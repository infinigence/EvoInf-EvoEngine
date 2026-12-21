"""Fused residual-add -> Gemma RMSNorm seams for the compact Pi05 L stage.

``ENGINETAILOR_PI05_L_RMSNORM=flashinfer_fused`` is a default-OFF, candidate-only
specialized L-prefix runner.  It keeps the first decoder input RMSNorm as the
original patched-Gemma expression, then folds every one of the 36 residual adds
into the norm that immediately consumes it:

* 18 attention residuals -> the same layer's post-attention norm;
* 17 MLP residuals -> the next layer's input norm;
* the final MLP residual -> the language model's final norm.

The runner still calls each original ``self_attn`` and current ``mlp`` module.
It therefore composes with compiled FlashInfer L attention, the custom
``down_proj``, dual-GeGLU, and the compiled-L outer CUDA graph.  Only the data
flow between those modules changes from ``add; norm`` to pinned FlashInfer
0.6.12 ``gemma_fused_add_rmsnorm``.

Two precision-risk modes use the identical runner but fuse only one seam class:
``flashinfer_fused_attn`` selects the 18 attention-to-post-norm seams, while
``flashinfer_fused_mlp`` selects the 17 MLP-to-next-input-norm seams plus the
final MLP-to-model-norm seam.  Unselected seams execute the literal original
BF16 add followed by the original norm module.

``flashinfer_fused_noclone`` is a lower-overhead, default-OFF 35-seam variant.
It deliberately leaves the first attention-to-post-norm seam literal.  That
first out-of-place BF16 add establishes an owned residual tensor, so the
remaining 35 mutation seams do not need the all-36 runner's protective prefix
clone.  The caller's prefix remains read-only, and a partially-mutating native
failure can still retry the whole prefix from that pristine input.

``triton_fused`` is the compile-visible, functional all-36 comparison.  Its
Triton kernel returns both the BF16-rounded updated residual and the Gemma
RMSNorm output, so it can fuse the first seam without mutating the caller's
prefix or paying the protective clone.  The add has an explicit BF16 landing;
only the following reduction and affine use FP32, with no ``rsqrt`` fast path.

FlashInfer 0.6.12 disables its own ``torch.library.custom_op`` decorator in the
pinned build.  The mutation-only custom op below makes both in-place outputs
explicit to AOTDispatcher/Inductor.  Unsupported contracts, setup failures, and
non-strict eager launch failures retain the original BF16-add followed by
FP32-reduction Gemma expression.  The eager oracle is never installed with this
runner.
"""
from __future__ import annotations

import contextlib
import inspect
import os
from typing import Any

import torch
from torch import nn

try:
    from .pi05_l_triton_add_rmsnorm import (
        l_add_gemma_rmsnorm_triton_cuda,
    )
except ImportError:  # pragma: no cover - Triton-less import-only environment
    l_add_gemma_rmsnorm_triton_cuda = None


M = 650
H = 2048
LAYERS = 18
EPS = 1e-6
FUSED_SEAMS = 2 * LAYERS
HALF_FUSED_SEAMS = LAYERS
NOCLONE_FUSED_SEAMS = FUSED_SEAMS - 1
PINNED_FLASHINFER_VERSION = "0.6.12"

_ENV = "ENGINETAILOR_PI05_L_RMSNORM"
_STRICT_ENV = "ENGINETAILOR_PI05_L_RMSNORM_STRICT"
_CACHE_ATTR = "_omoe_pi05_l_fused_rmsnorm_v1"
_OFF = frozenset(("", "0", "off", "false", "no"))
_FUSED_MODES = frozenset((
    "flashinfer_fused",
    "flashinfer_fused_attn",
    "flashinfer_fused_mlp",
    "flashinfer_fused_noclone",
    "triton_fused",
))
_MISSING = object()


class _NativeFusedRMSNormFailed(RuntimeError):
    """Internal signal requesting one literal whole-L retry."""


def l_rmsnorm_mode() -> str:
    """Return the canonical default-OFF compact-L RMSNorm mode."""

    raw = os.environ.get(_ENV, "off").strip().lower().replace("-", "_")
    if raw in _OFF:
        return "off"
    if raw in _FUSED_MODES:
        return raw
    allowed = ",".join(("off", *sorted(_FUSED_MODES)))
    raise ValueError(f"{_ENV}={raw!r} not in {{{allowed}}}")


def l_rmsnorm_enabled() -> bool:
    return l_rmsnorm_mode() != "off"


def l_rmsnorm_fused_seams(mode: str) -> int:
    """Return the exact number of native mutation seams selected by ``mode``."""

    if mode == "off":
        return 0
    if mode in ("flashinfer_fused", "triton_fused"):
        return FUSED_SEAMS
    if mode == "flashinfer_fused_noclone":
        return NOCLONE_FUSED_SEAMS
    if mode in ("flashinfer_fused_attn", "flashinfer_fused_mlp"):
        return HALF_FUSED_SEAMS
    raise ValueError(f"unsupported Pi05 L RMSNorm mode {mode!r}")


def l_rmsnorm_strict() -> bool:
    return (
        os.environ.get(_STRICT_ENV, "0").strip().lower()
        in ("1", "on", "true", "yes")
    )


def l_rmsnorm_compile_mode(net) -> str:
    """Return the mode actually installed for the current candidate call.

    Setup can fail closed while the environment still requests the fused mode.
    Keying the compile cache on the installed runner prevents an original-runner
    fallback graph from being silently reused if a later call can install the
    fused runner (and vice versa).
    """

    runner = net.__dict__.get("run_language_model_prefix")
    return runner.mode if isinstance(runner, _FusedLPrefixRunner) else "off"


def _reference_gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Literal regular norm from the pinned patched Gemma implementation."""

    variance = torch.mean(torch.square(x.float()), dim=-1, keepdim=True)
    normalized = x * torch.rsqrt(variance + float(eps))
    return (normalized * (1.0 + weight.float())).to(x.dtype)


def _reference_fused_add_rmsnorm(
    delta: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Faithful fallback with an explicit BF16 residual materialization."""

    updated_residual = residual + delta
    normalized = _reference_gemma_rmsnorm(updated_residual, weight, eps)
    return normalized, updated_residual


def _flashinfer_module():
    from .pi05_flashinfer_attn import _flashinfer

    return _flashinfer()


def validate_flashinfer_fused_api(
    *,
    require_version: str | None = PINNED_FLASHINFER_VERSION,
) -> tuple[str, inspect.Signature]:
    """Validate the pinned Gemma fused-add API without allocating or launching."""

    flashinfer = _flashinfer_module()
    version = str(getattr(flashinfer, "__version__", "unknown"))
    if require_version is not None and version != require_version:
        raise RuntimeError(
            f"FlashInfer {require_version} required, imported {version} from "
            f"{getattr(flashinfer, '__file__', '<unknown>')}"
        )
    function = getattr(getattr(flashinfer, "norm", None),
                       "gemma_fused_add_rmsnorm", None)
    if function is None:
        raise RuntimeError(
            "pinned FlashInfer lacks norm.gemma_fused_add_rmsnorm"
        )
    signature = inspect.signature(function)
    parameters = signature.parameters
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    missing = {
        name
        for name in ("input", "residual", "weight", "eps", "enable_pdl")
        if name not in parameters and not accepts_kwargs
    }
    if missing:
        raise RuntimeError(
            "FlashInfer Gemma fused-add API lacks: "
            + ", ".join(sorted(missing))
        )
    return version, signature


def _flashinfer_gemma_fused_add_rmsnorm(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    """Pinned native call; explicit PDL=False avoids an Orin capability probe."""

    _flashinfer_module().norm.gemma_fused_add_rmsnorm(
        input.reshape(-1, input.shape[-1]),
        residual.reshape(-1, residual.shape[-1]),
        weight,
        eps=float(eps),
        enable_pdl=False,
    )


@torch.library.custom_op(
    "omoe_pi05::l_gemma_fused_add_rmsnorm",
    mutates_args=("input", "residual"),
)
def l_gemma_fused_add_rmsnorm(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    """Mutation seam used by the specialized L runner.

    On return, ``residual`` is the BF16-rounded add and ``input`` is the
    Gemma-normalized value, matching FlashInfer's documented contract.
    """

    _flashinfer_gemma_fused_add_rmsnorm(input, residual, weight, eps)


@l_gemma_fused_add_rmsnorm.register_fake
def _(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    del input, residual, weight, eps


def _tensor_version(tensor: torch.Tensor) -> int | None:
    try:
        return int(tensor._version)
    except RuntimeError:
        return None


def _norm_signature(norm: nn.Module) -> tuple[Any, ...]:
    weight = norm.weight
    return (
        id(norm),
        weight.data_ptr(),
        tuple(weight.shape),
        weight.dtype,
        weight.device.type,
        weight.device.index,
        _tensor_version(weight),
        float(norm.eps),
        getattr(norm, "dense", _MISSING) is None,
    )


def _regular_norms(language_model) -> tuple[nn.Module, ...]:
    norms = []
    for layer in language_model.layers:
        norms.extend((layer.input_layernorm, layer.post_attention_layernorm))
    norms.append(language_model.norm)
    return tuple(norms)


def _runner_signature(language_model) -> tuple[Any, ...]:
    return (
        id(language_model),
        tuple(_norm_signature(norm) for norm in _regular_norms(language_model)),
    )


def _runtime_contract(
    delta: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> bool:
    return (
        delta.is_cuda
        and residual.is_cuda
        and weight.is_cuda
        and delta.device == residual.device == weight.device
        and delta.dtype == residual.dtype == weight.dtype == torch.bfloat16
        and delta.ndim >= 2
        and tuple(delta.shape) == tuple(residual.shape)
        and delta.shape[-1] == H
        and delta.numel() == M * H
        and tuple(weight.shape) == (H,)
        and delta.is_contiguous()
        and residual.is_contiguous()
        and weight.stride(0) == 1
        and float(eps) == EPS
    )


def _validate_product_contract(
    language_model,
    prefix_len: int,
    mode: str,
) -> None:
    """Fail closed unless this is the qualified compact sm_87 BF16 L stack."""

    if int(prefix_len) != M:
        raise RuntimeError(
            f"fused L RMSNorm requires compact prefix M={M}, got {prefix_len}"
        )
    layers = language_model.layers
    if len(layers) != LAYERS:
        raise RuntimeError(
            f"fused L RMSNorm requires {LAYERS} layers, got {len(layers)}"
        )
    norms = _regular_norms(language_model)
    if len(norms) != 2 * LAYERS + 1:
        raise RuntimeError("unexpected compact-L regular norm topology")
    for index, norm in enumerate(norms):
        if getattr(norm, "dense", _MISSING) is not None:
            raise RuntimeError(
                f"fused L RMSNorm refuses adaptive norm site {index}"
            )
        weight = getattr(norm, "weight", None)
        if weight is None:
            raise RuntimeError(f"regular norm site {index} has no weight")
        if (
            not weight.is_cuda
            or weight.dtype != torch.bfloat16
            or tuple(weight.shape) != (H,)
            or weight.stride(0) != 1
            or float(norm.eps) != EPS
        ):
            raise RuntimeError(
                f"regular norm site {index} violates BF16 H={H}/eps={EPS} contract"
            )
    device = norms[0].weight.device
    if any(norm.weight.device != device for norm in norms):
        raise RuntimeError("compact-L norm weights span multiple devices")
    if torch.cuda.get_device_capability(device) != (8, 7):
        raise RuntimeError(
            "fused L RMSNorm is qualified only for CUDA capability sm_87"
        )
    if mode == "triton_fused":
        from .pi05_l_triton_add_rmsnorm import (
            validate_triton_op_registration,
        )

        validate_triton_op_registration()
    else:
        from .pi05_flashinfer_attn import flashinfer_available

        if not flashinfer_available():
            raise RuntimeError(
                "pinned FlashInfer unavailable; set ANE_FLASHINFER_SITE to the "
                "qualified sm_87 build"
            )
        validate_flashinfer_fused_api()


class _FusedLPrefixRunner(nn.Module):
    """Stable whole-L runner carrying one materialized BF16 residual stream."""

    def __init__(
        self,
        language_model,
        *,
        mode: str = "flashinfer_fused",
        signature=None,
        native=True,
    ):
        super().__init__()
        if mode not in _FUSED_MODES:
            raise ValueError(f"unsupported Pi05 L RMSNorm mode {mode!r}")
        # Do not register a second copy of the frozen language model in the
        # checkpoint tree; this is a temporary candidate runner, not an owner.
        object.__setattr__(self, "_language_model", language_model)
        self.mode = mode
        self.fuse_attention = mode in (
            "flashinfer_fused",
            "flashinfer_fused_attn",
            "flashinfer_fused_noclone",
            "triton_fused",
        )
        self.fuse_mlp = mode in (
            "flashinfer_fused",
            "flashinfer_fused_mlp",
            "flashinfer_fused_noclone",
            "triton_fused",
        )
        self.triton_visible = mode == "triton_fused"
        self.bootstrap_plain_first = mode == "flashinfer_fused_noclone"
        self.no_prefix_clone = mode in (
            "flashinfer_fused_noclone",
            "triton_fused",
        )
        self.fused_seams = l_rmsnorm_fused_seams(mode)
        self.signature = (
            _runner_signature(language_model) if signature is None else signature
        )
        self.native = bool(native)
        self._native_failed = False
        self._failure_warned = False

    def is_current(self, language_model) -> bool:
        return (
            self._language_model is language_model
            and self.signature == _runner_signature(language_model)
        )

    def _add_then_norm(
        self,
        delta: torch.Tensor,
        residual: torch.Tensor,
        norm: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self.native
            and not self._native_failed
            and _runtime_contract(delta, residual, norm.weight, norm.eps)
        ):
            try:
                if self.triton_visible:
                    return l_add_gemma_rmsnorm_triton_cuda(
                        delta, residual, norm.weight
                    )
                else:
                    l_gemma_fused_add_rmsnorm(
                        delta, residual, norm.weight, float(norm.eps)
                    )
                    return delta, residual
            except Exception as exc:
                if l_rmsnorm_strict():
                    raise
                # Do not continue from possibly partially-mutated tensors.
                # ``forward`` catches this internal signal and replays the whole
                # L prefix from its pristine input with the native path disabled.
                self._native_failed = True
                if not self._failure_warned:
                    print(
                        "[pi05] L fused-add RMSNorm launch unavailable, "
                        "literal add+norm fallback: "
                        f"{type(exc).__name__}: "
                        f"{str(exc).splitlines()[0][:100]}"
                    )
                    self._failure_warned = True
                raise _NativeFusedRMSNormFailed(
                    "pinned FlashInfer fused-add RMSNorm failed"
                ) from exc
        return _reference_fused_add_rmsnorm(
            delta, residual, norm.weight, float(norm.eps)
        )

    @staticmethod
    def _plain_add_then_norm(
        delta: torch.Tensor,
        residual: torch.Tensor,
        norm: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Literal original seam used by the selectable 18-seam controls."""

        updated_residual = residual + delta
        normalized, gate = norm(updated_residual)
        if gate is not None:
            raise RuntimeError("regular compact-L norm returned a gate")
        return normalized, updated_residual

    def _run_once(
        self,
        prefix_embs: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        kv_buffer,
    ) -> torch.Tensor:
        lm_model = self._language_model
        layers = lm_model.layers
        residual = prefix_embs.to(
            dtype=layers[0].input_layernorm.weight.dtype
        )
        if not self.no_prefix_clone:
            # Keep a pristine source for a whole-prefix recovery if a native call
            # throws after partially mutating either operand. This one MxH copy
            # also preserves the original method's non-mutating input contract.
            residual = residual.clone()
        position_embeddings = lm_model.rotary_emb(residual, position_ids)
        cache_position = torch.arange(
            residual.shape[1], device=residual.device
        )

        # There is no preceding residual add for the first norm.  Keep the
        # patched-Gemma expression visible to Inductor instead of inserting a
        # standalone FlashInfer norm custom op.
        normalized, first_gate = layers[0].input_layernorm(residual)
        if first_gate is not None:
            raise RuntimeError("regular compact-L first norm returned a gate")

        for layer_index, layer in enumerate(layers):
            attention_delta, _ = layer.self_attn(
                hidden_states=normalized,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=kv_buffer,
                use_cache=True,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )
            # The no-clone variant bootstraps ownership with the first literal,
            # out-of-place BF16 add. From that point ``residual`` is private to
            # this invocation, so every later mutation seam is retry-safe.
            if self.fuse_attention and not (
                self.bootstrap_plain_first and layer_index == 0
            ):
                normalized, residual = self._add_then_norm(
                    attention_delta,
                    residual,
                    layer.post_attention_layernorm,
                )
            else:
                normalized, residual = self._plain_add_then_norm(
                    attention_delta,
                    residual,
                    layer.post_attention_layernorm,
                )
            mlp_delta = layer.mlp(normalized)
            next_norm = (
                layers[layer_index + 1].input_layernorm
                if layer_index + 1 < len(layers)
                else lm_model.norm
            )
            if self.fuse_mlp:
                normalized, residual = self._add_then_norm(
                    mlp_delta,
                    residual,
                    next_norm,
                )
            else:
                normalized, residual = self._plain_add_then_norm(
                    mlp_delta,
                    residual,
                    next_norm,
                )
        return normalized

    def forward(
        self,
        prefix_embs: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        kv_buffer,
    ) -> torch.Tensor:
        try:
            return self._run_once(
                prefix_embs,
                attention_mask,
                position_ids,
                kv_buffer,
            )
        except _NativeFusedRMSNormFailed:
            # All layer KV slots reached by the failed attempt are overwritten
            # by this complete literal retry. ``_native_failed`` prevents any
            # second native attempt in the same or later candidate call.
            return self._run_once(
                prefix_embs,
                attention_mask,
                position_ids,
                kv_buffer,
            )


def _cached_runner(language_model, mode: str) -> _FusedLPrefixRunner:
    cache = getattr(language_model, _CACHE_ATTR, None)
    if not isinstance(cache, dict):
        cache = {}
        object.__setattr__(language_model, _CACHE_ATTR, cache)
    cached = cache.get(mode)
    if (
        not isinstance(cached, _FusedLPrefixRunner)
        or not cached.is_current(language_model)
    ):
        cached = _FusedLPrefixRunner(language_model, mode=mode)
        cache[mode] = cached
    return cached


@contextlib.contextmanager
def install_l_fused_rmsnorm(
    net,
    *,
    prefix_len: int,
    mode: str | None = None,
    keepalive=None,
):
    """Temporarily install the stable specialized runner on the candidate only."""

    selected = l_rmsnorm_mode() if mode is None else mode
    if selected == "off":
        yield None
        return
    if selected not in _FUSED_MODES:
        raise ValueError(f"unsupported Pi05 L RMSNorm mode {selected!r}")

    language_model = (
        net.paligemma_with_expert.paligemma.language_model
    )
    _validate_product_contract(language_model, prefix_len, selected)
    runner = _cached_runner(language_model, selected)
    if keepalive is not None:
        keepalive.clear()
        keepalive.append(runner)

    attribute = "run_language_model_prefix"
    original = net.__dict__.get(attribute, _MISSING)
    object.__setattr__(net, attribute, runner)
    try:
        yield runner
    finally:
        if original is _MISSING:
            object.__delattr__(net, attribute)
        else:
            object.__setattr__(net, attribute, original)
