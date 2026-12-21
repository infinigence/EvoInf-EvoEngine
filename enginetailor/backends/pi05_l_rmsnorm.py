"""Default-OFF FlashInfer RMSNorm for the compact Pi05 L prefix.

``ENGINETAILOR_PI05_L_RMSNORM=flashinfer`` temporarily replaces only the 37 regular
Gemma-2B language norms (two per decoder layer plus the final norm) inside
``forward_candidate``. The action expert's adaptive norms and the eager oracle
are never touched.

The qualified fast contract is fixed to the current compact Orin path:
M=650, H=2048, contiguous CUDA BF16 on sm_87. Inputs are flattened to 2-D for
``flashinfer.norm.gemma_rmsnorm`` and restored to their original shape. The
FlashInfer 0.6.12 build disables its own torch custom-op registration, so this
module supplies a mutation-only custom-op seam around the preallocated output.
That keeps the native FlashInfer call inside the compiled L graph while leaving
the allocation visible to Dynamo/Inductor.

The default is OFF. Unsupported contracts and non-strict launch failures use
the literal patched-Gemma regular RMSNorm expression. Wrappers share the frozen
weight parameters, have stable cached identities, and are restored in
``finally`` after each candidate call.
"""
from __future__ import annotations

import contextlib
import functools
import os

import torch
import torch.nn as nn


M = 650
H = 2048
_ENV = "ENGINETAILOR_PI05_L_RMSNORM"
_STRICT_ENV = "ENGINETAILOR_PI05_L_RMSNORM_STRICT"
_CACHE_ATTR = "_omoe_pi05_l_rmsnorm_flashinfer_v1"
_OFF = frozenset(("", "0", "off", "false", "no"))
_FLASHINFER = frozenset(("1", "on", "true", "yes", "flashinfer", "fi"))
_FUSED = frozenset((
    "flashinfer_fused",
    "flashinfer_fused_attn",
    "flashinfer_fused_mlp",
    "flashinfer_fused_noclone",
    "triton_fused",
))


def l_rmsnorm_mode() -> str:
    """Return ``off`` or ``flashinfer`` for the product knob."""

    raw = os.environ.get(_ENV, "off").strip().lower().replace("-", "_")
    # The fused whole-L backend shares this product knob. Treat its modes as
    # disabled here so the candidate dispatcher can hand them to that backend
    # without making the legacy standalone wrapper parser reject them.
    if raw in _OFF or raw in _FUSED:
        return "off"
    if raw in _FLASHINFER:
        return "flashinfer"
    raise ValueError(f"{_ENV}={raw!r} not in {{off,flashinfer}}")


def l_rmsnorm_enabled() -> bool:
    return l_rmsnorm_mode() == "flashinfer"


def l_rmsnorm_strict() -> bool:
    return os.environ.get(_STRICT_ENV, "0").strip().lower() in (
        "1",
        "on",
        "true",
        "yes",
    )


def _reference_gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    x_float = x.float()
    variance = torch.mean(torch.square(x_float), dim=-1, keepdim=True)
    normalized = x_float * torch.rsqrt(variance + eps)
    return (normalized * (1.0 + weight.float())).to(x.dtype)


@functools.lru_cache(maxsize=None)
def _is_sm87(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device) == (8, 7)


def _has_exact_weight_contract(weight: torch.Tensor, eps: float) -> bool:
    return (
        weight.is_cuda
        and _is_sm87(weight.device)
        and weight.dtype == torch.bfloat16
        and tuple(weight.shape) == (H,)
        and weight.stride(0) == 1
        and float(eps) == 1e-6
    )


def _has_exact_input_contract(
    x: torch.Tensor,
    weight: torch.Tensor,
) -> bool:
    return (
        x.is_cuda
        and x.device == weight.device
        and x.dtype == torch.bfloat16
        and x.ndim >= 2
        and x.shape[-1] == H
        and x.numel() == M * H
        and x.is_contiguous()
    )


def _is_exact_cuda_contract(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> bool:
    return _has_exact_weight_contract(
        weight, eps
    ) and _has_exact_input_contract(x, weight)


def _flashinfer_available() -> bool:
    from .pi05_flashinfer_attn import flashinfer_available

    return flashinfer_available()


def _flashinfer_gemma_rmsnorm():
    from .pi05_flashinfer_attn import _flashinfer

    return _flashinfer().norm.gemma_rmsnorm


@torch.library.custom_op(
    "omoe_pi05::l_gemma_rmsnorm_flashinfer_out",
    mutates_args=("output",),
)
def _flashinfer_gemma_rmsnorm_out(
    x: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    eps: float,
) -> None:
    """Run FlashInfer into a caller-owned output buffer."""

    _flashinfer_gemma_rmsnorm()(
        x,
        weight,
        eps,
        out=output,
        # Orin does not support PDL. Supplying the fixed value also avoids a
        # per-launch capability probe inside FlashInfer.
        enable_pdl=False,
    )


@_flashinfer_gemma_rmsnorm_out.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    eps: float,
) -> None:
    del x, weight, output, eps


def l_gemma_rmsnorm_flashinfer(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Guarded fixed-shape FlashInfer norm with literal fallback."""

    if not _is_exact_cuda_contract(x, weight, eps):
        return _reference_gemma_rmsnorm(x, weight, eps)
    output = torch.empty_like(x)
    try:
        _flashinfer_gemma_rmsnorm_out(
            x.reshape(M, H),
            weight,
            output.reshape(M, H),
            float(eps),
        )
    except Exception:
        if l_rmsnorm_strict():
            raise
        return _reference_gemma_rmsnorm(x, weight, eps)
    return output


def _parameter_signature(module: nn.Module) -> tuple:
    weight = module.weight
    try:
        version = weight._version
    except RuntimeError:
        version = None
    return (
        weight.data_ptr(),
        tuple(weight.shape),
        weight.dtype,
        weight.device.type,
        weight.device.index,
        version,
        float(module.eps),
    )


class _FlashInferGemmaRMSNorm(nn.Module):
    """Stable drop-in wrapper for patched regular GemmaRMSNorm."""

    def __init__(self, original: nn.Module):
        super().__init__()
        if getattr(original, "dense", None) is not None:
            raise ValueError("Pi05 L RMSNorm integration refuses adaptive norms")
        self.weight = original.weight
        self.eps = float(original.eps)
        self.dense = None
        # Resolve hardware and weight guards before Dynamo traces the forward.
        self.fast_weight = _has_exact_weight_contract(self.weight, self.eps)
        self.signature = _parameter_signature(original)

    def is_current(self, original: nn.Module) -> bool:
        return (
            getattr(original, "dense", None) is None
            and self.signature == _parameter_signature(original)
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None]:
        if (
            cond is None
            and self.fast_weight
            and _has_exact_input_contract(x, self.weight)
        ):
            output = torch.empty_like(x)
            try:
                _flashinfer_gemma_rmsnorm_out(
                    x.reshape(M, H),
                    self.weight,
                    output.reshape(M, H),
                    self.eps,
                )
                return output, None
            except Exception:
                if l_rmsnorm_strict():
                    raise
        return _reference_gemma_rmsnorm(x, self.weight, self.eps), None


def _cached_wrapper(norm: nn.Module) -> _FlashInferGemmaRMSNorm:
    cached = getattr(norm, _CACHE_ATTR, None)
    if (
        not isinstance(cached, _FlashInferGemmaRMSNorm)
        or not cached.is_current(norm)
    ):
        cached = _FlashInferGemmaRMSNorm(norm)
        object.__setattr__(norm, _CACHE_ATTR, cached)
    return cached


def _l_norm_slots(net):
    lm_model = net.paligemma_with_expert.paligemma.language_model
    for layer in lm_model.layers:
        yield layer, "input_layernorm"
        yield layer, "post_attention_layernorm"
    yield lm_model, "norm"


@contextlib.contextmanager
def install_l_rmsnorm(net, *, mode: str | None = None, keepalive=None):
    """Temporarily replace only regular L-stage norms with stable wrappers."""

    selected = l_rmsnorm_mode() if mode is None else mode
    if selected == "off":
        yield ()
        return
    if selected != "flashinfer":
        raise ValueError(f"unsupported Pi05 L RMSNorm mode {selected!r}")
    if not _flashinfer_available():
        raise RuntimeError(
            "FlashInfer RMSNorm unavailable; set ANE_FLASHINFER_SITE to the "
            "pinned sm_87 build"
        )

    saved = []
    pinned = []
    try:
        for owner, attribute in _l_norm_slots(net):
            original = getattr(owner, attribute)
            if isinstance(original, _FlashInferGemmaRMSNorm):
                pinned.append(original)
                continue
            wrapper = _cached_wrapper(original)
            saved.append((owner, attribute, original))
            setattr(owner, attribute, wrapper)
            pinned.append(wrapper)
        if keepalive is not None:
            keepalive.clear()
            keepalive.extend(pinned)
        yield tuple(pinned)
    finally:
        for owner, attribute, original in reversed(saved):
            setattr(owner, attribute, original)
