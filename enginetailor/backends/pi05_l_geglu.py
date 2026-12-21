"""Default-OFF compact-L dual-GeGLU integration for Pi05 on sm_87.

``ENGINETAILOR_PI05_L_GEGLU=dual`` replaces each of the 18 Gemma-2B MLP modules only
inside ``forward_candidate``. The wrapper calls one opaque functional custom
op for the gate/up projections plus tanh-GeLU/multiply, then delegates to the
*current* ``down_proj``. ``dual_visible`` is an independent default-OFF
comparison mode backed by ``torch.library.triton_op`` + ``wrap_triton``:
AOTDispatcher exposes its allocation and Triton launch to Inductor instead of
leaving an opaque fallback node. Both modes compose with the accepted
``ENGINETAILOR_PI05_CUSTOM_OPS=down`` wrapper and share the same measured kernel/config.

The selected kernel is the manager-measured exact-shape winner:

    M=650, K=2048, N=16384, BM=64, BN=128, BK=64, W=4, stages=3
    69.139 -> 61.608 ms for the 18-layer front-end chain
    saving=7.530 ms, speedup=1.1222x, relerr=6.173e-3

The default is OFF. The eager oracle is never swapped. Wrappers have stable
cached identities, share the frozen gate/up parameters without copies, and are
restored in ``finally`` after every candidate call.  CPU, other shapes/dtypes,
and other devices execute the faithful two-linear tanh-GeLU fallback.
"""
from __future__ import annotations

import contextlib
import functools
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton

    _HAVE_TRITON = True
except Exception:  # pragma: no cover - CPU smoke may lack a usable CUDA JIT
    triton = None
    _HAVE_TRITON = False
from torch.library import triton_op, wrap_triton

from .pi05_l_geglu_probe import (
    K,
    M,
    N,
    DUAL_GEGLU_CONFIGS,
    _dual_geglu_kernel,
    launch_dual_geglu,
)


_ENV = "ENGINETAILOR_PI05_L_GEGLU"
_CACHE_ATTR = "_omoe_pi05_l_geglu_dual_v1"
_OFF = frozenset(("", "0", "off", "false", "no"))
_DUAL = frozenset(("1", "on", "true", "yes", "dual"))
_VISIBLE = frozenset(("dual_visible", "visible", "traceable"))
BEST_DUAL_CONFIG = next(
    config
    for config in DUAL_GEGLU_CONFIGS
    if (
        config.block_m,
        config.block_n,
        config.block_k,
        config.num_warps,
    )
    == (64, 128, 64, 4)
)


def l_geglu_mode() -> str:
    """Return ``off``, ``dual`` or ``dual_visible`` for the product knob."""

    raw = os.environ.get(_ENV, "off").strip().lower().replace("-", "_")
    if raw in _OFF:
        return "off"
    if raw in _DUAL:
        return "dual"
    if raw in _VISIBLE:
        return "dual_visible"
    raise ValueError(f"{_ENV}={raw!r} not in {{off,dual,dual_visible}}")


def l_geglu_enabled() -> bool:
    return l_geglu_mode() != "off"


def l_geglu_strict() -> bool:
    return os.environ.get(
        "ENGINETAILOR_PI05_L_GEGLU_STRICT", "0"
    ).strip().lower() in ("1", "on", "true", "yes")


def _reference_geglu(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
) -> torch.Tensor:
    gate = F.linear(x, gate_weight)
    up = F.linear(x, up_weight)
    return F.gelu(gate, approximate="tanh") * up


@functools.lru_cache(maxsize=None)
def _is_sm87(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device) == (8, 7)


def _has_exact_weight_contract(
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
) -> bool:
    return (
        gate_weight.is_cuda
        and up_weight.is_cuda
        and gate_weight.device == up_weight.device
        and _is_sm87(gate_weight.device)
        and gate_weight.dtype == up_weight.dtype == torch.bfloat16
        and tuple(gate_weight.shape) == (N, K)
        and tuple(up_weight.shape) == (N, K)
        and gate_weight.stride(1) == 1
        and up_weight.stride(1) == 1
    )


def _has_exact_input_contract(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
) -> bool:
    return (
        x.is_cuda
        and x.device == gate_weight.device
        and x.dtype == torch.bfloat16
        and x.ndim >= 2
        and x.shape[-1] == K
        and x.numel() == M * K
        and x.is_contiguous()
    )


def _is_exact_cuda_contract(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
) -> bool:
    return _has_exact_weight_contract(
        gate_weight, up_weight
    ) and _has_exact_input_contract(x, gate_weight)


@torch.library.custom_op("omoe_pi05::l_dual_geglu", mutates_args=())
def l_dual_geglu(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
) -> torch.Tensor:
    """Functional opaque dual projection + tanh-GeLU/multiply custom op.

    Only the manager-qualified compact CUDA BF16 contract dispatches to Triton.
    Every other contract executes the literal model expression.
    """

    if not _is_exact_cuda_contract(x, gate_weight, up_weight):
        return _reference_geglu(x, gate_weight, up_weight)
    try:
        output = launch_dual_geglu(
            x.reshape(M, K),
            gate_weight,
            up_weight,
            BEST_DUAL_CONFIG,
        )
    except Exception:
        if l_geglu_strict():
            raise
        return _reference_geglu(x, gate_weight, up_weight)
    return output.reshape((*x.shape[:-1], N))


@l_dual_geglu.register_fake
def _(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
) -> torch.Tensor:
    del up_weight
    return x.new_empty((*x.shape[:-1], gate_weight.shape[0]))


if _HAVE_TRITON:

    @triton_op(
        "omoe_pi05::l_dual_geglu_visible_cuda",
        mutates_args={},
    )
    def l_dual_geglu_visible_cuda(
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        up_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Compile-visible exact-contract dual kernel.

        Unlike :func:`l_dual_geglu`, AOTDispatcher decomposes this operator into a
        visible allocation plus a wrapped Triton launch, so Inductor can own buffer
        planning and scheduling. Callers must guard the fixed CUDA BF16 contract.
        """

        x_2d = x.reshape(M, K)
        output = torch.empty(
            (*x.shape[:-1], N),
            device=x.device,
            dtype=x.dtype,
        )
        output_2d = output.reshape(M, N)
        grid = (
            triton.cdiv(M, BEST_DUAL_CONFIG.block_m)
            * triton.cdiv(N, BEST_DUAL_CONFIG.block_n),
        )
        wrap_triton(_dual_geglu_kernel)[grid](
            x_2d,
            gate_weight,
            up_weight,
            output_2d,
            M,
            N,
            K,
            x_2d.stride(0),
            x_2d.stride(1),
            gate_weight.stride(0),
            gate_weight.stride(1),
            up_weight.stride(0),
            up_weight.stride(1),
            output_2d.stride(0),
            output_2d.stride(1),
            BLOCK_M=BEST_DUAL_CONFIG.block_m,
            BLOCK_N=BEST_DUAL_CONFIG.block_n,
            BLOCK_K=BEST_DUAL_CONFIG.block_k,
            GROUP_M=BEST_DUAL_CONFIG.group_m,
            num_warps=BEST_DUAL_CONFIG.num_warps,
            num_stages=BEST_DUAL_CONFIG.num_stages,
        )
        return output



else:  # pragma: no cover - import-only environments

    def l_dual_geglu_visible_cuda(*args, **kwargs):
        raise RuntimeError(
            "Triton is required for ENGINETAILOR_PI05_L_GEGLU=dual_visible"
        )


def l_dual_geglu_visible(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
) -> torch.Tensor:
    """Guarded visible variant with the same strict/fallback contract."""

    if not _is_exact_cuda_contract(x, gate_weight, up_weight):
        return _reference_geglu(x, gate_weight, up_weight)
    try:
        return l_dual_geglu_visible_cuda(x, gate_weight, up_weight)
    except Exception:
        if l_geglu_strict():
            raise
        return _reference_geglu(x, gate_weight, up_weight)


def _parameter_signature(module: nn.Module) -> tuple:
    weight = module.weight
    try:
        version = weight._version
    except RuntimeError:
        # Parameters created/loaded under inference_mode deliberately have no
        # version counter. Their frozen pointer/shape/dtype/device are enough.
        version = None
    return (
        weight.data_ptr(),
        tuple(weight.shape),
        weight.dtype,
        weight.device.type,
        weight.device.index,
        version,
    )


class _DualGeGLUMLP(nn.Module):
    """Stable whole-MLP wrapper sharing original parameters and current down."""

    def __init__(self, original: nn.Module, mode: str):
        super().__init__()
        if (
            getattr(original.gate_proj, "bias", None) is not None
            or getattr(original.up_proj, "bias", None) is not None
            or getattr(original.down_proj, "bias", None) is not None
        ):
            raise ValueError("Pi05 compact L MLP unexpectedly has projection bias")
        self.gate_weight = original.gate_proj.weight
        self.up_weight = original.up_proj.weight
        self.down_proj = original.down_proj
        self.mode = mode
        # Resolve the hardware/weight half of the fixed contract once, outside
        # Dynamo tracing. The visible forward then contains only tensor
        # metadata guards plus the decomposable triton_op.
        self.visible_fast_weights = (
            mode == "dual_visible"
            and _has_exact_weight_contract(
                self.gate_weight, self.up_weight
            )
        )
        self.signature = (
            mode,
            _parameter_signature(original.gate_proj),
            _parameter_signature(original.up_proj),
            id(original.down_proj),
        )

    def is_current(self, original: nn.Module, mode: str) -> bool:
        return self.signature == (
            mode,
            _parameter_signature(original.gate_proj),
            _parameter_signature(original.up_proj),
            id(original.down_proj),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "dual_visible":
            if self.visible_fast_weights and _has_exact_input_contract(
                x, self.gate_weight
            ):
                try:
                    hidden = l_dual_geglu_visible_cuda(
                        x, self.gate_weight, self.up_weight
                    )
                except Exception:
                    if l_geglu_strict():
                        raise
                    hidden = _reference_geglu(
                        x, self.gate_weight, self.up_weight
                    )
            else:
                hidden = _reference_geglu(
                    x, self.gate_weight, self.up_weight
                )
        else:
            hidden = l_dual_geglu(x, self.gate_weight, self.up_weight)
        return self.down_proj(hidden)


def _cached_wrapper(mlp: nn.Module, mode: str) -> _DualGeGLUMLP:
    cached = getattr(mlp, _CACHE_ATTR, None)
    if not isinstance(cached, dict):
        cached = {}
        object.__setattr__(mlp, _CACHE_ATTR, cached)
    key = (
        mode,
        _parameter_signature(mlp.gate_proj),
        _parameter_signature(mlp.up_proj),
        id(mlp.down_proj),
    )
    wrapper = cached.get(key)
    if (
        not isinstance(wrapper, _DualGeGLUMLP)
        or not wrapper.is_current(mlp, mode)
    ):
        wrapper = _DualGeGLUMLP(mlp, mode)
        cached[key] = wrapper
    return wrapper


def _l_layers(net):
    return net.paligemma_with_expert.paligemma.language_model.layers


@contextlib.contextmanager
def install_l_geglu(net, *, mode: str | None = None, keepalive=None):
    """Temporarily replace the 18 L-stage MLPs with stable dual wrappers."""

    selected = l_geglu_mode() if mode is None else mode
    if selected == "off":
        yield ()
        return
    if selected not in ("dual", "dual_visible"):
        raise ValueError(f"unsupported Pi05 L GeGLU mode {selected!r}")

    from .pi05_l_gate_up_pack import l_gate_up_pack_mode
    from .pi05_quant_l import quant_l_mode

    if quant_l_mode() not in _OFF:
        raise RuntimeError(
            f"{_ENV}={selected} is strict-BF16 and requires "
            "ENGINETAILOR_PI05_QUANT_L=off"
        )
    if l_gate_up_pack_mode() != "off":
        raise RuntimeError(
            f"{_ENV}={selected} requires ENGINETAILOR_PI05_L_GATE_UP_PACK=off"
        )

    saved = []
    pinned = []
    try:
        for layer in _l_layers(net):
            original = layer.mlp
            if isinstance(original, _DualGeGLUMLP):
                pinned.append(original)
                continue
            wrapper = _cached_wrapper(original, selected)
            saved.append((layer, original))
            layer.mlp = wrapper
            pinned.append(wrapper)
        if keepalive is not None:
            keepalive.clear()
            keepalive.extend(pinned)
        yield tuple(pinned)
    finally:
        for layer, original in reversed(saved):
            layer.mlp = original
