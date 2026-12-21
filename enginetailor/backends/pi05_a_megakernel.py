"""Default-OFF strict-BF16 A-stage dual-GeGLU megakernel probe.

``ENGINETAILOR_PI05_A_MEGAKERNEL=dual_geglu`` temporarily replaces the 18
Gemma-300M A-stage MLPs while the manual denoise CUDA graph is warmed and
captured.  Each wrapper calls one original-weight Triton kernel for

    gate_proj(x), up_proj(x), gelu_tanh(gate_bf16)_bf16 * up_bf16

and then delegates to the original ``down_proj``.  Original gate/up/down
parameters are shared by reference; no packed or duplicate weights are
allocated, and the eager oracle is never swapped.

VERDICT: KEPT PROBE (default OFF).  The exact sm_87 kernel is offline-buildable
and removes two BF16 raw intermediates plus the standalone GeLU/multiply
dispatches.  Runtime qualification remains manager-GPU work; the measured
projection-pack composition result (+0.8 ms full) and the byte/kernel ceiling
make >=3 ms full-product savings possible only if this kernel also matches the
two cuBLAS GEMMs, not from launch deletion alone.
"""
from __future__ import annotations

import contextlib
import functools
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pi05_a_megakernel_probe import (
    A_GEGLU_CONFIGS,
    K,
    M,
    N,
    launch_a_dual_geglu,
)


_ENV = "ENGINETAILOR_PI05_A_MEGAKERNEL"
_CONFIG_ENV = "ENGINETAILOR_PI05_A_MEGAKERNEL_CONFIG"
_CACHE_ATTR = "_omoe_pi05_a_megakernel_dual_geglu_v1"
_OFF = frozenset(("", "0", "off", "false", "no"))
_DUAL = frozenset(("1", "on", "true", "yes", "dual", "dual_geglu"))
_CONFIG_BY_NAME = {config.name: config for config in A_GEGLU_CONFIGS}

# Resource-screened default only; CUDA-event timing must still select the
# target winner. BM64 reads each weight row once at M=50, while BN64/BK32 keeps
# the two FP32 accumulator tiles to 144 registers with no local spill on the
# explicit sm_87 offline build. The otherwise-similar BK64 variant uses 241.
DEFAULT_CONFIG = next(
    config
    for config in A_GEGLU_CONFIGS
    if (
        config.block_m,
        config.block_n,
        config.block_k,
        config.num_warps,
    )
    == (64, 64, 32, 4)
)


def a_megakernel_mode() -> str:
    """Return ``off`` or ``dual_geglu`` for the experimental product knob."""

    raw = os.environ.get(_ENV, "off").strip().lower().replace("-", "_")
    if raw in _OFF:
        return "off"
    if raw in _DUAL:
        return "dual_geglu"
    raise ValueError(f"{_ENV}={raw!r} not in {{off,dual_geglu}}")


def a_megakernel_enabled() -> bool:
    return a_megakernel_mode() == "dual_geglu"


def a_megakernel_config():
    """Resolve the bounded launch config without querying a CUDA device."""

    name = os.environ.get(_CONFIG_ENV, DEFAULT_CONFIG.name).strip().lower()
    try:
        return _CONFIG_BY_NAME[name]
    except KeyError as exc:
        choices = ",".join(sorted(_CONFIG_BY_NAME))
        raise ValueError(f"{_CONFIG_ENV}={name!r} not in {{{choices}}}") from exc


def a_megakernel_signature() -> tuple[str, str | None]:
    """Stable graph-cache key for mode/config transitions."""

    mode = a_megakernel_mode()
    return mode, a_megakernel_config().name if mode != "off" else None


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


def _is_exact_cuda_contract(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
) -> bool:
    return (
        x.is_cuda
        and _is_sm87(x.device)
        and gate_weight.is_cuda
        and up_weight.is_cuda
        and x.device == gate_weight.device == up_weight.device
        and x.dtype == gate_weight.dtype == up_weight.dtype == torch.bfloat16
        and x.ndim >= 2
        and x.shape[-1] == K
        and x.numel() == M * K
        and tuple(gate_weight.shape) == (N, K)
        and tuple(up_weight.shape) == (N, K)
        and x.is_contiguous()
        and gate_weight.stride(1) == 1
        and up_weight.stride(1) == 1
    )


@torch.library.custom_op("omoe_pi05::a_dual_geglu", mutates_args=())
def a_dual_geglu(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
) -> torch.Tensor:
    """Functional exact-shape dual projection + tanh-GeLU/multiply op."""

    if not _is_exact_cuda_contract(x, gate_weight, up_weight):
        return _reference_geglu(x, gate_weight, up_weight)
    output = launch_a_dual_geglu(
        x.reshape(M, K),
        gate_weight,
        up_weight,
        a_megakernel_config(),
    )
    return output.reshape((*x.shape[:-1], N))


@a_dual_geglu.register_fake
def _(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
) -> torch.Tensor:
    del up_weight
    return x.new_empty((*x.shape[:-1], gate_weight.shape[0]))


def _parameter_signature(module: nn.Module) -> tuple:
    weight = module.weight
    try:
        version = weight._version
    except RuntimeError:
        # Frozen weights created under inference_mode have no readable version
        # counter. Their storage + metadata identity is sufficient here.
        version = None
    return (
        weight.data_ptr(),
        tuple(weight.shape),
        weight.dtype,
        weight.device.type,
        weight.device.index,
        version,
    )


class _ADualGeGLUMLP(nn.Module):
    """Stable A-stage MLP wrapper sharing all three original projections."""

    def __init__(self, original: nn.Module):
        super().__init__()
        if (
            getattr(original.gate_proj, "bias", None) is not None
            or getattr(original.up_proj, "bias", None) is not None
            or getattr(original.down_proj, "bias", None) is not None
        ):
            raise ValueError("Pi05 A MLP unexpectedly has projection bias")
        self.gate_weight = original.gate_proj.weight
        self.up_weight = original.up_proj.weight
        self.down_proj = original.down_proj
        self.signature = (
            _parameter_signature(original.gate_proj),
            _parameter_signature(original.up_proj),
            id(original.down_proj),
        )

    def is_current(self, original: nn.Module) -> bool:
        return self.signature == (
            _parameter_signature(original.gate_proj),
            _parameter_signature(original.up_proj),
            id(original.down_proj),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = a_dual_geglu(x, self.gate_weight, self.up_weight)
        return self.down_proj(hidden)


def _cached_wrapper(mlp: nn.Module) -> _ADualGeGLUMLP:
    cached = getattr(mlp, _CACHE_ATTR, None)
    if not isinstance(cached, dict):
        cached = {}
        object.__setattr__(mlp, _CACHE_ATTR, cached)
    key = (
        _parameter_signature(mlp.gate_proj),
        _parameter_signature(mlp.up_proj),
        id(mlp.down_proj),
    )
    wrapper = cached.get(key)
    if not isinstance(wrapper, _ADualGeGLUMLP) or not wrapper.is_current(mlp):
        wrapper = _ADualGeGLUMLP(mlp)
        cached[key] = wrapper
    return wrapper


def _a_layers(net):
    return net.paligemma_with_expert.gemma_expert.model.layers


@contextlib.contextmanager
def install_a_megakernel(net, *, mode: str | None = None, keepalive=None):
    """Temporarily replace the 18 A-stage MLPs during graph capture only."""

    selected = a_megakernel_mode() if mode is None else mode
    if selected == "off":
        yield ()
        return
    if selected not in {"dual", "dual_geglu"}:
        raise ValueError(f"unsupported Pi05 A megakernel mode {selected!r}")

    from .pi05_quant_a import quant_enabled

    if quant_enabled():
        raise RuntimeError(
            f"{_ENV}=dual_geglu is strict-BF16 and requires ENGINETAILOR_PI05_QUANT=off"
        )
    projection_pack = os.environ.get("ENGINETAILOR_PI05_A_PROJ_PACK", "off").strip().lower()
    if projection_pack not in _OFF:
        raise RuntimeError(
            f"{_ENV}=dual_geglu consumes the separate original gate/up weights "
            "and requires ENGINETAILOR_PI05_A_PROJ_PACK=off"
        )

    saved = []
    pinned = []
    try:
        for layer in _a_layers(net):
            original = layer.mlp
            if isinstance(original, _ADualGeGLUMLP):
                pinned.append(original)
                continue
            wrapper = _cached_wrapper(original)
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
