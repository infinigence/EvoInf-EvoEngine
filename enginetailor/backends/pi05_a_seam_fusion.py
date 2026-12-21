"""Default-OFF strict-BF16 residual→AdaRMS seam fusion for manual Pi05 A.

``ENGINETAILOR_PI05_A_SEAM_FUSION=resid_adarms`` is installed only while
``Pi05DenoiseGraph`` warms and captures the action expert.  It defers each
adaptive ``_gated_residual(x, y, gate)`` until the immediately following
AdaRMSNorm, then emits one Triton kernel that:

1. computes the accepted fused-A residual FMA,
2. explicitly rounds and stores that residual as BF16,
3. reloads the same rounded value logically for the FP32 RMS reduction,
4. reads scale/shift/the next gate directly from the existing modulation table,
5. stores the normalized BF16 value and broadcast BF16 gate.

The explicit BF16 round before RMS is load-bearing: it preserves the tensor seam
between the existing ``_fma_kernel`` and ``_adarms_kernel``.  The materialized
residual is also returned because the Gemma block reuses it around the MLP.

Call graph (patched Gemma action expert):

    input norm                         table-direct AdaRMS (first layer only)
      -> attention
      -> gated residual ─┐
                         ├-> seam kernel -> residual + post-attn norm + gate
      -> MLP             │
      -> gated residual ─┘
                         └-> next input norm (or final norm): seam kernel

At 18 layers × 10 steps this replaces 360 residual-FMA + 360 table gathers +
360 AdaRMS launches with 360 seam launches.  The 10 first-input norms use the
table-direct kernel, removing their gathers too: 1,100 launches become 370,
for a deterministic reduction of 730 launches/action.

The carrier is a plain Python object, never a Tensor subclass, and exists only
during manual CUDA-graph capture.  Unsupported contracts materialize through
the saved residual function and call the saved norm.  All module/function swaps
are restored in ``finally``; an exception therefore falls through the existing
candidate-graph recovery with the eager oracle untouched.

VERDICT: KEPT PROBE (default OFF).  The exact sm_87 kernels are driver-free
offline-buildable.  Runtime/e2e qualification remains manager-owned GPU work.
"""
from __future__ import annotations

import contextlib
import os
from typing import Callable

import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except Exception:  # pragma: no cover - Triton is present in the pinned target env
    _HAVE_TRITON = False


_ENV = "ENGINETAILOR_PI05_A_SEAM_FUSION"
_OFF = frozenset(("", "0", "off", "false", "no"))
_ON = frozenset(("1", "on", "true", "yes", "resid_adarms", "strict_bf16"))
_VERSION = "v1"

ACTION_ROWS = 50
ACTION_WIDTH = 1024
ACTION_LAYERS = 18
FLOW_STEPS = 10
RESIDUAL_NORM_SITES = 2 * ACTION_LAYERS
TABLE_ONLY_SITES = 1
BASELINE_LAUNCHES_PER_ACTION = (
    RESIDUAL_NORM_SITES * FLOW_STEPS * 3
    + TABLE_ONLY_SITES * FLOW_STEPS * 2
)
FUSED_LAUNCHES_PER_ACTION = (
    RESIDUAL_NORM_SITES + TABLE_ONLY_SITES
) * FLOW_STEPS
REMOVED_LAUNCHES_PER_ACTION = (
    BASELINE_LAUNCHES_PER_ACTION - FUSED_LAUNCHES_PER_ACTION
)


def a_seam_fusion_mode() -> str:
    """Return the canonical experimental product mode (default ``off``)."""

    raw = os.environ.get(_ENV, "off").strip().lower().replace("-", "_")
    if raw in _OFF:
        return "off"
    if raw in _ON:
        return "resid_adarms"
    raise ValueError(f"{_ENV}={raw!r} not in {{off,resid_adarms}}")


def a_seam_fusion_enabled() -> bool:
    return a_seam_fusion_mode() == "resid_adarms"


def a_seam_fusion_signature() -> tuple[str, str | None]:
    """Stable graph/compile-cache key for mode transitions."""

    mode = a_seam_fusion_mode()
    return mode, _VERSION if mode != "off" else None


def _next_pow2(value: int) -> int:
    block = 1
    while block < value:
        block <<= 1
    return block


def _cached_modulation_source(dense):
    """Return only the existing AdaRMS-table wrapper's exact source tensors."""

    from .pi05_adarms_table import _CachedModulationDense

    if not isinstance(dense, _CachedModulationDense):
        return None
    return dense._table, dense._step_idx


def _valid_table_layout(
    table: torch.Tensor,
    step_idx: torch.Tensor,
    width: int,
) -> bool:
    return (
        torch.is_tensor(table)
        and table.dim() == 2
        and table.shape[0] > 0
        and table.shape[1] == 3 * width
        and table.stride(0) > 0
        and table.stride(1) > 0
        and torch.is_tensor(step_idx)
        and step_idx.dim() == 1
        and step_idx.numel() == 1
        and step_idx.dtype == torch.long
        and step_idx.is_contiguous()
    )


def _cpu_table_row(
    table: torch.Tensor,
    step_idx: torch.Tensor,
    width: int,
    ndim: int,
):
    """CPU/mock reference only; CUDA reads the device index inside Triton."""

    step = int(step_idx.reshape(-1)[0].item())
    step = min(max(step, 0), table.shape[0] - 1)
    row = table[step : step + 1]
    if ndim == 3:
        row = row.unsqueeze(1)
    return (
        row[..., :width],
        row[..., width : 2 * width],
        row[..., 2 * width : 3 * width],
    )


def _reference_adarms_from_table(
    x: torch.Tensor,
    table: torch.Tensor,
    step_idx: torch.Tensor,
    eps: float,
):
    """Literal table-direct AdaRMS math used by CPU/mock tests."""

    width = x.shape[-1]
    scale, shift, gate = _cpu_table_row(table, step_idx, width, x.dim())
    value = x.to(torch.float32)
    variance = torch.mean(value * value, dim=-1, keepdim=True)
    normed = value * torch.rsqrt(variance + eps)
    normed = normed * (1.0 + scale.to(torch.float32))
    normed = normed + shift.to(torch.float32)
    return normed.to(x.dtype), gate.to(x.dtype)


def _reference_residual_adarms_from_table(
    x: torch.Tensor,
    y: torch.Tensor,
    residual_gate: torch.Tensor,
    table: torch.Tensor,
    step_idx: torch.Tensor,
    eps: float,
):
    """Literal strict-BF16 seam reference used by CPU/mock tests.

    The conversion to ``x.dtype`` before the RMS reduction is the explicit
    residual landing that the CUDA kernel preserves.
    """

    residual = (
        x.to(torch.float32)
        + y.to(torch.float32) * residual_gate.to(torch.float32)
    ).to(x.dtype)
    normed, next_gate = _reference_adarms_from_table(
        residual,
        table,
        step_idx,
        eps,
    )
    return residual, normed, next_gate


if _HAVE_TRITON:

    @triton.jit
    def _adarms_table_direct_kernel(
        x_ptr,
        table_ptr,
        step_idx_ptr,
        norm_ptr,
        next_gate_ptr,
        rows,
        width,
        table_rows,
        eps,
        sxm,
        sxw,
        stn,
        stw,
        snm,
        snw,
        BLOCK: tl.constexpr,
    ):
        """First input norm: direct table row + RMS/affine/gate, one launch."""

        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < width
        step = tl.load(step_idx_ptr)
        step = tl.minimum(tl.maximum(step, 0), table_rows - 1)
        modulation = table_ptr + step * stn

        value = tl.load(
            x_ptr + row * sxm + cols * sxw,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        variance = tl.sum(value * value, axis=0) / width
        inv_rms = 1.0 / tl.sqrt(variance + eps)
        scale = tl.load(
            modulation + cols * stw,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        shift = tl.load(
            modulation + (cols + width) * stw,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        output = value * inv_rms
        output = output * (1.0 + scale) + shift
        gate_mask = mask & (row == 0)
        next_gate = tl.load(
            modulation + (cols + 2 * width) * stw,
            mask=gate_mask,
            other=0.0,
        )
        tl.store(
            norm_ptr + row * snm + cols * snw,
            output.to(norm_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(next_gate_ptr + cols, next_gate, mask=gate_mask)


    @triton.jit
    def _residual_adarms_table_kernel(
        x_ptr,
        y_ptr,
        residual_gate_ptr,
        table_ptr,
        step_idx_ptr,
        residual_ptr,
        norm_ptr,
        next_gate_ptr,
        rows,
        width,
        table_rows,
        eps,
        sxm,
        sxw,
        sym,
        syw,
        stn,
        stw,
        srm,
        srw,
        snm,
        snw,
        BLOCK: tl.constexpr,
    ):
        """Residual FMA + explicit BF16 landing + table AdaRMS + next gate."""

        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < width

        x = tl.load(
            x_ptr + row * sxm + cols * sxw,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        y = tl.load(
            y_ptr + row * sym + cols * syw,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        residual_gate = tl.load(
            residual_gate_ptr + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)

        # Strict seam: match the accepted standalone fused-A FMA, then preserve
        # its BF16 output boundary before the following RMS reduction.
        residual_fp32 = x + y * residual_gate
        residual_bf16 = residual_fp32.to(tl.bfloat16)
        tl.store(
            residual_ptr + row * srm + cols * srw,
            residual_bf16,
            mask=mask,
        )
        landed = residual_bf16.to(tl.float32)
        variance = tl.sum(landed * landed, axis=0) / width
        inv_rms = 1.0 / tl.sqrt(variance + eps)

        step = tl.load(step_idx_ptr)
        step = tl.minimum(tl.maximum(step, 0), table_rows - 1)
        modulation = table_ptr + step * stn
        scale = tl.load(
            modulation + cols * stw,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        shift = tl.load(
            modulation + (cols + width) * stw,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        output = landed * inv_rms
        output = output * (1.0 + scale) + shift

        gate_mask = mask & (row == 0)
        next_gate = tl.load(
            modulation + (cols + 2 * width) * stw,
            mask=gate_mask,
            other=0.0,
        )
        tl.store(
            norm_ptr + row * snm + cols * snw,
            output.to(norm_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(next_gate_ptr + cols, next_gate, mask=gate_mask)


def _exact_table_cuda_contract(
    x: torch.Tensor,
    table: torch.Tensor,
    step_idx: torch.Tensor,
) -> bool:
    width = x.shape[-1]
    return (
        _HAVE_TRITON
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() == 3
        and x.shape[0] == 1
        and x.shape[1] == ACTION_ROWS
        and width == ACTION_WIDTH
        and x.stride(-1) == 1
        and _valid_table_layout(table, step_idx, width)
        and table.is_cuda
        and table.dtype == torch.bfloat16
        and table.device == x.device
        and step_idx.is_cuda
        and step_idx.device == x.device
    )


def adarms_from_table(
    x: torch.Tensor,
    table: torch.Tensor,
    step_idx: torch.Tensor,
    eps: float,
):
    """Return table-direct ``(normed, gate)`` or ``None`` if unsupported.

    CPU tensors intentionally execute the literal reference for mock validation.
    CUDA tensors never gather or copy a modulation row outside the kernel.
    """

    if not x.is_cuda:
        if (
            x.dtype == torch.bfloat16
            and x.dim() in (2, 3)
            and _valid_table_layout(table, step_idx, x.shape[-1])
            and not table.is_cuda
            and not step_idx.is_cuda
        ):
            return _reference_adarms_from_table(x, table, step_idx, eps)
        return None
    if not _exact_table_cuda_contract(x, table, step_idx):
        return None

    width = x.shape[-1]
    x2 = x.reshape(-1, width)
    rows = x2.shape[0]
    normed = torch.empty_like(x2)
    gate = torch.empty((1, 1, width), device=x.device, dtype=x.dtype)
    _adarms_table_direct_kernel[(rows,)](
        x2,
        table,
        step_idx,
        normed,
        gate,
        rows,
        width,
        table.shape[0],
        float(eps),
        x2.stride(0),
        x2.stride(1),
        table.stride(0),
        table.stride(1),
        normed.stride(0),
        normed.stride(1),
        BLOCK=_next_pow2(width),
        num_warps=4,
    )
    return normed.reshape_as(x), gate


def residual_adarms_from_table(
    x: torch.Tensor,
    y: torch.Tensor,
    residual_gate: torch.Tensor,
    table: torch.Tensor,
    step_idx: torch.Tensor,
    eps: float,
):
    """Return ``(landed_residual, normed, next_gate)`` or ``None``.

    The CUDA fast path accepts only the fixed manual-A BF16 contract.  It creates
    no contiguous copies: an unexpected layout falls back to the saved kernels.
    """

    if not x.is_cuda:
        if (
            x.dtype == y.dtype == residual_gate.dtype == torch.bfloat16
            and x.shape == y.shape
            and x.dim() in (2, 3)
            and residual_gate.numel() == x.shape[-1]
            and _valid_table_layout(table, step_idx, x.shape[-1])
            and not y.is_cuda
            and not residual_gate.is_cuda
            and not table.is_cuda
            and not step_idx.is_cuda
        ):
            return _reference_residual_adarms_from_table(
                x,
                y,
                residual_gate,
                table,
                step_idx,
                eps,
            )
        return None

    if (
        not _exact_table_cuda_contract(x, table, step_idx)
        or not y.is_cuda
        or y.device != x.device
        or y.dtype != torch.bfloat16
        or y.shape != x.shape
        or y.stride(-1) != 1
        or not residual_gate.is_cuda
        or residual_gate.device != x.device
        or residual_gate.dtype != torch.bfloat16
        or residual_gate.numel() != ACTION_WIDTH
        or not residual_gate.is_contiguous()
    ):
        return None

    width = x.shape[-1]
    x2 = x.reshape(-1, width)
    y2 = y.reshape(-1, width)
    gate1 = residual_gate.reshape(-1)
    rows = x2.shape[0]
    residual = torch.empty_like(x2)
    normed = torch.empty_like(x2)
    next_gate = torch.empty((1, 1, width), device=x.device, dtype=x.dtype)
    _residual_adarms_table_kernel[(rows,)](
        x2,
        y2,
        gate1,
        table,
        step_idx,
        residual,
        normed,
        next_gate,
        rows,
        width,
        table.shape[0],
        float(eps),
        x2.stride(0),
        x2.stride(1),
        y2.stride(0),
        y2.stride(1),
        table.stride(0),
        table.stride(1),
        residual.stride(0),
        residual.stride(1),
        normed.stride(0),
        normed.stride(1),
        BLOCK=_next_pow2(width),
        num_warps=4,
    )
    return residual.reshape_as(x), normed.reshape_as(x), next_gate


class _ResidualSeam:
    """Deferred adaptive residual, consumed by the immediately following norm."""

    __slots__ = ("x", "y", "gate", "_fallback", "_materialized")

    def __init__(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        gate: torch.Tensor,
        fallback: Callable,
    ):
        self.x = x
        self.y = y
        self.gate = gate
        self._fallback = fallback
        self._materialized = None

    def materialize(self) -> torch.Tensor:
        if self._materialized is None:
            self._materialized = self._fallback(self.x, self.y, self.gate)
        return self._materialized


def _materialize(value):
    return value.materialize() if isinstance(value, _ResidualSeam) else value


def defer_gated_residual(x, y, gate, *, fallback: Callable):
    """Signature-compatible capture-scope replacement for ``_gated_residual``."""

    if x is None and y is None:
        return fallback(x, y, gate)
    x = _materialize(x)
    if (
        not torch.is_tensor(x)
        or not torch.is_tensor(y)
        or not torch.is_tensor(gate)
        or x.shape != y.shape
        or x.dim() not in (2, 3)
        or gate.numel() != x.shape[-1]
        or x.dtype != torch.bfloat16
        or y.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
    ):
        return fallback(x, y, gate)
    return _ResidualSeam(x, y, gate, fallback)


class _SeamAdaRMSNorm(nn.Module):
    """Consume a deferred residual and the existing table in one strict kernel."""

    def __init__(self, fallback_norm: nn.Module, source_norm: nn.Module):
        super().__init__()
        self._fallback_norm = fallback_norm
        self._source_norm = source_norm

    def forward(self, x, cond=None):
        source = self._source_norm
        dense = getattr(source, "dense", None)
        table_source = _cached_modulation_source(dense)
        if cond is not None and table_source is not None:
            table, step_idx = table_source
            if isinstance(x, _ResidualSeam):
                result = residual_adarms_from_table(
                    x.x,
                    x.y,
                    x.gate,
                    table,
                    step_idx,
                    source.eps,
                )
                if result is not None:
                    residual, normed, next_gate = result
                    x._materialized = residual
                    return normed, next_gate
            else:
                result = adarms_from_table(
                    x,
                    table,
                    step_idx,
                    source.eps,
                )
                if result is not None:
                    return result

        # Fail closed to the already-selected residual and norm paths.
        return self._fallback_norm(_materialize(x), cond)


def _adarms_sites(net):
    expert = net.paligemma_with_expert.gemma_expert.model
    sites = []
    for layer in expert.layers:
        sites.append((layer, "input_layernorm"))
        sites.append((layer, "post_attention_layernorm"))
    sites.append((expert, "norm"))
    return [
        (owner, attr)
        for owner, attr in sites
        if getattr(getattr(owner, attr), "dense", None) is not None
        or getattr(getattr(getattr(owner, attr), "_orig", None), "dense", None)
        is not None
    ]


def _source_norm(norm: nn.Module) -> nn.Module:
    """Unwrap only the existing fused-A norm wrapper when it is installed."""

    from .pi05_fused_a import _FusedAdaRMSNorm

    return norm._orig if isinstance(norm, _FusedAdaRMSNorm) else norm


@contextlib.contextmanager
def install_a_seam_fusion(
    net,
    *,
    mode: str | None = None,
    keepalive: list | None = None,
):
    """Install only around manual-A warmup/capture and restore on every exit."""

    selected = a_seam_fusion_mode() if mode is None else mode
    if selected == "off":
        if keepalive is not None:
            keepalive.clear()
        yield ()
        return
    if selected not in ("resid_adarms", "strict_bf16"):
        raise ValueError(f"unsupported Pi05 A seam-fusion mode {selected!r}")

    from .pi05_adarms_table import adarms_table_enabled
    from .pi05_fused_a import (
        _sel,
        _sel2,
        fused_a2_enabled,
        fused_a2_mode,
        fused_a_enabled,
        fused_a_mode,
    )
    from .pi05_quant_a import quant_enabled

    if not adarms_table_enabled():
        raise RuntimeError(
            f"{_ENV}=resid_adarms requires ENGINETAILOR_PI05_ADARMS_TABLE=1"
        )
    norm_on, _ = _sel(fused_a_mode())
    residual_on, _ = _sel2(fused_a2_mode())
    if not (fused_a_enabled() and norm_on):
        raise RuntimeError(
            f"{_ENV}=resid_adarms preserves the accepted _adarms_kernel "
            "arithmetic and requires ENGINETAILOR_PI05_FUSED_A to include norm"
        )
    if not (fused_a2_enabled() and residual_on):
        raise RuntimeError(
            f"{_ENV}=resid_adarms preserves the accepted _fma_kernel "
            "arithmetic and requires ENGINETAILOR_PI05_FUSED_A2 to include resid"
        )
    if quant_enabled():
        raise RuntimeError(
            f"{_ENV}=resid_adarms is strict-BF16 and requires ENGINETAILOR_PI05_QUANT=off"
        )

    # Validate the nesting/table contract before mutating any module or function.
    prepared = []
    for owner, attr in _adarms_sites(net):
        fallback_norm = getattr(owner, attr)
        source_norm = _source_norm(fallback_norm)
        if _cached_modulation_source(getattr(source_norm, "dense", None)) is None:
            raise RuntimeError(
                f"{_ENV}=resid_adarms must be entered inside "
                "install_modulation_tables"
            )
        prepared.append(
            (
                owner,
                attr,
                fallback_norm,
                _SeamAdaRMSNorm(fallback_norm, source_norm),
            )
        )

    from transformers.models.gemma import modeling_gemma

    if not hasattr(modeling_gemma, "_gated_residual"):
        raise RuntimeError("patched Gemma _gated_residual seam is unavailable")
    saved_residual = modeling_gemma._gated_residual
    wrappers = [item[3] for item in prepared]

    def _deferred(x, y, gate):
        return defer_gated_residual(
            x,
            y,
            gate,
            fallback=saved_residual,
        )

    swapped = []
    try:
        for owner, attr, fallback_norm, wrapper in prepared:
            setattr(owner, attr, wrapper)
            swapped.append((owner, attr, fallback_norm))
        modeling_gemma._gated_residual = _deferred
        if keepalive is not None:
            keepalive.clear()
            keepalive.extend(wrappers)
        yield tuple(wrappers)
    finally:
        modeling_gemma._gated_residual = saved_residual
        for owner, attr, fallback_norm in reversed(swapped):
            setattr(owner, attr, fallback_norm)
