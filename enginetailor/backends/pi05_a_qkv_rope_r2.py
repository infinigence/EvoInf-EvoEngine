"""Strict-BF16 Pi05 repeated-A QKV plus RoPE producer probes.

The fixed action expert consumes a contiguous ``[1, 50, 1024]`` BF16 tensor
in each of 18 layers and projects it to Q=2048, K=256, and V=256.  The
production path uses three independent GEMMs, then the accepted faithful
Q/K-RoPE implementation.  This module retains that incumbent and two bounded
row-packed probes:

``packed_separate_rope``
    One frozen ``[Q|K|V]`` weight and one BF16 GEMM, followed by the accepted
    separate Q/K RoPE kernels and a V compaction required by FlashInfer NHD.

``packed_fused_nhd``
    The same frozen BF16 projection seam followed by one Triton kernel that
    applies faithful Q/K RoPE and copies V directly into contiguous NHD
    backing.  It removes two GEMMs and collapses Q-RoPE, K-RoPE, and the
    otherwise-required V layout copy into one launch.

The exact distinct-weight screen admitted ``packed_fused_nhd`` at
2.370 ms/action (9.621 -> 7.251 ms for 18 layers x 10 steps).  Product dispatch
is therefore scoped to A-graph capture behind ``ENGINETAILOR_PI05_A_QKV_ROPE_R2``.
``=0`` restores the accepted separate production path without mutating the
original projection modules or their state dict.
"""
from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except Exception:  # pragma: no cover - CPU smoke may lack a usable CUDA JIT
    triton = None
    tl = None
    _HAVE_TRITON = False


M = 50
INPUT_WIDTH = 1024
Q_WIDTH = 2048
K_WIDTH = 256
V_WIDTH = 256
PACKED_WIDTH = Q_WIDTH + K_WIDTH + V_WIDTH
HEAD_DIM = 256
Q_HEADS = Q_WIDTH // HEAD_DIM
KV_HEADS = 1
LAYERS = 18
FLOW_STEPS = 10
RELERR_BAR = 8e-3
CHAIN_WIN_MS = 1.5


class _IncumbentSeparateQKVRope:
    """VERDICT: MERGED incumbent · three BF16 projections plus faithful Q/K
    RoPE · accepted product path at task start; retained as the exact control."""


class _PackedSeparateRope:
    """VERDICT: KEPT control · frozen row-packed QKV GEMM plus separate
    faithful RoPE and required V compaction · exact chain 9.623 -> 7.882
    ms/action (1.741 ms gain); not selected because fused NHD was faster."""


class _PackedFusedNHD:
    """VERDICT: MERGED product WIN · frozen row-packed BF16 QKV GEMM plus one
    faithful Q/K-RoPE and V-to-NHD postprocess · exact chain 9.621 -> 7.251
    ms/action; e2e 193.944 -> 191.300 ms (1.363%); Pi05 gate PASS at
    3.906e-3 relative error (8e-3 bar)."""


VARIANTS = {
    "incumbent": _IncumbentSeparateQKVRope,
    "packed_separate_rope": _PackedSeparateRope,
    "packed_fused_nhd": _PackedFusedNHD,
}


_OFF = {"", "0", "off", "false", "no"}
_ON = {"1", "on", "true", "yes", "packed_fused_nhd"}


def a_qkv_rope_r2_mode() -> str:
    """Return the canonical product mode.

    The measured winner in the private campaign defaulted ON. This lane ships it
    default OFF so that the port does not change the public lane's default
    kernels ahead of behavioural requalification on the declared hardware. Set
    ``ENGINETAILOR_PI05_A_QKV_ROPE_R2=1`` for the measured configuration; ``0``
    and unset both take the incumbent separate-projection path.
    """
    raw = os.environ.get("ENGINETAILOR_PI05_A_QKV_ROPE_R2", "0").strip().lower()
    if raw in _OFF:
        return "off"
    if raw in _ON:
        return "packed_fused_nhd"
    raise ValueError(
        "ENGINETAILOR_PI05_A_QKV_ROPE_R2 must be 0/off or 1/packed_fused_nhd, "
        f"got {raw!r}"
    )


def a_qkv_rope_r2_enabled() -> bool:
    return a_qkv_rope_r2_mode() == "packed_fused_nhd"


def a_qkv_rope_r2_signature() -> tuple[str]:
    """Cache signature for manual and full CUDA-graph ownership."""
    return (a_qkv_rope_r2_mode(),)


def _weight_signature(weights: Iterable[torch.Tensor]) -> tuple:
    result = []
    for weight in weights:
        try:
            version = weight._version
        except RuntimeError:
            version = None
        result.append(
            (
                weight.data_ptr(),
                tuple(weight.shape),
                tuple(weight.stride()),
                weight.dtype,
                weight.device.type,
                weight.device.index,
                version,
            )
        )
    return tuple(result)


class FrozenQKVPack(nn.Module):
    """One setup-only row concatenation of an action layer's Q/K/V weights."""

    def __init__(self, q_proj: nn.Module, k_proj: nn.Module, v_proj: nn.Module):
        super().__init__()
        modules = (q_proj, k_proj, v_proj)
        if any(getattr(module, "bias", None) is not None for module in modules):
            raise ValueError("Pi05 A Q/K/V projections unexpectedly have bias")
        weights = tuple(module.weight for module in modules)
        expected = (
            (Q_WIDTH, INPUT_WIDTH),
            (K_WIDTH, INPUT_WIDTH),
            (V_WIDTH, INPUT_WIDTH),
        )
        if tuple(tuple(weight.shape) for weight in weights) != expected:
            raise ValueError(
                "Pi05 A Q/K/V weights do not match the fixed "
                f"{expected} contract"
            )
        first = weights[0]
        if any(
            weight.dtype != torch.bfloat16
            or weight.device != first.device
            or weight.stride(1) != 1
            for weight in weights
        ):
            raise ValueError("Pi05 A Q/K/V pack requires K-contiguous BF16 weights")
        object.__setattr__(self, "_originals", modules)
        self.signature = _weight_signature(weights)
        with torch.no_grad():
            packed = torch.cat([weight.detach() for weight in weights], dim=0)
            packed = packed.contiguous()
        self.register_buffer("packed_weight", packed, persistent=False)

    @property
    def extra_bytes(self) -> int:
        return self.packed_weight.numel() * self.packed_weight.element_size()

    def is_current(self) -> bool:
        return self.signature == _weight_signature(
            module.weight for module in self._originals
        )

    def project(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.dtype != torch.bfloat16
            or tuple(x.shape) != (1, M, INPUT_WIDTH)
            or not x.is_contiguous()
        ):
            raise ValueError(
                "Pi05 A packed QKV expects contiguous BF16 "
                f"[1,{M},{INPUT_WIDTH}], got {tuple(x.shape)} {x.dtype}"
            )
        return F.linear(x, self.packed_weight)


def build_frozen_qkv_packs(net) -> tuple[FrozenQKVPack, ...]:
    """Build all 18 setup-only packs without replacing original weights."""
    layers = net.paligemma_with_expert.gemma_expert.model.layers
    if len(layers) != LAYERS:
        raise ValueError(f"Pi05 A expected {LAYERS} layers, got {len(layers)}")
    return tuple(
        FrozenQKVPack(
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
        )
        for layer in layers
    )


def _as_hnd(value: torch.Tensor, heads: int) -> torch.Tensor:
    return value.view(1, M, heads, HEAD_DIM).transpose(1, 2)


def incumbent_qkv_rope(
    x: torch.Tensor,
    layer,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The accepted projection and faithful-RoPE operator boundary."""
    from .pi05_fused_a import fused_apply_rotary_pos_emb

    q = _as_hnd(layer.self_attn.q_proj(x), Q_HEADS)
    k = _as_hnd(layer.self_attn.k_proj(x), KV_HEADS)
    v = _as_hnd(layer.self_attn.v_proj(x), KV_HEADS)
    q, k = fused_apply_rotary_pos_emb(q, k, cos, sin)
    return q, k, v


def packed_separate_rope(
    x: torch.Tensor,
    pack: FrozenQKVPack,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Packed-GEMM control retaining separate RoPE and consumer-safe V."""
    from .pi05_fused_a import fused_apply_rotary_pos_emb

    projected = pack.project(x)
    q_flat = projected[..., :Q_WIDTH]
    k_flat = projected[..., Q_WIDTH : Q_WIDTH + K_WIDTH]
    # The packed row stride is 2560, so V must be compacted before its HND
    # transpose becomes the contiguous NHD view required by FlashInfer.
    v_flat = projected[..., Q_WIDTH + K_WIDTH :].contiguous()
    q, k = fused_apply_rotary_pos_emb(
        _as_hnd(q_flat, Q_HEADS),
        _as_hnd(k_flat, KV_HEADS),
        cos,
        sin,
    )
    return q, k, _as_hnd(v_flat, KV_HEADS)


if _HAVE_TRITON:

    @triton.jit
    def _qkv_rope_nhd_kernel(
        projected_ptr,
        cos_ptr,
        sin_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        projected_stride_m,
        cos_stride_m,
        q_stride_m,
        q_stride_h,
        k_stride_m,
        v_stride_m,
        HALF: tl.constexpr,
        QH: tl.constexpr,
        TOTAL_HEADS: tl.constexpr,
        HD: tl.constexpr,
    ):
        """One program per (token, q/k/v head), faithful BF16 RoPE products."""
        pid = tl.program_id(0)
        token = pid // TOTAL_HEADS
        head = pid % TOTAL_HEADS
        offsets = tl.arange(0, HALF)
        base = (
            projected_ptr
            + token * projected_stride_m
            + head * HD
        )
        x_lo = tl.load(base + offsets).to(tl.float32)
        x_hi = tl.load(base + offsets + HALF).to(tl.float32)

        rotary = head < (QH + 1)
        cos_base = cos_ptr + token * cos_stride_m
        c_lo = tl.load(cos_base + offsets, mask=rotary, other=0.0).to(
            tl.float32
        )
        c_hi = tl.load(
            cos_base + offsets + HALF, mask=rotary, other=0.0
        ).to(tl.float32)
        sin_base = sin_ptr + token * cos_stride_m
        s_lo = tl.load(sin_base + offsets, mask=rotary, other=0.0).to(
            tl.float32
        )
        s_hi = tl.load(
            sin_base + offsets + HALF, mask=rotary, other=0.0
        ).to(tl.float32)

        # Match the accepted eager-seam contract: the GEMM has already rounded
        # to BF16, and each RoPE product rounds to BF16 before the final add.
        p_lo_c = (x_lo * c_lo).to(tl.bfloat16).to(tl.float32)
        p_hi_s = (x_hi * s_lo).to(tl.bfloat16).to(tl.float32)
        p_hi_c = (x_hi * c_hi).to(tl.bfloat16).to(tl.float32)
        p_lo_s = (x_lo * s_hi).to(tl.bfloat16).to(tl.float32)
        rope_lo = p_lo_c - p_hi_s
        rope_hi = p_hi_c + p_lo_s
        out_lo = tl.where(rotary, rope_lo, x_lo)
        out_hi = tl.where(rotary, rope_hi, x_hi)

        is_q = head < QH
        q_base = q_ptr + token * q_stride_m + head * q_stride_h
        tl.store(q_base + offsets, out_lo, mask=is_q)
        tl.store(q_base + offsets + HALF, out_hi, mask=is_q)

        is_k = head == QH
        k_base = k_ptr + token * k_stride_m
        tl.store(k_base + offsets, out_lo, mask=is_k)
        tl.store(k_base + offsets + HALF, out_hi, mask=is_k)

        is_v = head == (QH + 1)
        v_base = v_ptr + token * v_stride_m
        tl.store(v_base + offsets, out_lo, mask=is_v)
        tl.store(v_base + offsets + HALF, out_hi, mask=is_v)


def qkv_rope_nhd_postprocess(
    projected: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    v_nhd_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply Q/K RoPE and emit consumer-contiguous NHD-backed Q/K/V."""
    if not _HAVE_TRITON:
        raise RuntimeError("Triton is required for packed_fused_nhd")
    if (
        not projected.is_cuda
        or projected.dtype != torch.bfloat16
        or tuple(projected.shape) != (1, M, PACKED_WIDTH)
        or projected.stride(-1) != 1
    ):
        raise ValueError(
            "packed_fused_nhd expects CUDA BF16 "
            f"[1,{M},{PACKED_WIDTH}] projected output"
        )
    if (
        cos.dtype != torch.bfloat16
        or sin.dtype != torch.bfloat16
        or tuple(cos.shape) != (1, M, HEAD_DIM)
        or tuple(sin.shape) != (1, M, HEAD_DIM)
        or cos.stride(-1) != 1
        or sin.stride(-1) != 1
    ):
        raise ValueError(
            "packed_fused_nhd expects contiguous-last-dim BF16 "
            f"cos/sin [1,{M},{HEAD_DIM}]"
        )
    q_nhd = torch.empty(
        (1, M, Q_HEADS, HEAD_DIM),
        device=projected.device,
        dtype=projected.dtype,
    )
    k_nhd = torch.empty(
        (1, M, KV_HEADS, HEAD_DIM),
        device=projected.device,
        dtype=projected.dtype,
    )
    if v_nhd_out is None:
        v_nhd = torch.empty_like(k_nhd)
    else:
        if (
            tuple(v_nhd_out.shape) != (1, M, KV_HEADS, HEAD_DIM)
            or v_nhd_out.dtype != projected.dtype
            or v_nhd_out.device != projected.device
            or not v_nhd_out.is_contiguous()
        ):
            raise ValueError(
                "packed_fused_nhd V output must be contiguous "
                f"[1,{M},{KV_HEADS},{HEAD_DIM}] BF16 on the projection device"
            )
        v_nhd = v_nhd_out
    _qkv_rope_nhd_kernel[(M * (Q_HEADS + 2),)](
        projected,
        cos,
        sin,
        q_nhd,
        k_nhd,
        v_nhd,
        projected.stride(1),
        cos.stride(1),
        q_nhd.stride(1),
        q_nhd.stride(2),
        k_nhd.stride(1),
        v_nhd.stride(1),
        HALF=HEAD_DIM // 2,
        QH=Q_HEADS,
        TOTAL_HEADS=Q_HEADS + 2,
        HD=HEAD_DIM,
        num_warps=4,
    )
    return (
        q_nhd.transpose(1, 2),
        k_nhd.transpose(1, 2),
        v_nhd.transpose(1, 2),
    )


def packed_fused_nhd(
    x: torch.Tensor,
    pack: FrozenQKVPack,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Frozen packed BF16 projection plus one Q/K-RoPE and V-layout kernel."""
    return qkv_rope_nhd_postprocess(pack.project(x), cos, sin)


@dataclass
class _PendingProductProjection:
    group: "_ProductQKVGroup"
    x: torch.Tensor
    projected: torch.Tensor
    v_flat: torch.Tensor | None = None
    next_role: str = "k"


class _ProductQKVController:
    """Bridge HF's q/k/v call order to one projection and one RoPE/V kernel."""

    def __init__(self):
        self.pending: _PendingProductProjection | None = None

    def project(
        self,
        group: "_ProductQKVGroup",
        role: str,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if role == "q":
            if self.pending is not None:
                raise RuntimeError("Pi05 packed QKV saw q before prior RoPE consumed")
            projected = group.pack.project(x)
            self.pending = _PendingProductProjection(group, x, projected)
            return projected[..., :Q_WIDTH]

        pending = self.pending
        if pending is None or pending.group is not group or pending.x is not x:
            raise RuntimeError(
                f"Pi05 packed QKV {role} did not follow its matching q projection"
            )
        if role != pending.next_role:
            raise RuntimeError(
                f"Pi05 packed QKV expected {pending.next_role}, got {role}"
            )
        if role == "k":
            pending.next_role = "v"
            return pending.projected[..., Q_WIDTH : Q_WIDTH + K_WIDTH]
        if role == "v":
            pending.v_flat = torch.empty(
                (1, M, V_WIDTH),
                dtype=pending.projected.dtype,
                device=pending.projected.device,
            )
            pending.next_role = "rope"
            return pending.v_flat
        raise RuntimeError(f"unknown Pi05 packed QKV projection role {role!r}")

    def apply_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        pending = self.pending
        if pending is None:
            return None
        if pending.next_role != "rope" or pending.v_flat is None:
            raise RuntimeError("Pi05 packed QKV reached RoPE before q/k/v completed")
        if tuple(q.shape) != (1, Q_HEADS, M, HEAD_DIM):
            raise RuntimeError(f"unexpected packed Q shape at RoPE: {tuple(q.shape)}")
        if tuple(k.shape) != (1, KV_HEADS, M, HEAD_DIM):
            raise RuntimeError(f"unexpected packed K shape at RoPE: {tuple(k.shape)}")
        try:
            q_out, k_out, _ = qkv_rope_nhd_postprocess(
                pending.projected,
                cos,
                sin,
                v_nhd_out=pending.v_flat.view(1, M, KV_HEADS, HEAD_DIM),
            )
            return q_out, k_out
        finally:
            self.pending = None


class _ProductQKVGroup:
    def __init__(
        self,
        layer_index: int,
        pack: FrozenQKVPack,
        controller: _ProductQKVController,
    ):
        self.layer_index = int(layer_index)
        self.pack = pack
        self.controller = controller


class _ProductProjectionSlice(nn.Module):
    """Temporary capture-only q/k/v adapter; originals stay intact."""

    def __init__(self, group: _ProductQKVGroup, role: str):
        super().__init__()
        object.__setattr__(self, "_group", group)
        self.role = role

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._group.controller.project(self._group, self.role, x)


def build_product_qkv_groups(net) -> tuple[_ProductQKVGroup, ...]:
    """Build persistent setup-only packed weights for the admitted product."""
    controller = _ProductQKVController()
    packs = build_frozen_qkv_packs(net)
    return tuple(
        _ProductQKVGroup(index, pack, controller)
        for index, pack in enumerate(packs)
    )


@contextlib.contextmanager
def install_product_qkv_rope(
    net,
    groups: tuple[_ProductQKVGroup, ...],
    *,
    keepalive: list,
):
    """Install the admitted producer only during A-graph warmup/capture."""
    layers = net.paligemma_with_expert.gemma_expert.model.layers
    if len(groups) != len(layers) or len(groups) != LAYERS:
        raise ValueError("Pi05 packed QKV product requires exactly 18 groups")
    if any(not group.pack.is_current() for group in groups):
        raise RuntimeError("Pi05 packed QKV weights changed after setup")

    from transformers.models.gemma import modeling_gemma

    controller = groups[0].controller
    saved_rope = modeling_gemma.apply_rotary_pos_emb
    swaps = []
    try:
        for layer, group in zip(layers, groups, strict=True):
            attention = layer.self_attn
            for role in ("q", "k", "v"):
                attr = f"{role}_proj"
                original = getattr(attention, attr)
                wrapper = _ProductProjectionSlice(group, role)
                setattr(attention, attr, wrapper)
                swaps.append((attention, attr, original))
                keepalive.append(wrapper)

        def _packed_apply_rotary(
            q,
            k,
            cos,
            sin,
            position_ids=None,
            unsqueeze_dim=1,
        ):
            result = controller.apply_rope(q, k, cos, sin)
            if result is not None:
                return result
            if position_ids is None:
                return saved_rope(
                    q, k, cos, sin, unsqueeze_dim=unsqueeze_dim
                )
            return saved_rope(
                q,
                k,
                cos,
                sin,
                position_ids=position_ids,
                unsqueeze_dim=unsqueeze_dim,
            )

        modeling_gemma.apply_rotary_pos_emb = _packed_apply_rotary
        keepalive.extend(groups)
        keepalive.append(controller)
        yield
        if controller.pending is not None:
            raise RuntimeError("Pi05 packed QKV capture ended with pending projection")
    finally:
        controller.pending = None
        modeling_gemma.apply_rotary_pos_emb = saved_rope
        for owner, attr, original in reversed(swaps):
            setattr(owner, attr, original)


@dataclass(frozen=True)
class LayoutReport:
    q_shape: tuple[int, ...]
    k_shape: tuple[int, ...]
    v_shape: tuple[int, ...]
    q_nhd_contiguous: bool
    k_nhd_contiguous: bool
    v_nhd_contiguous: bool


def layout_report(
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> LayoutReport:
    """Report the exact HND producer and NHD consumer layout contract."""
    q, k, v = outputs
    return LayoutReport(
        q_shape=tuple(q.shape),
        k_shape=tuple(k.shape),
        v_shape=tuple(v.shape),
        q_nhd_contiguous=q[0].transpose(0, 1).is_contiguous(),
        k_nhd_contiguous=k[0].transpose(0, 1).is_contiguous(),
        v_nhd_contiguous=v[0].transpose(0, 1).is_contiguous(),
    )
