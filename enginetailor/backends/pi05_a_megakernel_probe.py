"""Strict-BF16 dual-projection GeGLU megakernel probe for Pi05 A.

The fixed libero action expert executes the same MLP shape 18 layers x 10 flow
steps:

    gate/up: (M=50, K=1024) @ (N=4096, K=1024).T
    GeGLU:    gelu_tanh(gate_bf16) * up_bf16 -> (50, 4096) bf16
    down:     (M=50, K=4096) @ (N=1024, K=4096).T

This file implements the largest practical single-kernel unit without
recomputing work: both gate/up GEMMs plus their mandatory BF16 projection
boundaries and GeGLU, with one final BF16 store.  It reads the original frozen
gate/up weights directly; no packed or duplicate weights are created.

Fusing ``down`` into the same conventional CTA is not useful for this shape.
The 50x4096 GeGLU intermediate is 400 KiB, too large for an sm_87 CTA's shared
memory.  Tiling down's 1024 output columns would therefore either materialize
that intermediate globally anyway or recompute both gate/up projections once
per down-N tile.  The latter multiplies the dominant gate/up work by at least
four.  A cooperative two-phase kernel would retain the global intermediate and
remove only two graph-launched dispatches, so it is a separate, lower-ceiling
experiment rather than this probe.

No configuration is claimed as a runtime win until the CUDA-event chain probe
is run on the target.  The bounded matrix is deliberately available for
driver-free sm_87 offline compilation and later manager-run qualification.
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools

import torch

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except Exception:  # pragma: no cover - CPU smoke may lack a usable CUDA JIT
    triton = None
    tl = None
    _HAVE_TRITON = False

if _HAVE_TRITON:
    try:
        from triton.language.extra.cuda.libdevice import tanh as _tanh
    except Exception:  # pragma: no cover - present in the pinned Triton 3.6
        _tanh = None
else:  # pragma: no cover - import-only environments
    _tanh = None


M = 50
K = 1024
N = 4096
LAYERS = 18
FLOW_STEPS = 10

# Per layer, the unfused graph materializes gate, up, gelu(gate), and the final
# product. Counting the corresponding reads as well, the dual kernel removes
# 2.34 MiB/layer (421.9 MiB/action) while leaving 16 MiB/layer of gate/up weight
# reads and all tensor-core arithmetic intact.
ORIGINAL_WEIGHT_BYTES_PER_LAYER = 2 * N * K * 2
UNFUSED_FRONTEND_BYTES_PER_LAYER = (
    # gate/up GEMM stores
    2 * M * N * 2
    # gelu reads gate and writes its result
    + 2 * M * N * 2
    # multiply reads gelu+up and writes the down input
    + 3 * M * N * 2
)
FUSED_FRONTEND_BYTES_PER_LAYER = M * N * 2
REMOVABLE_BYTES_PER_ACTION = (
    (UNFUSED_FRONTEND_BYTES_PER_LAYER - FUSED_FRONTEND_BYTES_PER_LAYER)
    * LAYERS
    * FLOW_STEPS
)


@dataclass(frozen=True)
class AGeGLUConfig:
    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int = 3
    group_m: int = 8

    @property
    def name(self) -> str:
        return (
            f"bm{self.block_m}_bn{self.block_n}_bk{self.block_k}_"
            f"w{self.num_warps}_s{self.num_stages}"
        )


# M=50 makes BM=64 especially important: it reads each distinct gate/up weight
# row once. BM=32 is retained as the occupancy control, despite reading the
# weights once for each of two M tiles. The runtime probe, not this prior,
# selects the winner.
A_GEGLU_CONFIGS = tuple(
    AGeGLUConfig(block_m, block_n, block_k, num_warps)
    for block_m, block_n, block_k, num_warps in itertools.product(
        (32, 64), (64, 128), (32, 64), (4, 8)
    )
)


if _HAVE_TRITON:

    @triton.jit
    def _a_dual_geglu_kernel(
        x_ptr,
        gate_weight_ptr,
        up_weight_ptr,
        out_ptr,
        m_size,
        n_size,
        k_size,
        x_stride_m,
        x_stride_k,
        gate_stride_n,
        gate_stride_k,
        up_stride_n,
        up_stride_k,
        out_stride_m,
        out_stride_n,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Two original-weight BF16 NT GEMMs + tanh-GeLU/mul, one output store."""

        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(m_size, BLOCK_M)
        num_pid_n = tl.cdiv(n_size, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offsets_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % m_size
        offsets_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % n_size
        offsets_k = tl.arange(0, BLOCK_K)
        x_ptrs = (
            x_ptr
            + offsets_m[:, None] * x_stride_m
            + offsets_k[None, :] * x_stride_k
        )
        gate_ptrs = (
            gate_weight_ptr
            + offsets_n[:, None] * gate_stride_n
            + offsets_k[None, :] * gate_stride_k
        )
        up_ptrs = (
            up_weight_ptr
            + offsets_n[:, None] * up_stride_n
            + offsets_k[None, :] * up_stride_k
        )

        gate_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        up_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_block in range(0, tl.cdiv(k_size, BLOCK_K)):
            k_mask = offsets_k[None, :] < k_size - k_block * BLOCK_K
            x = tl.load(x_ptrs, mask=k_mask, other=0.0)
            gate_weight = tl.load(gate_ptrs, mask=k_mask, other=0.0)
            up_weight = tl.load(up_ptrs, mask=k_mask, other=0.0)
            gate_acc += tl.dot(x, gate_weight.T)
            up_acc += tl.dot(x, up_weight.T)
            x_ptrs += BLOCK_K * x_stride_k
            gate_ptrs += BLOCK_K * gate_stride_k
            up_ptrs += BLOCK_K * up_stride_k

        # Match the manual-A graph seams: both linears materialize BF16, the eager
        # GeLU is a separate BF16-output kernel, and the following multiply writes
        # the BF16 down-projection input.
        gate = gate_acc.to(tl.bfloat16).to(tl.float32)
        up = up_acc.to(tl.bfloat16).to(tl.float32)
        inner = 0.7978845608028654 * (
            gate + 0.044715 * gate * gate * gate
        )
        gelu = (
            0.5 * gate * (1.0 + _tanh(inner))
        ).to(tl.bfloat16).to(tl.float32)
        value = (gelu * up).to(tl.bfloat16)

        out_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        out_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        out_ptrs = (
            out_ptr
            + out_m[:, None] * out_stride_m
            + out_n[None, :] * out_stride_n
        )
        tl.store(
            out_ptrs,
            value,
            mask=(out_m[:, None] < m_size) & (out_n[None, :] < n_size),
        )


def launch_a_dual_geglu(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    config: AGeGLUConfig,
) -> torch.Tensor:
    """Launch one exact-shape A-stage dual-accumulator GeGLU kernel."""

    if not _HAVE_TRITON:
        raise RuntimeError("Triton is required for the A dual GeGLU probe")
    if _tanh is None:
        raise RuntimeError("Triton CUDA libdevice tanh is unavailable")
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or gate_weight.dtype != torch.bfloat16
        or up_weight.dtype != torch.bfloat16
    ):
        raise ValueError("A dual GeGLU probe requires CUDA BF16 tensors")
    x_2d = x.reshape(-1, x.shape[-1])
    if tuple(x_2d.shape) != (M, K):
        raise ValueError(
            f"A dual GeGLU fixed x shape is {(M, K)}, "
            f"got {tuple(x_2d.shape)}"
        )
    if (
        tuple(gate_weight.shape) != (N, K)
        or tuple(up_weight.shape) != (N, K)
    ):
        raise ValueError(f"A dual GeGLU weights must have shape {(N, K)}")
    if x_2d.stride(1) != 1:
        x_2d = x_2d.contiguous()
    if gate_weight.stride(1) != 1 or up_weight.stride(1) != 1:
        raise ValueError("A dual GeGLU weights must be K-contiguous")

    output = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
    grid = (
        triton.cdiv(M, config.block_m) * triton.cdiv(N, config.block_n),
    )
    _a_dual_geglu_kernel[grid](
        x_2d,
        gate_weight,
        up_weight,
        output,
        M,
        N,
        K,
        x_2d.stride(0),
        x_2d.stride(1),
        gate_weight.stride(0),
        gate_weight.stride(1),
        up_weight.stride(0),
        up_weight.stride(1),
        output.stride(0),
        output.stride(1),
        BLOCK_M=config.block_m,
        BLOCK_N=config.block_n,
        BLOCK_K=config.block_k,
        GROUP_M=config.group_m,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )
    return output
