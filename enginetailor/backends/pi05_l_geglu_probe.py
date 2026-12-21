"""Triton kernel substrate and standalone Pi05 compact-L GeGLU probe.

It implements the second-stage screen requested after plain row packing: one
CTA computes gate and up with two FP32 dot accumulators, rounds both GEMM
results to BF16 like the real projection boundary, applies Gemma's
``gelu_pytorch_tanh`` expression, multiplies, and writes only the BF16
intermediate consumed by ``down_proj``.

The exact target is M=650, K=2048, N=16384 on sm_87.  The bounded tile matrix is
kept explicit for offline resource compilation and manager-run CUDA-event
measurement.  The BM64/BN128/BK64/W4 config cleared the product gate at
7.530 ms/action and 1.1222x with 6.173e-3 error; the default-OFF integration
lives in :mod:`enginetailor.backends.pi05_l_geglu`.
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


M = 650
K = 2048
N = 16384


@dataclass(frozen=True)
class DualGeGLUConfig:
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


DUAL_GEGLU_CONFIGS = tuple(
    DualGeGLUConfig(block_m, block_n, block_k, num_warps)
    for block_m, block_n, block_k, num_warps in itertools.product(
        (32, 64), (64, 128), (32, 64), (4, 8)
    )
)

# Low-cost second wave requested after the first GPU qualification.  These
# extend stages and accumulator aspect ratios without changing the qualified
# product selection.  Only variants that pass explicit offline sm_87 lowering
# remain in this tuple; the manager-run chain probe decides runtime value.
SECOND_WAVE_CONFIGS = (
    DualGeGLUConfig(64, 128, 64, 4, num_stages=2),
    DualGeGLUConfig(64, 128, 64, 4, num_stages=4),
    DualGeGLUConfig(64, 256, 32, 8, num_stages=2),
    DualGeGLUConfig(64, 256, 32, 8, num_stages=3),
    DualGeGLUConfig(32, 256, 32, 8, num_stages=2),
    DualGeGLUConfig(32, 256, 32, 8, num_stages=3),
    DualGeGLUConfig(32, 256, 64, 8, num_stages=2),
    DualGeGLUConfig(32, 256, 64, 8, num_stages=3),
    DualGeGLUConfig(128, 128, 32, 8, num_stages=2),
    DualGeGLUConfig(128, 128, 32, 8, num_stages=3),
    DualGeGLUConfig(128, 64, 64, 8, num_stages=2),
    DualGeGLUConfig(128, 64, 64, 8, num_stages=3),
)
ALL_DUAL_GEGLU_CONFIGS = DUAL_GEGLU_CONFIGS + SECOND_WAVE_CONFIGS


if _HAVE_TRITON:

    @triton.jit
    def _dual_geglu_kernel(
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
        """Two BF16 NT GEMMs plus faithful tanh-GeLU/mul, one output store."""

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

        # The real Gemma configuration is hidden_activation="gelu_pytorch_tanh".
        # L is Inductor-compiled: gate/up are materialized BF16 GEMM outputs, while
        # the pointwise GELU+mul stays fused and writes one BF16 intermediate.  Thus
        # the load-visible gate/up BF16 rounds are required; no extra GELU round is.
        gate = gate_acc.to(tl.bfloat16).to(tl.float32)
        up = up_acc.to(tl.bfloat16).to(tl.float32)
        inner = 0.7978845608028654 * (
            gate + 0.044715 * gate * gate * gate
        )
        gelu = 0.5 * gate * (1.0 + _tanh(inner))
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



def launch_dual_geglu(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    config: DualGeGLUConfig,
) -> torch.Tensor:
    """Launch one exact-shape dual-accumulator GeGLU kernel.

    No fallback is intentional: the standalone probe must expose resource or
    launch failures instead of silently timing cuBLAS.
    """

    if not _HAVE_TRITON:
        raise RuntimeError("Triton is required for the dual GeGLU probe")
    if _tanh is None:
        raise RuntimeError("Triton CUDA libdevice tanh is unavailable")
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or gate_weight.dtype != torch.bfloat16
        or up_weight.dtype != torch.bfloat16
    ):
        raise ValueError("dual GeGLU probe requires CUDA BF16 tensors")
    x_2d = x.reshape(-1, x.shape[-1])
    if tuple(x_2d.shape) != (M, K):
        raise ValueError(
            f"dual GeGLU fixed x shape is {(M, K)}, "
            f"got {tuple(x_2d.shape)}"
        )
    if tuple(gate_weight.shape) != (N, K) or tuple(up_weight.shape) != (N, K):
        raise ValueError("dual GeGLU fixed weight shape is (16384,2048)")
    if x_2d.stride(1) != 1:
        x_2d = x_2d.contiguous()
    if gate_weight.stride(1) != 1 or up_weight.stride(1) != 1:
        raise ValueError("dual GeGLU weights must be K-contiguous")

    output = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
    grid = (
        triton.cdiv(M, config.block_m) * triton.cdiv(N, config.block_n),
    )
    _dual_geglu_kernel[grid](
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


if not _HAVE_TRITON:  # pragma: no cover - import-only environments
    # A sibling imports this name at module scope. Keep it resolvable on a
    # Triton-less host; every launch path raises before it is dereferenced.
    _dual_geglu_kernel = None
