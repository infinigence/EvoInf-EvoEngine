"""Compile-visible strict-BF16 add + Gemma RMSNorm for compact Pi05 L.

The exact product contract is ``M=650, H=2048``, contiguous CUDA BF16 on
sm_87.  One Triton program owns one row.  It first lands ``residual + delta`` at
an explicit BF16 boundary, converts that rounded value back to FP32 for the RMS
reduction, and applies Gemma's ``1 + weight`` affine in FP32 before the final
BF16 store.

The operator is functional: it returns both the normalized tensor and the
updated residual.  ``torch.library.triton_op`` plus ``wrap_triton`` exposes both
allocations and the launch to AOTDispatcher/Inductor, so the whole-L compiler
can plan their lifetimes.  Callers must guard the fixed contract.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except Exception:  # pragma: no cover - CPU smoke may lack a usable CUDA JIT
    triton = None
    tl = None
    _HAVE_TRITON = False
from torch.library import triton_op, wrap_triton


M = 650
H = 2048
EPS = 1e-6
BLOCK = H
NUM_WARPS = 8


if _HAVE_TRITON:

    @triton.jit
    def _l_add_gemma_rmsnorm_kernel(
        delta_ptr,
        residual_ptr,
        weight_ptr,
        normed_ptr,
        updated_ptr,
        EPSILON: tl.constexpr,
        WIDTH: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """One row/CTA, with a load-bearing BF16 landing before FP32 reduction."""

        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        offsets = row * WIDTH + cols

        delta = tl.load(delta_ptr + offsets).to(tl.float32)
        residual = tl.load(residual_ptr + offsets).to(tl.float32)

        # Strict seam: torch's out-of-place BF16 add materializes this rounding
        # boundary before Gemma RMSNorm sees the residual.
        updated_bf16 = (residual + delta).to(tl.bfloat16)
        tl.store(updated_ptr + offsets, updated_bf16)

        updated = updated_bf16.to(tl.float32)
        variance = tl.sum(updated * updated, axis=0) / WIDTH
        # Triton 3.6 lowers plain tl.sqrt to sqrt.approx on CUDA. Pin both scalar
        # operations to IEEE round-to-nearest PTX for this no-fast-math candidate.
        inv_rms = tl.inline_asm_elementwise(
            asm="""
            {
                .reg .f32 root;
                sqrt.rn.f32 root, $1;
                div.rn.f32 $0, 0f3F800000, root;
            }
            """,
            constraints="=f,f",
            args=[variance + EPSILON],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        weight = tl.load(weight_ptr + cols).to(tl.float32)
        normed = updated * inv_rms * (1.0 + weight)
        tl.store(normed_ptr + offsets, normed.to(tl.bfloat16))


    @triton_op(
        "omoe_pi05::l_add_gemma_rmsnorm_triton_cuda",
        mutates_args={},
    )
    def l_add_gemma_rmsnorm_triton_cuda(
        delta: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(normed, BF16-rounded residual + delta)`` for the exact contract."""

        normed = torch.empty_like(delta)
        updated = torch.empty_like(residual)
        wrap_triton(_l_add_gemma_rmsnorm_kernel)[(M,)](
            delta.reshape(M, H),
            residual.reshape(M, H),
            weight,
            normed.reshape(M, H),
            updated.reshape(M, H),
            EPSILON=EPS,
            WIDTH=H,
            BLOCK_SIZE=BLOCK,
            num_warps=NUM_WARPS,
            num_stages=1,
            enable_fp_fusion=False,
            enable_reflect_ftz=False,
        )
        return normed, updated


def validate_triton_op_registration() -> None:
    """Prove that AOTDispatcher can see the wrapped kernel without a GPU query."""

    if not _HAVE_TRITON:
        raise RuntimeError(
            "Triton is required for the compile-visible Pi05 L add-RMSNorm"
        )
    from torch._library.triton import get_triton_kernels_for_op

    kernels = get_triton_kernels_for_op(
        "omoe_pi05::l_add_gemma_rmsnorm_triton_cuda"
    )
    if _l_add_gemma_rmsnorm_kernel not in kernels:
        raise RuntimeError(
            "compile-visible Pi05 L add-RMSNorm did not register its Triton kernel"
        )


if not _HAVE_TRITON:  # pragma: no cover - import-only environments
    # A sibling imports these names at module scope. Keep them resolvable on a
    # Triton-less host; every launch path raises before they are dereferenced.
    _l_add_gemma_rmsnorm_kernel = None

    def l_add_gemma_rmsnorm_triton_cuda(*_args, **_kwargs):
        raise RuntimeError("l_add_gemma_rmsnorm_triton_cuda requires Triton")
