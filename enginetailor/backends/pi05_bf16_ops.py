"""enginetailor-owned custom **bf16** GEMM ops for π₀.₅ (Pi05) on Jetson Orin (sm_87).

VERDICT: WIN (default-ON, kill switch ``ENGINETAILOR_PI05_CUSTOM_OPS=off``). Measured e2e
340.6 ms vs the 383.9 ms tip = **+43.0 ms / +11.2 %**, gate PASS @ relerr 5.86e-3
(bar 8e-3). See ``runs/pi05-enginetailor-orin-bf16-custom-ops/RESULT.md``.

Lever & evidence (microbench, median-25, warm, on the leased sm_87 box)
----------------------------------------------------------------------
The Gemma-2B **L-stage `down_proj`** GEMM — ``F.linear(x[968,16384], w[2048,16384])``
→ ``(968,2048)`` bf16 — runs at only **~35 % of the sm_87 bf16 peak** under BOTH
eager cuBLAS *and* inductor (the ``STAGES=LA`` tip): 6.44 ms, ~10 TFLOP/s. cuBLAS
has no good bf16 **large-K transposed-weight (NT)** kernel on sm_87 and falls back
to a slow *and lossy* path (per-kernel relerr 9.5e-3 vs fp32). A hand-written
Triton kernel that reads the ``(N,K)`` weight directly (contraction over the
*contiguous* K axis, tensor-core MMA) with **fp32 accumulation** reaches
**2.59 ms = 2.49×**, and is *more* faithful than cuBLAS (relerr 2.5e-3 vs fp32).

Only ``down_proj`` is swapped. Microbench across every pi05 projection shape:

    op          M     K      N     cuBLAS   triton  speedup
    L gate    968  2048  16384    2.41 ms  2.40 ms   1.00x   (already ~95% peak)
    L up      968  2048  16384    2.38 ms  2.41 ms   0.99x
    L q/o     968  2048   2048    0.34 ms  0.42 ms   0.80x   (small-K: cuBLAS wins)
    L kv      968  2048    256    0.13 ms  0.17 ms   0.73x
    L down    968 16384   2048    6.48 ms  2.36 ms   2.75x   ← the only win
    A *        50  ...     ...      ~0.1 ms   ~0.18 ms <1x    (M=50: cuBLAS wins)

so the op set is deliberately just the 18 Gemma-2B ``down_proj`` layers.

Composition
-----------
``down_linear`` is a ``torch.library.custom_op`` so it traces cleanly inside the
``STAGES=LA`` inductor compile of ``run_language_model_prefix`` (the L-prefix). It
also runs correctly on the eager / manual-A-graph path (``ENGINETAILOR_PI05_COMPILE=0``).
A fixed launch config (no runtime autotune) keeps it compile- and replay-safe; on
any launch failure it falls back to ``F.linear`` (cuBLAS) so the path never
regresses below the tip.

Faithfulness
------------
fp32-accumulate bf16 GEMM → per-kernel relerr vs fp32 is 2.5e-3 ≪ the 8e-3 gate
bar. The candidate-vs-oracle **e2e action relerr** is the only accept authority
(``python -m enginetailor.models.pi05.gate``); this module never edits the oracle.

Env gate
--------
``ENGINETAILOR_PI05_CUSTOM_OPS`` = ``down`` (default, the WIN) | ``off``. Kill switch:
``off`` / 0 → the STAGES=LA cuBLAS tip (383.9 ms) is restored bit-for-bit. When
``down`` is on, ``compile_stages()`` also drops A-fusion (keeps the bit-identical
manual A-graph) so the combined path stays under the 8e-3 relerr bar.

``ENGINETAILOR_PI05_DOWN_CONFIG`` is an unset-by-default tuning seam for one validated
fixed config (for example ``BM64_BN256_BK64_GM8_W8_S3``).  It never changes the
merged M=968 default unless explicitly supplied.  The canonical config joins
the Pi05 compile signature so an in-process A/B cannot replay a stale outer-L
CUDA graph under a new candidate label.
"""
from __future__ import annotations

import contextlib
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:  # pragma: no cover - exercised in the no-Triton import test
    _HAVE_TRITON = False

from .pi05_bf16_down_tuning import down_config_from_env

# ---- fixed launch config (compile/replay-safe; picked by mb_pickcfg.py) ----- #
# BM128/BN256/BK64/warps8/stages4 was the fastest sm_87 config that fits shared
# memory for the down shape (2.59 ms, 2.49x). A conservative fallback is tried on
# OutOfResources, then cuBLAS as the final safety net.
_PRIMARY = dict(BM=128, BN=256, BK=64, GM=8, num_warps=8, num_stages=4)
_FALLBACK = dict(BM=64, BN=128, BK=128, GM=8, num_warps=4, num_stages=4)


if _HAVE_TRITON:
    @triton.jit
    def _linear_nt_kernel(a_ptr, w_ptr, c_ptr, M, N, K,
                          sam, sak, swn, swk, scm, scn,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                          GM: tl.constexpr):
        """C[M,N] = A[M,K] @ W[N,K].T  (torch ``F.linear`` semantics, no bias).

        W is the ``nn.Linear`` weight stored ``(N_out, K_in)`` row-major, so both A and
        W are contiguous along the K (contraction) axis — the tensor-core-preferred
        layout that cuBLAS mishandles for large K on sm_87. Accumulate in fp32.
        """
        pid = tl.program_id(0)
        n_m = tl.cdiv(M, BM)
        n_n = tl.cdiv(N, BN)
        n_in_group = GM * n_n
        gid = pid // n_in_group
        first_m = gid * GM
        gsize = min(n_m - first_m, GM)
        pid_m = first_m + (pid % gsize)
        pid_n = (pid % n_in_group) // gsize
        offm = (pid_m * BM + tl.arange(0, BM)) % M
        offn = (pid_n * BN + tl.arange(0, BN)) % N
        offk = tl.arange(0, BK)
        a_ptrs = a_ptr + offm[:, None] * sam + offk[None, :] * sak
        w_ptrs = w_ptr + offn[:, None] * swn + offk[None, :] * swk
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BK)):
            kmask = offk[None, :] < K - k * BK
            a = tl.load(a_ptrs, mask=kmask, other=0.0)
            w = tl.load(w_ptrs, mask=kmask, other=0.0)
            acc += tl.dot(a, w.T)
            a_ptrs += BK * sak
            w_ptrs += BK * swk
        cm = pid_m * BM + tl.arange(0, BM)
        cn = pid_n * BN + tl.arange(0, BN)
        c_ptrs = c_ptr + cm[:, None] * scm + cn[None, :] * scn
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty),
                 mask=(cm[:, None] < M) & (cn[None, :] < N))


def _launch(x2d: torch.Tensor, w: torch.Tensor, cfg: dict) -> torch.Tensor:
    M, K = x2d.shape
    N = w.shape[0]
    c = torch.empty((M, N), device=x2d.device, dtype=x2d.dtype)
    grid = (triton.cdiv(M, cfg["BM"]) * triton.cdiv(N, cfg["BN"]),)
    _linear_nt_kernel[grid](
        x2d, w, c, M, N, K,
        x2d.stride(0), x2d.stride(1), w.stride(0), w.stride(1),
        c.stride(0), c.stride(1),
        BM=cfg["BM"], BN=cfg["BN"], BK=cfg["BK"], GM=cfg["GM"],
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )
    return c


def _triton_linear(x2d: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """BF16 ``x2d @ w.T`` with fp32 accumulation and a safe default ladder."""
    override = down_config_from_env()
    primary = _PRIMARY if override is None else override.kernel_kwargs()
    try:
        return _launch(x2d, w, primary)
    except Exception:
        # Tuning runs must fail loudly instead of accidentally timing the fixed
        # fallback under a candidate label.  The default path retains its
        # original Triton -> conservative Triton -> cuBLAS safety ladder.
        if override is not None:
            raise
        try:
            return _launch(x2d, w, _FALLBACK)
        except Exception:
            return F.linear(x2d, w)


# ---- torch.library custom op (composes with the STAGES=LA inductor compile) -- #
@torch.library.custom_op("enginetailor_pi05::down_linear", mutates_args=())
def down_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Faithful bf16 replacement for ``down_proj`` = ``F.linear(x, weight)``.

    Accepts ``(B, S, K)`` or ``(M, K)``; contiguity along K is enforced for the
    kernel. Non-CUDA / non-bf16 inputs fall through to ``F.linear`` (the oracle
    math), so the negative-control / CPU paths keep the reference body.
    """
    if (not _HAVE_TRITON) or (not x.is_cuda) or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return F.linear(x, weight)
    out_shape = (*x.shape[:-1], weight.shape[0])
    x2d = x.reshape(-1, x.shape[-1])
    if x2d.stride(1) != 1:
        x2d = x2d.contiguous()
    if weight.stride(1) != 1:
        weight = weight.contiguous()
    out = _triton_linear(x2d, weight)
    return out.reshape(out_shape)


@down_linear.register_fake
def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


# ---- env gate + candidate-only module swap --------------------------------- #
def custom_ops_mode() -> str:
    """``ENGINETAILOR_PI05_CUSTOM_OPS`` lowercased. Default ``down`` (the merged WIN).

    Kill switch: ``ENGINETAILOR_PI05_CUSTOM_OPS=off`` (or 0/false/no) → the STAGES=LA
    cuBLAS tip (383.9 ms) is restored bit-for-bit. ``down`` enables the Triton
    L-stage down_proj + (via ``compile_stages`` coupling) the bit-identical manual
    A-graph, the gate-safe +11.2 % path (340.6 ms, relerr 5.86e-3).
    """
    return os.environ.get("ENGINETAILOR_PI05_CUSTOM_OPS", "down").strip().lower()


def custom_ops_enabled() -> bool:
    """Whether the Triton custom-op lane is executable on this installation."""
    return _HAVE_TRITON and custom_ops_mode() not in ("", "0", "off", "false", "no")


class _DownProjTriton(nn.Module):
    """Wraps a frozen ``nn.Linear`` down_proj; forwards through the custom op.

    Shares the original weight tensor (no copy). Bias is ``None`` for Gemma MLP.
    """

    def __init__(self, orig: nn.Linear):
        super().__init__()
        self.weight = orig.weight
        assert getattr(orig, "bias", None) is None, "down_proj unexpectedly has bias"

    def forward(self, x):
        return down_linear(x, self.weight)


@contextlib.contextmanager
def swap_l_down_proj(net):
    """Swap the 18 Gemma-2B (L-stage) ``mlp.down_proj`` to the Triton custom op
    for the duration of the block, then restore the frozen originals.

    Candidate-only: the caller invokes this inside ``forward_candidate``; the
    ``finally`` restores the originals before the gate times / re-runs the oracle,
    so ``forward`` stays bit-for-bit frozen. Only the L-stage (gemma_2b) is
    swapped — the A-stage expert down (M=50) loses to cuBLAS in microbench.

    The wrapper object is created once and cached on the MLP module, so the module
    swapped in has a **stable identity** across calls — otherwise a fresh wrapper
    each call would trip ``torch.compile``'s guards and force a per-call recompile
    of the L-prefix, destroying the win.
    """
    lm = net.paligemma_with_expert.paligemma.language_model
    saved = []
    try:
        for layer in lm.layers:
            orig = layer.mlp.down_proj
            if isinstance(orig, _DownProjTriton):
                continue  # already swapped (defensive against nesting)
            wrap = getattr(layer.mlp, "_enginetailor_down_triton", None)
            if wrap is None or wrap.weight is not orig.weight:
                wrap = _DownProjTriton(orig)
                layer.mlp._enginetailor_down_triton = wrap
            saved.append((layer, orig))
            layer.mlp.down_proj = wrap
        yield
    finally:
        for layer, orig in saved:
            layer.mlp.down_proj = orig


@contextlib.contextmanager
def maybe_custom_ops(net):
    """Apply the enabled custom-op swaps, or a no-op passthrough when off."""
    mode = custom_ops_mode()
    if custom_ops_enabled() and mode in ("down",) and torch.cuda.is_available():
        with swap_l_down_proj(net):
            yield
    else:
        yield
