"""FlashInfer ragged attention backends for Pi05 on Orin (sm_87).

VERDICT: ENABLE (durable substrate). Env-gated `ENGINETAILOR_PI05_ATTN_L=flashinfer`;
default OFF (tip keeps compiled-eager L attention). Kill-switch: unset the knob
or set it to ``eager``/``sdpa``.

VERDICT (A-stage candidate, pending GPU gate): ``ENGINETAILOR_PI05_ATTN_A=flashinfer``
uses a fixed-shape, CUDA-graph-enabled ragged wrapper for native 8:1 GQA at
Q=50/D=256.  Dense M=968 uses KV=1018 plus the exact padding custom mask;
compact M=650 uses KV=700 and an all-True non-custom plan.  The wrapper owns
fixed indptr buffers plus custom-mask buffers only when required, plans exactly
once before the manual A graph is captured, and only calls ``run`` while
capturing. This targets the 360 materialized repeat-K/V copies measured at
16.47 ms/action chunk. Kill switch: ``ENGINETAILOR_PI05_ATTN_A=sdpa`` (the unchanged
default).

VERDICT (experimental compiled-L candidate, CPU contract only):
``ENGINETAILOR_PI05_COMPACT_PREFIX=1 ENGINETAILOR_PI05_ATTN_L=flashinfer_compiled`` keeps L in
``torch.compile`` and exposes one already-planned FlashInfer native-GQA call as an opaque
``torch.library.custom_op``. It is deliberately fixed to the current compact
contract B=1/M=650/Hq=8/Hkv=1/D=256/18 layers. Planning, mask packing,
workspace/output allocation, and host scalar reads all happen before the first
compiled call. A prepare-time dry run also materializes FlashInfer's lazy
run-time caches/JIT state. One wrapper/workspace is shared, but every layer owns
a distinct output buffer so inductor cannot observe an overwritten
earlier-layer result. The path is default-OFF and has not been GPU-gated;
unsupported contracts or a compile failure fall back to the existing eager
FlashInfer adapter.

VERDICT (experimental split-K plan control, CPU contract only):
``ENGINETAILOR_PI05_FI_SPLIT_KV`` is default-OFF and accepts ``off``/``default``,
``nosplit``, or ``fixed:N``.  ``ENGINETAILOR_PI05_FI_SPLIT_KV_L`` and
``ENGINETAILOR_PI05_FI_SPLIT_KV_A`` independently override the shared value, so L-only,
A-only, and both-stage pairs can be measured without changing attention
backends.  On the pinned FlashInfer 0.6.12 ragged wrapper, ``nosplit`` maps to
``disable_split_kv=True`` and ``fixed:N`` maps to ``fixed_split_size=N``.
Ragged planning hard-codes page_size=1, so N is both pages and KV tokens here.
The canonical plan modes are part of every eager/session, manual-A graph,
compiled-runtime, and compiled-L outer-graph signature; changing a mode cannot
silently replay a plan or graph captured under another mode.  With all three
variables unset (or ``off``/``default``), neither plan keyword is passed and the
pre-existing FlashInfer behavior is byte-for-byte unchanged.

Why this exists (mechanism, not a re-run of a loser). The fair-anchor ENABLE
(cell 10, 2026-07-25) measured a **+31.9 ms flashinfer-only residual** — enginetailor
matched-M=968 364.7 ms vs PhyAI flashinfer+graph 332.8 ms. PhyAI's pi0.5 stack
REJECTS sdpa and runs flashinfer paged L-prefill attention under a whole-step
CUDA graph. This module lands the FlashInfer path on this box so the residual is
attackable at all: FlashInfer was ABSENT from the tip env `.venv-gr00t`.

Screening finding (TASK §0 — the gate that decides the lever):
  * head_dim **256** bf16 batch_prefill IS supported on sm_87. The JIT-compiled
    kernel ``batch_prefill_..._head_dim_qk_256_head_dim_vo_256_...`` for arch 87
    already exists in the shared FlashInfer JIT cache — NOT dead-on-arrival (the
    prior ``triton-flash-headdim256-sm87-shared-mem-floor`` ANTI was a *hand*
    Triton flash; FlashInfer's tuned FA2-class kernel is a different mechanism).
  * §2 microbench on the REAL L shape (M=968, hd256, 1 KV head, GQA 8:1, enginetailor
    block-causal mask, mask packed once at plan): FlashInfer ragged prefill
    13.3 ms/×18 vs mem-eff SDPA 20.0 ms/×18 → **1.497× ≥ 1.2×**, relerr 1.47e-3.
    (single_prefill's per-call dense-mask packing is a 0.35× trap — use the
    wrapper and amortize the mask at plan.)

Why it's ENABLE not WIN (the honest e2e limit): the tip `torch.compile`s the
WHOLE L-prefix over *eager* attention (inductor fuses attn into the surrounding
GEMMs/norms — ~66% of wall). FlashInfer is an opaque custom op → it graph-breaks
that fusion, so selecting it forces the L-prefix to run eager (uncompiled). L
attention is only ~15-20 ms of the ~236 ms L-prefix, so buying a 1.5× on attn
while losing whole-prefix fusion is a net wash/loss at e2e. The +31.9 ms residual
is therefore **graph-coverage** (PhyAI graphs the full step; enginetailor compiles L +
graphs A separately), NOT a swappable attention kernel. The durable direction is
"full-step CUDA graph over the L-prefill", for which this wired+gate-safe
FlashInfer backend is the substrate. See RESULT.md.

Env / provenance (recorded per docs/library-source-fusion.md — layer B, OSS
precompiled, API-reuse; NOT a source patch):
  * flashinfer-python **0.6.12**, torch 2.11.0+cu130, CUDA 13.2, arch sm_87.
  * The active worker env `.venv-gr00t` lacks flashinfer. We make it importable
    by APPENDING a pinned flashinfer install to ``sys.path`` at the TAIL, so the
    active env's own torch always wins — the shared `.venv-gr00t` is NEVER
    mutated (no pip install/upgrade of any tip package). Default pinned build =
    the on-box PhyAI reference `.venv` (read-only; identical torch/py stack);
    override with ``ENGINETAILOR_FLASHINFER_SITE=<site-packages>``. JIT kernels are cached
    in ``~/.cache/flashinfer/0.6.12/87`` (shared, already populated for hd256).
"""
from __future__ import annotations

import functools
import inspect
import os
import sys
from contextlib import contextmanager
from contextvars import ContextVar

import torch

# Documented editable pin. The active env has no flashinfer; this pinned build
# (same torch 2.11.0+cu130 / py3.12 stack) is appended at the TAIL of sys.path so
# `.venv-gr00t`'s own torch is never shadowed. Override via ENGINETAILOR_FLASHINFER_SITE.
_DEFAULT_FLASHINFER_SITE = (
    ""  # site-specific; supply it via ENGINETAILOR_FLASHINFER_SITE
)

_MASK_NEG = -1e30  # enginetailor additive mask uses -2.38e38 for "masked"; > this == attend.
_WORKSPACE_BYTES = 128 * 1024 * 1024
_COMPILED_L_LEN = 650
_COMPILED_L_LAYERS = 18
_COMPILED_L_Q_HEADS = 8
_COMPILED_L_KV_HEADS = 1
_COMPILED_L_HEAD_DIM = 256
_FI_SPLIT_KV_ENV = "ENGINETAILOR_PI05_FI_SPLIT_KV"
_FI_SPLIT_KV_STAGE_ENVS = {
    "L": f"{_FI_SPLIT_KV_ENV}_L",
    "A": f"{_FI_SPLIT_KV_ENV}_A",
}
_FI_SPLIT_KV_OFF = frozenset(("", "0", "off", "default", "false", "no"))


def _tracked_tensor_version(tensor) -> int | None:
    """A mutation version for normal tensors; inference tensors fail closed."""

    try:
        return int(tensor._version)
    except RuntimeError:
        return None


def _canonical_split_kv_mode(raw: str, *, env_name: str) -> str:
    """Parse one FlashInfer plan mode without changing the default plan call."""

    value = raw.strip().lower()
    if value == "no-split":
        value = "nosplit"
    if value in _FI_SPLIT_KV_OFF:
        return "off"
    if value == "nosplit":
        return "nosplit"
    if value.startswith("fixed:"):
        size_text = value.removeprefix("fixed:")
        try:
            size = int(size_text)
        except ValueError as exc:
            raise ValueError(
                f"{env_name}={raw!r} requires fixed:<positive integer>"
            ) from exc
        if size <= 0 or str(size) != size_text:
            raise ValueError(
                f"{env_name}={raw!r} requires fixed:<positive integer>"
            )
        return f"fixed:{size}"
    raise ValueError(
        f"{env_name}={raw!r} not in {{off,default,nosplit,fixed:N}}"
    )


def fi_split_kv_modes() -> tuple[str, str]:
    """Return canonical ``(L, A)`` plan modes.

    The shared knob applies to both roles.  Role-specific variables override it,
    matching the existing ``ENGINETAILOR_PI05_ATTN{,_L,_A}`` convention.
    """

    shared_raw = os.environ.get(_FI_SPLIT_KV_ENV, "off")
    shared = _canonical_split_kv_mode(shared_raw, env_name=_FI_SPLIT_KV_ENV)
    modes = []
    for stage in ("L", "A"):
        env_name = _FI_SPLIT_KV_STAGE_ENVS[stage]
        raw = os.environ.get(env_name)
        modes.append(
            shared
            if raw is None
            else _canonical_split_kv_mode(raw, env_name=env_name)
        )
    return tuple(modes)


def fi_split_kv_mode(stage: str) -> str:
    """Return the canonical plan mode for stage ``L`` or ``A``."""

    normalized = stage.strip().upper()
    if normalized not in ("L", "A"):
        raise ValueError(f"FlashInfer split-KV stage must be L or A, got {stage!r}")
    return fi_split_kv_modes()[0 if normalized == "L" else 1]


def fi_split_kv_plan_kwargs(mode: str) -> dict[str, object]:
    """Map a canonical mode to FlashInfer 0.6.12 ``plan`` kwargs.

    ``off`` deliberately returns an empty mapping so the historic call does not
    start explicitly overriding either FlashInfer default.
    """

    canonical = _canonical_split_kv_mode(mode, env_name=_FI_SPLIT_KV_ENV)
    if canonical == "off":
        return {}
    if canonical == "nosplit":
        return {"disable_split_kv": True}
    return {"fixed_split_size": int(canonical.removeprefix("fixed:"))}


def validate_flashinfer_split_kv_api(*, require_version: str | None = None):
    """Validate the imported wrapper exposes the pinned split-KV plan surface.

    This only inspects Python metadata; it allocates no tensor and launches no
    CUDA work.  It returns ``(version, signature)`` for harness provenance.
    """

    fi = _flashinfer()
    version = str(getattr(fi, "__version__", "unknown"))
    if require_version is not None and version != require_version:
        raise RuntimeError(
            f"FlashInfer {require_version} required, imported {version} "
            f"from {getattr(fi, '__file__', '<unknown>')}"
        )
    plan = fi.BatchPrefillWithRaggedKVCacheWrapper.plan
    signature = inspect.signature(plan)
    parameters = signature.parameters
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    missing = {
        name
        for name in ("fixed_split_size", "disable_split_kv")
        if name not in parameters and not accepts_kwargs
    }
    if missing:
        raise RuntimeError(
            "FlashInfer ragged plan lacks split-KV controls: "
            + ", ".join(sorted(missing))
        )
    return version, signature


def _ensure_on_path() -> None:
    site = os.environ.get("ENGINETAILOR_FLASHINFER_SITE", _DEFAULT_FLASHINFER_SITE).strip()
    if site and site not in sys.path:
        sys.path.append(site)  # TAIL: active-env torch keeps priority.


@functools.lru_cache(maxsize=1)
def flashinfer_available() -> bool:
    """True iff flashinfer imports (via the pinned path) with the active torch."""
    try:
        _ensure_on_path()
        import flashinfer  # noqa: F401

        return True
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def _flashinfer():
    _ensure_on_path()
    import flashinfer

    return flashinfer


class _RaggedPrefill:
    """Cached eager single-request ragged wrapper (mask packed once at plan).

    The 18 L layers share one block-causal prefix mask per forward, so we re-plan
    only when the (Mq, Mkv, mask-identity) changes — one plan/forward, reused across
    layers. Distinct Q/KV lengths also make this a correct non-graph A fallback.
    Workspace is allocated once (128 MiB is ample for M=968 × hd256).
    """

    def __init__(self) -> None:
        self._wr = None
        self._key = None  # (Mq, Mkv, num_qo_heads, num_kv_heads, head_dim)
        self._mask_tag = None  # (data_ptr, sum) — cheap change detector
        self._ws = None

    def _plan(
        self,
        Mq,
        Mkv,
        HQ,
        HKV,
        D,
        mask_bool,
        scaling,
        dtype,
        device,
        plan_mode,
    ):
        fi = _flashinfer()
        if self._ws is None:
            self._ws = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        key = (Mq, Mkv, HQ, HKV, D, plan_mode)
        if self._wr is None or self._key != key:
            self._wr = fi.BatchPrefillWithRaggedKVCacheWrapper(self._ws, kv_layout="NHD")
            self._key = key
            self._mask_tag = None
        tag = (mask_bool.data_ptr(), int(mask_bool.sum().item()))
        if self._mask_tag != tag:
            qo_indptr = torch.tensor([0, Mq], dtype=torch.int32, device=device)
            kv_indptr = torch.tensor([0, Mkv], dtype=torch.int32, device=device)
            self._wr.plan(
                qo_indptr, kv_indptr, HQ, HKV, D, D,
                custom_mask=mask_bool, sm_scale=float(scaling),
                q_data_type=dtype, kv_data_type=dtype,
                **fi_split_kv_plan_kwargs(plan_mode),
            )
            self._mask_tag = tag
        return self._wr

    def run(self, query, key, value, attention_mask, scaling, *, stage=None):
        # query [B,HQ,M,D], key/value [B,HKV,M,D]; B==1 for the Pi05 L-prefill.
        B, HQ, Mq, D = query.shape
        HKV = key.shape[1]
        if B != 1:
            raise ValueError(f"Pi05 FlashInfer attention expects B=1, got {B}")
        dtype, device = query.dtype, query.device
        # enginetailor additive mask [B,1,Mq,Mkv] → bool [Mq,Mkv] (True == attend).
        Mkv = key.shape[2]
        am = attention_mask[:, :, :Mq, :Mkv]
        mask_bool = (am[0, 0] > _MASK_NEG).contiguous()
        if stage is None:
            stage = "L" if Mq == Mkv else "A"
        plan_mode = fi_split_kv_mode(stage)
        wr = self._plan(
            Mq,
            Mkv,
            HQ,
            HKV,
            D,
            mask_bool,
            scaling,
            dtype,
            device,
            plan_mode,
        )
        qf = query[0].transpose(0, 1).contiguous()  # [Mq,HQ,D]
        kf = key[0].transpose(0, 1).contiguous()     # [Mkv,HKV,D]
        vf = value[0].transpose(0, 1).contiguous()
        out = wr.run(qf, kf, vf)                      # [Mq,HQ,D]
        # HF contract: return [B,Mq,HQ,D] (caller reshapes to [B,Mq,HQ*D]).
        return out.unsqueeze(0), None


_PREFILL = _RaggedPrefill()


class _CUDAGraphRaggedPrefill:
    """One fixed-shape ragged-prefill plan owned by the manual Pi05 A graph.

    ``prepare`` work is deliberately all in ``__init__``: mask conversion and
    packing, metadata copies, backend selection/JIT, and ``plan`` happen before
    graph capture.  :meth:`run` contains no plan, mask work, allocation, or host
    scalar read.  The fixed output buffer also keeps its address stable across
    all 18 layer calls captured into the graph. Reuse is safe because each
    layer's output projection consumes the buffer before the next attention
    call, on the same capture stream; stream order prevents overwrite races.
    """

    def __init__(
        self,
        attention_mask,
        *,
        q_len,
        kv_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        scaling,
        dtype,
        device,
        plan_mode=None,
    ):
        self.q_len = int(q_len)
        self.kv_len = int(kv_len)
        self.num_qo_heads = int(num_qo_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.scaling = float(scaling)
        self.dtype = dtype
        self.device = torch.device(device)
        self.plan_mode = (
            fi_split_kv_mode("A")
            if plan_mode is None
            else _canonical_split_kv_mode(
                plan_mode, env_name=_FI_SPLIT_KV_STAGE_ENVS["A"]
            )
        )
        self.plan_options = fi_split_kv_plan_kwargs(self.plan_mode)
        if self.q_len <= 0 or self.kv_len <= 0:
            raise ValueError("FlashInfer A graph requires positive Q/KV lengths")
        if self.num_qo_heads % self.num_kv_heads:
            raise ValueError("num_qo_heads must be divisible by num_kv_heads")
        if attention_mask.ndim != 4 or attention_mask.shape[0] != 1:
            raise ValueError(
                "FlashInfer A graph expects additive mask [1,1,Q,KV], got "
                f"{tuple(attention_mask.shape)}"
            )
        if attention_mask.shape[2] < self.q_len or attention_mask.shape[3] < self.kv_len:
            raise ValueError(
                "FlashInfer A graph mask is smaller than the planned Q/KV shape: "
                f"{tuple(attention_mask.shape)} vs ({self.q_len},{self.kv_len})"
            )

        mask_bool = (
            attention_mask[0, 0, : self.q_len, : self.kv_len] > _MASK_NEG
        ).contiguous().view(-1)
        # A compacted prefix contains only valid tokens, so its 50xKV mask is
        # entirely True. Select FlashInfer's cheaper non-custom, non-causal
        # template in that case; the dense M=968 path retains its exact padding
        # mask and the custom-mask buffers below. This host read is prepare-only.
        self.uses_custom_mask = not bool(mask_bool.all().item())

        fi = _flashinfer()
        self._workspace = torch.empty(
            _WORKSPACE_BYTES, dtype=torch.uint8, device=self.device
        )
        # Canonicalize an index-less ``cuda`` request to the concrete device
        # reported by the allocation (e.g. cuda:0), matching q/k/v.device.
        self.device = self._workspace.device
        # FlashInfer 0.6.12's constructor doc says mask_indptr_buf=[batch], but
        # plan() copies _compute_mask_indptr(), whose actual shape is [batch+1].
        self._qo_indptr_buf = torch.empty(2, dtype=torch.int32, device=self.device)
        self._kv_indptr_buf = torch.empty(2, dtype=torch.int32, device=self.device)
        self._custom_mask_buf = None
        self._mask_indptr_buf = None
        wrapper_kwargs = {
            "kv_layout": "NHD",
            "use_cuda_graph": True,
            "qo_indptr_buf": self._qo_indptr_buf,
            "kv_indptr_buf": self._kv_indptr_buf,
        }
        if self.uses_custom_mask:
            packed_mask_bytes = (self.q_len * self.kv_len + 7) // 8
            self._custom_mask_buf = torch.empty(
                packed_mask_bytes, dtype=torch.uint8, device=self.device
            )
            self._mask_indptr_buf = torch.empty(
                2, dtype=torch.int32, device=self.device
            )
            wrapper_kwargs["custom_mask_buf"] = self._custom_mask_buf
            wrapper_kwargs["mask_indptr_buf"] = self._mask_indptr_buf
        self._wrapper = fi.BatchPrefillWithRaggedKVCacheWrapper(
            self._workspace, **wrapper_kwargs
        )

        qo_indptr = torch.tensor(
            [0, self.q_len], dtype=torch.int32, device=self.device
        )
        kv_indptr = torch.tensor(
            [0, self.kv_len], dtype=torch.int32, device=self.device
        )
        plan_kwargs = {
            "causal": False,
            "sm_scale": self.scaling,
            "q_data_type": self.dtype,
            "kv_data_type": self.dtype,
            "o_data_type": self.dtype,
            "non_blocking": False,
        }
        if self.uses_custom_mask:
            plan_kwargs["custom_mask"] = mask_bool
        plan_kwargs.update(self.plan_options)
        self._wrapper.plan(
            qo_indptr,
            kv_indptr,
            self.num_qo_heads,
            self.num_kv_heads,
            self.head_dim,
            self.head_dim,
            **plan_kwargs,
        )
        self._out = torch.empty(
            self.q_len,
            self.num_qo_heads,
            self.head_dim,
            dtype=self.dtype,
            device=self.device,
        )

    @property
    def backend(self) -> str:
        """The backend selected by FlashInfer after planning."""

        return str(getattr(self._wrapper, "_backend", "unknown"))

    @property
    def plan_signature(self) -> tuple[str, str]:
        return ("fi_split_kv", self.plan_mode)

    def run(self, query, key, value):
        """Run the already-planned native-GQA kernel; capture/replay-safe."""
        expected_q = (1, self.num_qo_heads, self.q_len, self.head_dim)
        expected_kv = (1, self.num_kv_heads, self.kv_len, self.head_dim)
        if tuple(query.shape) != expected_q:
            raise ValueError(f"FlashInfer A query {tuple(query.shape)} != {expected_q}")
        if tuple(key.shape) != expected_kv or tuple(value.shape) != expected_kv:
            raise ValueError(
                "FlashInfer A key/value shape mismatch: "
                f"{tuple(key.shape)}, {tuple(value.shape)} != {expected_kv}"
            )
        if query.dtype != self.dtype or key.dtype != self.dtype or value.dtype != self.dtype:
            raise ValueError("FlashInfer A graph dtype changed after plan")
        if query.device != self.device or key.device != self.device or value.device != self.device:
            raise ValueError("FlashInfer A graph device changed after plan")

        # Projection/RoPE produces HND views whose transpose is already contiguous
        # NHD at this exact shape.  Likewise Hkv=1 makes the combined KV transpose
        # a contiguous view.  Refuse an unexpected layout rather than silently
        # materializing a copy inside the captured graph.
        qf = query[0].transpose(0, 1)
        kf = key[0].transpose(0, 1)
        vf = value[0].transpose(0, 1)
        if not qf.is_contiguous():
            raise ValueError("FlashInfer A query NHD view unexpectedly non-contiguous")
        if not kf.is_contiguous() or not vf.is_contiguous():
            raise ValueError("FlashInfer A KV NHD view unexpectedly non-contiguous")
        out = self._wrapper.run(qf, kf, vf, out=self._out)
        return out.unsqueeze(0), None


def prepare_a_graph_prefill(
    attention_mask,
    *,
    q_len,
    kv_len,
    num_qo_heads,
    num_kv_heads,
    head_dim,
    scaling,
    dtype,
    device,
    plan_mode=None,
):
    """Plan the fixed A-stage wrapper once, before CUDA graph capture."""
    return _CUDAGraphRaggedPrefill(
        attention_mask,
        q_len=q_len,
        kv_len=kv_len,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        scaling=scaling,
        dtype=dtype,
        device=device,
        plan_mode=plan_mode,
    )


class _CompiledLFixedPlan:
    """Fixed compact-L plan used by the opaque inductor custom op.

    The FlashInfer wrapper and its plan metadata are shared across the 18
    identical-shape layer calls. Outputs are not shared: an earlier layer's
    attention result remains live through its output projection/residual path
    while later attention calls execute, and presenting the same storage for
    multiple functional custom-op results would give inductor a false alias
    contract. Eighteen distinct buffers cost about 48 MiB at M=650, while
    keeping a single 128 MiB FlashInfer workspace.
    """

    def __init__(
        self,
        attention_mask,
        *,
        num_layers,
        q_len,
        kv_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        scaling,
        dtype,
        device,
        plan_mode=None,
    ):
        contract = (
            int(q_len),
            int(kv_len),
            int(num_qo_heads),
            int(num_kv_heads),
            int(head_dim),
            int(num_layers),
        )
        expected = (
            _COMPILED_L_LEN,
            _COMPILED_L_LEN,
            _COMPILED_L_Q_HEADS,
            _COMPILED_L_KV_HEADS,
            _COMPILED_L_HEAD_DIM,
            _COMPILED_L_LAYERS,
        )
        if contract != expected:
            raise ValueError(
                "compiled FlashInfer L only supports fixed compact contract "
                f"(Q,KV,Hq,Hkv,D,layers)={expected}, got {contract}"
            )
        if attention_mask.ndim != 4 or tuple(attention_mask.shape) != (
            1,
            1,
            _COMPILED_L_LEN,
            _COMPILED_L_LEN,
        ):
            raise ValueError(
                "compiled FlashInfer L expects additive mask "
                f"[1,1,{_COMPILED_L_LEN},{_COMPILED_L_LEN}], got "
                f"{tuple(attention_mask.shape)}"
            )

        self.q_len = contract[0]
        self.kv_len = contract[1]
        self.num_qo_heads = contract[2]
        self.num_kv_heads = contract[3]
        self.head_dim = contract[4]
        self.num_layers = contract[5]
        self.scaling = float(scaling)
        self.dtype = dtype
        self.device = torch.device(device)
        self.plan_mode = (
            fi_split_kv_mode("L")
            if plan_mode is None
            else _canonical_split_kv_mode(
                plan_mode, env_name=_FI_SPLIT_KV_STAGE_ENVS["L"]
            )
        )
        self.plan_options = fi_split_kv_plan_kwargs(self.plan_mode)

        # All mask conversion and the only host scalar read are prepare-only.
        mask_bool = (attention_mask[0, 0] > _MASK_NEG).contiguous().view(-1)
        self._planned_mask = mask_bool
        self._mask_source = attention_mask
        self._mask_source_version = _tracked_tensor_version(attention_mask)
        self.uses_custom_mask = not bool(mask_bool.all().item())

        fi = _flashinfer()
        self._workspace = torch.empty(
            _WORKSPACE_BYTES, dtype=torch.uint8, device=self.device
        )
        self.device = self._workspace.device
        self._qo_indptr_buf = torch.empty(2, dtype=torch.int32, device=self.device)
        self._kv_indptr_buf = torch.empty(2, dtype=torch.int32, device=self.device)
        self._custom_mask_buf = None
        self._mask_indptr_buf = None
        wrapper_kwargs = {
            "kv_layout": "NHD",
            "use_cuda_graph": True,
            "qo_indptr_buf": self._qo_indptr_buf,
            "kv_indptr_buf": self._kv_indptr_buf,
        }
        if self.uses_custom_mask:
            packed_mask_bytes = (self.q_len * self.kv_len + 7) // 8
            self._custom_mask_buf = torch.empty(
                packed_mask_bytes, dtype=torch.uint8, device=self.device
            )
            self._mask_indptr_buf = torch.empty(
                2, dtype=torch.int32, device=self.device
            )
            wrapper_kwargs["custom_mask_buf"] = self._custom_mask_buf
            wrapper_kwargs["mask_indptr_buf"] = self._mask_indptr_buf
        self._wrapper = fi.BatchPrefillWithRaggedKVCacheWrapper(
            self._workspace, **wrapper_kwargs
        )

        qo_indptr = torch.tensor(
            [0, self.q_len], dtype=torch.int32, device=self.device
        )
        kv_indptr = torch.tensor(
            [0, self.kv_len], dtype=torch.int32, device=self.device
        )
        plan_kwargs = {
            "causal": False,
            "sm_scale": self.scaling,
            "q_data_type": self.dtype,
            "kv_data_type": self.dtype,
            "o_data_type": self.dtype,
            "non_blocking": False,
        }
        if self.uses_custom_mask:
            plan_kwargs["custom_mask"] = mask_bool
        plan_kwargs.update(self.plan_options)
        self._wrapper.plan(
            qo_indptr,
            kv_indptr,
            self.num_qo_heads,
            self.num_kv_heads,
            self.head_dim,
            self.head_dim,
            **plan_kwargs,
        )
        self._outputs = tuple(
            torch.empty(
                self.q_len,
                self.num_qo_heads,
                self.head_dim,
                dtype=self.dtype,
                device=self.device,
            )
            for _ in range(self.num_layers)
        )
        # FlashInfer run() lazily materializes small cached tensors (notably the
        # ALiBi-slopes placeholder even for non-ALiBi mode) and may finish JIT
        # setup on its first call. Warm the exact fixed layout now so the opaque
        # op contains no first-use allocation/JIT while the L graph executes.
        warm_q = torch.empty(
            self.q_len,
            self.num_qo_heads,
            self.head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        warm_k = torch.empty(
            self.kv_len,
            self.num_kv_heads,
            self.head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        warm_v = torch.empty_like(warm_k)
        self._wrapper.run(
            warm_q, warm_k, warm_v, out=self._outputs[0]
        )

    @property
    def backend(self) -> str:
        """The backend selected by FlashInfer after planning."""

        return str(getattr(self._wrapper, "_backend", "unknown"))

    @property
    def plan_signature(self) -> tuple[str, str]:
        return ("fi_split_kv", self.plan_mode)

    def validate_mask(self, attention_mask) -> None:
        """Guard fixed packed-mask reuse; called before entering torch.compile."""
        expected = (1, 1, self.q_len, self.kv_len)
        if tuple(attention_mask.shape) != expected:
            raise RuntimeError(
                "compiled FlashInfer L mask shape changed after plan: "
                f"{tuple(attention_mask.shape)} != {expected}"
            )
        current_version = _tracked_tensor_version(attention_mask)
        if (
            attention_mask is self._mask_source
            and current_version is not None
            and current_version == self._mask_source_version
        ):
            # The orchestration cache returns this exact immutable NORMAL tensor
            # every request. Avoid a 650x650 compare kernel + host sync.
            return
        current = (attention_mask[0, 0] > _MASK_NEG).contiguous().view(-1)
        if not torch.equal(current, self._planned_mask):
            raise RuntimeError(
                "compiled FlashInfer L cannot reuse a changed fixed prefix mask"
            )
        self._mask_source = attention_mask
        self._mask_source_version = current_version

    def run(self, query, key, value, layer_idx):
        """Run only the planned native-GQA kernel; no plan/sync/allocation."""
        expected_q = (
            1,
            self.num_qo_heads,
            self.q_len,
            self.head_dim,
        )
        expected_kv = (
            1,
            self.num_kv_heads,
            self.kv_len,
            self.head_dim,
        )
        if tuple(query.shape) != expected_q:
            raise ValueError(
                f"compiled FlashInfer L query {tuple(query.shape)} != {expected_q}"
            )
        if tuple(key.shape) != expected_kv or tuple(value.shape) != expected_kv:
            raise ValueError(
                "compiled FlashInfer L key/value shape mismatch: "
                f"{tuple(key.shape)}, {tuple(value.shape)} != {expected_kv}"
            )
        if query.dtype != self.dtype or key.dtype != self.dtype or value.dtype != self.dtype:
            raise ValueError("compiled FlashInfer L dtype changed after plan")
        if query.device != self.device or key.device != self.device or value.device != self.device:
            raise ValueError("compiled FlashInfer L device changed after plan")
        if not 0 <= layer_idx < self.num_layers:
            raise ValueError(
                f"compiled FlashInfer L layer index {layer_idx} outside "
                f"[0,{self.num_layers})"
            )

        # Gemma projection/RoPE yields HND views backed by contiguous NHD
        # projections. Borrow those views so native GQA sees Hkv=1 directly.
        qf = query[0].transpose(0, 1)
        kf = key[0].transpose(0, 1)
        vf = value[0].transpose(0, 1)
        if not qf.is_contiguous():
            raise ValueError(
                "compiled FlashInfer L query NHD view unexpectedly non-contiguous"
            )
        if not kf.is_contiguous() or not vf.is_contiguous():
            raise ValueError(
                "compiled FlashInfer L KV NHD view unexpectedly non-contiguous"
            )
        out = self._wrapper.run(qf, kf, vf, out=self._outputs[layer_idx])
        return out.unsqueeze(0)


def prepare_l_compiled_prefill(
    attention_mask,
    *,
    num_layers,
    q_len,
    kv_len,
    num_qo_heads,
    num_kv_heads,
    head_dim,
    scaling,
    dtype,
    device,
    plan_mode=None,
):
    """Build the fixed compact-L plan before the first compiled invocation."""
    return _CompiledLFixedPlan(
        attention_mask,
        num_layers=num_layers,
        q_len=q_len,
        kv_len=kv_len,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        scaling=scaling,
        dtype=dtype,
        device=device,
        plan_mode=plan_mode,
    )


_ACTIVE_A_GRAPH_PREFILL = ContextVar("_ACTIVE_A_GRAPH_PREFILL", default=None)
_ACTIVE_L_COMPILED_PREFILL = ContextVar("_ACTIVE_L_COMPILED_PREFILL", default=None)


@contextmanager
def activate_a_graph_prefill(session):
    """Route HF's registered callback to ``session`` during A warmup/capture."""
    token = _ACTIVE_A_GRAPH_PREFILL.set(session)
    try:
        yield session
    finally:
        _ACTIVE_A_GRAPH_PREFILL.reset(token)


@contextmanager
def activate_l_compiled_prefill(session):
    """Bind the preplanned L session during tracing and compiled execution."""
    token = _ACTIVE_L_COMPILED_PREFILL.set(session)
    try:
        yield session
    finally:
        _ACTIVE_L_COMPILED_PREFILL.reset(token)


@torch.library.custom_op(
    "enginetailor_pi05::flashinfer_l_prefill",
    mutates_args=(),
)
def flashinfer_l_prefill(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    layer_idx: int,
) -> torch.Tensor:
    """Opaque call into the already-planned fixed-L FlashInfer session."""
    session = _ACTIVE_L_COMPILED_PREFILL.get()
    if session is None:
        raise RuntimeError(
            "compiled FlashInfer L custom op called without an active fixed plan"
        )
    return session.run(query, key, value, layer_idx)


@flashinfer_l_prefill.register_fake
def _(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    layer_idx: int,
) -> torch.Tensor:
    del key, value, layer_idx
    return query.new_empty(
        (query.shape[0], query.shape[2], query.shape[1], query.shape[3])
    )


def flashinfer_attention_forward(module, query, key, value, attention_mask,
                                 dropout: float = 0.0, scaling=None, **kwargs):
    """HF ``ALL_ATTENTION_FUNCTIONS['flashinfer']`` interface for Gemma (hd256).

    Same math as ``sdpa``/``eager`` (bf16 softmax attention), GQA handled natively
    by FlashInfer (no repeat_kv expand). Returns ``(attn_output, None)``.
    """
    if scaling is None:
        scaling = module.head_dim ** -0.5
    graph_session = _ACTIVE_A_GRAPH_PREFILL.get()
    if graph_session is not None:
        return graph_session.run(query, key, value)
    # Pi05 L self-attention has Q==KV, while A appends the 50 action rows to
    # the fixed language prefix and therefore has Q<KV.  The graph/compiled
    # paths above carry an explicit role; this distinction covers their eager
    # fallbacks without adding a second HF registry name.
    return _PREFILL.run(query, key, value, attention_mask, scaling)


def flashinfer_compiled_attention_forward(
    module,
    query,
    key,
    value,
    attention_mask,
    dropout: float = 0.0,
    scaling=None,
    **kwargs,
):
    """HF callback for compiled L, with the legacy eager adapter as fallback."""
    del dropout, kwargs
    # Dynamo cannot trace ContextVar.get(), but recognizes is_compiling() as a
    # trace-time constant. The compiled branch therefore emits only the opaque
    # op; eager/manual fallback may safely inspect the context variable.
    if torch.compiler.is_compiling():
        return flashinfer_l_prefill(query, key, value, module.layer_idx), None
    session = _ACTIVE_L_COMPILED_PREFILL.get()
    if session is None:
        if scaling is None:
            scaling = module.head_dim ** -0.5
        return _PREFILL.run(query, key, value, attention_mask, scaling)
    return flashinfer_l_prefill(query, key, value, module.layer_idx), None


@functools.lru_cache(maxsize=1)
def register_flashinfer_attention() -> bool:
    """Register the ``flashinfer`` backend into HF's attention registry (idempotent).

    Returns False (no-op) if flashinfer is unavailable, so callers can fall back.
    """
    if not flashinfer_available():
        return False
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS.register("flashinfer", flashinfer_attention_forward)
        ALL_ATTENTION_FUNCTIONS.register(
            "flashinfer_compiled", flashinfer_compiled_attention_forward
        )
        return True
    except Exception:
        return False
