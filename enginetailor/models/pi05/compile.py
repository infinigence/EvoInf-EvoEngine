"""torch.compile (inductor) wrappers for the Pi05 candidate path — the fusion
lever that the manual CUDA-graph could not reach.

Why this exists (mechanism, not a re-run of a loser). The `graph-lprefix` STOP
proved the L-prefix is compute/GEMM-bound to *launch overhead* — capturing and
replaying the identical eager kernels recovered only 1.03×. That measured the
wrong axis for `torch.compile`: inductor **fuses** kernels (norm/activation/
residual into GEMM epilogues, fewer + cheaper kernels), which cuts the *compute/
memory traffic* a graph-replay leaves untouched. On this box (Orin sm_87, torch
2.11+cu130) inductor fires cleanly — 130-147 fused triton kernels, 0 graph
breaks — and the isolated L-prefix drops 277 → 243 ms (sdpa) / 237 ms (eager),
a 12-15% cut where the graph gave 3%. That is the sanctioned reopen of the STOP.

What it wraps (per-stage, mirroring mizar's `embed_prefix`/`denoise_all_steps`
granularity, read for reference only — never imported at runtime):

  * **L-prefix** (`run_language_model_prefix`, ~66% of wall) via `torch.compile`
    in ``default`` mode. reduce-overhead's built-in CUDA graph is *skipped* here
    because the shared `_KVBuffer.copy_` KV write is a mutated input (inductor
    logs "skipping cudagraphs due to mutated inputs") — so default ≡ reduce-
    overhead for L (fusion only, no cudagraph). This is the primary lever.
  * **A-stage** (`denoise_step`, reused in the 10-step loop) via `torch.compile`
    in ``reduce-overhead`` mode — the A-stage reads the KV read-only
    (`use_cache=False`), so no mutation blocks cudagraphs; inductor captures the
    step once + replays, fusing the kernels the manual graph replayed unfused
    (98-115 ms vs the manual graph's 126). **Razor caveat:** the A fusion adds
    drift (candidate-vs-oracle relerr 4.4e-3 → 7.8e-3 > the 5e-3 gate bar) whether
    the attention is sdpa or eager — the fp32-intermediate fusion, not the attn
    backend, is what breaches under a 5e-3 bar. Owner recalibration 2026-07-24
    raised ``AGREE_RELERR_BAR`` to 8e-3, so compiled-A is now **default-ON**
    (``ENGINETAILOR_PI05_COMPILE_STAGES=LA``). Kill-switch stages back to ``L`` (manual
    A-graph) if needed; the bit-identical ``Pi05DenoiseGraph`` remains the
    fallback when A is not listed in STAGES.

Reuse-first: nothing re-implements the model. The compiled callables drive the
FROZEN `run_language_model_prefix` / `denoise_step` verbatim, and the manual-A
path is the existing `Pi05DenoiseGraph`. The oracle `forward` and every frozen
helper are untouched.

Grad mode. `torch.compile` FAILS on this Gemma stack under `torch.inference_mode`
("Inference tensors cannot be saved for backward"); the working path is
`torch.no_grad()` with NORMAL (non-inference) tensors. `forward_candidate` is
`@torch.inference_mode()`, so the compile entry re-enters `inference_mode(False)`
+ `no_grad()` and clones its inputs to normal tensors; all persistent buffers
(the shared KV, the denoise cache) are likewise allocated as normal tensors.

Kill switch: `ENGINETAILOR_PI05_COMPILE=0` → the prior SDPA + manual A-graph tip
(450 ms). The compile path is **DEFAULT-ON** (the merged WIN). Any compile/
capture failure falls back cleanly to the graph tip (unless
`ENGINETAILOR_PI05_COMPILE_STRICT=1`). Env knobs:

  * ``ENGINETAILOR_PI05_COMPILE``        — "1"/on (DEFAULT) | "0"/off → tip.
  * ``ENGINETAILOR_PI05_COMPILE_STAGES`` — which stages inductor-compiles: "LA" (DEFAULT
    after owner bar→8e-3), "L" (compiled-L + manual A-graph), "A", or add "V"
    ("VLA") to also compile the V-stage ``embed_prefix``. Stages not listed run
    their tip path (eager V; eager/sdpa L; manual-graph A).
  * ``ENGINETAILOR_PI05_ATTN_L`` / ``ENGINETAILOR_PI05_ATTN_A`` — per-stage attention; compile-path
    defaults L=eager, A=sdpa (see `compile_attn`). Experimental
    ``ENGINETAILOR_PI05_ATTN_L=flashinfer_compiled`` keeps L compiled around a preplanned
    opaque native-GQA custom op.
  * ``ENGINETAILOR_PI05_L_OUTER_GRAPH`` — default-OFF manual CUDA graph around the warmed
    compiled L callable. It targets the residual launch gaps Inductor leaves
    because the persistent KV is a mutated input. Capture failure falls back to
    the same ungraphed compiled callable; ``..._STRICT=1`` raises instead.
  * ``ENGINETAILOR_PI05_FULL_OUTER_GRAPH`` — default-OFF flat CUDA graph containing the
    warmed compiled-L callable plus all ten raw manual-A steps. It avoids nested
    ``cudaGraphLaunch`` capture, refreshes current V embeddings/noise before
    replay, and requires the invariant orchestration cache. ``..._STRICT=1``
    turns any ineligible contract/capture failure into an error.
  * ``ENGINETAILOR_PI05_COMPILE_LMODE``  — L compile mode (default "default").
  * ``ENGINETAILOR_PI05_COMPILE_AMODE``  — A compile mode (default "reduce-overhead").
  * ``ENGINETAILOR_PI05_COMPILE_VMODE``  — V compile mode (default "default"; try
    "reduce-overhead" for cudagraphs — A/B decides; see `compile-v-fullgraph`).
  * ``ENGINETAILOR_PI05_FULLGRAPH_L`` / ``ENGINETAILOR_PI05_FULLGRAPH_A`` — force ``fullgraph=True``
    on L / A (default 0 = breaks allowed). See `compile_fullgraph`.
  * ``ENGINETAILOR_PI05_SM87_AUTOTUNE`` — opt in to Inductor GEMM max-autotune with the
    reproducible ``ATEN,TRITON`` backend set, only on an actual sm_87 CUDA
    device. Default OFF; V/L compile caches are keyed on this mode.
  * ``ENGINETAILOR_PI05_L_GEGLU=dual`` — default-OFF compact M=650 dual projection +
    tanh-GeLU/multiply opaque op. ``dual_visible`` selects the otherwise
    identical ``triton_op``/``wrap_triton`` compile-visible comparison. Their
    measured drift requires the bit-identical manual A graph, so either mode
    removes A from the compile stages.
  * ``ENGINETAILOR_PI05_L_RMSNORM=flashinfer`` — default-OFF replacement of only the 37
    regular compact-L Gemma norms. The fixed M=650/H=2048 BF16 path flattens to
    FlashInfer's 2-D API behind a compile-supported out-buffer custom op.
  * ``ENGINETAILOR_PI05_L_RMSNORM=flashinfer_fused`` — default-OFF specialized compact-L
    runner. It retains the original first input norm, then emits 36 pinned
    FlashInfer mutation custom ops that each consume one residual add and its
    following Gemma norm (including the final model norm). Precision-risk
    controls ``flashinfer_fused_attn`` and ``flashinfer_fused_mlp`` select the
    corresponding 18-seam half. ``flashinfer_fused_noclone`` leaves the first
    attention seam literal, whose out-of-place add establishes private residual
    ownership; the remaining 35 seams stay fused without a prefix clone.
    ``triton_fused`` instead exposes a functional all-36 strict-BF16 Triton
    add+Gemma-RMSNorm kernel to Inductor and needs neither mutation nor a clone.

VERDICT: WIN (default-ON). Owner 2026-07-24 raised the VLA bar 5e-3→8e-3 and
flipped ``ENGINETAILOR_PI05_COMPILE_STAGES`` default to ``LA``. Prior L-only tip was
450.8→414.4 ms (relerr 3.9e-3); STAGES=LA reaches ~384 ms (relerr ~7.8e-3) ≈
owner mizar cold-compile 383 ms. Kill switch: ``ENGINETAILOR_PI05_COMPILE=0`` or
``STAGES=L``. See RESULT.md.
"""
from __future__ import annotations

import os

import torch
import torch._dynamo

from enginetailor.models.pi05.graph import Pi05DenoiseGraph


def compile_stages() -> set[str]:
    """Parse ``ENGINETAILOR_PI05_COMPILE_STAGES`` → a set drawn from {"V","L","A"}.

    Default "LA" after owner raised ``AGREE_RELERR_BAR`` to 8e-3 (accepts the
    ~7.8e-3 A-fusion drift). Set to "L" to force the prior razor-safer tip
    (compiled-L + manual A-graph, relerr ~3.9e-3). Add "V" (e.g. "VLA") to also
    inductor-compile the V-stage ``embed_prefix`` (SigLIP vision + language
    embed, the last eager stage ~13% of wall) — see `Pi0Network._embed_prefix_compiled`.

    Custom-op coupling: the ``ENGINETAILOR_PI05_CUSTOM_OPS=down`` Triton down_proj adds a
    faithful (fp32-accumulate) L-stage bf16 drift that STACKS with the A-fusion
    drift — 7.81e-3 (A) + 3.9e-3 (down) = 1.17e-2 > the 8e-3 bar. The two fusions
    do not both fit under the bar, so when custom ops are on we drop A-fusion and
    keep the A-stage on the bit-identical manual CUDA-graph (relerr 5.86e-3, gate
    PASS). This trades ~28 ms of A-fusion for the ~72 ms down win — net +43 ms /
    +11.2 % (see runs/pi05-enginetailor-orin-bf16-custom-ops/RESULT.md). Kill switch
    ``ENGINETAILOR_PI05_CUSTOM_OPS=off`` restores the STAGES=LA tip.

    ``ENGINETAILOR_PI05_ATTN_L=flashinfer_compiled`` does not remove L here: its fixed
    plan is built before the first compiled call and the runtime call is an
    opaque custom-op node. The legacy ``=flashinfer`` drop remains in
    :func:`attention_compile_stages`.
    """
    raw = os.environ.get("ENGINETAILOR_PI05_COMPILE_STAGES", "LA").strip().upper()
    stages = {c for c in raw if c in ("V", "L", "A")}
    stages = stages or {"L", "A"}
    from enginetailor.backends.pi05_bf16_ops import custom_ops_enabled
    if custom_ops_enabled():
        stages = stages - {"A"}
    from enginetailor.backends.pi05_l_geglu import l_geglu_enabled
    if l_geglu_enabled():
        stages = stages - {"A"}
    # The strict-BF16 A dual-GeGLU probe is installed only while the manual
    # denoise CUDA graph is captured. Keep that seam reachable even if the
    # caller disables the accepted L down custom op.
    from enginetailor.backends.pi05_a_megakernel import a_megakernel_enabled
    if a_megakernel_enabled():
        stages = stages - {"A"}
    # The residual→AdaRMS carrier is deliberately a Python-only seam between
    # patched Gemma layers and is installed solely during manual-A graph capture.
    # Keep compiled A out of the route whenever the experiment is requested.
    from enginetailor.backends.pi05_a_seam_fusion import a_seam_fusion_enabled
    if a_seam_fusion_enabled():
        stages = stages - {"A"}
    # FlashInfer A uses an explicitly planned use_cuda_graph=True ragged wrapper.
    # plan() cannot run inside torch.compile; keep this backend on the manual A
    # graph even when the custom BF16 down-projection kill switch is off.
    _, a_attn = compile_attn()
    if a_attn == "flashinfer":
        stages = stages - {"A"}
    return stages or {"L"}


def compile_fullgraph() -> tuple[bool, bool]:
    """(L, A) ``fullgraph`` flags for ``torch.compile``. Default ``(False, False)``
    — the merged WIN tip compiles L/A with graph breaks ALLOWED (HF Gemma layers
    carry data-dependent control flow / cache branches). Set
    ``ENGINETAILOR_PI05_FULLGRAPH_L`` / ``ENGINETAILOR_PI05_FULLGRAPH_A`` = 1 to force
    ``fullgraph=True`` (no breaks): fewer breaks → potentially faster, but if the
    frozen HF stack can't trace whole-graph on sm_87 the compile RAISES and
    `forward_candidate` falls back cleanly (unless ``ENGINETAILOR_PI05_COMPILE_STRICT=1``).
    """
    def _b(name: str) -> bool:
        return os.environ.get(name, "0").strip().lower() in ("1", "true", "on", "yes")
    return _b("ENGINETAILOR_PI05_FULLGRAPH_L"), _b("ENGINETAILOR_PI05_FULLGRAPH_A")


def compile_enabled() -> bool:
    """Is the torch.compile candidate path on? DEFAULT-ON (the merged WIN).

    Kill switch: ``ENGINETAILOR_PI05_COMPILE=0`` (or false/off/no) → the prior SDPA +
    manual A-graph tip. Negative-control / CPU never reach here (they take the
    eager reference body), so the gate still convicts.
    """
    return os.environ.get("ENGINETAILOR_PI05_COMPILE", "1").strip().lower() not in ("0", "", "false", "off", "no")


def compile_attn() -> tuple[str, str]:
    """(L, A) attention backends for the compile path — WIN defaults L=eager,
    A=sdpa. Compiled-L over EAGER attention is both faster than compiled-sdpa on
    this box AND carries only fusion drift (no sdpa reorder), so it clears the
    5e-3 razor (relerr 3.9e-3 < the tip's own 4.4e-3) where compiled-sdpa-L (5.9e-3)
    does not. The A stage keeps SDPA: its manual graph is a bit-identical replay
    (adds no drift) and sdpa is ~19 ms faster than the eager graph. Per-stage
    ``ENGINETAILOR_PI05_ATTN_L`` / ``ENGINETAILOR_PI05_ATTN_A`` override these defaults.
    """
    la = os.environ.get("ENGINETAILOR_PI05_ATTN_L", "eager").strip().lower()
    aa = os.environ.get("ENGINETAILOR_PI05_ATTN_A", "sdpa").strip().lower()
    if la not in ("eager", "sdpa", "flashinfer", "flashinfer_compiled"):
        raise ValueError(
            f"ENGINETAILOR_PI05_ATTN_L={la!r} not in "
            "{'eager','sdpa','flashinfer','flashinfer_compiled'}"
        )
    if aa not in ("eager", "sdpa", "flashinfer"):
        raise ValueError(
            f"ENGINETAILOR_PI05_ATTN_A={aa!r} not in {{'eager','sdpa','flashinfer'}}")
    if la in ("flashinfer", "flashinfer_compiled") or aa == "flashinfer":
        from enginetailor.backends.pi05_flashinfer_attn import register_flashinfer_attention
        if not register_flashinfer_attention():
            raise RuntimeError(
                "Pi05 FlashInfer attention requested but flashinfer is unavailable "
                "(set ENGINETAILOR_FLASHINFER_SITE to a pinned sm_87 build).")
    return la, aa


def attention_compile_stages(stages, l_attn: str) -> set[str]:
    """Apply the L-attention/compile coupling without changing legacy behavior.

    The eager ``flashinfer`` adapter still plans in its callback and therefore
    cannot remain inside L. ``flashinfer_compiled`` is already planned and
    represented by a supported custom-op node, so it deliberately retains L.
    """
    adjusted = set(stages)
    if l_attn == "flashinfer":
        adjusted.discard("L")
    return adjusted


class Pi05Compiled:
    """Owns the persistent shared KV + the per-stage compiled callables.

    Composes the proven `Pi05DenoiseGraph` for (a) the persistent KV buffer that
    the L-prefix refills in place and (b) the bit-identical manual-graph A path
    used when the A-stage is not inductor-compiled. Captured/created lazily on the
    first call and reused across calls (fixed B=1 libero shape: prefix_len 968).
    """

    def __init__(
        self,
        net,
        prefix_len,
        device,
        dtype,
        stages,
        l_mode,
        a_mode,
        fg_l=False,
        fg_a=False,
        *,
        fi_split_kv_modes=("off", "off"),
    ):
        self.net = net
        self.prefix_len = int(prefix_len)
        self.device = device
        self.dtype = dtype
        self.stages = set(stages)
        self.l_mode = l_mode
        self.a_mode = a_mode
        self.fg_l = bool(fg_l)
        self.fg_a = bool(fg_a)
        if len(fi_split_kv_modes) != 2:
            raise ValueError("fi_split_kv_modes must be the canonical (L,A) pair")
        self.fi_split_kv_modes = tuple(fi_split_kv_modes)
        from enginetailor.backends.pi05_bf16_down_tuning import down_config_signature
        self.down_config_signature = down_config_signature()
        # Reuse the A-graph helper for the persistent KV + optional manual A.
        # Allocated here under the caller's no_grad / inference_mode(False) scope,
        # so its buffers are NORMAL tensors that torch.compile can consume.
        self.graph = Pi05DenoiseGraph(
            net,
            self.prefix_len,
            device,
            dtype,
            fi_split_kv_plan_mode=self.fi_split_kv_modes[1],
        )
        self.kv = self.graph.kv
        self._compiled_L = None
        # The compile *signature* in runtime keys on the L quant ROLE string
        # (quant_l_mode()) but NOT on the L layer-mask / SmoothQuant alpha. Those
        # select which of the 18 Gemma-2B mlp modules get swapped for the fused
        # int8 _QuantMLP, so a runtime change to ENGINETAILOR_PI05_QUANT_L_LAYERS / _ALPHA
        # would otherwise silently reuse a STALE compiled L-prefix (wrong result).
        # We record the (roles, layer_mask, alpha) the L graph was traced under and
        # retrace when it changes — a compile-correctness fix, inert on the default
        # (quant-off) path where the key is constant None. See backends/pi05_quant_l.
        self._compiled_L_quant_key = None
        self._compiled_step = None
        self._flashinfer_l = None
        self._l_outer_graph = None
        self._l_outer_graph_failed_sig = None
        self._l_outer_graph_warned = set()
        self._full_outer_graph = None
        self._full_outer_graph_failed_sig = None
        self._full_outer_graph_warned = set()
        from enginetailor.backends.pi05_l_gate_up_pack import l_gate_up_pack_mode
        self.l_gate_up_pack_mode = l_gate_up_pack_mode()
        from enginetailor.backends.pi05_l_geglu import l_geglu_mode
        self.l_geglu_mode = l_geglu_mode()
        from enginetailor.backends.pi05_l_rmsnorm import l_rmsnorm_mode
        self.l_rmsnorm_mode = l_rmsnorm_mode()
        from enginetailor.backends.pi05_l_fused_rmsnorm import (
            l_rmsnorm_compile_mode,
            l_rmsnorm_fused_seams,
        )
        if l_rmsnorm_compile_mode(net) != "off":
            self.l_rmsnorm_mode = l_rmsnorm_compile_mode(net)
            self.l_rmsnorm_fused_seams = l_rmsnorm_fused_seams(
                self.l_rmsnorm_mode
            )
        else:
            self.l_rmsnorm_fused_seams = 0

    # ---- lazy compiled callables ------------------------------------------- #
    def _quant_l_compile_key(self):
        """The (roles, layer_mask, alpha) the compiled L-prefix depends on but the
        model-level compile signature omits. ``None`` when the L-quant lever is off,
        so the default path key is constant and the retrace branch never fires."""
        from enginetailor.backends.pi05_quant_l import (
            quant_l_alpha,
            quant_l_enabled,
            quant_l_layer_mask,
            quant_l_roles,
        )
        if not quant_l_enabled():
            return None
        n_l = len(self.net.paligemma_with_expert.paligemma.language_model.layers)
        return (frozenset(quant_l_roles()), quant_l_layer_mask(n_l),
                round(quant_l_alpha(), 6))

    def _lprefix(self):
        # Compile-correctness: if the L-quant layer-mask / alpha changed since the
        # L graph was traced (the model compile signature does not key on them),
        # drop the stale compiled L and force a clean retrace. Global dynamo reset
        # is the safe invalidation because Dynamo guards do not track the swapped
        # submodule identities. Inert on the default path (key stays None).
        key = self._quant_l_compile_key()
        if self._compiled_L is not None and key != self._compiled_L_quant_key:
            self._compiled_L = None
            torch._dynamo.reset()
            self._compiled_step = None
        if self._compiled_L is None:
            net, kv = self.net, self.kv

            def _run_L(embs, mask, position_ids):
                return net.run_language_model_prefix(embs, mask, position_ids, kv)

            self._compiled_L = torch.compile(
                _run_L, mode=self.l_mode, dynamic=False, fullgraph=self.fg_l)
            self._compiled_L_quant_key = key
        return self._compiled_L

    def _step(self):
        if self._compiled_step is None:
            self._compiled_step = torch.compile(
                self.net.denoise_step, mode=self.a_mode, dynamic=False, fullgraph=self.fg_a)
        return self._compiled_step

    def _prepare_flashinfer_l(self, attention_mask):
        """Plan/guard the fixed compact-L session before entering torch.compile."""
        lm_model = self.net.paligemma_with_expert.paligemma.language_model
        if lm_model.config._attn_implementation != "flashinfer_compiled":
            return None
        if self._flashinfer_l is None:
            from enginetailor.backends.pi05_flashinfer_attn import prepare_l_compiled_prefill

            attn = lm_model.layers[0].self_attn
            self._flashinfer_l = prepare_l_compiled_prefill(
                attention_mask,
                num_layers=len(lm_model.layers),
                q_len=self.prefix_len,
                kv_len=self.prefix_len,
                num_qo_heads=attn.config.num_attention_heads,
                num_kv_heads=attn.config.num_key_value_heads,
                head_dim=attn.head_dim,
                scaling=attn.scaling,
                dtype=self.dtype,
                device=self.device,
                plan_mode=self.fi_split_kv_modes[0],
            )
        else:
            self._flashinfer_l.validate_mask(attention_mask)
        return self._flashinfer_l

    def _run_lprefix(self, prefix_embs, attention_mask, position_ids):
        """Run compiled L directly or through its default-OFF outer CUDA graph.

        The local fallback is intentionally narrower than the candidate's outer
        compile fallback: an unsupported CUDA capture loses only graph replay,
        not the already-proven Inductor fusion or compiled FlashInfer-L path.
        """
        compiled_l = self._lprefix()
        from enginetailor.models.pi05.graph_l import (
            Pi05CompiledLGraph,
            l_outer_graph_enabled,
            l_outer_graph_strict,
        )

        if torch.device(self.device).type != "cuda" or not l_outer_graph_enabled():
            compiled_l(prefix_embs, attention_mask, position_ids)
            self.kv._actual_seq_len = self.prefix_len
            return

        execution_signature = (
            "fi_split_kv_l",
            getattr(self, "fi_split_kv_modes", ("off", "off"))[0],
            "l_rmsnorm",
            getattr(self, "l_rmsnorm_mode", "off"),
        )
        signature = Pi05CompiledLGraph.signature_for(
            prefix_embs,
            attention_mask,
            position_ids,
            kv=self.kv,
            execution_signature=execution_signature,
        )
        # Fail closed for this exact contract after one capture/replay failure;
        # a shape/dtype/device change gets one fresh capture attempt.
        if self._l_outer_graph_failed_sig == signature:
            compiled_l(prefix_embs, attention_mask, position_ids)
            self.kv._actual_seq_len = self.prefix_len
            return
        if self._l_outer_graph is None:
            self._l_outer_graph = Pi05CompiledLGraph(
                compiled_l,
                self.kv,
                self.device,
                execution_signature=execution_signature,
            )
        try:
            self._l_outer_graph.run(
                prefix_embs, attention_mask, position_ids
            )
            # _KVBuffer.update's Python scalar assignment happens while tracing/
            # capturing, not on replay. Keep the host-visible cache contract fresh.
            self.kv._actual_seq_len = self.prefix_len
        except Exception as exc:
            if l_outer_graph_strict():
                raise
            self._l_outer_graph = None
            self._l_outer_graph_failed_sig = signature
            if signature not in self._l_outer_graph_warned:
                print(
                    "[pi05] compiled-L outer CUDA graph unavailable, "
                    "using ungraphed compiled L: "
                    f"{type(exc).__name__}: {str(exc).splitlines()[0][:100]}"
                )
                self._l_outer_graph_warned.add(signature)
            compiled_l(prefix_embs, attention_mask, position_ids)
            self.kv._actual_seq_len = self.prefix_len

    def _run_full_outer(
        self,
        prefix_embs,
        prefix_pad_masks,
        prefix_mask_4d,
        prefix_position_ids,
        num_flow_steps,
        noise,
        bsize,
        action_horizon,
        action_dim,
    ):
        """Try the default-OFF flat compiled-L→10×A CUDA graph.

        ``None`` means the exact pre-existing path should run.  A Tensor means
        the full graph handled the request.  The graph is intentionally limited
        to the measured fixed contract and never affects CPU/negative-control
        execution (those do not construct ``Pi05Compiled``).
        """
        from enginetailor.models.pi05.graph_full import (
            FULL_OUTER_FLOW_STEPS,
            Pi05FullOuterGraph,
            full_outer_graph_enabled,
            full_outer_graph_strict,
        )

        if (
            not full_outer_graph_enabled()
            or torch.device(self.device).type != "cuda"
        ):
            return None

        def _ineligible(message):
            if full_outer_graph_strict():
                raise RuntimeError(message)
            if message not in self._full_outer_graph_warned:
                print(f"[pi05] full outer CUDA graph bypassed: {message}")
                self._full_outer_graph_warned.add(message)
            return None

        if "L" not in self.stages or "A" in self.stages:
            return _ineligible(
                "requires compiled L and manual A (compile stages must include "
                "L and exclude A)"
            )
        if int(num_flow_steps) != FULL_OUTER_FLOW_STEPS:
            return _ineligible(
                f"requires exactly {FULL_OUTER_FLOW_STEPS} flow steps"
            )
        if noise is None:
            return _ineligible(
                "requires caller-supplied noise so capture failure cannot "
                "advance the stochastic fallback"
            )
        if int(bsize) != 1:
            return _ineligible("requires the fixed B=1 candidate contract")

        from enginetailor.backends.pi05_orch_cache import (
            get_orch_cache,
            orch_cache_enabled,
        )

        if not orch_cache_enabled():
            return _ineligible("requires ENGINETAILOR_PI05_ORCH_CACHE=1")

        flashinfer_l = self._prepare_flashinfer_l(prefix_mask_4d)
        x_t = noise.to(device=self.device, dtype=self.dtype)
        orch = get_orch_cache(self.net)
        denoise_cache, all_conds = orch.denoise(
            self.net,
            prefix_pad_masks,
            self.kv,
            x_t,
            num_flow_steps,
        )
        compiled_l = self._lprefix()
        from enginetailor.backends.pi05_adarms_table import adarms_table_enabled
        from enginetailor.backends.pi05_fused_a import fused_a_mode, fused_a2_mode
        from enginetailor.backends.pi05_quant_a import quant_spec

        quant_bitwidth, quant_roles = quant_spec()
        l_attention = (
            self.net.paligemma_with_expert.paligemma.language_model.config
            ._attn_implementation
        )
        execution_signature = (
            "flat_l_10xa_v1",
            "compiled_l_id",
            id(compiled_l),
            "flashinfer_l_id",
            id(flashinfer_l) if flashinfer_l is not None else None,
            "stages",
            tuple(sorted(self.stages)),
            "l_mode",
            self.l_mode,
            "a_mode",
            self.a_mode,
            "fi_split_kv",
            self.fi_split_kv_modes,
            "l_attention",
            l_attention,
            "l_rmsnorm",
            getattr(self, "l_rmsnorm_mode", "off"),
            getattr(self, "l_rmsnorm_fused_seams", 0),
            "l_gate_up_pack",
            getattr(self, "l_gate_up_pack_mode", "off"),
            "l_geglu",
            getattr(self, "l_geglu_mode", "off"),
            "down",
            getattr(self, "down_config_signature", None),
            "a_attention",
            getattr(self.graph, "attention_backend", None),
            "adarms_table",
            adarms_table_enabled(),
            "fused_a",
            fused_a_mode(),
            "fused_a2",
            fused_a2_mode(),
            "quant_a",
            (quant_bitwidth, tuple(sorted(quant_roles))),
            "a_megakernel",
            getattr(self.graph, "a_megakernel_signature", None),
            "a_seam",
            getattr(self.graph, "a_seam_fusion_signature", None),
            "a_qkv_rope_r2",
            getattr(self.graph, "a_qkv_rope_r2_signature", None),
            "action_shape",
            (int(bsize), int(action_horizon), int(action_dim)),
        )
        signature = Pi05FullOuterGraph.signature_for(
            prefix_embs,
            prefix_mask_4d,
            prefix_position_ids,
            x_t,
            all_conds,
            kv=self.kv,
            execution_signature=execution_signature,
        )
        if self._full_outer_graph_failed_sig == signature:
            return None
        if (
            self._full_outer_graph is None
            or self._full_outer_graph.execution_signature
            != execution_signature
        ):
            self._full_outer_graph = Pi05FullOuterGraph(
                compiled_l,
                self.graph,
                self.device,
                flashinfer_l=flashinfer_l,
                execution_signature=execution_signature,
            )
        try:
            out = self._full_outer_graph.run(
                prefix_embs,
                prefix_mask_4d,
                prefix_position_ids,
                x_t,
                denoise_cache,
                all_conds,
            )
            self.kv._actual_seq_len = self.prefix_len
            orch.mark_refreshed(self.graph)
            return out
        except Exception as exc:
            if full_outer_graph_strict():
                raise
            self._full_outer_graph = None
            self._full_outer_graph_failed_sig = signature
            if signature not in self._full_outer_graph_warned:
                print(
                    "[pi05] full outer CUDA graph unavailable, using "
                    "compiled-L/manual-A fallback: "
                    f"{type(exc).__name__}: "
                    f"{str(exc).splitlines()[0][:100]}"
                )
                self._full_outer_graph_warned.add(signature)
            return None

    # ---- the candidate forward (V already embedded upstream) --------------- #
    def run(self, prefix_embs, prefix_pad_masks, prefix_mask_4d, prefix_position_ids,
            num_flow_steps, noise, bsize, action_horizon, action_dim, *,
            prepared_call=None):
        net = self.net
        full_outer_out = self._run_full_outer(
            prefix_embs,
            prefix_pad_masks,
            prefix_mask_4d,
            prefix_position_ids,
            num_flow_steps,
            noise,
            bsize,
            action_horizon,
            action_dim,
        )
        if full_outer_out is not None:
            return full_outer_out
        # L-stage → persistent KV (fixed address; refilled in place each call).
        if "L" in self.stages:
            flashinfer_l = self._prepare_flashinfer_l(prefix_mask_4d)
            if flashinfer_l is None:
                self._run_lprefix(
                    prefix_embs, prefix_mask_4d, prefix_position_ids
                )
            else:
                from enginetailor.backends.pi05_flashinfer_attn import activate_l_compiled_prefill

                # The session is already planned. Keep it active both while
                # Dynamo traces the custom op and when the compiled graph invokes
                # its opaque runtime body.
                with activate_l_compiled_prefill(flashinfer_l):
                    self._run_lprefix(
                        prefix_embs, prefix_mask_4d, prefix_position_ids
                    )
        else:
            net.run_language_model_prefix(prefix_embs, prefix_mask_4d, prefix_position_ids, self.kv)

        actions_shape = (bsize, action_horizon, action_dim)
        x_t = noise.to(device=self.device, dtype=self.dtype) if noise is not None \
            else net.sample_noise(actions_shape, self.device)
        # Orchestration cache (ENGINETAILOR_PI05_ORCH_CACHE, tip default ON): the A-stage
        # denoise cache (masks/positions/RoPE) and the Euler-schedule all_conds are
        # INVARIANT for the fixed contract → build once, reuse across calls instead
        # of rebuilding every forward. Faithful (keyed on the padding masks). Kill
        # switch OFF = rebuild-per-call (byte-identical). See pi05_orch_cache.py.
        from enginetailor.backends.pi05_orch_cache import orch_cache_enabled, get_orch_cache
        _orch = get_orch_cache(net) if orch_cache_enabled() else None
        _prepared_denoise = (
            None
            if prepared_call is None
            else prepared_call.denoise_metadata(
                prefix_pad_masks,
                self.kv,
                x_t,
                num_flow_steps,
            )
        )
        if _prepared_denoise is not None:
            denoise_cache, all_conds = _prepared_denoise
        elif _orch is not None:
            denoise_cache, all_conds = _orch.denoise(
                net, prefix_pad_masks, self.kv, x_t, num_flow_steps)
            if prepared_call is not None:
                prepared_call.record_denoise(
                    denoise_cache,
                    all_conds,
                    kv_buffer=self.kv,
                    ref_tensor=x_t,
                    num_flow_steps=num_flow_steps,
                )
        else:
            denoise_cache = net._denoise_cache(prefix_pad_masks, self.kv, x_t)
            all_conds = net._all_conds(num_flow_steps, self.device)

        if "A" in self.stages:
            # Inductor-compiled denoise step, reused in the loop (cudagraph via
            # reduce-overhead; A reads KV read-only so no mutation blocks it).
            step = self._step()
            x = x_t
            for i in range(num_flow_steps):
                v = step(self.kv, x, denoise_cache, all_conds[i:i + 1])
                x = x - v / num_flow_steps
            return x
        # Razor-safe A: the bit-identical manual CUDA-graph replay (reuse). Passes
        # all_conds so the graph can (env-gated) precompute the AdaRMS modulation
        # table once and hoist the per-step dense projection out of the captured step.
        # With the orchestration cache the denoise_cache is invariant, so the
        # refresh copy into the persistent graph buffers is done ONCE per graph and
        # skipped thereafter (the captured buffers already hold the constant values).
        if _orch is None or _orch.needs_refresh(self.graph):
            self.graph.refresh_denoise_cache(denoise_cache)
            if _orch is not None:
                _orch.mark_refreshed(self.graph)
        self.graph.ensure_captured(x_t, all_conds[0:1], all_conds)
        return self.graph.run(x_t, all_conds, num_flow_steps)
