"""Pi05 candidate execution: vision, prefix and action denoising.

The owning Pi0Network supplies construction, reference stages and persistent
caches. ``_model`` is its live module context, retaining existing helper and
module bindings for instrumentation. This is not a standalone model export.
"""

import torch


def _candidate_attn_impl():
    """Attention backend(s) for the CANDIDATE path, read from the environment.

    The eager→SDPA lever for this cell lives entirely on the candidate path so
    the frozen oracle `Pi0Network.forward` is never touched (it hard-sets
    ``_attn_implementation='eager'`` in ``__init__`` and does not consult this).

    Returns ``(lm_impl, ex_impl)`` — the backend for the L-stage Gemma-2B prefix
    (``lm``) and the A-stage Gemma-300M denoise expert (``ex``) independently, so
    a subset of the two attention stages can be swapped:

      * ``$ENGINETAILOR_PI05_ATTN``   — default for BOTH stages (back-compat). Default
        ``sdpa`` after owner recalibration 2026-07-23 (bar 5e-3). Set to
        ``eager`` to force Phase-0 identity (candidate == oracle math).
      * ``$ENGINETAILOR_PI05_ATTN_L`` — override the L-stage (prefill) backend only.
      * ``$ENGINETAILOR_PI05_ATTN_A`` — override the A-stage (denoise) backend only.

    ``sdpa`` routes that stage's Gemma attention through torch
    ``F.scaled_dot_product_attention``. On this box (Orin sm_87, head_dim 256,
    additive block mask, GQA 8:1) FLASH and cuDNN SDPA kernels are unavailable,
    so SDPA dispatches to the **mem-efficient** backend — measured ~4.8x
    (prefill) / ~3.5x (denoise) faster than the eager fp32 math per attention
    call (scratch/probe_sdpa_backends.py). Owner-accepted: sdpa-both clears
    `enginetailor.models.pi05.gate` at AGREE_RELERR_BAR=8e-3 (owner 2026-07-24; SDPA class
    ~4.4e-3, compiled-A fusion class ~7.8e-3) and wins
    −42.8 ms / 4.8% vs the eager tip — see RESULT.md.
    """
    import os  # local: keep module-level bindings byte-identical for the guard

    default = os.environ.get("ENGINETAILOR_PI05_ATTN", "sdpa").strip().lower()
    lm = os.environ.get("ENGINETAILOR_PI05_ATTN_L", default).strip().lower()
    ex = os.environ.get("ENGINETAILOR_PI05_ATTN_A", default).strip().lower()
    # FlashInfer is available for the eager L prefill and, separately, as a
    # fixed-plan native-GQA wrapper captured by the manual A graph. The
    # experimental `flashinfer_compiled` L backend moves the already-planned
    # run behind a torch.library custom op so L remains inductor-compiled.
    # Registration is idempotent + cheap.
    if lm in ("flashinfer", "flashinfer_compiled") or ex == "flashinfer":
        from enginetailor.backends.pi05_flashinfer_attn import register_flashinfer_attention

        if not register_flashinfer_attention():
            raise RuntimeError(
                "Pi05 FlashInfer attention requested but flashinfer is unavailable "
                "(set ENGINETAILOR_FLASHINFER_SITE to a pinned sm_87 build)."
            )
    if lm not in ("eager", "sdpa", "flashinfer", "flashinfer_compiled"):
        raise ValueError(
            f"ENGINETAILOR_PI05_ATTN_L={lm!r} not in "
            "{'eager','sdpa','flashinfer','flashinfer_compiled'}"
        )
    if ex not in ("eager", "sdpa", "flashinfer"):
        raise ValueError(
            f"ENGINETAILOR_PI05_ATTN_A={ex!r} not in {{'eager','sdpa','flashinfer'}}")
    return lm, ex


@torch.inference_mode()
def forward_candidate(
    self,
    images,
    img_masks,
    lang_tokens,
    lang_masks,
    num_flow_steps=10,
    noise=None,
    break_stage=None,
    *,
    _model,
):
    """Phase-0 candidate path — the SAME math as the oracle `forward`
    (`break_stage=None`), so the gate expects exact agreement. `break_stage`
    is the negative-control knob the gate uses to prove it can convict:

      * ``"skip_L"`` — skip the Gemma-2B prefix forward, leaving the shared
        KV all-zeros, so the action expert attends to garbage. Actions must
        then diverge from the oracle and the candidate-vs-oracle stage FAILS.
      * ``"zero_out"`` — zero the action output projection, collapsing every
        action to the bias; also must be convicted.

    The optimized Pi05 path ships three stacked levers on this slot:

      1. **Attention backend** via ``$ENGINETAILOR_PI05_ATTN{,_L,_A}`` (default
         ``sdpa`` after owner recalibration; see `_candidate_attn_impl`).
         Configs are flipped only for this call and restored in ``finally``.
      2. **CUDA-graph replay of the frozen denoise step** (default-ON on
         CUDA; see `enginetailor/graph_pi05.py`). Kill switch: ``ENGINETAILOR_PI05_GRAPH=0``
         → eager denoise loop. Negative-control / CPU always take the eager
         loop so the gate still convicts through the reference body.
      3. **Prefix compaction** via ``ENGINETAILOR_PI05_COMPACT_PREFIX=1`` (default
         OFF). Rows already invalid in ``prefix_pad_masks`` are removed
         before L/A metadata and KV allocation. B>1/unsupported layouts
         fall back to dense.
      4. **Whole masked-view skip** via ``ENGINETAILOR_PI05_SKIP_MASKED_VIEWS=1``
         (default OFF, and requires prefix compaction). Safe B=1 camera
         views whose scalar mask is false are omitted before SigLIP, in
         original view order. Negative-control, unsafe attention-marker,
         and V-compile layouts stay dense.
    """
    device = images[0].device
    bsize = images[0].shape[0]

    # eager→SDPA lever: flip the CANDIDATE attention backend per stage,
    # restore after. lm = L-stage (Gemma-2B prefix), ex = A-stage expert.
    lm_impl, ex_impl = _model._candidate_attn_impl()
    lm_cfg = self.paligemma_with_expert.paligemma.language_model.config
    ex_cfg = self.paligemma_with_expert.gemma_expert.model.config
    _saved = (lm_cfg._attn_implementation, ex_cfg._attn_implementation)
    lm_cfg._attn_implementation = lm_impl
    ex_cfg._attn_implementation = ex_impl
    # enginetailor custom bf16 op lever (default-ON WIN; ENGINETAILOR_PI05_CUSTOM_OPS=off kills
    # it). Swaps the L-stage Gemma-2B down_proj to a Triton fp32-accumulate
    # GEMM that beats cuBLAS's slow bf16 large-K NT fallback on sm_87 (2.49x
    # microbench). When on, compile_stages() also drops A-fusion (bit-identical
    # manual A-graph) so the combined path stays gate-safe (relerr 5.86e-3);
    # net e2e 340.6 ms vs 383.9 tip (+11.2%). Candidate-only: modules are
    # restored in `finally` before the gate times / re-runs the frozen oracle.
    # Composes with the compiled L-prefix (the swap is a torch.library
    # custom_op) and the eager / A-graph paths. Negative-control / CPU keep the
    # reference body (maybe_custom_ops requires CUDA; the op falls to F.linear
    # off-CUDA and the L-stage is skipped under skip_L anyway).
    from enginetailor.backends.pi05_bf16_ops import maybe_custom_ops

    _cm = maybe_custom_ops(self)
    _cm.__enter__()
    _lq_cm = None  # L-W8A8 quant swap (entered after calibration, below)
    _lgup_cm = None  # strict-BF16 L gate/up row pack (default OFF)
    _lgeglu_cm = None  # qualified dual-GeGLU whole-MLP swap (default OFF)
    _lrms_cm = None  # compact-L RMSNorm experiments (default OFF)
    _prepared_call = None  # certified layout metadata; values remain fresh
    try:
        if break_stage is None:
            from enginetailor.backends.pi05_prepared_boundary import (
                maybe_begin_prepared_boundary,
            )

            _prepared_call = maybe_begin_prepared_boundary(
                self,
                images,
                img_masks,
                lang_tokens,
                lang_masks,
                num_flow_steps,
            )
        prefix_embs, prefix_pad_masks, prefix_att_masks = self._embed_prefix_candidate(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            device,
            break_stage,
            prepared_call=_prepared_call,
        )
        # Strict-BF16 Phase-1 candidate: after V (which is dense unless the
        # separately gated whole-view candidate safely omitted a false
        # camera), remove invalid prefix rows for L/A. Default OFF;
        # negative-control stays on the pre-existing dense/reference glue.
        if _prepared_call is not None:
            (
                prefix_embs,
                prefix_pad_masks,
                prefix_att_masks,
            ) = _prepared_call.compact_prefix(
                prefix_embs,
                prefix_pad_masks,
                prefix_att_masks,
                allow_compaction=break_stage is None,
            )
        else:
            from enginetailor.backends.pi05_prefix_compact import maybe_compact_prefix

            (
                prefix_embs,
                prefix_pad_masks,
                prefix_att_masks,
            ) = maybe_compact_prefix(
                prefix_embs,
                prefix_pad_masks,
                prefix_att_masks,
                allow_compaction=break_stage is None,
            )
        # Per-call orchestration cache (env-gated ENGINETAILOR_PI05_ORCH_CACHE, tip
        # default ON; kill =0): the block-causal prefix additive mask + position_ids are
        # INVARIANT for the fixed contract (functions of the padding pattern +
        # frozen shapes, not the pixels/tokens/noise), so build them ONCE and
        # reuse across calls as NORMAL tensors — which also lets the compile
        # entry skip its per-call clone. Faithful: keyed on an exact torch.equal
        # of the padding masks, so a changed pattern/shape rebuilds (never a
        # stale reuse). Kill switch OFF = rebuild-per-call (byte-identical tip).
        # See backends/pi05_orch_cache.py; negative-control rebuilds (cache OFF
        # for break_stage) so the gate still convicts through the reference glue.
        from enginetailor.backends.pi05_orch_cache import orch_cache_enabled, get_orch_cache

        _orch = (
            get_orch_cache(self)
            if (orch_cache_enabled() and break_stage is None)
            else None
        )
        _prepared_prefix = (
            None
            if _prepared_call is None
            else _prepared_call.prefix_metadata()
        )
        if _prepared_prefix is not None:
            prefix_mask_4d, prefix_position_ids = _prepared_prefix
        elif _orch is not None:
            prefix_mask_4d, prefix_position_ids = _orch.prefix(
                self, prefix_pad_masks, prefix_att_masks)
            if _prepared_call is not None:
                _prepared_call.record_prefix(
                    prefix_mask_4d, prefix_position_ids
                )
        else:
            prefix_att_2d = _model.make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_position_ids = _model.torch.cumsum(prefix_pad_masks, dim=1) - 1
            prefix_mask_4d = self._prepare_attention_masks_4d(prefix_att_2d)

        prefix_len = prefix_embs.shape[1]
        expert_cfg = _model._get_gemma_config(self.action_expert_variant)

        # L-stage W8A8 SmoothQuant (env-gated ENGINETAILOR_PI05_QUANT_L, default OFF).
        # Calibrate the SmoothQuant scales ONCE (an eager L-prefix + hooks on
        # a throwaway KV), then swap the 18 Gemma-2B mlp modules for the fused
        # int8 W8A8 _QuantMLP for the duration of this candidate call — so they
        # trace inside the STAGES=LA inductor compile of the L-prefix (same seam
        # as the custom bf16 down op) and are restored in `finally`. Kill switch
        # / non-CUDA / negative-control keep the bf16 L path (reference math).
        # quant_l_mode() joins the compile signature so toggling rebuilds the
        # compiled L-prefix. See backends/pi05_quant_l.py.
        from enginetailor.backends.pi05_quant_l import (
            quant_l_enabled,
            ensure_l_quant_calibrated,
            install_quant_l,
        )

        if quant_l_enabled() and break_stage is None and device.type == "cuda":
            try:
                ensure_l_quant_calibrated(
                    self,
                    prefix_embs,
                    prefix_mask_4d,
                    prefix_position_ids,
                    prefix_len,
                    device,
                )
                _lq_cm = install_quant_l(self)
                _lq_cm.__enter__()
            except Exception as exc:  # any calib/swap failure → bf16 L fallback
                if _model.os.environ.get("ENGINETAILOR_PI05_QUANT_L_STRICT", "0") == "1":
                    raise
                _lq_cm = None
                if not getattr(self, "_quant_l_warned", False):
                    print(
                        f"[pi05] L-W8A8 quant unavailable, bf16 L fallback: "
                        f"{type(exc).__name__}: {str(exc).splitlines()[0][:100]}"
                    )
                    self._quant_l_warned = True

        # Qualified compact-L dual GeGLU front-end (default OFF). The
        # original `dual` mode is opaque; `dual_visible` exposes the same
        # Triton launch to AOT/Inductor. Both consume original gate/up
        # weights, apply required BF16 boundaries plus tanh-GeLU/multiply,
        # and feed the current down_proj (including the accepted custom
        # down wrapper). Whole-MLP wrappers are cached with stable
        # identities, add no packed weights, and are restored in finally.
        from enginetailor.backends.pi05_l_geglu import (
            install_l_geglu,
            l_geglu_enabled,
            l_geglu_strict,
        )

        if (
            l_geglu_enabled()
            and break_stage is None
            and device.type == "cuda"
        ):
            try:
                keepalive = getattr(self, "_l_geglu_keepalive", None)
                if keepalive is None:
                    keepalive = []
                    self._l_geglu_keepalive = keepalive
                _lgeglu_cm = install_l_geglu(
                    self, keepalive=keepalive
                )
                _lgeglu_cm.__enter__()
            except Exception as exc:
                if l_geglu_strict():
                    raise
                _lgeglu_cm = None
                if not getattr(self, "_l_geglu_warned", False):
                    print(
                        "[pi05] L dual-GeGLU unavailable, separate BF16 "
                        f"fallback: {type(exc).__name__}: "
                        f"{str(exc).splitlines()[0][:100]}"
                    )
                    self._l_geglu_warned = True

        # Strict-BF16 compact-L gate/up row pack (default OFF).  Cache one
        # [gate|up] weight and two stable leaf wrappers per layer, then swap
        # only gate_proj/up_proj for this candidate call.  Keeping the HF
        # MLP itself (and the accepted custom down_proj) intact avoids the
        # whole-MLP Dynamo recompile pathology seen by the prior GeGLU
        # experiment. The qualified dual mode above supersedes packing; both
        # knobs cannot compose. The compile signature includes both modes.
        from enginetailor.backends.pi05_l_gate_up_pack import (
            install_l_gate_up_pack,
            l_gate_up_pack_enabled,
        )

        if (
            l_gate_up_pack_enabled()
            and not l_geglu_enabled()
            and break_stage is None
            and device.type == "cuda"
        ):
            try:
                keepalive = getattr(self, "_l_gate_up_pack_keepalive", None)
                if keepalive is None:
                    keepalive = []
                    self._l_gate_up_pack_keepalive = keepalive
                _lgup_cm = install_l_gate_up_pack(
                    self, keepalive=keepalive
                )
                _lgup_cm.__enter__()
            except Exception as exc:
                if _model.os.environ.get(
                    "ENGINETAILOR_PI05_L_GATE_UP_PACK_STRICT", "0"
                ) == "1":
                    raise
                _lgup_cm = None
                if not getattr(self, "_l_gate_up_pack_warned", False):
                    print(
                        "[pi05] L gate/up pack unavailable, separate BF16 "
                        f"fallback: {type(exc).__name__}: "
                        f"{str(exc).splitlines()[0][:100]}"
                    )
                    self._l_gate_up_pack_warned = True

        # Compact-L RMSNorm experiments (default OFF). ``flashinfer`` swaps
        # only the 37 regular Gemma norms for stable out-buffer wrappers.
        # The fused modes instead install a candidate-only whole-L runner
        # that carries the residual through 36 (or one selected set of 18)
        # residual-add -> next-norm seams. ``triton_fused`` is functional
        # and compile-visible; FlashInfer modes use mutation custom ops.
        # All retain original BF16 weights and leave A/the oracle untouched.
        from enginetailor.backends.pi05_l_rmsnorm import (
            install_l_rmsnorm,
            l_rmsnorm_enabled as l_rmsnorm_plain_enabled,
            l_rmsnorm_strict as l_rmsnorm_plain_strict,
        )
        from enginetailor.backends.pi05_l_fused_rmsnorm import (
            install_l_fused_rmsnorm,
            l_rmsnorm_enabled as l_rmsnorm_fused_enabled,
            l_rmsnorm_strict as l_rmsnorm_fused_strict,
        )

        _lrms_plain = l_rmsnorm_plain_enabled()
        _lrms_fused = (
            False
            if _lrms_plain
            else l_rmsnorm_fused_enabled()
        )
        _lrms_enabled = _lrms_plain or _lrms_fused
        _lrms_strict = (
            l_rmsnorm_plain_strict()
            if _lrms_plain
            else l_rmsnorm_fused_strict()
        )
        if (
            _lrms_enabled
            and break_stage is None
            and device.type == "cuda"
        ):
            try:
                if _lrms_plain:
                    keepalive = getattr(
                        self, "_l_rmsnorm_keepalive", None
                    )
                    if keepalive is None:
                        keepalive = []
                        self._l_rmsnorm_keepalive = keepalive
                    _lrms_cm = install_l_rmsnorm(
                        self, keepalive=keepalive
                    )
                else:
                    keepalive = getattr(
                        self, "_l_fused_rmsnorm_keepalive", None
                    )
                    if keepalive is None:
                        keepalive = []
                        self._l_fused_rmsnorm_keepalive = keepalive
                    _lrms_cm = install_l_fused_rmsnorm(
                        self,
                        prefix_len=prefix_len,
                        keepalive=keepalive,
                    )
                _lrms_cm.__enter__()
            except Exception as exc:
                if _lrms_strict:
                    raise
                _lrms_cm = None
                warning_attr = (
                    "_l_rmsnorm_warned"
                    if _lrms_plain
                    else "_l_fused_rmsnorm_warned"
                )
                if not getattr(self, warning_attr, False):
                    mode_label = (
                        "regular FlashInfer"
                        if _lrms_plain
                        else "fused-add"
                    )
                    print(
                        f"[pi05] L {mode_label} RMSNorm unavailable, "
                        f"original Gemma fallback: {type(exc).__name__}: "
                        f"{str(exc).splitlines()[0][:100]}"
                    )
                    setattr(self, warning_attr, True)

        # torch.compile (inductor) path — default-OFF kill switch
        # ENGINETAILOR_PI05_COMPILE (see enginetailor/models/pi05/compile.py). Drives the FROZEN
        # L-prefix / denoise-step through inductor fusion; the L-prefix is the
        # ~66%-of-wall lever the manual graph could not reach (compute-bound to
        # launch overhead, but fusible). Takes precedence over the A-graph when
        # enabled; falls back cleanly on any compile/capture failure. Only the
        # normal path on CUDA takes it; negative-control / CPU use the eager
        # body so the gate still convicts.
        from enginetailor.models.pi05.compile import compile_enabled

        use_compile = (
            break_stage is None and device.type == "cuda" and compile_enabled()
        )
        if use_compile:
            try:
                return self._denoise_compile_forward(
                    prefix_embs,
                    prefix_pad_masks,
                    prefix_mask_4d,
                    prefix_position_ids,
                    prefix_len,
                    num_flow_steps,
                    noise,
                    device,
                    bsize,
                    prepared_call=_prepared_call,
                )
            except Exception as exc:  # unsupported compile → clean fallback
                if (
                    _model.os.environ.get("ENGINETAILOR_PI05_COMPILE_STRICT", "0") == "1"
                    or (l_geglu_enabled() and l_geglu_strict())
                    or (_lrms_enabled and _lrms_strict)
                ):
                    raise
                self._pi05_compiled = None
                if not getattr(self, "_compile_warned", False):
                    print(
                        f"[pi05] torch.compile path unavailable, falling back: "
                        f"{type(exc).__name__}: {str(exc).splitlines()[0][:100]}"
                    )
                    self._compile_warned = True

        # CUDA-graph denoise (default-ON; ENGINETAILOR_PI05_GRAPH=0 kills it). Only the
        # normal path on CUDA replays the graph; negative-control / CPU fall
        # through to the eager reference loop below.
        use_graph = (
            break_stage is None
            and device.type == "cuda"
            and _model.os.environ.get("ENGINETAILOR_PI05_GRAPH", "1") != "0"
        )
        if use_graph:
            try:
                return self._denoise_graph_forward(
                    prefix_embs,
                    prefix_pad_masks,
                    prefix_mask_4d,
                    prefix_position_ids,
                    prefix_len,
                    num_flow_steps,
                    noise,
                    device,
                    bsize,
                )
            except Exception as exc:  # capture unsupported → clean eager fallback
                if _model.os.environ.get("ENGINETAILOR_PI05_GRAPH_STRICT", "0") == "1":
                    raise
                self._denoise_graph = None
                if not getattr(self, "_graph_warned", False):
                    print(
                        f"[pi05] CUDA-graph denoise unavailable, eager fallback: "
                        f"{type(exc).__name__}: {str(exc).splitlines()[0][:100]}"
                    )
                    self._graph_warned = True

        kv_buffer = _model._KVBuffer(
            num_layers=expert_cfg.depth,
            num_kv_heads=expert_cfg.num_kv_heads,
            head_dim=expert_cfg.head_dim,
            max_seq_len=prefix_len,
            device=device,
            dtype=self._torch_dtype,
        )
        if break_stage != "skip_L":  # negative control skips the L-stage
            self.run_language_model_prefix(
                prefix_embs, prefix_mask_4d, prefix_position_ids, kv_buffer
            )

        actions_shape = (bsize, self.action_horizon, self.action_dim)
        x_t = (
            noise.to(device=device, dtype=self._torch_dtype)
            if noise is not None
            else self.sample_noise(actions_shape, device)
        )
        denoise_cache = self._denoise_cache(prefix_pad_masks, kv_buffer, x_t)
        all_conds = self._all_conds(num_flow_steps, device)
        for step in range(num_flow_steps):
            v_t = self.denoise_step(
                kv_buffer, x_t, denoise_cache, all_conds[step : step + 1]
            )
            x_t = x_t - v_t / num_flow_steps
        if break_stage == "zero_out":
            x_t = _model.torch.zeros_like(x_t)
        return x_t
    finally:
        if _lrms_cm is not None:
            _lrms_cm.__exit__(None, None, None)
        if _lgeglu_cm is not None:
            _lgeglu_cm.__exit__(None, None, None)
        if _lgup_cm is not None:
            _lgup_cm.__exit__(None, None, None)
        if _lq_cm is not None:
            _lq_cm.__exit__(None, None, None)
        _cm.__exit__(None, None, None)
        lm_cfg._attn_implementation, ex_cfg._attn_implementation = _saved


def _embed_prefix_candidate(
    self, images, img_masks, lang_tokens, lang_masks, device, break_stage,
    *, prepared_call=None, _model,
):
    """Return `embed_prefix` (SigLIP vision + language embed, the V-stage),
    inductor-compiled when ``"V" in ENGINETAILOR_PI05_COMPILE_STAGES`` and the compile
    path is live. The V-stage is the last eager stage (~49 ms / ~13% of the
    383.9 ms tip); compiling it fuses the SigLIP norms/activations the eager
    path launches unfused. Negative-control / CPU take the eager oracle so the
    gate still convicts. Falls back cleanly on any compile failure (unless
    ``ENGINETAILOR_PI05_COMPILE_STRICT=1``)."""
    from enginetailor.models.pi05.compile import compile_enabled, compile_stages

    v_active = (
        break_stage is None
        and device.type == "cuda"
        and compile_enabled()
        and "V" in compile_stages()
    )
    # Phase-2 strict-BF16 candidate: the frozen embed_prefix layout assigns
    # every image token an attention marker of zero.  Supply that proof
    # explicitly to the fail-closed helper; it refuses to remove any masked
    # view that carries a marker.  The compiled-V cache signature below
    # includes the full image/mask tensor metadata, so a two-view candidate
    # cannot accidentally reuse a compiled three-view callable.  Filtering
    # is also coupled to Phase-1 compact-prefix so the final L/A prefix
    # remains the established compact layout.
    if prepared_call is not None:
        images, img_masks = prepared_call.select_views(
            images,
            img_masks,
            view_has_attention_markers=(False,) * len(images),
            allow_skip=break_stage is None,
            v_compile_active=v_active,
            v_compile_shape_safe=True,
        )
    else:
        from enginetailor.backends.pi05_skip_masked_views import maybe_skip_masked_views

        images, img_masks = maybe_skip_masked_views(
            images,
            img_masks,
            view_has_attention_markers=(False,) * len(images),
            allow_skip=break_stage is None,
            v_compile_active=v_active,
            v_compile_shape_safe=True,
        )
    if not v_active:
        return self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    try:
        return self._embed_prefix_compiled(images, img_masks, lang_tokens, lang_masks)
    except Exception as exc:  # unsupported compile → clean eager fallback
        if _model.os.environ.get("ENGINETAILOR_PI05_COMPILE_STRICT", "0") == "1":
            raise
        self._v_compiled = None
        if not getattr(self, "_v_compile_warned", False):
            print(
                f"[pi05] torch.compile V-stage unavailable, eager fallback: "
                f"{type(exc).__name__}: {str(exc).splitlines()[0][:100]}"
            )
            self._v_compile_warned = True
        return self.embed_prefix(images, img_masks, lang_tokens, lang_masks)


def _embed_prefix_compiled(self, images, img_masks, lang_tokens, lang_masks, *, _model):
    """Inductor-compiled `embed_prefix`. Same grad-mode dance as
    `_denoise_compile_forward`: torch.compile cannot trace under
    `torch.inference_mode`, so re-enter `inference_mode(False)` + `no_grad()`
    and clone the inference-mode inputs to NORMAL tensors first. The compiled
    callable is persistent (reused across calls; rebuilt only when the V mode
    changes). ``fullgraph=False`` because `embed_prefix` builds the att-mask
    list in Python (graph-broken glue) around the SigLIP/embed compute.
    VERDICT: see runs/pi05-enginetailor-orin-compile-v-fullgraph/RESULT.md."""
    v_mode = _model.os.environ.get("ENGINETAILOR_PI05_COMPILE_VMODE", "default").strip()
    from enginetailor.backends.pi05_sm87_autotune import (
        compile_cache_signature,
        prepare_sm87_autotune,
    )

    sm87_autotune = prepare_sm87_autotune(images[0].device)

    def _tensor_sig(tensor):
        return (
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
            tensor.device.type,
            tensor.device.index,
        )

    sig = compile_cache_signature(
        v_mode,
        tuple(_tensor_sig(image) for image in images),
        tuple(_tensor_sig(mask) for mask in img_masks),
        _tensor_sig(lang_tokens),
        _tensor_sig(lang_masks),
        sm87_autotune=sm87_autotune,
    )
    with _model.torch.inference_mode(False), _model.torch.no_grad():
        c = getattr(self, "_v_compiled", None)
        if c is None or getattr(self, "_v_compiled_sig", None) != sig:
            c = _model.torch.compile(
                self.embed_prefix, mode=v_mode, dynamic=False, fullgraph=False
            )
            self._v_compiled = c
            self._v_compiled_sig = sig
        imgs = [im.clone() for im in images]
        imms = [m.clone() for m in img_masks]
        lt = lang_tokens.clone()
        lm = lang_masks.clone()
        pe, ppm, pam = c(imgs, imms, lt, lm)
        return pe.clone(), ppm.clone(), pam.clone()


def _denoise_graph_forward(
    self,
    prefix_embs,
    prefix_pad_masks,
    prefix_mask_4d,
    prefix_position_ids,
    prefix_len,
    num_flow_steps,
    noise,
    device,
    bsize,
    *,
    _model,
):
    """Persistent-graph twin of the eager denoise loop. Reuses one persistent
    shared KV buffer (refilled in place by the L-prefix each call) and a
    persistent denoise-cache, so a single captured graph replays every step of
    every call. Bit-identical to the non-graph loop at the same attn backend.
    """
    from enginetailor.models.pi05.graph import Pi05DenoiseGraph

    g = getattr(self, "_denoise_graph", None)
    a_backend = (
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation
    )
    if a_backend == "flashinfer":
        from enginetailor.backends.pi05_flashinfer_attn import fi_split_kv_mode

        a_fi_plan_mode = fi_split_kv_mode("A")
    else:
        a_fi_plan_mode = "off"
    from enginetailor.backends.pi05_a_megakernel import a_megakernel_signature
    from enginetailor.backends.pi05_a_seam_fusion import a_seam_fusion_signature
    from enginetailor.backends.pi05_a_qkv_rope_r2 import a_qkv_rope_r2_signature

    a_mega_sig = a_megakernel_signature()
    a_seam_sig = a_seam_fusion_signature()
    a_qkv_rope_r2_sig = a_qkv_rope_r2_signature()
    if (g is None or g.prefix_len != prefix_len or
            g.dtype != self._torch_dtype or
            getattr(g, "attention_backend", None) != a_backend or
            getattr(g, "fi_split_kv_plan_mode", "off") != a_fi_plan_mode or
            getattr(g, "a_megakernel_signature", None) != a_mega_sig or
            getattr(g, "a_seam_fusion_signature", None) != a_seam_sig or
            getattr(g, "a_qkv_rope_r2_signature", None)
            != a_qkv_rope_r2_sig):
        g = Pi05DenoiseGraph(
            self,
            prefix_len,
            device,
            self._torch_dtype,
            fi_split_kv_plan_mode=a_fi_plan_mode,
        )
        self._denoise_graph = g
    # Refill the persistent shared KV in place (L-prefix, fixed address).
    self.run_language_model_prefix(
        prefix_embs, prefix_mask_4d, prefix_position_ids, g.kv
    )
    actions_shape = (bsize, self.action_horizon, self.action_dim)
    x_t = (
        noise.to(device=device, dtype=self._torch_dtype)
        if noise is not None
        else self.sample_noise(actions_shape, device)
    )
    # Orchestration cache (ENGINETAILOR_PI05_ORCH_CACHE, tip default ON): the A-stage
    # denoise cache (masks/positions/RoPE) + Euler-schedule all_conds are
    # invariant → build once, reuse; skip the refresh copy once this graph's
    # persistent buffers already hold the (constant) values.
    from enginetailor.backends.pi05_orch_cache import orch_cache_enabled, get_orch_cache

    _orch = get_orch_cache(self) if orch_cache_enabled() else None
    if _orch is not None:
        denoise_cache, all_conds = _orch.denoise(
            self, prefix_pad_masks, g.kv, x_t, num_flow_steps
        )
        if _orch.needs_refresh(g):
            g.refresh_denoise_cache(denoise_cache)
            _orch.mark_refreshed(g)
    else:
        denoise_cache = self._denoise_cache(prefix_pad_masks, g.kv, x_t)
        g.refresh_denoise_cache(denoise_cache)
        all_conds = self._all_conds(num_flow_steps, device)
    g.ensure_captured(x_t, all_conds[0:1], all_conds)
    return g.run(x_t, all_conds, num_flow_steps)


def _denoise_compile_forward(
    self,
    prefix_embs,
    prefix_pad_masks,
    prefix_mask_4d,
    prefix_position_ids,
    prefix_len,
    num_flow_steps,
    noise,
    device,
    bsize,
    *,
    prepared_call=None,
    _model,
):
    """Inductor-compiled twin of the candidate forward (see enginetailor/models/pi05/compile.py).

    torch.compile cannot trace this Gemma stack under `torch.inference_mode`
    ("Inference tensors cannot be saved for backward"), so this re-enters
    `inference_mode(False)` + `no_grad()` and clones the (inference-mode)
    inputs to NORMAL tensors before handing them to the compiled callables;
    the persistent KV / denoise-cache the compiled path allocates are likewise
    normal tensors. Reuses one `Pi05Compiled` per (prefix_len, dtype, stages,
    modes) — rebuilt only when that signature changes.
    """
    from enginetailor.models.pi05.compile import (
        Pi05Compiled,
        attention_compile_stages,
        compile_attn,
        compile_fullgraph,
        compile_stages,
    )

    stages = compile_stages()
    fg_l, fg_a = compile_fullgraph()
    l_mode = _model.os.environ.get("ENGINETAILOR_PI05_COMPILE_LMODE", "default").strip()
    a_mode = _model.os.environ.get("ENGINETAILOR_PI05_COMPILE_AMODE", "reduce-overhead").strip()
    # Compile-path attention: WIN defaults L=eager (fusion-only drift, fast),
    # A=sdpa (fast bit-identical graph). Overrides the sdpa-both that
    # forward_candidate set from _candidate_attn_impl; the caller's `finally`
    # restores the frozen oracle 'eager' values, so nothing leaks.
    l_attn, a_attn = compile_attn()
    # The legacy `flashinfer` L backend still drops L because it plans inside
    # the eager callback. The experimental `flashinfer_compiled` backend does
    # NOT: Pi05Compiled plans a fixed compact-M=650 session first, then an
    # opaque custom op keeps the surrounding L graph/fusion intact.
    if l_attn in ("flashinfer", "flashinfer_compiled") or a_attn == "flashinfer":
        from enginetailor.backends.pi05_flashinfer_attn import register_flashinfer_attention

        if not register_flashinfer_attention():
            raise RuntimeError(
                "Pi05 FlashInfer attention requested but flashinfer is unavailable "
                "(set ENGINETAILOR_FLASHINFER_SITE to a pinned sm_87 build)."
            )
    stages = attention_compile_stages(stages, l_attn)
    self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = (
        l_attn
    )
    self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = a_attn
    # Custom-op mode joins the compile signature: toggling ENGINETAILOR_PI05_CUSTOM_OPS
    # must rebuild Pi05Compiled so the L-prefix retraces with (or without) the
    # swapped Triton down_proj custom op baked into the inductor graph.
    from enginetailor.backends.pi05_bf16_ops import custom_ops_mode
    from enginetailor.backends.pi05_bf16_down_tuning import down_config_signature

    # L-W8A8 quant mode also joins the signature: toggling ENGINETAILOR_PI05_QUANT_L must
    # rebuild Pi05Compiled so the L-prefix retraces with (or without) the fused
    # int8 _QuantMLP swapped into the 18 Gemma-2B layers.
    from enginetailor.backends.pi05_quant_l import quant_l_mode
    from enginetailor.backends.pi05_l_gate_up_pack import l_gate_up_pack_mode
    from enginetailor.backends.pi05_l_geglu import l_geglu_mode
    from enginetailor.backends.pi05_l_fused_rmsnorm import l_rmsnorm_compile_mode
    from enginetailor.backends.pi05_flashinfer_attn import fi_split_kv_modes
    from enginetailor.backends.pi05_l_rmsnorm import l_rmsnorm_mode
    from enginetailor.backends.pi05_a_megakernel import a_megakernel_signature
    from enginetailor.backends.pi05_a_seam_fusion import a_seam_fusion_signature
    from enginetailor.backends.pi05_a_qkv_rope_r2 import a_qkv_rope_r2_signature
    from enginetailor.backends.pi05_sm87_autotune import (
        compile_cache_signature,
        prepare_sm87_autotune,
    )

    requested_fi_plan_modes = fi_split_kv_modes()
    fi_plan_modes = (
        requested_fi_plan_modes[0]
        if l_attn in ("flashinfer", "flashinfer_compiled")
        else "off",
        requested_fi_plan_modes[1] if a_attn == "flashinfer" else "off",
    )
    sm87_autotune = prepare_sm87_autotune(device)
    sig = compile_cache_signature(
        prefix_len, self._torch_dtype, frozenset(stages), l_mode, a_mode,
        l_attn, a_attn, fg_l, fg_a, custom_ops_mode(),
        down_config_signature(), quant_l_mode(),
        l_gate_up_pack_mode(), l_geglu_mode(),
        l_rmsnorm_mode(),
        l_rmsnorm_compile_mode(self),
        fi_plan_modes,
        a_megakernel_signature(),
        a_seam_fusion_signature(),
        a_qkv_rope_r2_signature(),
        sm87_autotune=sm87_autotune,
    )
    with _model.torch.inference_mode(False), _model.torch.no_grad():
        c = getattr(self, "_pi05_compiled", None)
        if c is None or getattr(self, "_pi05_compiled_sig", None) != sig:
            c = Pi05Compiled(
                self,
                prefix_len,
                device,
                self._torch_dtype,
                stages,
                l_mode,
                a_mode,
                fg_l,
                fg_a,
                fi_split_kv_modes=fi_plan_modes,
            )
            self._pi05_compiled = c
            self._pi05_compiled_sig = sig

        # Clone the inference-mode inputs into normal tensors for compile.
        # Cached orchestration tensors (ENGINETAILOR_PI05_ORCH_CACHE) are already NORMAL
        # (built once under inference_mode(False)) → skip their per-call clone;
        # content-varying inputs (embs, noise) always clone.
        def _norm(t):
            return t if (t is None or not t.is_inference()) else t.clone()

        pe = prefix_embs.clone()
        ppm = _norm(prefix_pad_masks)
        pm4 = _norm(prefix_mask_4d)
        ppos = _norm(prefix_position_ids)
        nz = noise.clone() if noise is not None else None
        out = c.run(
            pe,
            ppm,
            pm4,
            ppos,
            num_flow_steps,
            nz,
            bsize,
            self.action_horizon,
            self.action_dim,
            prepared_call=prepared_call,
        )
        return out.clone()
