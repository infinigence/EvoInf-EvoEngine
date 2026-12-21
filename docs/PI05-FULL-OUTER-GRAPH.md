# Pi05 full outer CUDA graph candidate

Status: default-OFF, measured reject on Jetson AGX Orin sm_87 (2026-07-28).

The task's one permitted capture repair was required: on the target,
`torch.cuda.graph` recorded the launches but the graph-owned output remained
all zeros until the first explicit replay. Replaying once immediately after
capture fixed that exact failure and the configured positive gate passed at
7.812e-3 relative error (8e-3 limit); the negative control also passed.

The exact product probe nevertheless rejected the flat graph before timing.
Compared with the reproduced compiled-L/manual-A path, graph ON changed the
output by 3.906e-3 on seed 0 and 5.882e-3 on a fresh seed-1 request. Those
outputs remain oracle-acceptable, but they violate the task's required stable
ON/OFF result. There is consequently no accepted flat-graph CUDA-event median
or SLA claim. Keep the candidate selectable and default OFF; reopen only if
the flat capture can preserve the established path's arithmetic order closely
enough to satisfy the ON/OFF stability check.

`ENGINETAILOR_PI05_FULL_OUTER_GRAPH=1` captures the fixed candidate suffix as one flat
CUDA graph:

```text
fresh V prefix embeddings
        │ copy into fixed buffer
        ▼
warmed compiled L ──► persistent KV ──► A₀ ─► Euler₀ ─► … ─► A₉ ─► Euler₉
```

V remains outside the graph in v1. This is intentional: the measured residual
is the L/A and A/A host-launch seams, while V produces the content-varying
prefix input that is cheap to copy into a stable buffer.

## Why the graph is flat

Calling `CUDAGraph.replay()` from inside another PyTorch stream capture turns
into `cudaGraphLaunch` during capture and is rejected by some deployed
CUDA/PyTorch combinations. The candidate does not use that route.

`Pi05DenoiseGraph` now exposes the same preparation and scoped swaps used by its
accepted one-step A graph. The full graph records the warmed compiled-L callable
and ten direct `denoise_step` kernel sequences under those scopes. This keeps
the AdaRMS table, fused-A, A seam, megakernel, quant kill switch, and FlashInfer
plans identical to the established path without a nested child graph.

## Fixed contract and safety

The candidate is eligible only when all of these hold:

- CUDA candidate compile path, batch 1;
- compiled L and manual A;
- exactly 10 flow steps;
- caller-supplied noise;
- `ENGINETAILOR_PI05_ORCH_CACHE=1`.

Every request copies fresh prefix embeddings and noise into persistent buffers.
Mask/position metadata is refreshed when its source or mutation version changes.
The A denoise cache and conditioning table must remain the exact invariant
orchestration-cache objects used at capture; a changed object/version fails
closed instead of replaying a stale FlashInfer packed mask or AdaRMS table.
The cache signature also includes tensor contracts, KV addresses, compile modes,
L/A fusion modes, attention plans, and fixed action shape.

The oracle and negative-control path are unchanged. CPU bypasses this helper.
Capture/replay failure falls back to the established compiled-L/manual-A route
once per signature. Set `ENGINETAILOR_PI05_FULL_OUTER_GRAPH_STRICT=1` to raise instead.

## Target probe

Run only with the target GPU lease:

```bash
PYTHONUNBUFFERED=1 PYTHONPATH=. \
  python scratch/ab_pi05_full_outer_graph.py
```

The probe has no fast/reduced-step mode. It:

1. pins the current strict-BF16 A-seam + L-only no-split product arm
   (`FI_SPLIT_KV_L=nosplit`, `FI_SPLIT_KV_A=off`);
2. captures ON before any one-step A graph exists;
3. checks oracle agreement and bit-exact ON/OFF agreement on seed 0;
4. repeats ON/OFF on seed 1 to prove fresh V/noise input copies;
5. alternates paired OFF/ON timings at exactly 10 steps.

The default success threshold is a 3.5 ms median paired wall reclaim. A flat
capture error under strict mode is a STOP, not a silent fallback. The target
qualification above stopped at the required correctness/stability filter, so
no timing threshold was evaluated.
