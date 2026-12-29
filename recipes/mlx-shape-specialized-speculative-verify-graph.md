---
id: mlx-shape-specialized-speculative-verify-graph
op: decode.speculative-verification
technique: graph-compilation
bottleneck: queue-submission
hardware: applegpu_g17d (Apple M5 Ultra, Metal, MLX affine Q4 group 64)
regime: decode, B=1 greedy DFlash-2, K=8, 52 layers, verify row counts 8, 7 and 5
verdict: CONDITIONAL
effect: Compiling the region after attention raised worker warm medians from 102.42 to 117.04 tok/s. Median gain across five pairs was 13.58%. First-use inclusive verification rose from 1098 to 1391 ms in separate traces.
evidence: Private Muse Glimmer 1.5 30B study. Independent speed gate 117.52 tok/s, FAIL against strictly above 200. Both paths retained supplemental prediction mismatches.
source: Native Metal multi-row verification through an MLX compiled callable
date: 2026-12-26
preconditions: recurrent row counts, stable dtypes and layouts, live layer weights passed as inputs, KV mutation and position updates outside the callable
failure-modes: capturing the first layer's weights, retracing on tail shapes, hiding first-use cost, conflating graph reuse with kernel fusion
---

# Reuse a compiled region across layers of the same shape

Start with a row-count histogram, including the final partial block. In one
128-output request, a shared callable traced once for each of three shapes
across 1,716 layer calls. The trace covered that generation only.

The compiled region began after attention. It kept residual additions,
normalization, the gate and up projections, SwiGLU, the down projection
and final normalization in their original order, including casts. The
callable received live activations and weights, capturing only fixed
epsilons. Prefill, one-row decode and cache updates kept their existing
paths. This measures local graph reuse. Physical fusion and whole-step
replay require separate evidence.

Count callbacks at first use and during reuse. Repeated tracing at an
unchanged shape or a new trace for every layer defeats the reuse premise.
Measure first use separately from warmed requests. Check logits and the
per-cycle acceptance sequence before attributing a gain to lower call cost.

Test [earlier submission](mlx-split-submit-speculative-verify.md) against
the same compiled path. With draft positions already aligned, submitting
after each nonfinal group of four layers gained a further 7.58% across five
pairs with unchanged acceptance vectors. That comparison used a different
baseline. Measure the full combination directly, including startup and
request latency for the intended service lifetime.
