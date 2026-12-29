---
id: pi05-l-geglu-resource-dataflow-sm87
op: gemm.projection
technique: scheduling
bottleneck: compute-bound
hardware: sm_87 (Jetson AGX Orin), CUDA 13.2, Triton 3.6
regime: fixed-shape dual BF16 GeGLU projection, M=650 K=2048 N=16384, 18 distinct frozen gate/up pairs
verdict: ANTI
effect: accepted dual-accumulator chain 61.754 ms; phased-global one-accumulator 88.486 ms and frozen block-interleaved paired-MMA 74.845/70.702 ms
evidence: all candidates exact across two fixed-layout seeds but STOP above 56.921 ms; runs/pi05-bf16-l-geglu-resource-dataflow/RESULT.md
source: task/pi05-bf16-l-geglu-resource-dataflow
date: 2026-07-30
model-scope: any compute-bound paired gated-MLP projection whose incumbent already sustains near-peak BF16 tensor throughput
preconditions: price BF16 seam staging traffic and launch count; preserve frozen-weight M reuse; require a proposed paired schedule to demonstrate near-incumbent achieved TFLOP/s before using lower registers/shared memory as evidence
failure-modes: global phasing adds one full gate-seam write/read plus a second launch; halving paired N doubles CTAs; restoring the grid can still lose because the compiler-issued paired MMA schedule sustains less tensor throughput
transfer:
---

**Lowering the resource signature of a compute-bound dual projection is not a
speedup unless the new dataflow preserves tensor-core throughput after all seam
traffic and CTA work are priced.**

The accepted Pi05 compact-L GeGLU kernel computes separate gate/up dots in one
CTA, holds both FP32 accumulators live, rounds each projection to BF16, and
applies tanh-GeLU/multiply. It uses 246 registers and 81,920 B dynamic shared
memory, but the real 18-layer chain sustains about 25.43 TFLOP/s and finishes in
61.754 ms.

Two materially different resource reductions were exact and spill-free:

| dataflow | registers | shared | grid / launches | TFLOP/s | chain |
|---|---:|---:|---:|---:|---:|
| phased gate seam → global, then up+GeGLU | 124 / 182 | 32,768 B each | 768 × 2 | 17.75 | 88.486 ms |
| adjacent gate/up prepack, paired BN64 MMA | 78 | 24,576 B | 2,816 × 1 | 20.98 | 74.845 ms |
| adjacent gate/up prepack, paired BN128 MMA | 126 | 40,960 B | 1,408 × 1 | 22.21 | 70.702 ms |

The phased family reduced accumulator liveness and improved M-side weight
reuse, but materialized a 20.3125 MiB BF16 gate seam per layer and launched a
second GEMM. The lower-resource paired BN64 form preserved the incumbent's
11-way M reuse for every frozen weight tile, yet doubled CTA count. Restoring
the incumbent 1,408-CTA grid with paired BN128 recovered some throughput but
still executed below the incumbent. Thus neither extra weight reload nor spills
are required for resource relief to regress: the generated MMA/staging schedule
itself can lose enough issue throughput to dominate.

This refines
`largek-bf16-gemm-occupancy-reload-tradeoff-sm87`: always price M-side reload,
but even when reuse is preserved, require an exact-shape timing or counter-backed
projection showing near-incumbent TFLOP/s before occupancy/resource numbers
justify a complete-chain run.

Reopens when an sm_87-capable shared-memory phase inside one CTA or a genuine
producer/consumer warp pipeline first demonstrates at least incumbent tensor
throughput without spills and projects the 18-layer chain at or below
56.921 ms.
