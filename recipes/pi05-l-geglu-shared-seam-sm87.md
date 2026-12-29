---
id: pi05-l-geglu-shared-seam-sm87
op: gemm.projection
technique: scheduling
bottleneck: compute-bound
hardware: sm_87 (Jetson AGX Orin), CUDA 13.2, CuTe/CUTLASS da5e086
regime: fixed-shape strict-BF16 dual GeGLU, M=650 K=2048 N=16384, 18 distinct frozen gate/up pairs
verdict: ANTI
effect: the intra-CTA BF16 seam was bit-identical and cut registers 246->162 without spills, but two-/three-stage standard-scheduler chains regressed 61.754-61.961 ms to 247.035/254.514 ms (6.36/6.17 versus 25.43 TFLOP/s)
evidence: exact opposite-order 10-warmup/30-repeat real-weight chain, ptxas, cuobjdump, and nvdisasm in runs/pi05-bf16-l-geglu-shared-seam-r2/RESULT.md
source: task/pi05-bf16-l-geglu-shared-seam-r2
date: 2026-07-30
model-scope: compute-saturated paired projections that would serialize two tensor-core mainloops to reuse accumulator registers
preconditions: model the local BF16 seam and unchanged M-side weight owners, then require an exact-shape prototype to preserve incumbent HMMA feed/store efficiency and near-incumbent TFLOP/s before treating register relief as headroom
failure-modes: sequential mainloops reload A and repeat fragment movement; a generic CuTe partition can emit far more LDSM plus scalar stores than a specialized dual-accumulator kernel; deeper cp.async staging does not repair that issue structure
transfer:
---

**An intra-CTA BF16 seam can remove accumulator overlap and global seam traffic
yet lose badly when serializing the two projections duplicates their tensor
feed path.**

The Pi05 compact-L incumbent holds gate and up accumulators together. Its exact
`sm_87` binary uses 246 registers/thread, 81,920 B dynamic shared memory, no
spills, and 128 HMMA instructions; the real 18-layer chain sustains about
25.43 TFLOP/s at 61.754-61.961 ms.

The tested standard-scheduler alternative did exactly what the resource
hypothesis requested:

1. compute one BM64/BN128 gate tile;
2. round/store its 8,192 values as a 16 KiB BF16 shared tile;
3. end the gate accumulator's lifetime;
4. reuse the same CTA pipeline for up;
5. reload the gate fragment and apply exact tanh-GeLU/multiply.

It retained the incumbent 1,408-CTA grid and eleven M owners per frozen weight
tile. Thus gate+up weight demand remained about 1.375 GiB/layer rather than the
archived BM8 full-MLP mechanism's 15.375 GiB/layer. The seam added only about
44 MiB/layer of shared read/write traffic and never touched global memory.

Nevertheless, the exact binaries and timings were:

| variant | registers | dynamic shared | spills/local | HMMA | LDSM | LDGSTS | 18-layer chain | TFLOP/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| incumbent dual | 246 | 81,920 B | 0 | 128 | 32 | 60 | 61.754 ms | 25.43 |
| shared S2 | 162 | 65,536 B | 0 | 128 | 100 | 48 | 247.035 ms | 6.36 |
| shared S3 | 162 | 90,112 B | 0 | 128 | 100 | 72 | 254.514 ms | 6.17 |

Both candidates were bit-identical across two fixed-layout seeds. Their exact
GeLU lowerings also retained 64 `MUFU.EX2` instructions, so the regression is
not an approximate-transcendental or correctness trade. The generic sequential
partition instead expanded fragment movement (`LDSM` 32→100), repeated input
staging, and emitted 64 output stores versus the incumbent's eight vector
stores. An extra async-copy stage increased feed instructions and shared
occupancy pressure without improving issue.

Do not infer useful headroom from a lower register count or a local seam alone.
Reopen only when a same-tile implementation first shows a specialized
input/weight-fragment reuse and vector epilogue in final SASS, remains
spill-free, and demonstrates about 27.6 TFLOP/s (or a complete real-weight
chain at or below 56.921 ms) before product wiring.
