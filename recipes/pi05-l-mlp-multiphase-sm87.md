---
id: pi05-l-mlp-multiphase-sm87
op: gemm.projection
technique: op-fusion
bottleneck: memory-bandwidth
hardware: sm_87 (Jetson AGX Orin), CUDA 13.2, CuTe/CUTLASS da5e086
regime: fixed-shape strict-BF16 gated MLP, M=650 H=2048 I=16384, 18 distinct frozen weight triples
verdict: ANTI
effect: no-recompute BM8/BK64 shared-accumulator family was bit-identical but moved the real 18-layer chain 96.229 -> 14513.460 ms (0.00663x)
evidence: configured default GATE PASS at 3.906e-3; exact paired chain and binary evidence in runs/pi05-bf16-l-mlp-multiphase-dataflow/RESULT.md
source: runs/pi05-bf16-l-mlp-multiphase-dataflow/
date: 2026-07-30
model-scope: any large-weight gated MLP fusion that assigns all output columns to one small persistent M tile without cross-CTA weight broadcast
preconditions: multiply total frozen-weight bytes by the number of persistent M tiles; price shared accumulator read/write per intermediate-K phase; require the global-traffic floor to clear the chain SLA before implementing
failure-modes: deleting one global activation seam is overwhelmed when every small M tile rereads all gate/up/down weights; a low register count and tensor-core SASS do not repair weight amplification or barrier-heavy shared accumulation
transfer:
---

**A no-recompute gated-MLP fusion can delete the global intermediate yet lose
catastrophically when its ownership rule amplifies frozen-weight traffic.**

The Pi05 compact-L incumbent materializes one 20.3125 MiB BF16 GeGLU tensor per
layer. Deleting its write plus down read saves only 40.625 MiB/layer. The
tested fused schedule assigned one CTA each eight token rows and required that
CTA to carry all 2,048 down-output columns, so every CTA necessarily consumed
the complete gate, up, and down weights.

For `M=650`, `BM=8` pads to 656 rows and creates 82 CTAs:

```
gate + up = 2 * 16384 * 2048 * 2 bytes = 128 MiB/CTA
down      =     2048 * 16384 * 2 bytes =  64 MiB/CTA
total     = 82 * 192 MiB = 15.375 GiB/layer
```

That is 16.514 GB/layer of device weight traffic. At the measured 110 GB/s
device rate its ideal floor is 150.13 ms/layer before tensor math. The exact
kernel measured 805.899 ms/layer and 14513.460 ms for 18 real weight triples,
versus 5.595/96.229 ms for the incumbent. It was bit-identical across two
fixed seeds, compiled for `sm_87`, used 64 registers/thread and 119,808 B
dynamic shared memory, had no stack/local/spills, and emitted HMMA/LDSM. The
loss is therefore not a fallback, spill, or missing tensor-core instruction.

The full FP32 output tile also moved 2.751 GB/layer through shared memory with
`BK=64`. Doubling to `BM=16` would only halve the device-weight floor to about
75 ms/layer while doubling the accumulator footprint toward the SM87
shared-memory edge; it cannot approach the required roughly 5.16 ms/layer.

Before implementing this family elsewhere, compare:

1. removed intermediate bytes;
2. total weight bytes multiplied by persistent M-tile count;
3. accumulator read/write bytes multiplied by K phases; and
4. the hardware mechanism, if any, that broadcasts one weight tile across
   independent M owners.

Without cross-CTA weight broadcast (SM87 has no Hopper cluster DSM/TMA
multicast), a small-M persistent owner is structurally wrong for this weight
ratio even when it satisfies the no-recompute rule.
