---
id: pi05-a-qkv-rope-producer-sm87
op: gemm.projection
technique: op-fusion
bottleneck: memory-bandwidth
hardware: sm_87 (Jetson AGX Orin), CUDA 13.2, Triton 3.6
regime: iterative denoise, B=1 M=50 K=1024, unequal Q=2048 K=256 V=256 BF16 projections, 18 distinct layers x 10 steps
verdict: CONDITIONAL
effect: exact QKV+RoPE chain 9.621 -> 7.251 ms/action; strict-BF16 full product 193.944 -> 191.300 ms CUDA-event median (-2.644 ms, -1.363%)
evidence: Pi05 gate PASS at 3.906e-3 relative error (8e-3 bar), negative control PASS; runs/pi05-bf16-a-qkv-rope-producer-r2/evidence/paired-ab.json
source: task/pi05-bf16-a-qkv-rope-producer-r2
date: 2026-07-30
model-scope: dense-transformer action experts with adjacent Q/K/V projection and rotary/layout consumers
preconditions: small-M frozen-weight reload regime; Q/K/V share input and dtype; BF16 projection outputs remain an explicit rounding seam; the adjacent postprocess can write the consumer's exact layout; setup-only packing; graph cache owns the mode
failure-modes: a plain row pack leaves strided Q/K/V views and can add consumer copies; large-M GEMMs can already be compute-saturated; changing N changes BF16 accumulation; timed repacking erases the gain; unsupported consumer layout or graph lifetime invalidates captured pointers
transfer:
---

**At small M, row-packing unequal Q/K/V projections becomes a product win only
when the adjacent rotary/layout producer consumes the packed stride and writes
the downstream layout directly.**

The Pi05 action expert repeats 18 distinct `[50,1024]` BF16 projections ten
times. Three separate GEMMs emit Q=2048, K=256, and V=256, then Q/K pass through
faithful BF16 RoPE and FlashInfer consumes NHD-contiguous backing. A frozen
`[Q|K|V]` row pack changes that to one N=2560 GEMM. The GEMM output itself is
BF16, preserving the required projection rounding seam before any rotary math.

Packing alone was useful but incomplete:

| exact 18-layer x 10-step path | CUDA-event ms/action | gain |
|---|---:|---:|
| separate Q/K/V + accepted RoPE | 9.623 | — |
| packed QKV + separate RoPE + V compaction | 7.882 | 1.741 |
| packed QKV + one Q/K-RoPE and V-to-NHD kernel | 7.251 | 2.370 |

The fused postprocess reads the packed row stride, rounds every RoPE product
through BF16 like the accepted eager seam, and writes Q/K/V into
consumer-contiguous NHD backing. Fresh node-level nsys traces attribute the
QKV+RoPE bucket reduction from 10.143 to 7.449 ms/action; D2D memcpy time stays
flat within 0.011 ms/action, so the win was not shifted into layout traffic.
The full strict-BF16 product moves 193.944 to 191.300 ms and passes the Pi05
gate at 3.906e-3 relative error.

The frozen 18-layer pack costs 90 MiB and 23.894 ms once, outside timed calls.
Original modules and weights remain intact. Capture-only adapters map the
framework's q→k→v→RoPE call order onto one packed projection, restore every
module/function afterward, and keep packed buffers alive with the CUDA graph.
The environment mode is part of both manual-graph and compile/full-graph cache
signatures, so `=0` cannot replay an ON graph.

Resource evidence explains why the postprocess stays cheap: the emitted sm_87
kernel uses 20 registers, zero shared/local/stack, 128 threads, and has no spill
path. It launches 500 CTAs per layer call (one per token and Q/K/V head role).

Do not transfer this as “always pack QKV.” First screen the exact distinct-
weight chain because a wider N can select a different BF16 accumulation
schedule. Then price the immediate consumer: if q/k normalization, RoPE, or
attention requires compact views and the producer cannot emit them directly,
the layout copy can erase the projection win. Keep the unfused path runnable
and let the model-specific gate judge the composed drift.
