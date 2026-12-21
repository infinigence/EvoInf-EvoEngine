# Pi05 strict-BF16 GEMM frontier R2

## Fixed evidence

This is an owner-authorized successor to the completed sm_87 kernel
deep-dive. It does not promote a candidate and it does not replace the Pi05
acceptance gate.

- target: Pi05 / `pi05_libero_base`, Jetson AGX Orin `sm_87`, GPU 0;
- workload: B=1, exactly three cameras, `(1, 50, 32)`, exactly ten flow
  steps, with fresh image, language, and noise values on every timed call;
- precision: strict BF16 weights and BF16 candidate outputs, quantization OFF,
  Fast mode OFF;
- accepted merged denominator:
  `7a46228f4eb5b4626095010f3d16c49f93b78709`, **196.086 ms** CUDA-event
  median;
- target: **<170 ms**, leaving a **26.086 ms** gap from the accepted
  denominator.

Fresh 193--198 ms unchanged-tip arms, the prepared-boundary OFF arm near
204 ms, and the original 311 ms route are not new denominators.

The accepted Nsight ledger attributes **192.654 ms/action** to kernels and
about **1.143 ms/action** to D2D. The GEMM-primary frontier is:

| bucket | current time/action | bounded target | target saving |
|---|---:|---:|---:|
| L dual-GeGLU, 18 calls | 61.921 ms | 56.921 ms | 5.000 ms |
| L down, 18 calls | 33.922 ms | 30.922 ms | 3.000 ms |
| A dual GeGLU, 180 calls | 20.312 ms | profile-gated | — |
| A five projections, 900 calls | 25.284 ms | profile-gated | — |
| **nominated GEMM frontier** | **141.439 ms** | — | — |

This **141.439 ms/action** frontier is 72.1% of the accepted denominator and
is the measured recoverable-ceiling source for the successor campaign.
Non-GEMM work is eligible only when it is the direct epilogue or consumer of a
GEMM whose traffic or launch is removed.

## R1 mechanisms that remain closed

The previous campaign completed three bounded screens. They remain named
STOPs:

1. **Smaller-BM non-Stream-K down CuTe.** The incumbent exact 18-layer chain
   was 34.184--34.327 ms. Tested variants were 108.185--178.931 ms. Lower
   occupancy lost M-side weight reuse and/or tensor throughput.
2. **Global-memory phased GeGLU.** The incumbent exact chain was 61.754 ms;
   candidates were 70.702--88.486 ms. The phase boundary materialized
   20.3125 MiB/layer, and paired layouts reached only 20.98--22.21 TF/s
   against the incumbent 25.43 TF/s.
3. **BM8 full-MLP no-recompute.** The exact screen regressed
   96.229 -> 14513.460 ms. Eighty-two M owners amplified frozen weights to
   about 15.375 GiB/layer.

Legacy Stream-K on the exact 48-CTA, three-wave down grid, deterministic
split-K, hybrid-tail, tile-only Triton sweeps, plain packed-N32768, and the
three mechanisms above may not be replayed under a new label.

## G1 — preserve the large down tile and improve its mainloop

The current down default is `BM128/BN256/BK64/GM8/W8/S4`. The exact
`M=650,N=2048,K=16384` grid has 48 CTAs, exactly three waves on 16 SMs.
Unlike the rejected smaller-BM screen, keep `BM128/BN256` and attack work
inside each CTA:

- use a standard, non-Stream-K scheduler;
- freeze a tile-major/swizzled BF16 weight prepack outside timed actions;
- compare CUTLASS/CuTe, a bounded inline-PTX mainloop, and the current Triton
  implementation at the same logical tile;
- inspect stage depth, async-copy/barrier placement, ldmatrix/MMA issue
  structure, register pressure, shared memory, spills, and code-object target.

At about 22.9 TF/s today, the 30.922 ms/action admission bar requires roughly
25.1 TF/s. A same-box strict-BF16 peak probe reached about 29.1 TF/s, so the
target is physically plausible but not assumed. Two well-formed same-tile
variants below the bar evidence-close this direction.

## G2 — shared-memory BF16 seam for dual GeGLU

Do not repeat the global two-phase seam. For exact
`M=650,K=2048,N=16384`, test whether one CTA can:

1. compute the gate projection tile;
2. round the gate tile to BF16 in shared memory;
3. reuse accumulator registers for the up projection;
4. reload the BF16 gate tile, apply exact GeLU, multiply, and store.

This retains the required BF16 projection seam while avoiding the rejected
20.3125 MiB/layer global round trip. A frozen paired/interleaved weight layout
is allowed. The 56.921 ms/action admission bar requires about 27.6 TF/s,
between the incumbent 25.43 TF/s and the same-box 29.1 TF/s peak probe.
Resource feasibility, synchronization cost, and complete 18-layer time decide
the result; lower register count alone is not a win.

## G3 — fuse A-stage QKV projection with RoPE production

The repeated A stage has a shared `[50,1024]` input and projection widths
`Q=2048`, `K=256`, `V=256`. Screen one strict-BF16
`M=50,K=1024,N=2560` projection using a frozen `[Q|K|V]` prepack, explicit
BF16 projection seams, Q/K RoPE in the epilogue, and direct writes in the NHD
layout consumed by FlashInfer.

The archived q-only backend screen projected **0.593 ms/action** and the
accepted Nsight RoPE bucket is **1.056 ms/action**, for an optimistic
**1.649 ms/action** before accounting for K/V utilization and new epilogue
cost. Product wiring is admitted only after the exact ten-step chain repeats
at least **1.5 ms/action** faster. A q-only backend substitution is already
closed and is not this direction.

## G4 — TensorRT 10 strict-BF16 exact-block tactic

TensorRT 10.16.2.10 and `BuilderFlag.BF16` are locally available. A worker may
screen one fixed-shape L-MLP block or A projection block as an implementation
provider, provided it proves:

- every relevant layer/tensor uses BF16 and no FP16/TF32 fallback satisfies
  the benchmark;
- initialization, engine build, and frozen-weight preparation are excluded
  from action timing but reported;
- runtime integration is capture-safe and owns a literal default-OFF rollback.

A full port is ineligible until an exact chain shows at least 3.0 ms/action
for L or 1.5 ms/action for A.

## Profiling on this host

Fresh Nsight Systems is required only for a screen survivor, to confirm the
claimed full-action bucket falls without shifting time elsewhere. CUDA-event
exact-shape and exact-chain timing is the latency authority.

Nsight Compute performance counters are denied on the current host. Workers
must not stall or claim counter evidence they cannot collect. Use controlled
same-tile ablations plus `ptxas -v`, `cuobjdump --dump-resource-usage`,
`cuobjdump --dump-sass`, and `nvdisasm` to record:

- registers, shared memory, local memory and spills;
- BF16 MMA/HMMA, async/global/shared loads, barriers and dependency structure;
- generated `sm_87` code rather than PTX-only forward compatibility.

The box reports MAXN nvpmodel, `nvhost_podgov`, and a maximum GPU clock near
1300.5 MHz. Exact screens must sample GPU/EMC clocks, power and thermal state
read-only around each arm. No worker may use sudo or change power/governor
settings.

## Scientific and acceptance protocol

- Screen exact shape first, then the complete repeated chain, and wire only a
  survivor into the full candidate.
- Use same-process opposite-order A/B, at least ten warmups and thirty measured
  calls per arm, CUDA-event plus wall samples, and two fixed-layout
  determinism seeds.
- Run positive gate, negative control, smoke, guard, and independent supervisor
  verification. The unchanged `python -m enginetailor.models.pi05.gate 10` quality bar is
  authoritative.
- Frozen preprocessing must be product-owned; report setup time and storage.
  Every action still consumes fresh inputs and recomputes V, L, ten A steps,
  and output.
- Keep all candidates default OFF until verified. A default-ON incremental
  win requires at least 1% e2e or 1.5 ms same-process improvement.
- Record rejected variants and mechanisms. A candidate that misses its
  pre-registered ceiling may teach a reusable STOP; it must not silently
  mutate into an unbounded search.
