# Pi05 strict-BF16 sm_87 kernel deep-dive

## Purpose and accepted anchor

This is the owner-side preflight for a new OMOE manager/worker campaign.  It
does not promote a candidate and does not replace the acceptance gate.

- target: Pi05 / `pi05_libero_base`, one Jetson AGX Orin `sm_87`, GPU 0;
- workload: B=1, exactly three cameras, `(1, 50, 32)`, exactly ten flow steps,
  with fresh image, language, and noise values on every timed call;
- precision: BF16 weights and BF16 candidate outputs, all quantization OFF;
- accepted merged denominator: commit
  `7a46228f4eb5b4626095010f3d16c49f93b78709`, **196.086 ms** CUDA-event
  median;
- target: **<170.0 ms**, leaving a **26.086 ms** gap.

The fresh 193--198 ms unchanged-tip arms in later STOP runs are session noise,
not new merged denominators.  The prepared-boundary OFF arm near 204 ms and
the old 311 ms route are provenance/rollback only.

The authoritative attribution remains
`docs/PI05-BF16-UNDER170-NSYS.md`: **192.654 ms/action** of kernels plus about
**1.143 ms/action** of D2D, leaving only about 2.3 ms outside measured device
work.  Reaching 170 ms therefore requires arithmetic or producer-consumer
dataflow changes rather than launch-only cleanup.

## What the previous CUTLASS result did and did not close

`runs/pi05-bf16-l-mlp-fullchain/RESULT.md` tested a precise scheduling
hypothesis for the L down projection:

- exact chain: 18 layers, `M=650`, down GEMM `N=2048, K=16384`;
- implementation family: CUTLASS 4.5
  `GemmUniversalStreamkWithBroadcast`;
- bounded matrix: BM64/BM128 and `avail_sms={device,8,12,16}`,
  `split_k_slices=1`;
- generated `sm_87` SASS was real and spill-free: BM64 used 160 registers and
  81,920 B shared memory; BM128 used 254 registers and 98,304 B shared memory;
- best exact-chain result regressed **96.856 -> 126.143 ms**, or
  **+29.287 ms/action**.

The mechanistic falsifier was conclusive for legacy Stream-K scheduling: the
incumbent down grid has exactly 48 CTAs on 16 SMs, hence exactly three waves
and no tail for Stream-K to redistribute.  Scheduler overhead loses.

That result does **not** close:

1. a non-Stream-K, shape-specialized CUDA or CUTLASS/CuTe kernel that improves
   per-CTA tensor-core issue and memory staging;
2. a frozen-weight blocked/interleaved layout prepared outside the timed
   action and consumed directly by such a kernel;
3. a low-register dual-GeGLU kernel with a different accumulator/dataflow
   schedule;
4. PTX/SASS-guided changes justified by measured issue, dependency, memory, or
   barrier stalls.

It does close repeating BM/BN/BK-only Triton sweeps, legacy Stream-K,
deterministic split-K, and claims based on a partial-wave tail.

## Current dominant kernels

From the accepted prepared-boundary trace:

| kernel bucket | calls/action | time/action | per call | launch resources |
|---|---:|---:|---:|---|
| L dual-GeGLU | 18 | **61.921 ms** | 3.440 ms | grid 1408, block 128, 246 registers/thread, 81,920 B dynamic shared |
| L direct-NT down | 18 | **33.922 ms** | 1.885 ms | grid 48, block 256, 255 registers/thread, 147,456 B dynamic shared |

Together they consume **95.843 ms/action**, 48.9% of the accepted end-to-end
latency.  Their high register and shared-memory footprints make one CTA/SM
behavior and instruction-pipeline efficiency plausible questions, but those
are hypotheses to measure, not assumed causes.

The current Triton down default is
`BM128/BN256/BK64/GM8/W8/S4`.  The fourteen-config direct-NT retune, split-K,
hybrid-tail, pretranspose, legacy CUTLASS NT, and Stream-K families are already
recorded in `docs/PI05-BF16-DOWN650-TUNING.md`; a new task must use a distinct
mechanism.

The current dual-GeGLU kernel holds two FP32 accumulator tiles concurrently,
rounds both GEMM results to BF16 at the required projection seams, evaluates
the tanh GeLU, multiplies, and writes one BF16 `650x16384` intermediate.  Its
ordinary Triton tile portfolio and plain packed-`N=32768` route are already
settled.

## Open, falsifiable directions

The manager owns ranking and may create better evidence-backed directions.
The following are open mechanisms, not a prescribed implementation order.

### D1 — shape-specialized L down pipeline

Screen a non-Stream-K CUDA/CUTLASS-CuTe kernel for exact
`M=650,N=2048,K=16384` that attacks per-CTA throughput:

- explicitly staged `cp.async` global-to-shared pipeline;
- direct
  `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`/equivalent
  tensor-core mainloop;
- frozen-weight blocked/interleaved prepack, with preparation excluded from
  warm action timing but initialization cost and storage reported;
- a measured raster/grouping strategy only if it changes reuse, not merely
  CTA order.

The 48-CTA exact-three-wave topology is fixed evidence.  A valid hypothesis
must improve a full wave's throughput; it must not cite tail redistribution.
The first admission target is at least **3.0 ms/action** projected saving:
down-chain time at or below **30.922 ms**, equivalently at most
**1.718 ms/layer** (about 1.097x over the traced incumbent).

### D2 — resource-reduced L dual-GeGLU pipeline

Screen a CUDA/CUTLASS-CuTe or materially different Triton implementation for
exact `M=650,K=2048,N=16384`.  Candidate mechanisms include:

- a phased accumulator schedule that rounds one projection tile to BF16
  shared memory before reusing registers for the second accumulator, trading
  measured shared traffic for lower register pressure;
- a paired gate/up MMA pipeline with a frozen interleaved weight layout;
- different producer/consumer warp roles or staging depth when supported on
  `sm_87`.

The BF16-round-before-tanh seam must be retained unless the unchanged
end-to-end gate proves an alternative order acceptable.  Merely fusing the
activation again is not new.  The first admission target is at least
**5.0 ms/action** projected saving: dual-GeGLU chain at or below
**56.921 ms**, about 1.088x over the trace.

### D3 — full L-MLP multi-phase dataflow

The BF16 GeGLU intermediate is about 20.3125 MiB per layer.  A proposal may
remove or change this materialization only when it includes an arithmetic and
traffic model.  It must not recompute gate/up for every down-N tile, and it
must not call fewer graph launches a device-time win.  A conventional
one-CTA whole MLP cannot retain the full intermediate on `sm_87`; a credible
proposal therefore needs a real multi-phase/cooperative/persistent mechanism
and a capture-safe rollback.

This direction should not lead unless its exact-shape screen demonstrates at
least 3 ms/action of recoverable device time beyond launch removal.

## Profiling and code-generation protocol

Use the tools for different questions:

1. **Nsight Systems** attributes the full warm action and confirms that a
   candidate reduced the claimed kernel bucket rather than shifting work.
2. **Nsight Compute** (when collection is supported) measures tensor-pipe
   utilization and issue/dependency, memory, shared-memory, and barrier stalls
   on a small exact-shape replay.  Collect only a bounded kernel/range so
   profiler perturbation does not become the performance metric.
3. `ptxas -v`, `cuobjdump --dump-resource-usage`, and
   `cuobjdump --dump-sass`/`nvdisasm` record registers, shared memory,
   stack/local/spills, architecture code, HMMA/MMA, load/store, async-copy,
   dependency, and barrier instruction structure.

Do not optimize instruction counts in isolation.  Every PTX/SASS change needs
a predicted bottleneck, an exact-shape CUDA-event result, and then a complete
18-layer chain result.  Nsight wall duration is not an acceptance number.

The local host currently exposes Nsight Systems 2025.6.3, Nsight Compute
2026.1.1, CUDA 13.2 `nvcc`, `cuobjdump`, and `nvdisasm`.  CUTLASS source is
available read-only from a pinned external checkout on the campaign host;
campaign code must vendor or pin any edited subset inside this repository and
must not mutate stock packages or external repositories.

## Accuracy, product, and stop gates

- Strict BF16 only; FP16, FP8, INT8, quantization, fewer cameras, fewer flow
  steps, and stale input/cache reuse are forbidden.
- Frozen-weight preprocessing is allowed only when the product owns it,
  initialization/storage are reported, and every action still consumes fresh
  inputs and recomputes V, L, ten A steps, and output.
- New implementations remain default OFF with a literal rollback until
  independently verified.
- Screen exact shape first; then measure the complete 18-layer chain; only a
  survivor is wired into the full candidate.
- Full-candidate evidence uses same-process opposite-order A/B, at least ten
  warmups and thirty measured calls per arm, CUDA-event and wall samples,
  two fixed-layout determinism seeds, positive gate, negative control, smoke,
  and guard.
- The unchanged `python -m enginetailor.models.pi05.gate 10` quality bar remains
  authoritative.
- Stop an implementation family when its measured ceiling is below the
  admission bar or two well-formed variants falsify the same mechanism.
  Preserve PTX/SASS and timing evidence so a tile rename cannot replay it.

