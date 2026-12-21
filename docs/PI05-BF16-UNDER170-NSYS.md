# Pi05 strict-BF16 under-170 baseline and Nsight ledger

## Provenance

This ledger is the owner-side interpretation of the fresh node-level Nsight
Systems trace produced by the normal OMOE worker
`pi05-bf16-prepared-boundary-r3`.

- hardware: one Jetson AGX Orin, `sm_87`, GPU 0;
- workload: B=1, exactly three cameras, one `(1, 50, 32)` action chunk,
  exactly ten flow steps, fresh image/language/noise values every call;
- precision: BF16 weights and BF16 candidate outputs, quantization off;
- candidate source commit:
  `32b3286f5158cabbf4e7638bf668790205bc0613`;
- paired evidence:
  `runs/pi05-bf16-prepared-boundary-r3/evidence/paired-ab.log`;
- trace:
  `runs/pi05-bf16-prepared-boundary-r3/evidence/prepared-hot.nsys-rep`;
- SQLite export:
  `runs/pi05-bf16-prepared-boundary-r3/evidence/prepared-hot.sqlite`.

The trace contains three instrumented warmups and fifteen steady actions after
eight uninstrumented warmups. It has 216 graph launches, exactly V + L + ten A
replays for each of the 18 captured actions. There are zero D2H copies and zero
`cudaStreamSynchronize` calls in the hot path. The sole
`cudaDeviceSynchronize` closes the entire capture after all 18 actions.

Node-level graph tracing substantially perturbs host/API duration. Therefore
the same-process CUDA-event pair, not the Nsight NVTX wall range, is the
performance authority:

| arm | CUDA-event median | wall median |
|---|---:|---:|
| prepared boundary OFF | 204.571 ms | 204.878 ms |
| prepared boundary ON | **196.086 ms** | **196.405 ms** |
| delta | **-8.485 ms (-4.148%)** | -8.473 ms |

Both fixed-layout seeds are exact between cold/hot and OFF/ON in this
qualification. The positive gate passes at relative error `3.906e-3` against
the unchanged `8e-3` bar, and the negative control is convicted at `1.167`.

## GPU ledger

The graph IDs and execution counts make stage attribution unambiguous:

| stage | graph ID | kernels/action | kernel sum/action |
|---|---:|---:|---:|
| L | 5 | 235 | **111.736 ms** |
| A, ten replays | 8 | 2,210 | **55.454 ms** |
| V | 11 | 389 | **25.310 ms** |
| non-graph | n/a | 31 | **0.154 ms** |
| total | | 2,865 | **192.654 ms** |

The capture also contains 430 D2D copies/action totaling about **1.143 ms** and
27 memsets/action totaling about 0.015 ms. Thus kernel plus device-memory work
is already about **193.8 ms/action**. Relative to the unperturbed 196.086 ms
CUDA-event median, only about 2.3 ms remains outside this measured GPU work.

The `<170.0 ms` SLA is 26.086 ms below the accepted prepared-boundary result.
Even deleting all remaining launch/host residual and all D2D cannot meet it.
The campaign must recover substantial kernel arithmetic or producer-consumer
dataflow time.

### L stage

| bucket | count/action | time/action |
|---|---:|---:|
| strict-BF16 dual GeGLU front end | 18 | **61.921 ms** |
| compact-M650 direct-NT down projection | 18 | **33.922 ms** |
| compiled fused norm/projection bucket | 36 | 7.031 ms |
| FlashInfer L attention main | 18 | 3.578 ms |
| remaining L kernels | | about 5.284 ms |

The L MLP front/down pair alone is **95.843 ms/action**. Simple front-end
fusion, N=32768 gate/up packing, and the bounded fourteen-config M=650 down
retune have already been measured. A new L task must introduce a distinct
backend or dataflow mechanism, such as BF16 library-source fusion, a proven
prepacked layout, or a multi-phase/persistent MLP schedule. A conventional CTA
that merely tries to retain the entire `650x16384` GeGLU intermediate is not a
credible route.

### A stage

| bucket | count/action | time/action |
|---|---:|---:|
| A dual-GeGLU | 180 | **20.312 ms** |
| cuBLAS BF16 GEMM buckets | 900 | **25.284 ms** |
| FlashInfer attention main + merge | 360 | **6.620 ms** |
| residual/AdaRMS seam | 360 | 1.959 ms |
| RoPE | 360 | 1.056 ms |
| remaining A kernels | | about 0.223 ms |

A is repeated ten times, so a small per-layer fixed-shape improvement can
accumulate. Credible new mechanisms include a fixed-Q=50/KV=700 GQA kernel
that removes the separate merge state, producer-to-KV direct writes, and a
multi-phase/persistent MLP schedule. The already tested A `nosplit` switch and
ordinary dual-GeGLU tile sweep are not new directions.

### V stage

| bucket | time/action |
|---|---:|
| main BF16 GEMM bucket | 10.602 ms |
| compiled addmm/projection bucket | 7.443 ms |
| attention and layout | 3.241 ms |
| GELU | 1.296 ms |
| norms | about 2.125 ms |
| remaining V kernels | about 0.603 ms |

V is a secondary once-per-action target. It should enter only after a
microbenchmark or source-level ceiling shows at least about 2 ms of end-to-end
headroom.

## Decision filters for the under-170 campaign

1. Do not optimize from 311 ms, 204 ms, or the prepared-boundary OFF arm.
   The cumulative strict-BF16 tip begins at the independently verified and
   merged prepared-boundary ON result near 196 ms.
2. Do not blindly retry whole-call graph or flat L-to-ten-A capture. The host
   residual is too small, the prior flat path failed stable-output acceptance,
   and graph coarsening has already shown regressions in the analogous OMOE
   ladder.
3. Prefer screen-first tasks. A worker should prove a real-shape kernel/dataflow
   ceiling before wiring a full product backend.
4. An arithmetic megakernel is a mechanism, not a launch-count objective. It
   must reduce measured device work while preserving BF16 projection
   boundaries or otherwise pass the unchanged gate.
5. Keep all accepted paths independently switchable. Every implementation
   needs a literal default-OFF rollback until paired evidence and supervisor
   verification promote it.
6. Treat D2D removal as an additive tail only. Its measured total is about
   1.143 ms/action and cannot lead the campaign.

