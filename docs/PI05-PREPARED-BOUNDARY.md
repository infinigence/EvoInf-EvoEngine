# Pi05 certified prepared-layout boundary

Date: 2026-07-29  
Target: Pi05 libero base, Jetson AGX Orin sm_87, B=1, three cameras, fixed
M=650 prefix, 50x32 action chunk, ten flow steps, strict BF16.

## Verdict

**WIN / task default ON.**  Set `ENGINETAILOR_PI05_PREPARED_BOUNDARY=1` for the
qualified fixed-layout path.  `ENGINETAILOR_PI05_PREPARED_BOUNDARY=0` is a literal
rollback to the exact dynamic helpers.

The same-process opposite-order benchmark measured:

| arm | CUDA-event median | range | wall median | range |
|---|---:|---:|---:|---:|
| dynamic OFF | 204.141 ms | 200.606--212.256 | 204.404 ms | 200.806--212.543 |
| prepared ON | 199.044 ms | 195.369--202.061 | 199.246 ms | 195.567--202.250 |

The candidate reclaimed 5.097 ms / 2.50% and cleared the task's absolute
`<200.0 ms` SLA.  No outliers were removed.  ON/OFF outputs were bit-exact on
two value seeds under the same admitted M=650 layout.

The exact configured gate passed at 3.906e-3 relative error (bar 8e-3), finite
shape `(1, 50, 32)`.  The negative control correctly convicted skip-L at
relative error 1.167.

## Certificate and fallback

The first eligible call executes the existing dynamic camera pruning, prefix
compaction, and orchestration cache.  It retains their exact view indices,
valid indices, additive masks, positions, denoise masks/RoPE, and conditioning
table.

Only layout metadata is reusable.  Camera-mask tensors and the language
validity mask are held by strong reference and checked on the hot path by:

- Python identity and CUDA storage pointer;
- shape, stride, dtype, layout, and device;
- PyTorch mutation version;
- a target capability token covering B=1, three views, ten steps, compact/skip
  and orchestration enablement, strict BF16, compiled V, sm_87, and full outer
  graph OFF.

The retained tensors have equivalent identity/pointer/version guards.  Any
shape, replacement, mutation, version, artifact, or capability miss executes
the existing exact dynamic path and can admit a new certificate only if the
result is again `(keep_views=(0,1), M=650)`.  Inference tensors without readable
version counters never certify.

Fresh image tensors, language-token tensors, and noise are explicitly allowed:
their layout contracts are checked, but their identity and contents are not
cached.  Every call still executes compiled V, compiled L, fresh KV writes,
all ten manual FlashInfer A replays, and fresh output.

## Trace proof

Nsight Systems 2025.6.3 captured eight pre-instrument warmups, then three
instrumented warmups plus fifteen steady calls using node-level CUDA graph
tracing.  Across all 18 captured calls:

- Device-to-Host copies: **0**;
- `cudaStreamSynchronize`: **0**;
- one `cudaDeviceSynchronize`, outside every action, closed the complete trace;
- 216 graph launches = 12/action (V + L + ten A), unchanged;
- D2D: 7,740 copies = 430/action (fresh values/KV/output still flow).

The runtime certificate reported one admission, 25 completed hot calls, and
zero late fallback.  The trace SHA256 is
`350aca47f959edecba001fc9b5e902a3ae50c488455a7cc3a17e21ed5624ce16`.

## Reproduction

Use the task contract environment and leased GPU 0:

```bash
python scratch/ab_pi05_prepared_boundary.py \
  --warmup 10 --repeats 30 --require-ms 200
```

For the trace, run `scratch/nsys_pi05_prepared_boundary.py` under Nsight
Systems with CUDA/NVTX/OS runtime tracing, node-level CUDA graph tracing, and
`--capture-range=cudaProfilerApi --capture-range-end=stop`.
