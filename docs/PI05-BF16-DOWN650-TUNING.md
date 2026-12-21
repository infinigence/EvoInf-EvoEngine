# Pi05 compact-L BF16 down tuning

Scope: Jetson Orin `sm_87`, strict BF16/no-fast, fixed
`M=650, K=16384, N=2048`, 18 Gemma-2B L-stage `down_proj` sites.
`ENGINETAILOR_PI05_DOWN_CONFIG` remains unset by default; nothing in this work changes
the product launch unless an explicit fixed config is supplied.

## Headroom and stop bar

The current nsys attribution supplied for the compact final arm is
**33.804 ms/action** across 18 sites, or **1.878 ms/site**. Recovering
3.000 ms/action requires the candidate kernel to retain at most
`30.804 / 33.804 = 91.125%` of the current time: at least **1.0974x** per-site
speedup and about **1.711 ms/site**.

The existing default is `BM128/BN256/BK64/GM8/W8/S4`. At M=650 it pads the row
dimension to 768. This gives a useful pre-measurement boundary:

| BM | padded M | ideal saving if only padded MMA changed | 33.804-ms projection |
|---:|---:|---:|---:|
| 128 | 768 | 0% | 0 ms |
| 64 | 704 | 8.33% | 2.817 ms |
| 32 | 672 | 12.50% | 4.226 ms |

Therefore BM64 cannot reach the 3-ms target from row-padding removal alone; it
also needs better tile/pipeline efficiency. BM32 is the only family whose
padding-only ceiling crosses the target, but it raises the `BN256` grid from 48
to 168 CTAs (three exact waves to 10.5 waves on a 16-SM Orin), so measurement
must decide whether its smaller accumulator tile repays the extra scheduling
and loop overhead.

Historical same-hardware evidence is already hostile to a large gain:

- At the prior M=968 shape, the product direct-NT Triton kernel measured
  2.74 ms / 23.7 TFLOP/s, faster than pretransposed cuBLAS NN at 3.44 ms and at
  the same practical BF16 ceiling as the 24–27 TFLOP/s gate/up GEMMs.
- The historical atomic split-K control was 252 ms and is closed.
- Default-OFF deterministic split-K, hybrid-tail, pretransposed NN, CUTLASS NT,
  and CUTLASS Stream-K probes exist on their own branches. Their build/offline
  evidence does not establish an M=650 board win; none is product-wired.

This leaves the bounded 14-config direct-NT matrix as the cheapest remaining
exact-shape question. A board result below 3 ms/action closes fixed single-kernel
retuning; it does not justify escalating to an unmeasured multi-kernel backend.

## Driver-free sm87 compile audit

Triton 3.6 compiled the product default plus all 14 candidates to sm87 cubins
with `CUDA_VISIBLE_DEVICES=""`; no device query, tensor allocation, or launch
was used. Selected resource results:

| config family | dynamic shared | registers/thread | stack/thread | audit |
|---|---:|---:|---:|---|
| default BM128/BN256/BK64/W8/S4 | 64 KiB | 255 | 0 B | one-CTA/SM pressure control |
| BM64/BN256/BK64/W8/S2–3 | 32 KiB | 183 | 0 B | viable BM64 lead |
| BM128/BN128/BK64/W8/S3 | 32 KiB | 176 | 0 B | viable smaller-N control |
| **BM32/BN256/BK64/W8/S3** | **16 KiB** | **109** | **0 B** | primary >=3-ms frontier |
| **BM32/BN128/BK64/W4/S3** | **8 KiB** | **96** | **0 B** | occupancy frontier |
| BM64/BN128/BK128/W4/S2 | 18 KiB | 40 | 4480 B | stack-spill negative control |
| BM32/BN128/BK128/W4/S3 | 10 KiB | 40 | 2688 B | stack-spill negative control |

`GM4` vs `GM8` and S2 vs S3 produced identical cubin resource summaries for
the corresponding BM64/BN256/BK64 body; they remain scheduling controls, not
claims of a distinct math path. The offline audit neither proves nor fabricates
performance, but it shows the only padding-qualified BM32 families compile
without spills and are therefore legitimate board candidates.

## Strict measurement ladder

1. Inspect or offline-compile without a GPU:

   ```bash
   PYTHONPATH=. python scratch/microbench_pi05_bf16_down_m650.py --list-configs
   PYTHONPATH=. /path/to/triton-python \
     scratch/microbench_pi05_bf16_down_m650.py --offline-compile
   ```

2. Under the manager sm_87 lease, run the per-config
   `A1(default) -> B(config) -> A2(default)` CUDA-event sweep. Every arm is BF16
   output with FP32 accumulation and must pass an FP32 oracle at max-relative
   error `<=8e-3`. Exit 0 requires a projected **>=3.0 ms/action**; exit 3 is
   STOP.

   ```bash
   PYTHONPATH=. python scratch/microbench_pi05_bf16_down_m650.py
   ```

3. Only for a micro winner, run the one-load full product bracket. It pins
   compact L dual-GeGLU, A dual-GeGLU
   `bm64_bn128_bk32_w8_s3`, A `resid_adarms`, strict outer-L graph, ten flow
   steps, quant off, and the eager oracle. A1/B/A2 must build distinct
   compiled-L/FlashInfer/A-graph/outer-graph objects; the decoded 20-field
   signature may differ only at `("down_config", ...)`. Exit 0 requires
   **>=3.0 ms CUDA-event saving**.

   ```bash
   PYTHONPATH=. python scratch/ab_pi05_bf16_down_config.py \
     --config <micro-winner> --warmup 10 --reps 30
   ```

4. A full-pair winner still requires the unchanged acceptance gate:

   ```bash
   ENGINETAILOR_PI05_DOWN_CONFIG=<micro-winner> python -m enginetailor.models.pi05.gate
   ```

The config cache key is part of product correctness, not benchmark decoration:
without it, changing the environment in one process can replay the old
compiled-L outer CUDA graph under a new candidate label.
