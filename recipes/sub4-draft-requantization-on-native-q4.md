---
id: sub4-draft-requantization-on-native-q4
op: decode.speculative-draft
technique: draft-only-quantization
bottleneck: memory-bandwidth
hardware: applegpu_g17d (Apple M5 Ultra, Metal, MLX affine Q4 group 64)
regime: decode, B=1 greedy DFlash-2, K=8, 128 output tokens on a short text prompt
verdict: ANTI
effect: Draft blocks Q4 to Q3 reduced throughput from 101.92 to 96.19 tok/s (5/5 pairs slower). A separate draft-only Q2 head reduced it from 102.09 to 95.33 tok/s (3/3 slower).
evidence: Private paired measurements on Muse Glimmer 1.5 30B. Ordinary ID check and controls passed. Neither change met the paired gain rule. No independent throughput win.
source: Native Metal draft blocks and a shared affine Q4 output head
date: 2026-12-25
preconditions: both the draft blocks and the shared output head are already Q4, the target weights and verifier stay fixed, the backend dispatches a different path below four bits
failure-modes: inferring latency from packed bytes alone, changing the target head, comparing different accepted lengths without reporting cycle counts
---

# Check the stored precision before copying draft weights

The [draft-only head optimization](draft-only-quantized-shared-head.md)
starts with a large unquantized weight. When the checkpoint already ships a
Q4 head, that saving has already been realized. Requantizing the copy can
increase time per proposal and lower the number accepted per cycle.

In a separate 129-token diagnostic, the Q4 draft took 6.02 ms per cycle
and averaged 2.88 accepted proposals. Q3 blocks took 8.91 ms and averaged
2.66. The draft-only Q2 head took 8.92 ms and also averaged 2.66. Both
changes increased the cycle count from 33 to 35. These timings include
the draft path and do not isolate an individual kernel.

Start with the checkpoint's actual group size, scale type and weight layout.
Time the unchanged draft on representative states. Change either the head
or the blocks, keep the verifier fixed and repeat. If the draft costs more
and accepts fewer tokens, a lower storage size alone cannot justify it on
this workload.

Revisit when the source head is wider, a different kernel is available, or
memory capacity is the objective. Recheck the real outputs, the complete
cycle including verification and rollback, and paired request latency.
