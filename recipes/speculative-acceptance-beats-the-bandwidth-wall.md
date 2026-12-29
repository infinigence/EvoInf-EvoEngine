---
id: speculative-acceptance-beats-the-bandwidth-wall
op: decode.speculative-verification
technique: speculative-decoding
bottleneck: memory-bandwidth
hardware: applegpu_g16p (Apple M4, 16 GiB unified, MLX 0.31.2, Metal)
regime: Batch-one greedy decode with a short proposal block
verdict: CONDITIONAL
effect: A three-proposal case reduced decode time from 52.52 to 33.01 ms per token.
evidence: Archived 2026-11-09 observation; recheck on the target as described below.
source: EngineTailor recipe archive, speculative-acceptance-beats-the-bandwidth-wall
date: 2026-11-09
preconditions: target weight reads dominate greedy decode, accepted tokens amortize draft and verification work, the request has enough remaining tokens
transfer: applegpu_g17d/Muse Glimmer 2026-12-24 HELD on oMLX 0.8.8 (independent TPOT 19.055 to 7.244 ms under the three-probe check)
---

# Batch-one greedy decode with a short proposal block

Use accepted tokens per weight read to choose a verification width.

Measure drafting, verification and rollback together. Compare time per
emitted token and full request latency. If a wider block adds more cycle
time than its relative gain in emitted tokens, keep the narrower block.

## Transfer to oMLX on M5 Ultra

Muse Glimmer 1.5 30B with DFlash-2, block size eight and adaptive verification
emitted four tokens per cycle on a short batch-one request. Independent
server measurements reduced median time per output token from 19.055 to
7.244 ms across 12 alternating pairs. All three factual spans matched and
the negative control failed as intended. The gate measured only the first
probe for timing. This was an optional configuration on oMLX 0.8.8.

Recheck complete answers on the intended prompts. A factual span can
survive a change in meaning elsewhere in the answer. For a tree, also
[count net verification passes](speculative-tree-net-verify-pass-accounting.md).
