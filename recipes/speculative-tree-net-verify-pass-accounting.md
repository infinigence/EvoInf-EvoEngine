---
id: speculative-tree-net-verify-pass-accounting
op: decode.speculative-verification
technique: scheduling
bottleneck: acceptance-rate
hardware: applegpu_g17d (Apple M5 Ultra, Metal, MLX affine Q4 group 64)
regime: decode, B=1 greedy DFlash-2 tree, K=8, 5 input tokens, 128 outputs with EOS ignored
verdict: CONDITIONAL
effect: A branch policy reduced cold target calls from 23 to 22 and verified rows from 364 to 348. Warm throughput rose from 184.74 to 192.83 tok/s in separate gate runs. Five paired runs had a median gain of 4.47%.
evidence: Private Muse Glimmer 1.5 30B measurements. Independent speed gate 192.80 tok/s, FAIL against strictly above 200. No deployment or general speedup established.
source: Native Metal text decode with a bounded proposal tree and target verification
date: 2026-12-28
preconditions: several paths share one verification call, accepted prefixes affect later proposals, a fixed output budget allows comparison at equal progress
failure-modes: counting extra hits twice, overlooking tail calls or more expensive verification, extrapolating from one prompt
---

# Count verification calls through the end of the request

A longer accepted branch changes the next anchor. An extra hit can simply
move a token from the next call into this one. On one trace, reusing a
sibling continuation gained two tokens and the next call emitted two fewer.
Both schedules reached the same output position in two calls. Combining
that local gain with another branch policy would double-count work.

1. Fix the prompt, stopping rule, output budget and cache reset. Trace each
   call's start position, actual rows, accepted path, correction token and
   end position. Count padding and rejected rows as executed work.
2. Align the two traces by emitted prefix. At the first common boundary,
   check whether either schedule actually saved a call. When the output
   changes, compare quality and total work separately.
3. Compare complete requests. Record draft, verification, path selection,
   KV commit and rollback times. Fewer passes can still lose if the tree
   makes each pass more expensive.
4. Time uninstrumented runs in alternating order. Here the warm metric
   covered 127 tokens after prefill and the first output. The call counts
   came from separate cold traces.

Check different kinds of prompts before selecting the policy. In the same
study one code task went from 30 to 28 calls while another went from 37 to
51. If the extra hits disappear at the next boundary and call cost stays
flat, move on to a different proposal rule or a cheaper verification pass.

See [marginal row cost](mtp-depth-priced-by-marginal-verify-row.md) when
the change also alters verification width.
