---
id: speculative-draft-pending-kv-position-alignment
op: kv-cache
technique: position-alignment
bottleneck: acceptance-rate
hardware: applegpu_g17d (Apple M5 Ultra, Metal, MLX affine Q4 group 64)
regime: decode, B=1 greedy DFlash-2, K=8, variable pending lengths 1 to 8, no sliding-window eviction
verdict: CONDITIONAL
effect: Changing the draft offset alone reduced target calls from 33 to 28 on one short prompt. Worker medians rose from 102.49 to 120.06 tok/s. Five paired comparisons gave a median gain of 17.81%.
evidence: Private Muse Glimmer 1.5 30B study. Independent speed gate 120.98 tok/s, FAIL against strictly above 200. Supplemental text and aligned prediction differences persisted.
source: Native Metal draft attention consuming pending target hidden states
date: 2026-12-26
preconditions: target cursor advances before the drafter appends pending rows, keys keep their RoPE positions, pending length varies between cycles
failure-modes: counting pending rows twice, treating physical cache length as an absolute position after eviction, checking final IDs alone
---

# Give pending keys their original positions

Let P be the absolute position of the next key before the append, S the
number of pending target rows and C the cursor after those rows have been
counted. For C = P + S, rotate incoming keys starting at P and the draft
block queries and temporary keys starting at C. Use checked subtraction
when deriving P from C. Advance the stored cache only for committed rows.

Starting the incoming keys at C shifts this chunk by S. A query in chunk i
then sees a key from chunk j at a relative distance displaced by Sᵢ − Sⱼ.
Within one chunk the shift cancels. Variable acceptance exposes the error
across chunks. With pending lengths five and then three, the first query of
the second block sees the first key at distance six instead of eight.

Trace two unequal appends after partial acceptance. Compare positions
against the sequential reference, then replay the same prefix and compare
logits, proposals and accepted lengths. Include a short final block and a
rollback. In the recorded reconstruction the displacement ranged from −7
to +7 even though the resulting 128 IDs matched on this input.

The corrected schedule needed fewer passes. Inclusive time per verification
call actually rose from 32.00 to 33.39 ms in separate diagnostics. Measure
whole requests and review full answers on several prompts. If the cursor
already refers to the pre-append position, subtracting S would introduce a
new error. Track absolute positions explicitly when keys can be evicted.
