---
id: draft-only-quantized-shared-head
op: decode.speculative-draft
technique: draft-only-quantization
bottleneck: memory-bandwidth
hardware: applegpu_g17d (Apple M5 Ultra, 80-core GPU, 96 GB), MLX 0.32.4
regime: decode, B=1, greedy, DSpark MTP depth 2 with an exact verify; GPU-bound cycle (about 17 ms at e1k); the draft shares the target's BF16 lm_head (V 201,024 x H 2304, 926 MB) and a folded Markov head; e1k and e100k
verdict: CONDITIONAL
effect: draft lm_head one-buffer GPU time BF16 7 / 2 / 1 rows 1.045 / 0.963 / 0.969 ms (flat in rows), q8 g64 2 rows 0.608 ms, q4 g64 2 rows 0.388 ms (7 rows 0.690 ms, e100k probe); draft propose 2.18 -> 1.56 ms; production cycle e1k 17.18 -> 16.50 ms, e100k 22.65 -> 22.04 ms; paired q4 TPOT +3.15 % e1k/256 (5/5) and +4.54 % e100k/128, tokens identical; judge suite 332.59 -> 322.04 s
evidence: Independent native judge 332.59 to 322.04 s (−3.17%), per-cell TPOT −3.7 to −5.2%, 18/18 byte-identical texts, semantic and numerical checks passed. Raw measurements remain private.
source: Inkling-2-Mini on M5 Ultra, DSpark with a BF16 shared output head
transfer: applegpu_g17d/Muse Glimmer 2026-12-25 NOT APPLICABLE (head already Q4). A draft-only Q2 copy lost 6.62% in paired throughput.
date: 2026-11-25
model-scope: speculative decoders whose drafter reuses the target's large unquantized output head (DSpark-style or MTP heads with a shared lm_head); large vocabularies
preconditions: the verify is exact, so draft numerics only decide which proposals are accepted; the draft reads a large unquantized head once per call; the cycle is GPU-bound, so removed GPU work shortens it; memory for the draft-only copy (+0.29 GB here for the q4 lm_head and folded Markov head); tokens per cycle reported per cell at full length
failure-modes: forecasting a row cut from bytes per row when the BF16 kernel reads the weight once per call (the BF16 cut to 2 rows moved the cycle 17.18 -> 17.22 ms); quantizing the target's own head, which is a semantic change and not this lever; judging the variant on acceptance instead of paired cycle time; cutting rows before quantizing; assuming MLX's M = 2 call equals rows 0..1 of the M = 7 call (it did not in any probe)
---

## Mechanism

A drafter that ends in the target's output head pays one full read of that
head per draft call. Here that is a 926 MB BF16 matrix, read every cycle. With
an exact verify the draft's numerics only decide which proposals get accepted;
the emitted tokens come from the target. So a draft-only lower-precision copy
of the head cannot change outputs. Judge it on cycle time and report
acceptance. The target's head and the verify stay BF16.

Two kernel facts decide how to apply it:
- **The BF16 call is flat in rows.** It is one weight pass per call: 7 rows
  1.045 ms, 2 rows 0.963 ms, 1 row 0.969 ms. Running it on only the k rows the
  proposal chain reads saved nothing.
- **The quantized call scales with rows.** MLX's qmv re-reads the weights per
  row (q4: 7 rows 0.690 ms vs 2 rows 0.367 ms at e100k). So quantize first,
  then run only on the used rows.

The drafter's folded Markov head ([V, rank]) got the same treatment. Both
copies are built once at load.

## What to do

1. Inventory the draft's per-cycle weight bytes, including shared target
   tensors. A drafter's file size is not its cycle cost
   (`speculative-acceptance-beats-the-bandwidth-wall`).
2. Confirm the cycle is GPU-bound and the verify is exact.
3. Time the head per row count, one command buffer per eval, on real states.
   Check whether the kernel reads weights once per call or once per row.
4. Pre-register a paired TPOT protocol and a tie rule between bit widths. Here
   q8 gave +1.92 / +1.70 % and q4 +3.15 / +4.54 % (e1k / e100k); the tie rule
   (larger e1k median) picked q4.
5. Report tokens per cycle per judge cell. Here they moved -0.35..+1.38 %; a
   large drop would eat the saving.

## Where it does not hold

- Verification that is not exact (sampling, tolerance): draft numerics then
  reach the output.
- Drafters with their own small head, or small vocabularies: little to save.
- Draft parts that are launch-bound rather than byte-bound. Lowering the draft
  layers' precision saved little and moved acceptance
  (`draft-precision-acceptance-is-content-local`).
- Cycles where the draft's GPU work is hidden behind host work: removing it
  does not shorten the cycle.

## Transfer to an already quantized checkpoint

Check the loaded head's storage before allocating another copy. On Muse
Glimmer 1.5 the shared head was already affine Q4 group 64. A draft-only Q2
copy slowed all three pairs. See [the lower-bit comparison](sub4-draft-requantization-on-native-q4.md)
for the per-cycle cost and acceptance checks.

For the original Inkling-2 implementation, inspect
`Inkling2DSparkModel.prepare_draft_head` and `DSparkDraft.propose` in
`enginetailor/models/inkling2/vendor/mtp_draft.py` on main.
