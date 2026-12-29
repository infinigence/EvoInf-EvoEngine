"""Short greedy decode on the 52-layer Muse Glimmer 1.5 30B text tower.

The model uses affine Q4 group 64 weights and BF16 compute. Each group of
four layers has three sliding attention layers and one full attention layer.
The reference and candidate use the same chat template and fresh KV state.
"""

from __future__ import annotations

import pathlib
from typing import NamedTuple

from . import workload as op_workload

# Identity of the released bytes is the same tuple as the op-level target; the
# pin and the resolver live with the op workload so there is one definition.
MODEL_DIR_NAME = op_workload.MODEL_DIR_NAME
PRECISION = op_workload.PRECISION

DECODE_TOKENS = 32
LAYERS = 52


class Case(NamedTuple):
    """One frozen decode case: a chat prompt and how many tokens to decode."""

    name: str
    user: str
    decode_tokens: int


# The frozen case set. One short-context case is declared supported now. The
# long-context cells are *declared deferred with a measured reason*, not hidden:
# this box pays 471.8 ms of prefill for a 16-token prompt, so a 1k-32k input grid
# would cost minutes per arm per round and is out of scope for the decode-body
# metric this target registers. A later stage may add cells with their own
# prefill budget.
CASES: tuple[Case, ...] = (
    Case("short-chat", "Write a haiku about the sea.", DECODE_TOKENS),
)

DEFERRED_CASES: tuple[dict[str, str], ...] = (
    {
        "name": "long-context (1k-32k prompt)",
        "reason": "prefill of a 16-token prompt costs 471.8 ms on this box; the "
                  "decode-body metric does not need it, and a full input grid "
                  "would dominate the wall clock",
    },
    {
        "name": "vision-tower and multimodal inputs",
        "reason": "different per-module quantization layout (8-bit group_size=32 "
                  "overrides) and a separate owner boundary",
    },
    {
        "name": "batched / speculative decoding",
        "reason": "this tuple is B=1 greedy only; batched decode is not "
                  "bit-reproducible and needs its own protocol",
    },
)

# Measured calibration, re-measured by the calibration task that opens the
# campaign (the bars below are the frozen author's statement of intent, and the
# calibration task is what turns them into evidence):
#   * the lossless lane requires an *exact* greedy token match against the
#     untouched reference arm, because both arms run the same weights through
#     the same upstream path and greedy decode of a fixed prompt is
#     deterministic. A candidate that changes numerics belongs to an opt-in
#     lane with its own protocol, not to this one.
#   * the negative control corrupts the candidate's KV cache state after prefill
#     (protected code). Its token agreement must fall below the bar; the
#     conviction margin is recorded by the calibration task and pinned here.
AGREEMENT_MIN = 1.0
CONTROL_AGREEMENT_MAX = 0.95
# Measured at bring-up on 2026-12-23: the corrupted arm agreed on 0.750 of the
# tokens, the untouched arms on 1.000, and repeated reference traversals on
# 1.000 (no nondeterminism seen). The bar sits between the two, closer to the
# faithful band, because a lossless-lane candidate has no legitimate reason to
# differ at all.
CONTROL_MEASURED_AGREEMENT = 0.750
REFERENCE_AGREEMENT = 1.000
# Reference level for the timing metric, measured before the target existed
# (MLX 0.32.5 and mlx-lm 0.32.2).
REFERENCE_MS_PER_TOKEN = 17.318

# Timing protocol read by the gate; the calibration task re-measures its floor.
MEASUREMENT_FLOOR_PCT = 0.31  # worst paired spread seen in the A/A twin at bring-up

# Positive control: a known device op is injected into the candidate arm once per
# token, and the reported paired delta must match what that costs *in context*.
#
# The op's isolated cost and its in-context cost are not the same thing, and that
# gap became the most useful number this instrument produced. Measured
# (4 rounds x 32 tokens, MLX 0.32.5):
#
#   reference loop                        17.475 ms per token
#   + 2048x2048 bf16 matmul per token     18.910 ms  (delta 1.436 ms/token = 8.22%)
#   the same op alone, keep-warm timed     0.357 ms  (so the delta is 4.02x the work it waits for)
#   the same op once per round, drained     no measurable delta
#
# A host sync inside this loop therefore drains the overlap the upstream loop's
# pipelining buys, and that overlap is worth >= 1 ms per token. A candidate that
# adds a sync per token loses more than it can gain; one that only merges host
# submission cannot move the metric at all (a 0.5 ms/token host sleep was
# absorbed entirely: +0.183% observed against +2.889% expected). What is left to
# win is device-side: the gap between the loop's 905 GB/s and the 983 GB/s
# marginal-bandwidth figure.
POSITIVE_CONTROL_MATMUL_DIM = 2048
POSITIVE_CONTROL_IN_CONTEXT_MS = 1.436  # per token, measured as above
POSITIVE_BAND_REL = 0.25

# Prefill is reported and guarded, not scored: a decode win that doubles prefill
# is not a win for this tuple.
PREFILL_REGRESSION_MAX_PCT = 5.0

# Measurement protocol, mirroring the op-level gate: short reads read low after a
# host sync on this box, so a keep-warm matmul precedes every timed round and the
# arms are interleaved with alternating order
# (recipe: memory-only-bandwidth-anchor-reads-low-after-pstate-droop).
KEEP_WARM_DIM = 4096
TIMING_ROUNDS = 6
WARMUP_ROUNDS = 2

# ENABLE / STOP bars. The objective and every task spec quote these; the gate
# itself only measures and judges faithfulness.
ENABLE_DELTA_PCT = -5.0
STOP_FLOOR_PCT = 1.5


def checkpoint_dir() -> pathlib.Path:
    return op_workload.checkpoint_dir()


def checkpoint_pin(directory: pathlib.Path) -> dict:
    return op_workload.checkpoint_pin(directory)


def token_agreement(actual: tuple[int, ...], reference: tuple[int, ...]) -> float:
    """Fraction of positions where two greedy token sequences agree.

    A sequence that stops short or runs long is scored over the longer width,
    so a truncated or runaway candidate cannot reach 1.0 by ending early.
    """
    if not reference:
        return 0.0
    width = max(len(actual), len(reference))
    matches = sum(
        1
        for index in range(width)
        if index < len(actual) and index < len(reference) and actual[index] == reference[index]
    )
    return matches / width


def prompt_tokens(tokenizer, case: Case) -> list[int]:
    """The one prompt construction the gate and every arm share."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": case.user}], add_generation_prompt=True
    )
