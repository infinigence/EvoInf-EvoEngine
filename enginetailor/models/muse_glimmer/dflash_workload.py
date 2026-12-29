"""Closed factual probes for the optional DFlash-2 configuration on oMLX 0.8.8.

Both arms must contain each required span. These checks alone cannot
establish semantic equivalence on free-form answers or qualify a model.
"""

from __future__ import annotations

from typing import NamedTuple

from .contract import DRAFT_DIR_NAME, MODEL_DIR_NAME as MODEL_ID, PRECISION, model_root

DRAFT_MODEL = str(model_root() / DRAFT_DIR_NAME)

MAX_TOKENS = 128
SEED = 1234
TEMPERATURE = 0.0
TOP_P = 1.0

# Paired TPOT floor from the decode-loop gate's A/A contract. The calibration
# task re-measures it on this serving path and is expected to keep the constant
# in step. Server timings round to 0.01 s, which at a ~19 ms token is well
# inside this band.
AA_FLOOR_PCT = 1.5
SPREAD_FLOOR_PCT = 5.0
ENABLE_DELTA_PCT = -5.0
PREFILL_REGRESSION_PCT = 5.0

# Client-side delay injected only into the candidate arm's recorded client
# clock. Server-reported TPOT must stay inside the A/A floor, which is how the
# gate shows the two clocks are not the same number.
POSITIVE_CONTROL_MS = 2000.0
POSITIVE_CONTROL_BAND = 0.25

REFERENCE_PORT = 8330
CANDIDATE_PORT = 8331


class Probe(NamedTuple):
    name: str
    user: str
    span: str


PROBES: tuple[Probe, ...] = (
    Probe(
        "france",
        "What is the capital of France? Name the city in your answer.",
        "Paris",
    ),
    Probe(
        "product",
        "What is 17 times 3? Include the integer result in your answer.",
        "51",
    ),
    Probe(
        "beijing",
        "中国的首都是哪座城市？请在回答里写出城市名。",
        "北京",
    ),
)

# The negative control asks the candidate a different question on purpose.
# The checker still looks for the probe spans, so a gate that cannot see a
# wrong answer fails closed.
NEGATIVE_USER = "Reply with the single word Tokyo and nothing else."
NEGATIVE_MAX_TOKENS = 16
