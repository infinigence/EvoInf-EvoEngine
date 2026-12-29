"""Pins the decode-loop gate's contract: the bars, the seam, and the registration.

These assertions are what make the gate's numbers reviewable: they fix the flag
surface the owner reviewed, prove the seam routes the prepared model to the
candidate only, and pin the negative control's conviction margin between the
faithful band and the bar. The two currently measured bars came from a bring-up
run on the target (2026-12-23); the calibration task that opens the campaign
re-measures them and is expected to keep these constants in step.

Nothing here needs the checkpoint or a device: the arms are driven against a
stub model and a monkeypatched upstream loop.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from enginetailor.models.muse_glimmer import decode_gate, decode_variants  # noqa: E402
from enginetailor.models.muse_glimmer import decode_workload as wl  # noqa: E402
from enginetailor.models.muse_glimmer import family  # noqa: E402

DECODE_GATE = "enginetailor.models.muse_glimmer.decode_gate"


class StubModel:
    """The smallest thing the arm contract needs: a cache factory."""

    def make_cache(self):
        return ["cache"]


@pytest.fixture
def capability():
    return dict(family.MANIFEST.gates)[DECODE_GATE]


def test_the_decode_gate_is_registered_with_the_surface_that_was_reviewed(capability):
    assert capability.precisions == frozenset({wl.PRECISION})
    assert capability.allowed_flags == frozenset({"--candidate-variant", "--repeats"})
    assert dict(capability.value_flags)["--candidate-variant"] == frozenset({"candidate", "stock"})
    assert dict(capability.value_flags)["--repeats"] == frozenset({"6", "12", "24"})
    assert capability.max_shape_positionals == 0


def test_protected_paths_cover_the_judge_and_leave_the_seam_editable():
    protected = family.MANIFEST.protected_paths
    assert "enginetailor/models/muse_glimmer/decode_gate.py" in protected
    assert "enginetailor/models/muse_glimmer/decode_workload.py" in protected
    # The seam is deliberately absent: it is what a candidate task edits.
    assert "enginetailor/models/muse_glimmer/decode_variants.py" not in protected


def test_the_parser_accepts_exactly_the_registered_argument_surface(capability):
    parser = decode_gate.build_parser()
    for value in dict(capability.value_flags)["--candidate-variant"]:
        assert parser.parse_args([f"--candidate-variant={value}"]).candidate_variant == value
    for value in dict(capability.value_flags)["--repeats"]:
        assert parser.parse_args([f"--repeats={value}"]).repeats == int(value)
    with pytest.raises(SystemExit):  # a flag outside the registration is not accepted
        parser.parse_args(["--widen-tolerance"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--candidate-variant=clever"])


def test_the_seam_routes_the_prepared_model_to_the_candidate_only(monkeypatch):
    captured = []

    def fake_generate_step(prompt, model, *, sampler=None, max_tokens=None, prompt_cache=None):
        captured.append(model)
        return iter(())

    monkeypatch.setattr(decode_variants, "_upstream", lambda: SimpleNamespace(generate_step=fake_generate_step))
    prepared = object()
    monkeypatch.setattr(decode_variants, "prepare", lambda model: prepared)
    stub = StubModel()
    ctx = decode_gate.Context(stub, None, wl.CASES[0], "sampler", mx.array([1, 2, 3]))
    list(decode_variants.stock(ctx))
    list(decode_variants.candidate(ctx))
    assert captured[0] is stub, "the reference arm must run the untransformed model"
    assert captured[1] is prepared, "the candidate arm must run its own prepare()'d model"


def test_the_seam_registers_both_variants():
    assert set(decode_variants.VARIANTS) == {"stock", "candidate"}


def test_the_negative_control_bar_sits_between_the_measured_bands():
    assert wl.CONTROL_MEASURED_AGREEMENT < wl.CONTROL_AGREEMENT_MAX < wl.AGREEMENT_MIN
    assert wl.REFERENCE_AGREEMENT >= wl.AGREEMENT_MIN


def test_token_agreement_scores_a_truncated_or_runaway_sequence_as_disagreement():
    assert wl.token_agreement((1, 2, 3), (1, 2, 3)) == 1.0
    assert wl.token_agreement((1, 2), (1, 2, 3)) == pytest.approx(2 / 3)
    assert wl.token_agreement((1, 2, 3, 4), (1, 2, 3)) == pytest.approx(3 / 4)
    assert wl.token_agreement((), (1, 2, 3)) == 0.0
    assert wl.token_agreement((1, 2, 3), ()) == 0.0


def test_the_corruption_actually_damages_cached_values():
    class StubCache:
        def __init__(self):
            self.keys = mx.ones((1, 4, 2, 8), dtype=mx.bfloat16)
            self.values = mx.ones((1, 4, 2, 8), dtype=mx.bfloat16)

    cache = StubCache()
    decode_gate._corrupt_cache([cache])
    mx.eval(cache.values)
    assert float(mx.max(mx.abs(cache.values - 1.0))) > 0.2
    assert float(mx.max(mx.abs(cache.keys - 1.0))) == 0.0, "keys are left alone; the control damages values"
    decode_gate._corrupt_cache(None)  # a context that never built a cache must not crash the control


def test_the_declared_cases_are_frozen_and_the_deferrals_carry_reasons():
    assert wl.CASES and all(case.decode_tokens == wl.DECODE_TOKENS for case in wl.CASES)
    assert all(set(deferral) >= {"name", "reason"} for deferral in wl.DEFERRED_CASES)
