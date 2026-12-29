"""Pins the DFlash opt-in gate's contract without a device or a server."""

from __future__ import annotations

import pytest

from enginetailor.models.muse_glimmer import dflash_gate, dflash_variants, family
from enginetailor.models.muse_glimmer import dflash_workload as wl

GATE = "enginetailor.models.muse_glimmer.dflash_gate"


@pytest.fixture
def capability():
    return dict(family.MANIFEST.gates)[GATE]


def test_the_dflash_gate_is_registered_with_the_reviewed_surface(capability):
    assert capability.precisions == frozenset({wl.PRECISION})
    assert capability.allowed_flags == frozenset({"--candidate-variant", "--repeats"})
    assert dict(capability.value_flags)["--candidate-variant"] == frozenset({"candidate", "stock"})
    assert dict(capability.value_flags)["--repeats"] == frozenset({"6", "12", "24"})
    assert capability.max_shape_positionals == 0
    assert capability.default_timeout_seconds == 7200


def test_protected_paths_cover_the_judge_and_leave_the_seam_editable():
    protected = family.MANIFEST.protected_paths
    assert "enginetailor/models/muse_glimmer/dflash_gate.py" in protected
    assert "enginetailor/models/muse_glimmer/dflash_workload.py" in protected
    assert "enginetailor/models/muse_glimmer/dflash_variants.py" not in protected


def test_the_parser_accepts_exactly_the_registered_argument_surface(capability):
    parser = dflash_gate.build_parser()
    for value in dict(capability.value_flags)["--candidate-variant"]:
        assert parser.parse_args([f"--candidate-variant={value}"]).candidate_variant == value
    for value in dict(capability.value_flags)["--repeats"]:
        assert parser.parse_args([f"--repeats={value}"]).repeats == int(value)
    with pytest.raises(SystemExit):
        parser.parse_args(["--widen-tolerance"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--candidate-variant=clever"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--repeats=3"])


def test_span_check_is_case_insensitive_and_counts_each_probe_once():
    assert dflash_gate.span_hits("The capital is paris.", ["Paris"]) == 1
    assert dflash_gate.span_hits("Tokyo", ["Paris", "51"]) == 0
    assert dflash_gate.span_hits("答案是北京。", ["北京"]) == 1


def test_text_of_reads_reasoning_when_content_is_empty():
    response = {"choices": [{"message": {"content": "", "reasoning_content": "Paris"}}]}
    assert dflash_gate.text_of(response) == "Paris"
    both = {"choices": [{"message": {"content": "51", "reasoning_content": "working"}}]}
    assert "51" in dflash_gate.text_of(both)
    assert "working" in dflash_gate.text_of(both)


def test_paired_delta_and_positive_control_band():
    assert dflash_gate.paired_delta_pct(20.0, 10.0) == pytest.approx(-50.0)
    assert dflash_gate.positive_control_holds(2100, 2000, 0.25)
    assert not dflash_gate.positive_control_holds(1400, 2000, 0.25)
    assert dflash_gate.spread_pct([1.0, 1.01, 0.99]) == pytest.approx(2.0)


def test_settings_merge_updates_one_model_and_hides_the_draft():
    document = {"version": 4, "models": {"other": {"dflash_enabled": False}}}
    dflash_gate.merge_settings(
        document, wl.MODEL_ID, "draft-id", dflash_variants.candidate_settings(),
    )
    assert document["models"]["other"]["dflash_enabled"] is False
    assert document["models"][wl.MODEL_ID]["dflash_enabled"] is True
    assert document["models"][wl.MODEL_ID]["dflash_block_size"] == 8
    assert document["models"][wl.MODEL_ID]["is_pinned"] is True
    assert document["models"]["draft-id"]["is_hidden"] is True


def test_health_is_ready_only_after_pinned_preload():
    assert dflash_gate.health_is_ready(200, {"status": "healthy"})
    assert not dflash_gate.health_is_ready(503, {"status": "loading"})
    assert not dflash_gate.health_is_ready(200, {"status": "loading"})
    assert not dflash_gate.health_is_ready(0, {})


def test_stock_variant_is_dflash_off_and_candidate_is_on():
    assert dflash_variants.reference_settings()["dflash_enabled"] is False
    assert dflash_variants.candidate_settings()["dflash_enabled"] is True
    assert dflash_variants.candidate_settings()["dflash_verify_mode"] == "adaptive"


def test_server_timing_and_answer_are_separate_from_the_client(monkeypatch, tmp_path):
    server = dflash_gate.Server("reference", 8330, tmp_path, dflash_variants.reference_settings())

    def respond(url, body):
        assert body["seed"] == 1234 and body["ignore_eos"] and body["temperature"] == 0
        assert body["max_tokens"] == 128 and not body["stream"]
        return {
            "choices": [{"message": {"reasoning_content": "Paris"}}],
            "usage": {
                "completion_tokens": 128,
                "generation_duration": 1.27,
                "time_to_first_token": 0.2,
                "prompt_tokens": 20,
            },
        }

    monkeypatch.setattr(dflash_gate, "_post_json", respond)
    sample = server.chat(wl.PROBES[0].user, wl.MAX_TOKENS)
    assert sample["text"] == "Paris"
    assert sample["tpot_ms"] == pytest.approx(10)
    assert sample["prefill_tok_s"] == pytest.approx(100)


def test_paired_timing_alternates_discards_warmups_and_requires_every_pair(monkeypatch):
    order = []

    class Arm:
        def __init__(self, name, tpot):
            self.name, self.tpot = name, tpot

        def chat(self, user, length):
            order.append(self.name)
            return {
                "tpot_ms": 999 if len(order) <= 2 else self.tpot,
                "prefill_tok_s": 100,
                "client_ms": 500,
            }

    reference, candidate = Arm("a", 20), Arm("b", 10)
    timings = dflash_gate._timing(reference, candidate, 6, inject_ms=0)
    assert "".join(order) == "ab" + "abba" * 3
    assert timings["delta_pct"] == -50 and timings["spread_pct"] == 0
    candidate.tpot = None
    with pytest.raises(RuntimeError, match="paired rounds"):
        dflash_gate._timing(reference, candidate, 6, inject_ms=0)


def test_server_failure_stops_owned_processes(tmp_path, monkeypatch):
    monkeypatch.setenv("ENGINETAILOR_DFLASH_BASE", str(tmp_path))
    (tmp_path / "reference").mkdir()
    (tmp_path / "reference/model_settings.json").write_text("{}")
    stopped = []

    def start(self):
        if self.name == "candidate":
            raise RuntimeError("preload failed")

    monkeypatch.setattr(dflash_gate.Server, "start", start)
    monkeypatch.setattr(dflash_gate.Server, "stop", lambda self: stopped.append(self.name))
    with pytest.raises(RuntimeError, match="preload failed"):
        dflash_gate.main([])
    assert sorted(stopped) == ["candidate", "reference"]
