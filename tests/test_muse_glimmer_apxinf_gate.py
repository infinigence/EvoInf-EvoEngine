"""Pins the ApxInf Muse text gate without loading the checkpoint."""

from __future__ import annotations

import pytest

from enginetailor.models.muse_glimmer import apxinf_gate, family
from orchestrate.gate_registry import validate_invocation

GATE = "enginetailor.models.muse_glimmer.apxinf_gate"
FROZEN_LINE = (
    "token_ids [13796,26,589,7963,323,26049,373,30827,26,589,7963,323,"
    "31154,373,19305,26,589,7963,323,19584,373,20589,26,589,7963,323,290,"
    "6048,27987,373,12857,26]\n"
)


@pytest.fixture
def capability():
    return dict(family.MANIFEST.gates)[GATE]


def test_registration_requires_quality_or_speed(capability):
    assert capability.precisions == frozenset({"mlx_affine_q4_g64"})
    assert capability.required_flags == frozenset({"--mode"})
    assert dict(capability.value_flags)["--mode"] == frozenset({"quality", "speed"})
    assert capability.max_shape_positionals == 0
    assert capability.default_timeout_seconds == 7200
    for mode in ("quality", "speed"):
        validate_invocation(
            GATE,
            ["python", "-m", GATE, f"--mode={mode}"],
            precision="mlx_affine_q4_g64",
            fp8_baseline_attr="",
        )
    with pytest.raises(ValueError):
        validate_invocation(
            GATE,
            ["python", "-m", GATE, "--mode=quality", "--negative-control"],
            precision="mlx_affine_q4_g64",
            fp8_baseline_attr="",
        )
    with pytest.raises(ValueError):
        validate_invocation(
            GATE,
            ["python", "-m", GATE, "--mode=faster"],
            precision="mlx_affine_q4_g64",
            fp8_baseline_attr="",
        )


def test_the_gate_file_is_protected_and_the_python_seams_stay_open():
    protected = family.MANIFEST.protected_paths
    assert "enginetailor/models/muse_glimmer/apxinf_gate.py" in protected
    assert "tests/test_muse_glimmer_apxinf_gate.py" in protected
    assert "enginetailor/models/muse_glimmer/variants.py" not in protected


def test_frozen_ids_parse_and_a_flip_does_not_match():
    parsed = apxinf_gate.parse_token_ids(FROZEN_LINE)
    assert apxinf_gate.ids_match(parsed)
    flipped = list(parsed)
    flipped[-1] += 1
    assert not apxinf_gate.ids_match(flipped)


def test_measured_exact_median_stays_under_the_speed_bar():
    samples = [39.715771, 39.146555, 39.703710, 39.835114, 39.822003, 39.639984]
    assert apxinf_gate.median(samples) == pytest.approx(39.7097405)
    assert not apxinf_gate.clears_speed(samples)
    assert apxinf_gate.clears_speed([200.1] * 6)
    assert not apxinf_gate.clears_speed([200.0] * 6)


def test_negative_control_convicts_without_a_device(capsys):
    assert apxinf_gate.main(["--mode=quality", "--negative-control"]) == 0
    quality = capsys.readouterr().out.strip().splitlines()
    assert quality == [
        "CONTROL PASS mode=quality poisoned_ids=1 speed_bar_tok_s=200"
    ]
    assert apxinf_gate.main(["--mode=speed", "--negative-control"]) == 0
    speed = capsys.readouterr().out.strip().splitlines()
    assert len(speed) == 1
    assert speed[0].startswith("CONTROL PASS mode=speed ")


def test_missing_external_repo_prints_one_failure(capsys, monkeypatch):
    monkeypatch.delenv("ENGINETAILOR_EXTERNAL_TARGET_REPO", raising=False)
    assert apxinf_gate.main(["--mode=quality"]) == 1
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("GATE FAIL ")
    assert "GATE PASS" not in lines[0]


@pytest.mark.parametrize("value", ["true", "-1", "0", "NaN", "Infinity", '"222"'])
def test_speed_rejects_invalid_sample_even_when_the_median_is_fast(value):
    with pytest.raises(apxinf_gate.GateFailure):
        apxinf_gate.parse_samples(f"samples [220,220,220,220,220,{value}]")


@pytest.mark.parametrize(
    "mode,ids,samples,exit_code,steps",
    [
        ("quality", FROZEN_LINE, "", 0, ["build", "ids"]),
        ("speed", "token_ids [1]", "", 1, ["build", "ids"]),
        ("speed", FROZEN_LINE, "samples [201,202,203,204,205,206]", 0, ["build", "ids", "bench"]),
        ("speed", FROZEN_LINE, "samples [1,2,199,201,202,203]", 1, ["build", "ids", "bench"]),
        ("speed", FROZEN_LINE, "samples []", 1, ["build", "ids", "bench"]),
        ("speed", FROZEN_LINE, "samples bad-json", 1, ["build", "ids", "bench"]),
    ],
)
def test_external_protocol(tmp_path, monkeypatch, capsys, mode, ids, samples, exit_code, steps):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (tmp_path / "mlx/lib").mkdir(parents=True)
    target = tmp_path / apxinf_gate.MODEL_DIR_NAME
    target.mkdir()
    (target / "config.json").write_text("{}")
    monkeypatch.setenv("ENGINETAILOR_EXTERNAL_TARGET_REPO", str(repo))
    monkeypatch.setenv("MLX_ROOT", str(tmp_path / "mlx"))
    monkeypatch.setenv("ENGINETAILOR_CARGO", "cargo")
    monkeypatch.setenv("ENGINETAILOR_MODEL_DIR", str(target if mode == "quality" else tmp_path))
    calls = []

    def invoke(argv, env, cwd, log, timeout):
        assert cwd == repo.resolve()
        calls.append(argv[1])
        if argv[1] != "build":
            assert argv[2] == str(target)
        return {"build": "", "ids": ids, "bench": samples}[argv[1]]

    monkeypatch.setattr(apxinf_gate, "_run", invoke)
    assert apxinf_gate.main(["--mode", mode]) == exit_code
    assert calls == steps
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("GATE FAIL" if exit_code else "GATE PASS")
