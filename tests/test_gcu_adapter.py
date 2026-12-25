from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataclasses import replace

from orchestrate import experiment_target as config
from orchestrate import reproduce_campaign as repro
from orchestrate.experiment_adapters import gcu

ROOT = Path(__file__).resolve().parents[1]
PRESET = ROOT / "targets/qwen3-4b-gcu-s60-bf16-b1-greedy"
COMMIT = "b968826d9c46dd6066d109eabc6255188de91218"
MANIFEST = "eb5e39a91f21f2a4971a37717a8246f5fc80b0e763460fd5f0675e479cb9bcc4"


def _target(monkeypatch):
    monkeypatch.setattr(Path, "is_absolute", lambda self: str(self).startswith(("/", "\\")) or self.drive != "")
    return repro.load_target(PRESET / "experiment.json")


def test_gcu_preset_loads_and_resolves_adapter(monkeypatch):
    target = _target(monkeypatch)
    assert target.repo_id == "Qwen/Qwen3-8B"
    assert target.revision == COMMIT
    assert target.checkpoint_manifest == MANIFEST
    assert target.accelerator == "gcu"
    assert config.adapter(target) is gcu
    assert gcu.semantic_runtime(target) == "gcu"


def test_gcu_adapter_rejects_wrong_revision(monkeypatch):
    target = replace(_target(monkeypatch), revision="0" * 40)
    with pytest.raises(Exception, match="gcu requires"):
        gcu.validate(target)


def test_gcu_delivery_inputs_tracked():
    spec = json.loads((PRESET / "target-spec.json").read_text())
    assert spec["family"] == "gcu"
    for path in spec["common_runtime_files"] + spec["overlay_files"] + spec["delivery"]["tools"]:
        assert (ROOT / path).is_file(), path
    assert spec["delivery"]["validators"]["check"] == "CHECK_JSON "


def test_gcu_preflight_parses_probe_and_sets_visible_device(monkeypatch):
    from types import SimpleNamespace

    target = _target(monkeypatch)
    monkeypatch.delenv("ENFLAME_VISIBLE_DEVICES", raising=False)
    seen = {}

    def fake_run(argv, env=None, capture=False):
        seen["env"] = env
        return SimpleNamespace(stdout='ENGINETAILOR_DEVICE={"count": 1}\n')

    gcu.preflight(target, "python", fake_run)
    assert seen["env"]["ENFLAME_VISIBLE_DEVICES"] == "0"

    def bad_run(argv, env=None, capture=False):
        return SimpleNamespace(stdout='ENGINETAILOR_DEVICE={"count": 2}\n')

    with pytest.raises(repro.ReproductionError, match="device count mismatch"):
        gcu.preflight(target, "python", bad_run)
