"""Multi-backend substrate contracts: accelerator registry, shared snapshot manifest,
unified allowlists, recipe backend detection, and backend-aware visibility exports."""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from enginetailor import accelerator, engine_plan, snapshot
from orchestrate import experiment_target
from orchestrate.campaign import cli_options, direction_inventory, state as campaign_state

ROOT = Path(__file__).resolve().parents[1]


def test_accelerator_registry_is_dependency_light():
    program = (
        "import sys, importlib.abc\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "BLOCKED = {'torch', 'mlx', 'mlx_lm', 'transformers', 'safetensors'}\n"
        "class Blocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in BLOCKED:\n"
        "            raise ImportError('blocked heavy import: ' + name)\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "import enginetailor.accelerator\n"
        "import enginetailor.snapshot\n"
        "import enginetailor.engine_plan\n"
        "assert 'cuda' in enginetailor.accelerator.EXECUTION_PLATFORMS\n"
        "assert 'gcu' in enginetailor.accelerator.EXECUTION_PLATFORMS\n"
        "assert 'ascend' in enginetailor.accelerator.EXECUTION_PLATFORMS\n"
        "assert 'metax' in enginetailor.accelerator.EXECUTION_PLATFORMS\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", program], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "kind,expected_env,expected_normal,expected_shield",
    [
        ("cuda", "CUDA_VISIBLE_DEVICES", {"CUDA_VISIBLE_DEVICES": "0,1"}, {"CUDA_VISIBLE_DEVICES": "-1"}),
        ("gcu", "ENFLAME_VISIBLE_DEVICES", {"ENFLAME_VISIBLE_DEVICES": "0"}, {"ENFLAME_VISIBLE_DEVICES": ""}),
        ("ascend", "ASCEND_RT_VISIBLE_DEVICES", {"ASCEND_RT_VISIBLE_DEVICES": "2"}, {"ASCEND_RT_VISIBLE_DEVICES": ""}),
        ("metax", "MACA_VISIBLE_DEVICES", {"MACA_VISIBLE_DEVICES": "0"}, {"MACA_VISIBLE_DEVICES": ""}),
        ("rocm", "HIP_VISIBLE_DEVICES", {"HIP_VISIBLE_DEVICES": "0"}, {"HIP_VISIBLE_DEVICES": "-1"}),
        ("musa", "MUSA_VISIBLE_DEVICES", {"MUSA_VISIBLE_DEVICES": "0"}, {"MUSA_VISIBLE_DEVICES": ""}),
        ("metal", None, {}, {}),
        ("cpu", None, {}, {}),
        ("other", None, {}, {}),
    ],
)
def test_device_visibility_exports_per_backend(kind, expected_env, expected_normal, expected_shield):
    assert accelerator.visible_devices_env(kind) == expected_env
    devices = next(iter(expected_normal.values()), "0")
    assert accelerator.device_visibility_exports(kind, devices, shield=False) == expected_normal
    assert accelerator.device_visibility_exports(kind, devices, shield=True) == expected_shield


def test_engine_plan_and_cli_share_single_backend_allowlist():
    assert engine_plan._DEVICE_KINDS == accelerator.DEVICE_KINDS
    parser = argparse.ArgumentParser()
    cli_options.triage_memory(parser)
    backend_action = next(action for action in parser._actions if action.dest == "backend")
    assert set(backend_action.choices) == accelerator.EXECUTION_PLATFORMS
    assert tuple(backend_action.choices) == accelerator.TRIAGE_BACKENDS


def test_recipe_metadata_detects_multiple_backends(tmp_path):
    cases = {
        "gcu.md": ("---\nhardware: Enflame L600 torch_gcu\n---\nbody\n", ["gcu"]),
        "ascend.md": ("---\nhardware: Huawei Ascend 910B CANN torch_npu\n---\nbody\n", ["ascend"]),
        "metax.md": ("---\nhardware: MetaX C500 MACA\n---\nbody\n", ["metax"]),
        "rocm.md": ("---\nhardware: AMD MI300X ROCm HIP\n---\nbody\n", ["rocm"]),
        "explicit.md": ("---\nbackend: musa\n---\nbody\n", ["musa"]),
    }
    for filename, (content, expected) in cases.items():
        path = tmp_path / filename
        path.write_text(content, encoding="utf-8")
        meta = direction_inventory.extract_recipe_metadata(path)
        assert meta["backends"] == expected


def test_triage_unassessed_supports_all_execution_platforms(tmp_path):
    recipes_dir = tmp_path / "recipes"
    recipes_dir.mkdir()
    (recipes_dir / "cuda-only.md").write_text("---\nbackend: cuda\n---\ncuda\n", encoding="utf-8")
    (recipes_dir / "ascend-only.md").write_text("---\nbackend: ascend\n---\nascend\n", encoding="utf-8")
    st = campaign_state.CampaignState(
        name="ascend-test",
        memory_inventory={
            "cuda-only": {"status": "unassessed", "source_path": "recipes/cuda-only.md"},
            "ascend-only": {"status": "unassessed", "source_path": "recipes/ascend-only.md"},
        },
    )
    result = direction_inventory.triage_unassessed(st, backend="ascend", repo_root=tmp_path)
    assert result["triaged_count"] == 1
    assert st.memory_inventory["cuda-only"]["status"] == "not_applicable"
    assert st.memory_inventory["ascend-only"]["status"] == "unassessed"


def test_shared_snapshot_manifest_and_safetensor_dtype_summary(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "qwen3"}\n', encoding="utf-8")
    header = json.dumps({
        "__metadata__": {"format": "pt"},
        "w.weight": {"dtype": "BF16", "shape": [4, 8], "data_offsets": [0, 64]},
    }).encode("utf-8")
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 64)

    digest, rows = snapshot.snapshot_manifest(tmp_path)
    assert len(digest) == 64
    assert [name for name, _, _ in rows] == ["config.json", "model.safetensors"]
    assert snapshot.safetensor_dtype_summary([weights]) == (("BF16", 1, 32),)


def test_experiment_target_environment_exports_backend_visibility(monkeypatch, tmp_path):
    suite = tmp_path / "suite.json"
    suite.write_text("{}", encoding="utf-8")
    fake_adapter = SimpleNamespace(semantic_runtime=lambda target: "gcu")
    monkeypatch.setattr(experiment_target, "adapter", lambda target: fake_adapter)

    gcu_target = SimpleNamespace(
        accelerator="gcu",
        lock="/tmp/gcu.lock",
        config_path=None,
        config_sha256="",
        experiment={
            "resources": {"mode": "lock", "queue_timeout": 60, "run_timeout": 120},
            "require_vendor_closure": False,
            "semantic": {"suite": str(suite), "candidate_variant": "public"},
        },
    )
    env = experiment_target.environment(gcu_target)
    assert env["ENGINETAILOR_ACCELERATOR_KIND"] == "gcu"
    assert env["ENGINETAILOR_VISIBLE_DEVICES_ENV"] == "ENFLAME_VISIBLE_DEVICES"

    metal_target = SimpleNamespace(
        accelerator="metal",
        lock="/tmp/metal.lock",
        config_path=None,
        config_sha256="",
        experiment=gcu_target.experiment,
    )
    metal_env = experiment_target.environment(metal_target)
    assert metal_env["ENGINETAILOR_ACCELERATOR_KIND"] == "metal"
    assert "ENGINETAILOR_VISIBLE_DEVICES_ENV" not in metal_env
