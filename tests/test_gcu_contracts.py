from __future__ import annotations

import importlib.util
import json
import struct
import sys
import types
from pathlib import Path

import pytest

from enginetailor.models.gcu import contracts, family, snapshot, variants


def _write_safetensors(path: Path, header: dict) -> None:
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def test_read_weight_dtypes_parses_safetensors_header(tmp_path):
    path = tmp_path / "weights.safetensors"
    _write_safetensors(path, {
        "__metadata__": {"format": "pt"},
        "a.weight": {"dtype": "BF16", "shape": [16, 8], "data_offsets": [0, 256]},
        "b.bias": {"dtype": "F16", "shape": [8], "data_offsets": [256, 272]},
    })
    assert snapshot._read_weight_dtypes(path) == (("BF16", 2, 0), ("F16", 1, 0))


def test_read_weight_dtypes_rejects_truncated_header(tmp_path):
    path = tmp_path / "truncated.safetensors"
    path.write_bytes(struct.pack("<Q", 999) + b"{}")
    with pytest.raises(ValueError, match="truncated"):
        snapshot._read_weight_dtypes(path)


def _make_snapshot(weight_dtypes):
    return contracts.Snapshot(
        repo=contracts.DEFAULT_MODEL,
        path=Path("."),
        revision="sha256:" + "a" * 64,
        size_bytes=0,
        manifest_sha256="a" * 64,
        manifest_file_count=0,
        identity_policy=snapshot.SNAPSHOT_MANIFEST_ALGORITHM,
        weight_dtypes=weight_dtypes,
    )


def test_require_bf16_accepts_bf16_only():
    snapshot.require_bf16(_make_snapshot((("BF16", 2, 0),)))
    with pytest.raises(ValueError, match="non-BF16"):
        snapshot.require_bf16(_make_snapshot((("BF16", 2, 0), ("F16", 1, 0))))


def test_resolve_snapshot_requires_explicit_model_dir(monkeypatch):
    monkeypatch.delenv("ENGINETAILOR_MODEL_DIR", raising=False)
    with pytest.raises(ValueError, match="--model-dir"):
        snapshot.resolve_snapshot(None)


def test_snapshot_manifest_matches_shared_mlx_format(tmp_path):
    from enginetailor.models.mlx.snapshot import snapshot_manifest as mlx_manifest

    (tmp_path / "config.json").write_text('{"model_type": "qwen3"}\n', encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    assert snapshot.snapshot_manifest(tmp_path) == mlx_manifest(tmp_path)


def test_variant_registry_and_apply(monkeypatch):
    import os
    monkeypatch.delenv("PYTORCH_GCU_ALLOC_CONF", raising=False)
    assert dict(family.MANIFEST.gates[0][1].value_flags)["--variant"] == frozenset(variants.registered_names())
    assert variants.apply_variant("public").env == {}
    assert os.environ.get("PYTORCH_GCU_ALLOC_CONF") is None
    assert variants.apply_variant("tops-malloc-async").env == {
        "PYTORCH_GCU_ALLOC_CONF": "backend:topsMallocAsync"
    }
    assert os.environ["PYTORCH_GCU_ALLOC_CONF"] == "backend:topsMallocAsync"


def test_family_oracles_are_repo_relative_paths():
    for path, _functions in family.MANIFEST.oracles:
        assert path.startswith("enginetailor/models/gcu/")
        assert Path(path).is_file()


def _load_gcu_module(monkeypatch, name: str, stubs: dict[str, object]):
    for mod_name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, mod_name, mod)
    monkeypatch.delitem(sys.modules, name, raising=False)
    path = Path(__file__).resolve().parents[1] / "enginetailor" / "models" / "gcu" / f"{name.split('.')[-1]}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def _torch_stubs():
    torch = types.ModuleType("torch")
    torch.__version__ = "stub"
    torch.Tensor = type("Tensor", (), {})
    torch.bfloat16 = "bfloat16"
    torch.long = "long"
    torch.float = "float"
    torch.no_grad = lambda: __import__("contextlib").nullcontext()
    return {"torch": torch}


def test_missing_torch_gcu_is_handled(monkeypatch):
    stubs = _torch_stubs()
    stubs["torch_gcu"] = None
    runtime = _load_gcu_module(monkeypatch, "enginetailor.models.gcu.runtime", stubs)
    assert runtime.available("gcu") is False
    assert runtime.device_count("gcu") == 0
    manifest = runtime.environment_manifest("gcu")
    assert "gcu-available=False" in manifest
    assert "gcu-count=0" in manifest


def test_teacher_forced_agreement_and_negative_control(monkeypatch):
    stubs = _torch_stubs()
    for name in ("safetensors", "safetensors.torch", "enginetailor.checkpoint",
                 "enginetailor.kv_cache", "enginetailor.models.qwen3.model"):
        mod = types.ModuleType(name)
        for attr in ("load_file", "load_safetensors_checkpoint", "KVCache", "Qwen3"):
            setattr(mod, attr, lambda *a, **k: None)
        stubs[name] = mod
    runner = _load_gcu_module(monkeypatch, "enginetailor.models.gcu.runner", stubs)

    monkeypatch.setattr(runner, "new_cache", lambda *a, **k: None)
    monkeypatch.setattr(runner, "_prefill", lambda m, c, ids, dev: dev)
    monkeypatch.setattr(runner, "_step", lambda m, c, tok, dev: dev)

    monkeypatch.setattr(runner, "greedy_step", lambda logits: 7)
    agreement = runner.teacher_forced_agreement("ref", "cand", [1, 2, 3], steps=5, max_context=32)
    assert agreement.passed and agreement.agree == agreement.total == 5
    assert runner.negative_control_convicted(agreement) is False

    monkeypatch.setattr(runner, "greedy_step", lambda logits: 1 if logits == "cpu" else 2)
    broken = runner.teacher_forced_agreement("ref", "cand", [1, 2, 3], steps=5, max_context=32)
    assert not broken.passed
    assert runner.negative_control_convicted(broken) is True
