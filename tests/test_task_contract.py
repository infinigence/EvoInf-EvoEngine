from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from orchestrate.campaign.collect import parse_front_matter
from orchestrate import guard, verify_config
from orchestrate.task_contract import (
    TaskContractError,
    compile_task_contract,
    main,
    verify_compiled_contract,
)


V1_TASK = """---
task_contract_version: 1
model: "Qwen3-4B"
hardware: "1x NVIDIA SM100"
workload: "service concurrency=16, duration=20s"
primary_metric: aggregate_throughput_tok_s
metric_direction: higher
benchmark_command: "python -m enginetailor.models.qwen3.bench_batch --concurrency 16 --duration 20"
benchmark_repeats: 5
guardrail_command: "python -m enginetailor.models.qwen3.gate"
noise_budget: "<=0.5%"
win_bar: ">=5% e2e"
headroom_citation: runs/profile/sample
budget_limit: "4h / 3 candidates"
gate_module: enginetailor.models.qwen3.gate  # trusted acceptance module
gate_command: "python -m enginetailor.models.qwen3.gate 128"
precision: bf16
fp8_baseline_attr:
---

# TASK

The benchmark command in front matter is authoritative.
"""

V2_TASK = V1_TASK.replace(
    "task_contract_version: 1",
    """task_contract_version: 2
change_class: candidate
source_change_paths: "enginetailor/ops/attention.py,tests/test_attention.py"
integration_policy: automated""",
)

V3_TASK = (
    V2_TASK.replace("task_contract_version: 2", "task_contract_version: 3")
    .replace(
        "precision: bf16",
        """precision: bf16
quant_artifact_path: targets/quantization/sample-artifact.json
quality_contract_path: targets/quantization/sample-quality.json
execution_platform: cuda
resource_policy: hardware-envelope
execution_oracle: same-quant-reference
quality_oracle: base-model""",
    )
)


def test_trusted_registered_gate_resolves_without_a_worker_judge(tmp_path, monkeypatch):
    from dataclasses import replace
    from orchestrate import gate_registry
    # Exercise the shared trusted-entry contract using the worked family that
    # exists in both source main and its generated substrate projection.
    module = "enginetailor.models.llama.gate"
    monkeypatch.setitem(gate_registry.GATES, module,
                        replace(gate_registry.GATES[module], trusted_entry=True))
    task = tmp_path / "TASK.md"
    task.write_text(V2_TASK.replace("enginetailor.models.qwen3.gate 128", module)
                    .replace("enginetailor.models.qwen3.gate", module))
    smoke = tmp_path / "enginetailor/models/llama/smoke.py"
    smoke.parent.mkdir(parents=True)
    smoke.write_text("# immutable seed CPU smoke\n")
    compiled = compile_task_contract(task, strict=True, repo_root=tmp_path)
    path = tmp_path / ".task-contract.json"
    path.write_text(json.dumps(compiled))
    assert not (smoke.parent / "gate.py").exists()
    resolved = verify_config.resolve(tmp_path)
    assert resolved["gate_module"] == module
    from orchestrate import acceptance_runner
    argv, env, _ = acceptance_runner.command(tmp_path)
    trusted = Path(acceptance_runner.__file__).resolve().parents[1] / "enginetailor/models/llama/gate.py"
    assert argv[1] == str(trusted) and argv[3] == str(tmp_path.resolve())
    assert env["PYTHONSAFEPATH"] == "1"


def test_registered_gate_outside_the_models_package_is_accepted(tmp_path, monkeypatch):
    from dataclasses import replace
    from orchestrate import gate_registry
    # A capability reviewed into the registry may name a module that does not
    # match the enginetailor.models.<lane>.gate pattern.
    module = "external_provider.acceptance.gate"
    monkeypatch.setitem(gate_registry.GATES, module,
                        replace(gate_registry.GATES["enginetailor.models.qwen3.gate"], trusted_entry=False))
    task = tmp_path / "TASK.md"
    task.write_text(V2_TASK.replace("enginetailor.models.qwen3.gate 128", module)
                    .replace("enginetailor.models.qwen3.gate", module))
    gate_file = tmp_path / "external_provider" / "acceptance" / "gate.py"
    gate_file.parent.mkdir(parents=True)
    gate_file.write_text("# reviewed external acceptance gate seed\n")
    compiled = compile_task_contract(task, repo_root=tmp_path)
    assert compiled["acceptance"]["gate_module"] == module


def test_unregistered_gate_outside_the_models_package_is_rejected(tmp_path):
    import pytest
    task = tmp_path / "TASK.md"
    task.write_text(V2_TASK.replace("enginetailor.models.qwen3.gate 128", "external_provider.acceptance.gate")
                    .replace("enginetailor.models.qwen3.gate", "external_provider.acceptance.gate"))
    with pytest.raises(TaskContractError, match="invalid gate_module"):
        compile_task_contract(task, repo_root=tmp_path)


def _trusted_recipe_fixture(tmp_path, monkeypatch, *, trusted=True):
    from dataclasses import replace
    from orchestrate import gate_registry, task_contract
    module = "enginetailor.models.llama.gate"
    monkeypatch.setitem(gate_registry.GATES, module,
                        replace(gate_registry.GATES[module], trusted_entry=trusted))
    controller = tmp_path / "controller"
    worker = tmp_path / "worker"
    controller.mkdir()
    worker.mkdir()
    recipes = controller / "recipes"
    recipes.mkdir()
    (recipes / "graph-capture.md").write_text("reviewed controller recipe\n")
    (recipes / "INDEX.md").write_text("[graph-capture](graph-capture.md)\n")
    gate = controller / "enginetailor/models/llama/gate.py"
    gate.parent.mkdir(parents=True)
    gate.write_text("# controller-owned judge\n")
    smoke = worker / "enginetailor/models/llama/smoke.py"
    smoke.parent.mkdir(parents=True)
    smoke.write_text("# immutable runtime seed smoke\n")
    monkeypatch.setattr(task_contract, "__file__", str(controller / "orchestrate/task_contract.py"))
    body = V2_TASK.replace("enginetailor.models.qwen3.gate 128", module)
    body = body.replace("enginetailor.models.qwen3.gate", module)
    body = body.replace("headroom_citation:", "recipe_ids: graph-capture\nheadroom_citation:")
    task = worker / "TASK.md"
    task.write_text(body)
    compiled = compile_task_contract(task, strict=True, repo_root=controller)
    (worker / ".task-contract.json").write_text(json.dumps(compiled))
    return controller, worker, compiled


def test_trusted_recipe_resolves_from_controller_without_changing_old_seed(tmp_path, monkeypatch):
    controller, worker, stored = _trusted_recipe_fixture(tmp_path, monkeypatch)
    assert not (worker / "recipes").exists()
    resolved = verify_config.resolve(worker)
    assert resolved["argv"] == stored["acceptance"]["argv"]
    assert resolved["environment"] == stored["acceptance"]["environment"]
    verified = verify_compiled_contract(worker / "TASK.md", worker / ".task-contract.json", repo_root=worker)
    assert verified["policy"] == stored["policy"]
    assert not (worker / "recipes").exists()


def test_worker_recipe_cannot_replace_missing_trusted_recipe(tmp_path, monkeypatch):
    import pytest
    controller, worker, _ = _trusted_recipe_fixture(tmp_path, monkeypatch)
    (controller / "recipes/graph-capture.md").unlink()
    (worker / "recipes").mkdir()
    (worker / "recipes/graph-capture.md").write_text("worker replacement\n")
    (worker / "recipes/INDEX.md").write_text("[graph-capture](graph-capture.md)\n")
    with pytest.raises(TaskContractError, match="missing files"):
        verify_config.resolve(worker)


def test_worker_index_cannot_replace_missing_trusted_index_entry(tmp_path, monkeypatch):
    import pytest
    controller, worker, _ = _trusted_recipe_fixture(tmp_path, monkeypatch)
    (controller / "recipes/INDEX.md").write_text("# no declared entry\n")
    (worker / "recipes").mkdir()
    (worker / "recipes/INDEX.md").write_text("[graph-capture](graph-capture.md)\n")
    with pytest.raises(TaskContractError, match="not present"):
        verify_config.resolve(worker)


def test_missing_trusted_recipe_index_fails_closed(tmp_path, monkeypatch):
    import pytest
    controller, worker, _ = _trusted_recipe_fixture(tmp_path, monkeypatch)
    (controller / "recipes/INDEX.md").unlink()
    with pytest.raises(TaskContractError, match="index does not exist"):
        verify_config.resolve(worker)


def test_nontrusted_gate_still_requires_worker_recipe_material(tmp_path, monkeypatch):
    import pytest
    _, worker, _ = _trusted_recipe_fixture(tmp_path, monkeypatch, trusted=False)
    with pytest.raises(TaskContractError, match="index does not exist"):
        verify_config.resolve(worker)


def test_trusted_recipe_lookup_does_not_admit_stale_compiled_contract(tmp_path, monkeypatch):
    import pytest
    _, worker, stored = _trusted_recipe_fixture(tmp_path, monkeypatch)
    stored["policy"]["recipe_ids"] = []
    (worker / ".task-contract.json").write_text(json.dumps(stored))
    with pytest.raises(TaskContractError, match="stale or changed"):
        verify_config.resolve(worker)


def test_trusted_recipe_lookup_does_not_admit_changed_task_bytes(tmp_path, monkeypatch):
    import pytest
    _, worker, _ = _trusted_recipe_fixture(tmp_path, monkeypatch)
    task = worker / "TASK.md"
    task.write_text(task.read_text() + "\nchanged task\n")
    with pytest.raises(TaskContractError, match="source hash mismatch"):
        verify_config.resolve(worker)


def test_trusted_recipe_authority_does_not_replace_worker_intake_root(tmp_path, monkeypatch):
    import pytest
    controller, worker, _ = _trusted_recipe_fixture(tmp_path, monkeypatch)
    intake = controller / "intake.json"
    intake.write_text("{}\n")
    task = worker / "TASK.md"
    fields = ("ecosystem_policy_version: 1\noptimization_intake_path: intake.json\n"
              "optimization_intake_sha256: " + "0" * 64 + "\n"
              "ecosystem_candidate_ids: none\n")
    task.write_text(task.read_text().replace("headroom_citation:", fields + "headroom_citation:"))
    with pytest.raises(TaskContractError, match="optimization_intake_path does not exist") as caught:
        compile_task_contract(task, repo_root=worker)
    assert str(worker / "intake.json") in str(caught.value)


def test_legacy_gate_still_requires_worker_source(tmp_path):
    task = tmp_path / "TASK.md"
    task.write_text(V2_TASK)
    with __import__("pytest").raises(TaskContractError, match="gate module does not exist"):
        compile_task_contract(task, strict=True, repo_root=tmp_path)


class ModelGateConfigTests(unittest.TestCase):
    def test_stock_benchmark_and_profile_are_protected_infrastructure(self):
        self.assertTrue(guard._is_whole_file_protected("enginetailor/bench_mlx_stock.py"))
        self.assertTrue(guard._is_whole_file_protected("enginetailor/profile_mlx_stock.py"))
        self.assertTrue(guard._is_whole_file_protected("enginetailor/pi05_gemma.py"))
        self.assertFalse(guard._is_whole_file_protected("enginetailor/mlx_runtime.py"))

    def _resolve(self, family: str, fields: str):
        with tempfile.TemporaryDirectory() as directory:
            worktree = Path(directory)
            (worktree / "TASK.md").write_text(f"---\n{fields}\n---\n")
            module = worktree / "enginetailor" / "models" / family
            module.mkdir(parents=True)
            (module / "gate.py").touch()
            return verify_config.resolve(worktree)

    def test_fp8_requires_dual_gate_attribute(self):
        with self.assertRaisesRegex(ValueError, "fp8_baseline_attr"):
            self._resolve("qwen3", "precision: fp8")

    def test_resolves_model_specific_gate(self):
        config = self._resolve("qwen35", "gate_module: enginetailor.models.qwen35.gate\nprecision: bf16")
        self.assertEqual(config["gate_module"], "enginetailor.models.qwen35.gate")

    def test_resolves_registered_mlx_gate(self):
        config = self._resolve(
            "mlx",
            'gate_module: enginetailor.models.mlx.gate\n'
            'gate_command: "python -m enginetailor.models.mlx.gate"\nprecision: bf16',
        )
        self.assertEqual(config["gate_module"], "enginetailor.models.mlx.gate")
        self.assertEqual(
            config["argv"], ["python", "-m", "enginetailor.models.mlx.gate"]
        )


class TaskContractTests(unittest.TestCase):
    def _repo(self, root: Path) -> tuple[Path, Path]:
        model = root / "enginetailor" / "models" / "qwen3"
        model.mkdir(parents=True)
        (model / "gate.py").touch()
        tasks = root / "tasks"
        tasks.mkdir()
        task = tasks / "sample.md"
        return root, task

    def test_optional_worker_budget_preserves_old_contract_shape(self):
        with tempfile.TemporaryDirectory() as td:
            root, task = self._repo(Path(td))
            task.write_text(V2_TASK)
            old = compile_task_contract(task, strict=True, repo_root=root)
            self.assertNotIn("worker_wall_minutes", old["policy"])
            task.write_text(V2_TASK.replace("budget_limit:", "worker_wall_minutes: 180\nbudget_limit:"))
            new = compile_task_contract(task, strict=True, repo_root=root)
            self.assertEqual(new["policy"]["worker_wall_minutes"], 180)
            self.assertEqual(old["benchmark"], new["benchmark"])
            self.assertEqual(old["acceptance"], new["acceptance"])
            for raw in ("0", "-1", "180.0", "true", "inf", "nan", ""):
                task.write_text(V2_TASK.replace("budget_limit:", f"worker_wall_minutes: {raw}\nbudget_limit:"))
                with self.subTest(raw=raw), self.assertRaises(TaskContractError):
                    compile_task_contract(task, strict=True, repo_root=root)
            task.write_text(V1_TASK.replace("budget_limit:", "worker_wall_minutes: 180\nbudget_limit:"))
            with self.assertRaises(TaskContractError):
                compile_task_contract(task, strict=True, repo_root=root)

    def test_hiker_defaults_only_apply_to_new_hiker_tasks(self):
        with tempfile.TemporaryDirectory() as td:
            root, task = self._repo(Path(td))

            def policy(fields):
                task.write_text(V2_TASK.replace("budget_limit:", fields + "\nbudget_limit:"))
                return compile_task_contract(task, strict=True, repo_root=root)["policy"]

            legacy = policy("")
            self.assertNotIn("worker_executor", legacy)
            self.assertNotIn("hiker_flow", legacy)
            default = policy("worker_executor: hiker")
            self.assertEqual(default["hiker_flow"], "ralph_loop_variants/basic")
            self.assertNotIn("hiker_agents", default)
            explicit = policy("worker_executor: hiker\nhiker_flow: predict_then_calibrate\n"
                              "hiker_agents: large_model=primary, small_model=advisor")
            self.assertEqual(explicit["hiker_flow"], "predict_then_calibrate")
            self.assertEqual(explicit["hiker_agents"], {"large_model": "primary", "small_model": "advisor"})
            hmz = policy("worker_executor: hmz\nhmz_flow: rlar\nhmz_agents: actor=primary, reviewer=advisor")
            self.assertEqual(hmz["hmz_agents"], {"actor": "primary", "reviewer": "advisor"})
            self.assertNotIn("hiker_flow", hmz)

            for fields in ("worker_executor: spawn\nhiker_flow: x", "hiker_agents: agent=a",
                           "worker_executor: hiker\nhmz_flow: rlar", "worker_executor: hiker\nhiker_dir: ./",
                           "worker_executor: hiker\nhiker_flow: ../flow", "worker_executor: hiker\nhiker_flow: x.py",
                           "worker_executor: hiker\nhiker_agents: a=first,a=second",
                           "worker_executor: hiker\nhiker_agents: agent=codex/model",
                           "worker_executor: hiker\nhiker_agents: "):
                with self.subTest(fields=fields), self.assertRaises(TaskContractError):
                    policy(fields)

    def test_v1_compiles_exact_benchmark_and_gate(self):
        with tempfile.TemporaryDirectory() as td:
            root, task = self._repo(Path(td))
            task.write_text(V1_TASK)
            contract = compile_task_contract(task, strict=True, repo_root=root)

        self.assertEqual(contract["mode"], "v1")
        self.assertEqual(contract["target"]["model"], "Qwen3-4B")
        self.assertEqual(contract["target"]["accelerator_count"], 1)
        self.assertEqual(contract["benchmark"]["direction"], "higher")
        self.assertEqual(contract["benchmark"]["repeats"], 5)
        self.assertEqual(
            contract["benchmark"]["argv"][-4:],
            ["--concurrency", "16", "--duration", "20"],
        )
        self.assertEqual(
            contract["acceptance"]["argv"], ["python", "-m", "enginetailor.models.qwen3.gate", "128"]
        )
        self.assertEqual(contract["warnings"], [])
        self.assertEqual(len(contract["source_sha256"]), 64)

    def test_stable_paired_acceptance_rule_does_not_require_five_percent(self):
        with tempfile.TemporaryDirectory() as td:
            root, task = self._repo(Path(td))
            task.write_text(
                V1_TASK.replace(
                    'win_bar: ">=5% e2e"',
                    'win_bar: "stable paired positive gain: candidate median '
                    'below baseline and paired-delta median below zero"',
                )
            )
            contract = compile_task_contract(task, strict=True, repo_root=root)

        self.assertIn("stable paired positive gain", contract["policy"]["win_bar"])

    def test_open_ended_improvement_is_not_an_acceptance_rule(self):
        with tempfile.TemporaryDirectory() as td:
            root, task = self._repo(Path(td))
            task.write_text(
                V1_TASK.replace('win_bar: ">=5% e2e"', 'win_bar: "improve"')
            )
            with self.assertRaisesRegex(TaskContractError, "explicit acceptance rule"):
                compile_task_contract(task, strict=True, repo_root=root)

    def test_multi_accelerator_count_is_explicit_and_positive(self):
        with tempfile.TemporaryDirectory() as td:
            root, task = self._repo(Path(td))
            task.write_text(
                V2_TASK.replace(
                    'hardware: "1x NVIDIA SM100"',
                    'hardware: "2x NVIDIA SM100"\naccelerator_count: 2',
                )
            )
            contract = compile_task_contract(task, strict=True, repo_root=root)
            self.assertEqual(contract["target"]["accelerator_count"], 2)

            task.write_text(task.read_text().replace("accelerator_count: 2", "accelerator_count: 0"))
            with self.assertRaisesRegex(TaskContractError, "accelerator_count must be >=1"):
                compile_task_contract(task, strict=True, repo_root=root)

    def test_mlx_gate_capability_pins_public_bf16_selector(self):
        with tempfile.TemporaryDirectory() as td:
            root, task = self._repo(Path(td))
            (root / "enginetailor" / "models" / "mlx").mkdir(parents=True, exist_ok=True); (root / "enginetailor" / "models" / "mlx" / "gate.py").write_text("")
            task.write_text(
                V1_TASK.replace("enginetailor.models.qwen3.gate 128", "enginetailor.models.mlx.gate")
                .replace("gate_module: enginetailor.models.qwen3.gate", "gate_module: enginetailor.models.mlx.gate")
            )
            contract = compile_task_contract(task, strict=True, repo_root=root)
            self.assertEqual(
                contract["acceptance"]["argv"],
                ["python", "-m", "enginetailor.models.mlx.gate"],
            )

            task.write_text(
                task.read_text().replace(
                    "python -m enginetailor.models.mlx.gate",
                    "python -m enginetailor.models.mlx.gate --candidate-variant=public",
                )
            )
            contract = compile_task_contract(task, strict=True, repo_root=root)
            self.assertEqual(
                contract["acceptance"]["argv"],
                ["python", "-m", "enginetailor.models.mlx.gate", "--candidate-variant=public"],
            )

            task.write_text(
                task.read_text().replace("--candidate-variant=public", "--candidate-variant=fusion")
            )
            contract = compile_task_contract(task, strict=True, repo_root=root)
            self.assertEqual(contract["acceptance"]["argv"][-1], "--candidate-variant=fusion")
            task.write_text(task.read_text().replace("--candidate-variant=fusion", "--candidate-variant=public"))

            task.write_text(
                task.read_text().replace("--candidate-variant=public", "--candidate-variant=compile-seams")
            )
            contract = compile_task_contract(task, strict=True, repo_root=root)
            self.assertEqual(contract["acceptance"]["argv"][-1], "--candidate-variant=compile-seams")
            task.write_text(task.read_text().replace("--candidate-variant=compile-seams", "--candidate-variant=public"))

            task.write_text(task.read_text().replace("--candidate-variant=public", "--candidate-variant=public 128"))
            with self.assertRaisesRegex(TaskContractError, "does not register positional"):
                compile_task_contract(task, strict=True, repo_root=root)
            task.write_text(task.read_text().replace("--candidate-variant=public 128", "--candidate-variant=public"))

            task.write_text(
                task.read_text().replace(
                    "--candidate-variant=public", "--candidate-variant=metal-qk-norm-rope"
                )
            )
            with self.assertRaisesRegex(TaskContractError, "requires one of"):
                compile_task_contract(task, strict=True, repo_root=root)

            task.write_text(
                task.read_text().replace("--candidate-variant=metal-qk-norm-rope", "--negative-control")
            )
            with self.assertRaisesRegex(TaskContractError, "negative-control"):
                compile_task_contract(task, strict=True, repo_root=root)

    def test_v2_compiles_candidate_change_intent(self):
        with tempfile.TemporaryDirectory() as td:
            root, task = self._repo(Path(td))
            task.write_text(V2_TASK)
            contract = compile_task_contract(task, strict=True, repo_root=root)

        self.assertEqual(contract["mode"], "v2")
        self.assertEqual(contract["policy"]["change_class"], "candidate")
        self.assertEqual(
            contract["policy"]["source_change_paths"],
            ["enginetailor/ops/attention.py", "tests/test_attention.py"],
        )
        self.assertEqual(contract["policy"]["integration_policy"], "automated")

    def test_v3_compiles_quantization_and_quality_contracts(self):
        artifact = {
            "schema_version": 1,
            "artifact_id": "sample-fp8",
            "format": "derived-ptq",
            "source": {"model": "Qwen/Qwen3-4B", "revision": "1" * 40},
            "method": {
                "name": "dynamic-rowwise-fp8",
                "training_free": True,
                "uses_gradients": False,
                "optimizer_steps": 0,
            },
            "quantization": {
                "weights": {
                    "dtype": "fp8_e4m3",
                    "bits": 8,
                    "scheme": "per-output-channel",
                },
                "activations": {"dtype": "fp8_e4m3"},
                "kv_cache": {"dtype": "bf16"},
                "compute": {
                    "input_dtype": "fp8_e4m3",
                    "accumulator_dtype": "fp32",
                    "output_dtype": "bf16",
                },
                "scope": {"include_roles": ["q_proj"], "exclude_roles": []},
            },
        }
        quality = {
            "schema_version": 1,
            "profile": "parity",
            "reference": {
                "kind": "base-model",
                "model": "Qwen/Qwen3-4B",
                "revision": "1" * 40,
            },
            "limits": [
                {
                    "metric": "relative_ppl_delta_pct",
                    "scope": "each_slice",
                    "max": 1.0,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            root, task = self._repo(Path(td))
            target_dir = root / "targets" / "quantization"
            target_dir.mkdir(parents=True)
            (target_dir / "sample-artifact.json").write_text(json.dumps(artifact))
            (target_dir / "sample-quality.json").write_text(json.dumps(quality))
            task.write_text(V3_TASK)

            contract = compile_task_contract(task, strict=True, repo_root=root)

        self.assertEqual(contract["mode"], "v3")
        self.assertEqual(contract["acceptance"]["precision"], "bf16")
        self.assertEqual(
            contract["quantization"]["artifact"]["artifact_id"], "sample-fp8"
        )
        self.assertEqual(
            contract["quantization"]["artifact"]["quantization"]["weights"]["dtype"],
            "fp8_e4m3",
        )
        self.assertEqual(contract["quantization"]["quality"]["profile"], "parity")
        self.assertEqual(
            contract["quantization"]["resource_policy"], "hardware-envelope"
        )

    def test_v3_rejects_quality_reference_for_a_different_base_model(self):
        artifact = {
            "schema_version": 1,
            "artifact_id": "sample-w8",
            "format": "derived-ptq",
            "source": {"model": "Qwen/Qwen3-4B", "revision": "1" * 40},
            "method": {
                "name": "weight-only",
                "training_free": True,
                "uses_gradients": False,
                "optimizer_steps": 0,
            },
            "quantization": {
                "weights": {
                    "dtype": "int8",
                    "bits": 8,
                    "scheme": "affine",
                    "group_size": 64,
                },
                "activations": {"dtype": "bf16"},
                "kv_cache": {"dtype": "bf16"},
                "compute": {
                    "input_dtype": "bf16",
                    "accumulator_dtype": "fp32",
                    "output_dtype": "bf16",
                },
                "scope": {"include_roles": ["q_proj"], "exclude_roles": []},
            },
        }
        quality = {
            "schema_version": 1,
            "profile": "parity",
            "reference": {
                "kind": "base-model",
                "model": "Other/Model",
                "revision": "2" * 40,
            },
            "limits": [
                {
                    "metric": "relative_ppl_delta_pct",
                    "scope": "each_slice",
                    "max": 1.0,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            root, task = self._repo(Path(td))
            target_dir = root / "targets" / "quantization"
            target_dir.mkdir(parents=True)
            (target_dir / "sample-artifact.json").write_text(json.dumps(artifact))
            (target_dir / "sample-quality.json").write_text(json.dumps(quality))
            task.write_text(V3_TASK)

            with self.assertRaisesRegex(TaskContractError, "base-model reference"):
                compile_task_contract(task, strict=True, repo_root=root)

    def test_v2_candidate_rejects_protected_benchmark_and_profile_paths(self):
        for protected_path in (
            "enginetailor/bench_mlx_stock.py",
            "enginetailor/profile_mlx_stock.py",
            "enginetailor/models/mlx/agent_text_oracle_lifetime.py",
            "tests/test_agent_text_oracle_lifetime.py",
        ):
            with self.subTest(path=protected_path), tempfile.TemporaryDirectory() as td:
                root, task = self._repo(Path(td))
                task.write_text(
                    V2_TASK.replace(
                        "enginetailor/ops/attention.py,tests/test_attention.py",
                        protected_path,
                    )
                )
                with self.assertRaisesRegex(
                    TaskContractError, "protected infrastructure"
                ):
                    compile_task_contract(task, repo_root=root)

    def test_v2_measurement_is_read_only_and_archive_only(self):
        measurement = (
            V2_TASK.replace("change_class: candidate", "change_class: measurement")
            .replace(
                'source_change_paths: "enginetailor/ops/attention.py,tests/test_attention.py"',
                "source_change_paths:",
            )
            .replace(
                "integration_policy: automated",
                "integration_policy: archive_only",
            )
        )
        with tempfile.TemporaryDirectory() as td:
            root, task = self._repo(Path(td))
            task.write_text(measurement)
            contract = compile_task_contract(task, repo_root=root)
            self.assertEqual(contract["policy"]["source_change_paths"], [])

            task.write_text(
                measurement.replace(
                    "integration_policy: archive_only",
                    "integration_policy: automated",
                )
            )
            with self.assertRaisesRegex(TaskContractError, "archive_only"):
                compile_task_contract(task, repo_root=root)

    def test_v2_protected_infrastructure_requires_owner_review(self):
        protected = (
            V2_TASK.replace(
                "change_class: candidate",
                "change_class: protected_infrastructure",
            )
            .replace(
                "enginetailor/ops/attention.py,tests/test_attention.py",
                "enginetailor/bench_mlx_stock.py",
            )
            .replace(
                "integration_policy: automated",
                "integration_policy: owner_review",
            )
        )
        with tempfile.TemporaryDirectory() as td:
            root, task = self._repo(Path(td))
            task.write_text(protected)
            contract = compile_task_contract(task, repo_root=root)

        self.assertEqual(
            contract["policy"]["change_class"], "protected_infrastructure"
        )
        self.assertEqual(contract["policy"]["integration_policy"], "owner_review")

    def test_v2_rejects_non_exact_or_escaping_source_paths(self):
        for invalid_path in (
            "enginetailor/ops/*.py",
            "/tmp/candidate.py",
            "../candidate.py",
            "enginetailor/ops//candidate.py",
            "enginetailor/ops/candidate.py,enginetailor/ops/candidate.py",
        ):
            with self.subTest(path=invalid_path), tempfile.TemporaryDirectory() as td:
                root, task = self._repo(Path(td))
                task.write_text(
                    V2_TASK.replace(
                        "enginetailor/ops/attention.py,tests/test_attention.py",
                        invalid_path,
                    )
                )
                with self.assertRaisesRegex(
                    TaskContractError,
                    "exact POSIX|repository-relative|not normalized|duplicate",
                ):
                    compile_task_contract(task, repo_root=root)

    def test_recipe_policy_requires_real_indexed_ids(self):
        with tempfile.TemporaryDirectory() as td:
            root, task = self._repo(Path(td))
            recipes = root / "recipes"
            recipes.mkdir()
            (recipes / "INDEX.md").write_text(
                "| [graph-capture](graph-capture.md) | e2e | launch | WIN | hook |\n"
            )
            (recipes / "graph-capture.md").write_text("recipe\n")
            task.write_text(
                V1_TASK.replace(
                    "win_bar: \">=5% e2e\"",
                    'win_bar: ">=5% e2e"\n'
                    "floor_item: 1.2\n"
                    "recipe_ids: graph-capture\n"
                    "direction_id: graph",
                )
            )
            contract = compile_task_contract(task, repo_root=root)
            self.assertEqual(
                contract["policy"],
                {
                    "win_bar": ">=5% e2e",
                    "headroom_citation": "runs/profile/sample",
                    "budget_limit": "4h / 3 candidates",
                    "change_class": None,
                    "source_change_paths": [],
                    "integration_policy": None,
                    "floor_item": "1.2",
                    "recipe_ids": ["graph-capture"],
                    "direction_id": "graph",
                },
            )

            task.write_text(task.read_text().replace("graph-capture", "missing"))
            with self.assertRaisesRegex(TaskContractError, "missing files"):
                compile_task_contract(task, repo_root=root)

    def test_inline_front_matter_comments_are_not_values(self):
        parsed = parse_front_matter(
            '---\nprecision: bf16  # comment\nname: "value # retained" # removed\n---\n'
        )
        self.assertEqual(parsed["precision"], "bf16")
        self.assertEqual(parsed["name"], "value # retained")

    def _reject_v1(self, content: str, reason: str) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root, task = self._repo(Path(directory))
            task.write_text(content)
            with self.assertRaisesRegex(TaskContractError, reason):
                compile_task_contract(task, repo_root=root)

    def test_v1_rejects_unknown_metric_direction(self):
        self._reject_v1(
            V1_TASK.replace("metric_direction: higher", "metric_direction: fast"),
            "metric_direction",
        )

    def test_v1_gate_must_be_direct_python_module_invocation(self):
        self._reject_v1(
            V1_TASK.replace(
                'gate_command: "python -m enginetailor.models.qwen3.gate 128"',
                'gate_command: "bash -c enginetailor.models.qwen3.gate"',
            ),
            "must start",
        )

    def test_v1_gate_cannot_predeclare_negative_control(self):
        self._reject_v1(
            V1_TASK.replace(
                'gate_command: "python -m enginetailor.models.qwen3.gate 128"',
                'gate_command: "python -m enginetailor.models.qwen3.gate 128 --negative-control"',
            ),
            "faithful gate",
        )

    def test_v1_rejects_unregistered_gate(self):
        with tempfile.TemporaryDirectory() as td:
            root, task = self._repo(Path(td))
            (root / "enginetailor" / "models" / "qwen3" / "gate_legacy.py").touch()
            task.write_text(
                V1_TASK.replace("enginetailor.models.qwen3.gate", "enginetailor.models.qwen3.gate_legacy")
            )
            with self.assertRaisesRegex(TaskContractError, "unregistered"):
                compile_task_contract(task, repo_root=root)

    def test_fp8_gate_rejects_duplicate_baseline_attribute(self):
        self._reject_v1(
            V1_TASK.replace("precision: bf16", "precision: fp8")
            .replace("fp8_baseline_attr:", "fp8_baseline_attr: use_fast_path")
            .replace(
                'gate_command: "python -m enginetailor.models.qwen3.gate 128"',
                'gate_command: "ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen3.gate 128 '
                '--fp8-baseline-attr=use_fast_path '
                '--fp8-baseline-attr=other"',
            ),
            "exactly one|duplicate",
        )

    def test_v1_rejects_unfilled_placeholder(self):
        self._reject_v1(V1_TASK.replace("Qwen3-4B", "{{MODEL}}"), "unfilled placeholders")

    def test_fp8_requires_dual_gate_attribute(self):
        self._reject_v1(V1_TASK.replace("precision: bf16", "precision: fp8"), "fp8_baseline_attr")

    def test_fp8_gate_command_must_encode_dual_gate(self):
        self._reject_v1(
            V1_TASK.replace("precision: bf16", "precision: fp8").replace(
                "fp8_baseline_attr:", "fp8_baseline_attr: use_fast_path"
            ),
            "ENGINETAILOR_PREFILL_GEMM",
        )

    def test_fp8_gate_environment_is_separated_from_argv(self):
        with tempfile.TemporaryDirectory() as td:
            root, task = self._repo(Path(td))
            task.write_text(
                V1_TASK.replace("precision: bf16", "precision: fp8")
                .replace("fp8_baseline_attr:", "fp8_baseline_attr: use_fast_path")
                .replace(
                    'gate_command: "python -m enginetailor.models.qwen3.gate 128"',
                    'gate_command: "ENGINETAILOR_PREFILL_GEMM=fp8 python -m enginetailor.models.qwen3.gate 128 '
                    '--fp8-baseline-attr=use_fast_path"',
                )
            )
            contract = compile_task_contract(task, repo_root=root)

        self.assertEqual(
            contract["acceptance"]["environment"],
            {"ENGINETAILOR_PREFILL_GEMM": "fp8"},
        )
        self.assertEqual(contract["acceptance"]["argv"][0], "python")

    def test_bf16_rejects_fp8_baseline_attribute(self):
        self._reject_v1(
            V1_TASK.replace(
                "fp8_baseline_attr:", "fp8_baseline_attr: use_fast_path"
            ),
            "must leave",
        )

    def test_legacy_task_compiles_with_warnings(self):
        legacy = """# TASK
- Model: Qwen3-4B
- Hardware: SM100
- Workload: batch=1 decode
- Success metric: latency ms/token

Acceptance: python -m enginetailor.models.qwen3.gate
"""
        with tempfile.TemporaryDirectory() as td:
            root, task = self._repo(Path(td))
            task.write_text(legacy)
            contract = compile_task_contract(task, repo_root=root)

        self.assertEqual(contract["mode"], "legacy")
        self.assertEqual(contract["acceptance"]["gate_module"], "enginetailor.models.qwen3.gate")
        self.assertIsNone(contract["benchmark"]["shell_command"])
        self.assertTrue(any("legacy prose task" in warning for warning in contract["warnings"]))
        self.assertTrue(
            any("exact benchmark_command" in warning for warning in contract["warnings"])
        )

    def test_legacy_multiline_ab_command_is_preserved_without_dispatch_failure(self):
        legacy = """# TASK
python -m enginetailor.models.qwen3.gate

```yaml
primary_metric: latency_ms
l1_command: |
  MODE=off python -m enginetailor.models.qwen3.bench_batch \\
    --concurrency 16 --duration 20
  MODE=on python -m enginetailor.models.qwen3.bench_batch \\
    --concurrency 16 --duration 20
repeats: 5
```
"""
        with tempfile.TemporaryDirectory() as td:
            root, task = self._repo(Path(td))
            task.write_text(legacy)
            contract = compile_task_contract(task, repo_root=root)

        self.assertIn("MODE=off", contract["benchmark"]["shell_command"])
        self.assertIn("MODE=on", contract["benchmark"]["shell_command"])
        self.assertIsNone(contract["benchmark"]["argv"])
        self.assertTrue(
            any("multiple commands" in warning for warning in contract["warnings"])
        )

    def test_strict_mode_rejects_legacy_task(self):
        with tempfile.TemporaryDirectory() as td:
            root, task = self._repo(Path(td))
            task.write_text("# TASK\npython -m enginetailor.models.qwen3.gate\n")
            with self.assertRaisesRegex(TaskContractError, "strict mode"):
                compile_task_contract(task, strict=True, repo_root=root)

    def test_cli_writes_compiled_json(self):
        with tempfile.TemporaryDirectory() as td:
            root, task = self._repo(Path(td))
            task.write_text(V1_TASK)
            output = root / "compiled.json"
            rc = main(
                [
                    str(task),
                    "--strict",
                    "--repo-root",
                    str(root),
                    "--json-out",
                    str(output),
                ]
            )
            payload = json.loads(output.read_text())

        self.assertEqual(rc, 0)
        self.assertEqual(payload["task_contract_version"], 1)
        self.assertEqual(payload["benchmark"]["primary_metric"], "aggregate_throughput_tok_s")

    def test_compiled_contract_detects_task_drift(self):
        with tempfile.TemporaryDirectory() as td:
            root, task = self._repo(Path(td))
            task.write_text(V1_TASK)
            compiled = root / "compiled.json"
            compiled.write_text(
                json.dumps(compile_task_contract(task, repo_root=root), sort_keys=True)
            )
            verify_compiled_contract(task, compiled, repo_root=root)
            task.write_text(V1_TASK.replace("--duration 20", "--duration 60"))
            with self.assertRaisesRegex(TaskContractError, "source hash mismatch"):
                verify_compiled_contract(task, compiled, repo_root=root)

    def test_result_cannot_override_compiled_gate(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "enginetailor" / "models" / "qwen3").mkdir(parents=True)
            (root / "enginetailor" / "models" / "qwen3").mkdir(parents=True, exist_ok=True); (root / "enginetailor" / "models" / "qwen3" / "gate.py").write_text("")
            (root / "enginetailor" / "models" / "qwen35").mkdir(parents=True, exist_ok=True); (root / "enginetailor" / "models" / "qwen35" / "gate.py").write_text("")
            task = root / "TASK.md"
            task.write_text(V1_TASK)
            compiled = root / ".task-contract.json"
            compiled.write_text(
                json.dumps(compile_task_contract(task, repo_root=root), sort_keys=True)
            )
            (root / "RESULT.md").write_text(
                "---\ngate_module: enginetailor.models.qwen35.gate\nprecision: bf16\n---\n"
            )
            with self.assertRaisesRegex(ValueError, "conflicts with dispatch contract"):
                verify_config.resolve(root)


if __name__ == "__main__":
    unittest.main()
