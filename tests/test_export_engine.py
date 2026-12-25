from __future__ import annotations

import importlib.metadata
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from enginetailor.engine_plan import RUNTIME_OPTION_NAMES
from orchestrate.exporter.builder import build
from orchestrate.exporter.cli import _validate_fixed_profile, main
from orchestrate.exporter.common import (
    bundle_identity,
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
)
from orchestrate.exporter.contract import ExportError, load_spec
from orchestrate.exporter.profiles import profile, profile_descriptor
from orchestrate.exporter.qualification import (
    _active_observed_distributions,
    _api_smoke_script,
    _distribution_versions,
)
from orchestrate.exporter.source import (
    GitSourceError,
    commit_tree,
    resolve_commit,
    verify_tracked_checkout,
)
from orchestrate.exporter.verifier import (
    _apply_external_cache_environment,
    _load_profile_descriptor,
    _verify_check_argv,
    verify_bundle,
)
from orchestrate.task_contract import compile_task_contract

TASK = """\
---
task_contract_version: 1
model: Fixture-1B
hardware: Fixture GPU sm_100
workload: service concurrency=4 max_len=256
primary_metric: aggregate_throughput_tok_s
metric_direction: higher
benchmark_command: "python -m enginetailor.models.qwen3.bench_batch --concurrency 4"
benchmark_repeats: 5
win_bar: ">=5% e2e"
headroom_citation: runs/profile/fixture
budget_limit: "1h / 1 candidate"
gate_module: enginetailor.models.llama.gate
gate_command: "python -m enginetailor.models.llama.gate 128"
precision: bf16
fp8_baseline_attr:
---

# Fixture target
"""



ROOT = Path(__file__).resolve().parents[1]

class ExportEngineTests(unittest.TestCase):
    def _git(self, repo: Path, *args: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip()

    def _repo(
        self,
        root: Path,
        profile_name: str = "llama",
        *,
        include_plan_sources: bool = True,
    ) -> tuple[Path, Path]:
        repo = root / "repo"
        repo.mkdir()
        self._git(repo, "init", "-b", "main")
        self._git(repo, "config", "user.email", "fixture@example.com")
        self._git(repo, "config", "user.name", "Fixture")

        for relative in profile(profile_name).source_files:
            if not include_plan_sources and relative in {
                "enginetailor/accelerator.py",
                "enginetailor/engine_plan.py",
                "enginetailor/models/qwen3/plan.py",
                "enginetailor/models/llama/plan.py",
            }:
                continue
            path = repo / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if relative == "enginetailor/models/_manifest.py" or relative.endswith("/family.py"):
                # The manifest framework is dependency-light and carries the
                # symbols model_registry imports; copy it verbatim rather than
                # stubbing it, exactly as a real bundle would.
                shutil.copyfile(ROOT / relative, path)
            elif relative.endswith(".py"):
                path.write_text(f'"""fixture {relative}"""\n')
            else:
                path.write_text(f"// fixture {relative}\n")
        gate = repo / "enginetailor" / "models" / "llama" / "gate.py"
        gate.parent.mkdir(parents=True, exist_ok=True)
        gate.write_text("print('GATE PASS — fixture')\n")
        self._git(repo, "add", "enginetailor")
        self._git(repo, "commit", "-m", "fixture runtime")
        source_commit = resolve_commit(repo, "main")

        run = repo / "runs" / "fixture"
        run.mkdir(parents=True)
        (run / ".task-base").write_text(source_commit + "\n")
        task = run / "TASK.md"
        task.write_text(TASK)
        contract = compile_task_contract(task, strict=True, repo_root=repo)
        (run / ".task-contract.json").write_bytes(canonical_json_bytes(contract))
        (run / "RESULT.md").write_text(
            "---\nslug: fixture\ngate: PASS\nverdict: WIN\n---\nfixture\n"
        )
        return repo, run

    def _spec(
        self,
        root: Path,
        *,
        include_plan_sources: bool = True,
    ) -> tuple[Path, Path, Path]:
        repo, run = self._repo(
            root,
            include_plan_sources=include_plan_sources,
        )
        spec_path = repo / "deploy" / "fixture.toml"
        rc = main(
            [
                "init",
                "--name",
                "fixture",
                "--from-run",
                str(run),
                "--repo-root",
                str(repo),
                "--profile",
                "llama",
                "--gpu-name",
                "Fixture GPU",
                "--compute-capability",
                "10.0",
                "--cuda-version",
                "13.0",
                "--capacity",
                "4",
                "--max-len",
                "256",
                "--env",
                "ENGINETAILOR_BP_SRC_SWIGLU=0",
                "--output",
                str(spec_path),
            ]
        )
        self.assertEqual(rc, 0)
        return repo, run, spec_path

    def _receipt(self, spec_path: Path) -> Path:
        spec = load_spec(spec_path)
        receipt_root = spec.receipt.parent
        logs = receipt_root / "logs"
        logs.mkdir(parents=True)
        compiled = json.loads(spec.task_contract.read_text())
        hardware = {
            "gpu_name": "Fixture GPU",
            "gpu_capability": [10, 0],
            "torch_cuda": "13.0",
        }
        markers = {
            "guard": "guard: PASS — fixture",
            "smoke": "SMOKE PASS — fixture",
            "faithful_gate": "GATE PASS — fixture",
            "negative_control": "CONTROL PASS — fixture",
            "benchmark": "fixture benchmark output",
            "api_smoke": "API SMOKE PASS",
            "hardware": "HARDWARE PASS",
        }
        log_names = {
            "guard": "guard",
            "smoke": "smoke",
            "faithful_gate": "faithful-gate",
            "negative_control": "negative-control",
            "benchmark": "benchmark",
            "api_smoke": "api-smoke",
            "hardware": "hardware",
        }
        checks = {}
        for name, marker in markers.items():
            if name == "benchmark":
                repeats = compiled["benchmark"]["repeats"]
                output = "".join(
                    f"=== repetition {index}/{repeats} ===\nfixture benchmark output\n"
                    for index in range(1, repeats + 1)
                )
            elif name == "hardware":
                output = json.dumps(hardware, sort_keys=True) + "\n" + marker + "\n"
            else:
                output = marker + "\n"
            log = logs / f"{log_names[name]}.log"
            log.write_text(output)
            if name == "faithful_gate":
                argv = [sys.executable, *compiled["acceptance"]["argv"][1:]]
            elif name == "negative_control":
                argv = [
                    sys.executable,
                    *compiled["acceptance"]["argv"][1:],
                    "--negative-control",
                ]
            elif name == "benchmark":
                argv = [sys.executable, *compiled["benchmark"]["argv"][1:]]
            elif name == "smoke":
                argv = [sys.executable, "-m", "enginetailor.smoke"]
            elif name == "guard":
                argv = [
                    sys.executable,
                    str(spec.repo / "orchestrate" / "guard.py"),
                    spec.data["source"]["commit"],
                    "--worktree",
                    str(spec.repo / "fixture-worktree"),
                    "--warnings-as-errors",
                ]
            elif name == "api_smoke":
                argv = [
                    sys.executable,
                    "-I",
                    "-c",
                    _api_smoke_script(
                        spec.repo / "fixture-worktree",
                        arch="llama",
                        model_dir=Path("/models/model"),
                        capacity=4,
                        max_len=256,
                        served_model_name="fixture",
                    ),
                ]
            elif name == "hardware":
                argv = [sys.executable, "-I", "-c", "print('fixture')"]
            else:
                argv = ["fixture"]
            checks[name] = {
                "argv": argv,
                "returncode": 0,
                "marker": "EXIT 0" if name == "benchmark" else marker,
                "output_sha256": sha256_bytes(output.encode()),
                "log": f"logs/{log_names[name]}.log",
                "log_sha256": sha256_file(log),
            }
            if name == "benchmark":
                checks[name]["repeats"] = compiled["benchmark"]["repeats"]
        optional_distributions = {
            "flashinfer-python",
            "flashinfer-cubin",
            "flashinfer-jit-cache",
            "nvidia-cutlass-dsl-libs-cu13",
            "sglang-kernel",
            "sglang",
            "sgl-deep-gemm",
            "flash-attn-4",
            "triton",
            "cuda-python",
            "cuda-bindings",
            "cuda-pathfinder",
            "cuda-toolkit",
            "apache-tvm-ffi",
            "ninja",
            "packaging",
        }
        distributions = {
            "torch": "1.0",
            "safetensors": "1.0",
            "tokenizers": "1.0",
            "fastapi": "1.0",
            "uvicorn": "1.0",
        }
        distributions.update({name: None for name in optional_distributions})
        receipt = {
            "schema_version": 1,
            "kind": "enginetailor.release-qualification",
            "overall": "PASS",
            "export_contract_sha256": spec.digest,
            "source": {
                "commit": spec.data["source"]["commit"],
                "tree": commit_tree(spec.repo, spec.data["source"]["commit"]),
                "main_ref": "main",
            },
            "target": spec.data["target"],
            "runtime": {
                "profile": "llama",
                "arch": "llama",
                "environment": {"ENGINETAILOR_BP_SRC_SWIGLU": "0"},
                "jit_policy": "runtime",
            },
            "task_contract": {
                "base_commit": spec.task_base.read_text().strip(),
                "task_base_sha256": sha256_file(spec.task_base),
                "task_sha256": sha256_file(spec.task),
                "compiled_sha256": sha256_file(spec.task_contract),
                "gate_module": compiled["acceptance"]["gate_module"],
                "gate_argv": compiled["acceptance"]["argv"],
                "gate_environment": compiled["acceptance"]["environment"],
                "benchmark_argv": compiled["benchmark"]["argv"],
                "benchmark_environment": compiled["benchmark"]["environment"],
                "benchmark_repeats": compiled["benchmark"]["repeats"],
            },
            "control_plane": {
                "commit": spec.data["source"]["commit"],
                "files": [
                    {
                        "path": "orchestrate/export_engine.py",
                        "sha256": "3" * 64,
                    }
                ],
            },
            "environment": {
                "python": "3.14.0",
                "platform": {
                    "system": "Linux",
                    "machine": "x86_64",
                    "libc": ["glibc", "2.39"],
                    "python_implementation": "CPython",
                    "python_cache_tag": "cpython-314",
                    "python_soabi": "cpython-314-x86_64-linux-gnu",
                },
                "distributions": distributions,
                "hardware": hardware,
            },
            "weights": {
                "mode": "external",
                "files": [
                    {"path": "config.json", "size": 2, "sha256": "0" * 64},
                    {"path": "tokenizer.json", "size": 2, "sha256": "1" * 64},
                    {"path": "model.safetensors", "size": 8, "sha256": "2" * 64},
                ],
            },
            "assets": [],
            "checks": checks,
        }
        spec.receipt.write_bytes(canonical_json_bytes(receipt))
        return spec.receipt

    def test_init_pins_full_commit_and_strict_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            repo, _run, spec_path = self._spec(Path(td))
            spec = load_spec(spec_path)
            expected_commit = resolve_commit(repo, "main")

        self.assertEqual(
            spec.data["source"]["commit"],
            expected_commit,
        )
        self.assertEqual(
            spec.data["target"]["workload"], "service concurrency=4 max_len=256"
        )
        self.assertEqual(
            spec.data["runtime"]["environment"], {"ENGINETAILOR_BP_SRC_SWIGLU": "0"}
        )
        self.assertFalse(spec.receipt.exists())

    def test_build_is_minimal_deterministic_and_verifiable(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _repo, _run, spec_path = self._spec(root)
            self._receipt(spec_path)
            spec = load_spec(spec_path, require_receipt=True)
            first = build(
                spec,
                root / "bundle-a",
                validate_control=False,
                import_check=False,
            )
            second = build(
                spec,
                root / "bundle-b",
                validate_control=False,
                import_check=False,
            )
            first_manifest = verify_bundle(first)
            second_manifest = verify_bundle(second)

            self.assertEqual(
                (first / "manifest.json").read_bytes(),
                (second / "manifest.json").read_bytes(),
            )
            self.assertEqual(first_manifest["bundle_id"], second_manifest["bundle_id"])
            self.assertTrue((first / "runtime" / "enginetailor" / "models" / "llama" / "model.py").is_file())
            self.assertFalse((first / "runtime" / "enginetailor" / "models" / "qwen3" / "model.py").exists())
            self.assertTrue((first / "config" / "profile.json").is_file())
            embedded_contract = json.loads((first / "export-contract.json").read_text())
            self.assertNotIn("repo", embedded_contract["source"])
            self.assertEqual(
                set(embedded_contract["evidence"]),
                {
                    "task_base_sha256",
                    "task_sha256",
                    "task_contract_sha256",
                    "result_sha256",
                },
            )
            self.assertNotIn("qualification", embedded_contract)
            for excluded in ("runs", "recipes", "orchestrate", "tests", "campaigns"):
                self.assertFalse((first / excluded).exists())
            requirements = (first / "locks" / "requirements-runtime.txt").read_text()
            for dependency in (
                "torch",
                "safetensors",
                "tokenizers",
                "fastapi",
                "uvicorn",
            ):
                self.assertIn(dependency + "==", requirements)
            self.assertNotIn("pytest", requirements)
            self.assertNotIn("huggingface_hub", requirements)
            launcher = (first / "engine.py").read_text()
            for cache_variable in (
                "FLASHINFER_WORKSPACE_BASE",
                "TVM_FFI_CACHE_DIR",
                "SGLANG_CACHE_DIR",
            ):
                self.assertIn(cache_variable, launcher)

    def test_profile_descriptor_freezes_embedded_control_invocation(self):
        descriptor = profile_descriptor(profile("engine-provider"))
        gate = next(
            item
            for item in descriptor["gates"]
            if item["module"] == "enginetailor.models.qwen35.gate_moe"
        )

        self.assertEqual(gate["control_argv_suffix"], [])
        self.assertEqual(gate["control_marker"], "GATE PASS")

        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td)
            (bundle / "config").mkdir()
            (bundle / "config" / "profile.json").write_bytes(
                canonical_json_bytes(descriptor)
            )
            loaded = _load_profile_descriptor(
                bundle,
                {
                    "profile_descriptor": descriptor,
                    "runtime": {
                        "profile": descriptor["name"],
                        "arch": descriptor["arch"],
                    },
                    "capabilities": descriptor["capabilities"],
                },
            )

        loaded_gate = next(
            item for item in loaded.gates if item.module == "enginetailor.models.qwen35.gate_moe"
        )
        self.assertEqual(loaded_gate.control_argv_suffix, ())
        self.assertEqual(loaded_gate.control_marker, "GATE PASS")
        _verify_check_argv(
            "negative_control",
            [
                sys.executable,
                "-m",
                "enginetailor.models.qwen35.gate_moe",
                "--fp8-baseline-attr=checkpoint_native_block_fp8",
            ],
            {
                "gate_argv": [
                    "python",
                    "-m",
                    "enginetailor.models.qwen35.gate_moe",
                    "--fp8-baseline-attr=checkpoint_native_block_fp8",
                ]
            },
            "0" * 40,
            control_argv_suffix=loaded_gate.control_argv_suffix,
        )

        with self.assertRaisesRegex(ExportError, "argv differs"):
            _verify_check_argv(
                "negative_control",
                [
                    sys.executable,
                    "-m",
                    "enginetailor.models.qwen35.gate_moe",
                    "--fp8-baseline-attr=checkpoint_native_block_fp8",
                    "--negative-control",
                ],
                {
                    "gate_argv": [
                        "python",
                        "-m",
                        "enginetailor.models.qwen35.gate_moe",
                        "--fp8-baseline-attr=checkpoint_native_block_fp8",
                    ]
                },
                "0" * 40,
                control_argv_suffix=loaded_gate.control_argv_suffix,
            )

    def test_historical_profile_defaults_to_external_control_invocation(self):
        descriptor = profile_descriptor(profile("llama"))
        for gate in descriptor["gates"]:
            gate.pop("control_argv_suffix")

        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td)
            (bundle / "config").mkdir()
            (bundle / "config" / "profile.json").write_bytes(
                canonical_json_bytes(descriptor)
            )
            loaded = _load_profile_descriptor(
                bundle,
                {
                    "profile_descriptor": descriptor,
                    "runtime": {
                        "profile": descriptor["name"],
                        "arch": descriptor["arch"],
                    },
                    "capabilities": descriptor["capabilities"],
                },
            )

        self.assertEqual(
            loaded.gates[0].control_argv_suffix,
            ("--negative-control",),
        )
        self.assertEqual(loaded.gates[0].control_marker, "CONTROL PASS")

    def test_historical_v1_source_without_plan_modules_still_builds(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _repo, _run, spec_path = self._spec(
                root,
                include_plan_sources=False,
            )
            self._receipt(spec_path)
            bundle = build(
                load_spec(spec_path, require_receipt=True),
                root / "bundle",
                validate_control=False,
                import_check=False,
            )

            manifest = verify_bundle(bundle)
            sources = set(manifest["profile_descriptor"]["source_files"])
            self.assertEqual(manifest["schema_version"], 1)
            self.assertNotIn("enginetailor/engine_plan.py", sources)
            self.assertNotIn("enginetailor/models/llama/plan.py", sources)
            self.assertFalse(
                (bundle / "runtime" / "enginetailor" / "engine_plan.py").exists()
            )

    def test_tamper_is_detected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _repo, _run, spec_path = self._spec(root)
            self._receipt(spec_path)
            bundle = build(
                load_spec(spec_path, require_receipt=True),
                root / "bundle",
                validate_control=False,
                import_check=False,
            )
            (bundle / "runtime" / "enginetailor" / "models" / "llama" / "model.py").write_text("tampered\n")

            with self.assertRaisesRegex(ExportError, "size differs|hash differs"):
                verify_bundle(bundle)

    def test_v1_api_smoke_must_use_legacy_constructor(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _repo, _run, spec_path = self._spec(root)
            receipt_path = self._receipt(spec_path)
            receipt = json.loads(receipt_path.read_text())
            receipt["checks"]["api_smoke"]["argv"][3] = (
                "from enginetailor.serve_openai import Engine\n"
                "Engine.from_plan(None,model_dir='/models/model')\n"
            )
            receipt_path.write_bytes(canonical_json_bytes(receipt))

            with self.assertRaisesRegex(ExportError, "qualification API smoke"):
                build(
                    load_spec(spec_path, require_receipt=True),
                    root / "bundle",
                    validate_control=False,
                    import_check=False,
                )

    def test_manifest_checksum_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _repo, _run, spec_path = self._spec(root)
            self._receipt(spec_path)
            bundle = build(
                load_spec(spec_path, require_receipt=True),
                root / "bundle",
                validate_control=False,
                import_check=False,
            )
            checksum = bundle / "MANIFEST.sha256"
            outside = root / "outside-checksum"
            outside.write_bytes(checksum.read_bytes())
            checksum.unlink()
            checksum.symlink_to(outside)

            with self.assertRaisesRegex(ExportError, "missing or symlinked"):
                verify_bundle(bundle)

    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _repo, _run, spec_path = self._spec(root)
            self._receipt(spec_path)
            output = root / "bundle"
            output.mkdir()
            sentinel = output / "keep"
            sentinel.write_text("owned by user")

            with self.assertRaises(FileExistsError):
                build(
                    load_spec(spec_path, require_receipt=True),
                    output,
                    validate_control=False,
                    import_check=False,
                )
            self.assertEqual(sentinel.read_text(), "owned by user")

    def test_receipt_must_bind_exact_export_contract(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _repo, _run, spec_path = self._spec(root)
            receipt_path = self._receipt(spec_path)
            receipt = json.loads(receipt_path.read_text())
            receipt["export_contract_sha256"] = "f" * 64
            receipt_path.write_bytes(canonical_json_bytes(receipt))

            with self.assertRaisesRegex(ExportError, "does not bind this export spec"):
                build(
                    load_spec(spec_path, require_receipt=True),
                    root / "bundle",
                    validate_control=False,
                    import_check=False,
                )

    def test_profile_must_match_the_registered_acceptance_gate(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo, run = self._repo(root, profile_name="qwen3")
            rc = main(
                [
                    "init",
                    "--name",
                    "wrong-profile",
                    "--from-run",
                    str(run),
                    "--repo-root",
                    str(repo),
                    "--profile",
                    "qwen3",
                    "--gpu-name",
                    "Fixture GPU",
                    "--compute-capability",
                    "10.0",
                    "--cuda-version",
                    "13.0",
                    "--capacity",
                    "4",
                    "--max-len",
                    "256",
                    "--output",
                    str(repo / "deploy" / "wrong-profile.toml"),
                ]
            )

        self.assertEqual(rc, 1)

    def test_llama_profile_does_not_inherit_qwen_sglang_dependencies(self):
        llama = profile("llama")
        qwen = profile("qwen3")
        minimal = profile("qwen3-bf16-c16")

        for selected in (llama, qwen, minimal):
            self.assertIn("enginetailor/engine_plan.py", selected.source_files)
        self.assertIn("enginetailor/models/llama/plan.py", llama.source_files)
        self.assertNotIn("enginetailor/models/qwen3/plan.py", llama.source_files)
        for selected in (qwen, minimal):
            self.assertIn("enginetailor/models/qwen3/plan.py", selected.source_files)
            self.assertNotIn("enginetailor/models/llama/plan.py", selected.source_files)
        self.assertNotIn("sglang", llama.observed_distributions)
        self.assertNotIn("sglang-kernel", llama.observed_distributions)
        self.assertIn("sglang", qwen.observed_distributions)
        self.assertIn("sglang-kernel", qwen.observed_distributions)
        self.assertNotIn("sglang", minimal.observed_distributions)
        self.assertIn("sglang-kernel", minimal.observed_distributions)
        self.assertIn("apache-tvm-ffi", minimal.required_distributions)
        self.assertIn("enginetailor/backends/sgl_jit_runtime.py", minimal.source_files)
        self.assertIn(
            "nvidia-cutlass-dsl-libs-cu13",
            llama.observed_distributions,
        )
        self.assertIn(
            "nvidia-cutlass-dsl-libs-cu13",
            qwen.observed_distributions,
        )
        self.assertIn("sgl-deep-gemm", llama.source_swiglu_distributions)
        self.assertNotIn("sgl-deep-gemm", llama.observed_distributions)

    def test_qwen_runtime_selectors_are_covered_by_plan_adapter(self):
        repo = Path(__file__).resolve().parents[1]
        selectors = set()
        for relative in profile("qwen3").source_files:
            path = repo / relative
            if path.suffix == ".py":
                selectors.update(
                    re.findall(
                        r"ENGINETAILOR_[A-Z0-9_]+",
                        path.read_text(),
                    )
                )

        non_policy_inputs = {
            "ENGINETAILOR_MODEL_DIR",
            "ENGINETAILOR_WORKER",
            # Shared backend documentation for another model family; Qwen3
            # never dispatches this selector.
            "ENGINETAILOR_QWEN35_DECODE_GEMM_BACKEND",
            # C++ compile-time macro names in the vendored DeepGEMM patch,
            # not process-environment selectors.
            "ENGINETAILOR_SWIGLU_IMPL",
            "ENGINETAILOR_SWIGLU_N",
            "ENGINETAILOR_SWIGLU_N0",
        }
        self.assertEqual(
            sorted(selectors - RUNTIME_OPTION_NAMES - non_policy_inputs),
            [],
        )

    def test_qwen_minimal_profile_is_bound_to_the_fixed_target(self):
        valid = {
            "model": "Qwen3-4B",
            "hardware": "NVIDIA SM100",
            "precision": "bf16",
            "capacity": 16,
            "max_len": 2048,
            "gpu_name": "NVIDIA SM100",
            "compute_capability": "10.0",
            "cuda_version": "13.0",
        }
        _validate_fixed_profile("qwen3-bf16-c16", **valid)
        with self.assertRaisesRegex(ExportError, "capacity must be 16"):
            _validate_fixed_profile("qwen3-bf16-c16", **{**valid, "capacity": 8})

    def test_source_swiglu_dependencies_are_conditional_roots(self):
        selected = profile("llama")

        disabled = _active_observed_distributions(selected, {"ENGINETAILOR_BP_SRC_SWIGLU": "0"})
        enabled = _active_observed_distributions(selected, {"ENGINETAILOR_BP_SRC_SWIGLU": "1"})

        self.assertNotIn("sgl-deep-gemm", disabled)
        self.assertTrue(set(selected.source_swiglu_distributions) <= set(enabled))

    def test_dependency_closure_propagates_requested_extras(self):
        class Distribution:
            def __init__(self, version, requires=()):
                self.version = version
                self.requires = list(requires)

        distributions = {
            "root": Distribution(
                "1",
                ("child[accelerated]==2",),
            ),
            "child": Distribution(
                "2",
                (
                    "base==4",
                    "accelerator==3; extra == 'accelerated'",
                ),
            ),
            "accelerator": Distribution("3"),
            "base": Distribution("4"),
        }

        def lookup(name):
            key = str(name).lower().replace("_", "-")
            try:
                return distributions[key]
            except KeyError as exc:
                raise importlib.metadata.PackageNotFoundError(key) from exc

        with mock.patch(
            "orchestrate.exporter.qualification.importlib.metadata.distribution",
            side_effect=lookup,
        ):
            closure = _distribution_versions(("root",), ())

        self.assertEqual(
            closure,
            {
                "accelerator": "3",
                "base": "4",
                "child": "2",
                "root": "1",
            },
        )

    def test_external_import_uses_launcher_cache_policy(self):
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td) / "cache"
            environment = {
                "HOME": "/proc/enginetailor-home",
                "ENGINETAILOR_CACHE_DIR": str(cache),
            }

            _apply_external_cache_environment(environment)

            for variable, child in (
                ("FLASHINFER_WORKSPACE_BASE", "flashinfer-workspace"),
                ("TVM_FFI_CACHE_DIR", "tvm-ffi"),
                ("SGLANG_CACHE_DIR", "sglang"),
            ):
                self.assertEqual(
                    environment[variable],
                    str((cache / child).resolve()),
                )

    def test_schema_v1_cannot_redirect_the_trusted_main_ref(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _repo, _run, spec_path = self._spec(root)
            text = spec_path.read_text().replace(
                'main_ref = "main"',
                'main_ref = "feature"',
                1,
            )
            spec_path.write_text(text)

            with self.assertRaisesRegex(ExportError, "fixes source.main_ref"):
                load_spec(spec_path)

    def test_swiglu_kill_switch_rejects_ambiguous_boolean_spelling(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _repo, _run, spec_path = self._spec(root)
            text = spec_path.read_text().replace(
                'ENGINETAILOR_BP_SRC_SWIGLU = "0"',
                'ENGINETAILOR_BP_SRC_SWIGLU = "false"',
                1,
            )
            spec_path.write_text(text)

            with self.assertRaisesRegex(ExportError, "literal '0' or '1'"):
                load_spec(spec_path)

    def test_qualification_source_mutation_is_detected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo, _run = self._repo(root)
            commit = resolve_commit(repo, "main")
            verify_tracked_checkout(repo, commit)
            (repo / "enginetailor" / "models" / "llama" / "model.py").write_text("mutated\n")

            with self.assertRaisesRegex(
                GitSourceError,
                "tracked source changed",
            ):
                verify_tracked_checkout(repo, commit)

    def test_semantic_config_tamper_is_detected_after_rehashing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _repo, _run, spec_path = self._spec(root)
            self._receipt(spec_path)
            bundle = build(
                load_spec(spec_path, require_receipt=True),
                root / "bundle",
                validate_control=False,
                import_check=False,
            )
            config_path = bundle / "config" / "engine.json"
            config = json.loads(config_path.read_text())
            config["name"] = "forged"
            config_path.write_bytes(canonical_json_bytes(config))

            manifest_path = bundle / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            for record in manifest["files"]:
                if record["path"] == "config/engine.json":
                    record["size"] = config_path.stat().st_size
                    record["sha256"] = sha256_file(config_path)
                    break
            source = manifest["source"]
            manifest["bundle_id"] = bundle_identity(
                source_tree=source["tree"],
                export_contract_sha256=source["export_contract_sha256"],
                qualification_receipt_sha256=source["qualification_receipt_sha256"],
                files=manifest["files"],
            )
            manifest_path.write_bytes(canonical_json_bytes(manifest))
            (bundle / "MANIFEST.sha256").write_text(
                f"{sha256_file(manifest_path)}  manifest.json\n"
            )

            with self.assertRaisesRegex(ExportError, "engine config differs"):
                verify_bundle(bundle)

    def test_default_build_rejects_an_unqualified_control_plane(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _repo, _run, spec_path = self._spec(root)
            self._receipt(spec_path)
            output = root / "bundle"

            with self.assertRaisesRegex(ExportError, "control-plane"):
                build(
                    load_spec(spec_path, require_receipt=True),
                    output,
                    import_check=False,
                )
            self.assertFalse(output.exists())

    def test_prepublish_verification_failure_leaves_no_artifact(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _repo, _run, spec_path = self._spec(root)
            self._receipt(spec_path)
            output = root / "bundle"

            with mock.patch(
                "orchestrate.exporter.verifier.verify_bundle",
                side_effect=ExportError("forced verification failure"),
            ):
                with self.assertRaisesRegex(ExportError, "forced verification"):
                    build(
                        load_spec(spec_path, require_receipt=True),
                        output,
                        validate_control=False,
                        import_check=False,
                    )
            self.assertFalse(output.exists())

    def test_legacy_run_cannot_initialize_release(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo, run = self._repo(root)
            contract = json.loads((run / ".task-contract.json").read_text())
            contract["mode"] = "legacy"
            contract["task_contract_version"] = 0
            (run / ".task-contract.json").write_bytes(canonical_json_bytes(contract))

            rc = main(
                [
                    "init",
                    "--name",
                    "legacy",
                    "--from-run",
                    str(run),
                    "--repo-root",
                    str(repo),
                    "--profile",
                    "llama",
                    "--gpu-name",
                    "Fixture GPU",
                    "--compute-capability",
                    "10.0",
                    "--cuda-version",
                    "13.0",
                    "--capacity",
                    "1",
                    "--max-len",
                    "128",
                    "--output",
                    str(repo / "deploy" / "legacy.toml"),
                ]
            )

        self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
