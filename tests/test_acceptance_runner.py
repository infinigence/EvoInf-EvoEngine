from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import pytest

from orchestrate import acceptance_runner
from orchestrate.gate_registry import capability
from orchestrate.task_contract import compile_task_contract


TASK = """---
task_contract_version: 1
model: test
hardware: cpu
workload: shape=128
primary_metric: latency_ms
metric_direction: lower
benchmark_command: "python -m enginetailor.bench 128"
benchmark_repeats: 1
win_bar: ">=5% e2e"
headroom_citation: runs/profile/test
budget_limit: "1h / 1 candidate"
gate_module: enginetailor.models.qwen3.gate
gate_command: "GATE_TOKEN=contract python -m enginetailor.models.qwen3.gate 128"
precision: bf16
fp8_baseline_attr:
---
test task
"""

EMBEDDED_TASK = (
    TASK.replace("gate_module: enginetailor.models.qwen3.gate", "gate_module: enginetailor.models.qwen35.gate_moe")
    .replace(
        'gate_command: "GATE_TOKEN=contract python -m enginetailor.models.qwen3.gate 128"',
        'gate_command: "GATE_TOKEN=contract ENGINETAILOR_PREFILL_GEMM=fp8 python -m '
        'enginetailor.models.qwen35.gate_moe '
        '--fp8-baseline-attr=checkpoint_native_block_fp8"',
    )
    .replace("precision: bf16", "precision: fp8")
    .replace(
        "fp8_baseline_attr:\n",
        "fp8_baseline_attr: checkpoint_native_block_fp8\n",
    )
)


class AcceptanceRunnerTests(unittest.TestCase):
    def _worktree(self, root: Path) -> tuple[Path, Path]:
        package = root / "enginetailor"
        (package / "models" / "qwen3").mkdir(parents=True)
        (package / "__init__.py").write_text("")
        capture = root / "capture.json"
        (package / "models" / "qwen3" / "gate.py").write_text(
            "import json, os, sys\n"
            "from pathlib import Path\n"
            f"Path({str(capture)!r}).write_text(json.dumps("
            "{'argv': sys.argv[1:], 'token': os.environ.get('GATE_TOKEN'), "
            "'ambient_fp8': os.environ.get('ENGINETAILOR_PREFILL_GEMM'), "
            "'campaign_gpus': os.environ.get('ENGINETAILOR_CAMPAIGN_GPUS')}))\n"
            "print('CONTROL PASS — test' if '--negative-control' in sys.argv "
            "else 'GATE PASS — test')\n"
        )
        (root / "TASK.md").write_text(TASK)
        (root / ".task-contract.json").write_text(
            json.dumps(compile_task_contract(root / "TASK.md", repo_root=root))
        )
        return root, capture

    def _embedded_worktree(self, root: Path) -> tuple[Path, Path]:
        package = root / "enginetailor"
        (package / "models" / "qwen35").mkdir(parents=True)
        (package / "models" / "qwen3").mkdir(parents=True)
        (package / "__init__.py").write_text("")
        capture = root / "capture.json"
        (package / "models" / "qwen35" / "gate_moe.py").write_text(
            "import json, sys\n"
            "from pathlib import Path\n"
            f"Path({str(capture)!r}).write_text(json.dumps("
            "{'argv': sys.argv[1:]}))\n"
            "print('GATE PASS — embedded control completed')\n"
        )
        (root / "TASK.md").write_text(EMBEDDED_TASK)
        (root / ".task-contract.json").write_text(
            json.dumps(compile_task_contract(root / "TASK.md", repo_root=root))
        )
        return root, capture

    def test_executes_compiled_shape_argument_and_environment(self):
        with tempfile.TemporaryDirectory() as td:
            worktree, capture = self._worktree(Path(td))
            rc = acceptance_runner.execute(
                worktree,
                environ={
                    "ENGINETAILOR_CAMPAIGN_GPUS": "0",
                    "ENGINETAILOR_PREFILL_GEMM": "fp8",
                },
            )
            payload = json.loads(capture.read_text())

        self.assertEqual(rc, 0)
        self.assertEqual(payload["argv"], ["128"])
        self.assertEqual(payload["token"], "contract")
        self.assertIsNone(payload["ambient_fp8"])
        self.assertEqual(payload["campaign_gpus"], "0")

    def test_negative_control_only_appends_one_argument(self):
        with tempfile.TemporaryDirectory() as td:
            worktree, capture = self._worktree(Path(td))
            rc = acceptance_runner.execute(
                worktree,
                negative_control=True,
                environ={},
            )
            payload = json.loads(capture.read_text())

        self.assertEqual(rc, 0)
        self.assertEqual(payload["argv"], ["128", "--negative-control"])

    def test_mlx_selector_survives_independent_control_derivation(self):
        for variant in ("public", "fusion", "compile-seams"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as td:
                worktree = Path(td)
                gate = worktree / "enginetailor" / "models" / "mlx" / "gate.py"
                gate.parent.mkdir(parents=True)
                gate.write_text("", encoding="utf-8")
                task = TASK.replace(
                    "enginetailor.models.qwen3.gate 128",
                    f"enginetailor.models.mlx.gate --candidate-variant={variant}",
                ).replace("gate_module: enginetailor.models.qwen3.gate", "gate_module: enginetailor.models.mlx.gate")
                (worktree / "TASK.md").write_text(task, encoding="utf-8")
                (worktree / ".task-contract.json").write_text(
                    json.dumps(compile_task_contract(worktree / "TASK.md", repo_root=worktree)),
                    encoding="utf-8",
                )
                faithful, _, _ = acceptance_runner.command(worktree, python_executable="/pin/python")
                control, _, _ = acceptance_runner.command(
                    worktree, negative_control=True, python_executable="/pin/python"
                )
                self.assertEqual(
                    faithful,
                    ["/pin/python", "-m", "enginetailor.models.mlx.gate", f"--candidate-variant={variant}"],
                )
                self.assertEqual(control, [*faithful, "--negative-control"])

    def test_embedded_control_reruns_faithful_argv_and_marker(self):
        with tempfile.TemporaryDirectory() as td:
            worktree, capture = self._embedded_worktree(Path(td))
            rc = acceptance_runner.execute(
                worktree,
                negative_control=True,
                environ={},
            )
            payload = json.loads(capture.read_text())

        registered = capability("enginetailor.models.qwen35.gate_moe")
        self.assertEqual(rc, 0)
        self.assertEqual(
            payload["argv"],
            ["--fp8-baseline-attr=checkpoint_native_block_fp8"],
        )
        self.assertEqual(registered.control.argv_suffix, ())
        self.assertEqual(registered.control.expected_marker, "GATE PASS")

    def test_embedded_control_zero_exit_without_registered_marker_fails(self):
        with tempfile.TemporaryDirectory() as td:
            worktree, _ = self._embedded_worktree(Path(td))
            # The embedded contract's gate is the qwen35 one, so the wrong marker
            # has to be written there to be the marker the runner actually reads.
            (worktree / "enginetailor" / "models" / "qwen35" / "gate_moe.py").write_text(
                "print('CONTROL PASS — wrong embedded marker')\n"
            )
            rc = acceptance_runner.execute(
                worktree,
                negative_control=True,
                environ={},
            )

        self.assertEqual(rc, 1)

    def test_negative_control_accepts_colon_delimited_registered_verdict(self):
        with tempfile.TemporaryDirectory() as td:
            worktree, _ = self._worktree(Path(td))
            (worktree / "enginetailor" / "models" / "qwen3" / "gate.py").write_text(
                "import sys\n"
                "print('CONTROL PASS: convicted' if '--negative-control' "
                "in sys.argv else 'GATE PASS: faithful')\n"
            )
            rc = acceptance_runner.execute(
                worktree,
                negative_control=True,
                environ={},
            )

        self.assertEqual(rc, 0)

    def test_zero_exit_without_registered_verdict_fails(self):
        with tempfile.TemporaryDirectory() as td:
            worktree, _ = self._worktree(Path(td))
            (worktree / "enginetailor" / "models" / "qwen3" / "gate.py").write_text("print('not a verdict')\n")
            rc = acceptance_runner.execute(worktree, environ={})

        self.assertEqual(rc, 1)

    def test_timeout_terminates_gate_process_group(self):
        with tempfile.TemporaryDirectory() as td:
            worktree, _ = self._worktree(Path(td))
            (worktree / "enginetailor" / "models" / "qwen3" / "gate.py").write_text(
                "import time\n"
                "time.sleep(10)\n"
                "print('GATE PASS — too late')\n"
            )
            rc = acceptance_runner.execute(
                worktree,
                environ={},
                timeout_seconds=0.05,
            )

        self.assertEqual(rc, 124)


if __name__ == "__main__":
    unittest.main()


def test_registered_trusted_gate_uses_control_bytes_and_exact_runtime_checkout(tmp_path, monkeypatch):
    from dataclasses import replace
    from orchestrate import acceptance_runner as runner, gate_registry
    # This is a shared path-resolution test: use the worked family retained in
    # generated base.
    module = "enginetailor.models.llama.gate"
    monkeypatch.setitem(gate_registry.GATES, module,
                        replace(gate_registry.GATES[module], trusted_entry=True))
    worker_shadow = tmp_path / "enginetailor/models/llama/gate.py"
    worker_shadow.parent.mkdir(parents=True)
    worker_shadow.write_text("raise AssertionError('worker judge must not execute')\n")
    monkeypatch.setattr(runner, "resolve", lambda _: {
        "argv": ["python", "-m", module, "--candidate-variant=candidate"],
        "gate_module": module, "environment": {}})
    argv, environment, _ = runner.command(tmp_path, python_executable="/trusted/python")
    trusted = Path(runner.__file__).resolve().parents[1] / "enginetailor/models/llama/gate.py"
    assert argv == ["/trusted/python", str(trusted), "--runtime-worktree", str(tmp_path.resolve()),
                    "--candidate-variant=candidate"]
    assert environment == {"PYTHONSAFEPATH": "1"}
    control, _, _ = runner.command(tmp_path, negative_control=True,
                                   python_executable="/trusted/python")
    assert control == [*argv, "--negative-control"]


def test_unregistered_trusted_entry_is_never_selected_by_task_environment(tmp_path, monkeypatch):
    from orchestrate import acceptance_runner as runner
    module = "enginetailor.models.llama.gate"
    monkeypatch.setattr(runner, "resolve", lambda _: {
        "argv": ["python", "-m", module, "--candidate-variant=candidate"],
        "gate_module": module, "environment": {"ENGINETAILOR_TRUSTED_ENTRY": "/evil"},
        "trusted_entry": True})
    argv, _, _ = runner.command(tmp_path, python_executable="/trusted/python")
    assert argv == ["/trusted/python", "-m", module, "--candidate-variant=candidate"]


@pytest.mark.parametrize("entry", ["execute", "cli"])
@pytest.mark.parametrize("override", [None, 17.5])
def test_ordinary_gate_timeout_default_and_override(tmp_path, monkeypatch, entry, override):
    module = "enginetailor.models.llama.gate"
    monkeypatch.setattr(acceptance_runner, "resolve", lambda _: {
        "argv": ["python", "-m", module], "gate_module": module,
        "environment": {}, "mode": "compiled"})
    observed = []

    def capture(argv, *, cwd, environment, timeout_seconds):
        observed.append(timeout_seconds)
        return 0, "GATE PASS\n"

    monkeypatch.setattr(acceptance_runner, "_run_captured", capture)
    if entry == "execute":
        rc = acceptance_runner.execute(tmp_path, environ={}, timeout_seconds=override)
    else:
        argv = [str(tmp_path)]
        if override is not None:
            argv += ["--timeout-seconds", str(override)]
        rc = acceptance_runner.main(argv)
    assert rc == 0
    assert observed == [3600 if override is None else override]


@pytest.mark.parametrize("invalid", [True, 0])
def test_registry_rejects_invalid_default_timeout(invalid):
    with pytest.raises(ValueError, match="positive integer"):
        replace(capability("enginetailor.models.llama.gate"), default_timeout_seconds=invalid)


def test_clean_environment_keeps_dispatch_pinned_external_target():
    pinned = {
        "ENGINETAILOR_MODEL_DIR": "/models/muse",
        "ENGINETAILOR_MODEL_REPO": "muse-glimmer",
        "ENGINETAILOR_CAMPAIGN_GPUS": "0",
        "ENGINETAILOR_EXTERNAL_TARGET_ENGINE": "apxinf",
        "ENGINETAILOR_EXTERNAL_TARGET_REPO": "/tmp/apxinf-task",
        "ENGINETAILOR_EXTERNAL_TARGET_BRANCH": "et-task/example",
        "ENGINETAILOR_EXTERNAL_SOURCE_COMMIT": "a" * 40,
    }
    cleaned = acceptance_runner._clean_environment(
        {
            **pinned,
            "ENGINETAILOR_CANDIDATE_KNOB": "smuggled",
            "PYTHONPATH": "/tmp/worker",
            "PYTHONHOME": "/tmp/home",
            "PATH": "/usr/bin",
        },
        {"GATE_TOKEN": "contract"},
    )
    assert cleaned == {**pinned, "PATH": "/usr/bin", "GATE_TOKEN": "contract"}
