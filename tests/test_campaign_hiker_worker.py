"""Exercise real Hiker schedules with a local Git task and offline Goal turns."""
import datetime as dt
import json
import subprocess

import pytest

from orchestrate.campaign import agent_profile, codex_round, hiker_worker, supervisor
from orchestrate.canonical import sha256_file


@pytest.fixture
def worker(tmp_path, monkeypatch):
    for key in ("AGENT_PROFILE", "WORKER_MEMBER", "AGENT_MEMBER", "ACCELERATOR_LOCK"):
        monkeypatch.delenv(f"ENGINETAILOR_{key}", raising=False)
    root = tmp_path / "task worktree"
    root.mkdir()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    git("init", "-qb", "task/sample")
    git("-c", "user.name=test", "-c", "user.email=test@example.org",
        "commit", "-qm", "dispatch", "--allow-empty")
    base = git("rev-parse", "HEAD")
    (root / ".task-base").write_text(base)
    (root / "TASK.md").write_text("Measure the current candidate.")
    (root / ".worker-prompt.txt").write_text("Run the fixed workload.")
    contract = {"source_sha256": sha256_file(root / "TASK.md"), "policy": {
        "worker_executor": "hiker", "hiker_flow": "ralph_loop_variants/basic",
        "change_class": "measurement", "source_change_paths": [], "recipe_ids": [],
    }}
    (root / ".task-contract.json").write_text(json.dumps(contract))
    return root


def run(root, *, check=False, seconds=120):
    deadline = dt.datetime.now(dt.UTC) + dt.timedelta(seconds=seconds)
    return hiker_worker.run_worker(root, "sample", deadline.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                   agent_profile.Agent("codex", "test", "high"), check=check)


def finalization(root):
    task = {"worker_executor": "hiker", "worktree": str(root),
            "base_commit": (root / ".task-base").read_text()}
    return supervisor._worker_finalization(task, "sample")[0]


def test_source_activity_excludes_notes_and_handles_new_subtree_files(worker):
    paths = ["src/", "kernel.py"]
    (worker / "notes.md").write_text("next action")
    assert hiker_worker._source(worker, paths) == {}
    (worker / "src").mkdir()
    (worker / "src" / "one.py").write_text("first")
    (worker / "kernel.py").write_text("second")
    assert hiker_worker._source(worker, paths) == {"src/one.py": b"first", "kernel.py": b"second"}


def test_preflight_rejects_expired_and_reused_task(worker):
    assert run(worker, check=True) == 0
    assert not (worker / "runs").exists()
    with pytest.raises(ValueError, match="expired"):
        run(worker, check=True, seconds=-1)
    (worker / "runs/sample/hiker").mkdir(parents=True)
    with pytest.raises(ValueError, match="previous worker evidence"):
        run(worker, check=True)


def test_preflight_requires_an_existing_lock_when_configured(worker, monkeypatch):
    lock = worker.parent / "device.lock"
    monkeypatch.setenv("ENGINETAILOR_ACCELERATOR_LOCK", str(lock))
    with pytest.raises(ValueError, match="ENGINETAILOR_ACCELERATOR_LOCK"):
        run(worker, check=True)
    assert not (worker / "runs").exists()

    lock.touch()
    assert run(worker, check=True) == 0
    assert not (worker / "runs").exists()


def test_native_writer_advisor_handoff(worker, monkeypatch):
    profile = worker.parent / "profile.json"
    agents = {}
    for name in ("writer", "advisor"):
        env = worker.parent / name
        env.write_text(f"OPENAI_API_KEY=private-{name}")
        env.chmod(0o600)
        agents[name] = {"backend": "codex", "model": name, "effort": "high", "env_file": str(env)}
    profile.write_text(json.dumps({
        "schema_version": 1, "agents": agents, "roles": {"worker": "writer", "manager": "advisor"},
    }))
    monkeypatch.setenv("ENGINETAILOR_AGENT_PROFILE", str(profile))
    path = worker / ".task-contract.json"
    contract = json.loads(path.read_text())
    contract["policy"].update(hiker_flow="predict_then_calibrate",
                              hiker_agents={"large_model": "writer", "small_model": "advisor"})
    path.write_text(json.dumps(contract))
    models = []
    out = worker / "runs/sample/hiker"

    def goal(**args):
        assert args["env"]["OPENAI_API_KEY"] == "private-" + args["model"]
        assert 0 < args["timeout"] <= 60
        models.append(args["model"])
        (out / "state/STATE.md").write_text(str(len(models)))
        if len(models) == 6:
            (worker / "RESULT.md").write_text("---\nslug: sample\nverdict: STOP\n---\nTASK-DONE sample\n")
            assert finalization(worker) == "wait"
        return 0

    monkeypatch.setattr(codex_round, "run_goal", goal)
    assert run(worker) == 0
    assert models == ["writer"] * 4 + ["advisor", "writer"]
    assert json.loads((out / "flow_result.json").read_text())["exit_reason"] == "host_stop"
    assert finalization(worker) == "inspect"
    assert all("private-" not in p.read_text() for p in out.rglob("*") if p.is_file())


def test_convergence_does_not_manufacture_a_result(worker, monkeypatch):
    monkeypatch.setattr(codex_round, "run_goal", lambda **kwargs: 0)
    assert run(worker) == 1
    flow = json.loads((worker / "runs/sample/hiker/flow_result.json").read_text())
    assert (flow["exit_reason"], flow["rounds_idle"]) == ("converged", 3)
    assert not (worker / "RESULT.md").exists()
    assert finalization(worker) == "failed"


def test_candidate_must_still_match_the_handoff(worker, monkeypatch):
    path = worker / ".task-contract.json"
    contract = json.loads(path.read_text())
    contract["policy"].update(change_class="candidate", source_change_paths=["kernel.py"])
    path.write_text(json.dumps(contract))

    def commit():
        subprocess.run(["git", "add", "kernel.py"], cwd=worker, check=True)
        subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.org",
                        "commit", "-qm", "trial"], cwd=worker, check=True)

    def goal(**kwargs):
        (worker / "kernel.py").write_text("trial")
        commit()
        (worker / "RESULT.md").write_text("---\nslug: sample\nverdict: STOP\n---\nTASK-DONE sample\n")
        return 0

    monkeypatch.setattr(codex_round, "run_goal", goal)
    assert run(worker) == 0
    flow = json.loads((worker / "runs/sample/hiker/flow_result.json").read_text())
    assert flow["rounds_with_progress"] == 1
    assert finalization(worker) == "inspect"
    (worker / "kernel.py").write_text("later")
    commit()
    assert finalization(worker) == "failed"


def test_timeout_cannot_hide_task_mutation(worker, monkeypatch):
    def timeout(**kwargs):
        (worker / "TASK.md").write_text("changed")
        raise TimeoutError

    monkeypatch.setattr(codex_round, "run_goal", timeout)
    with pytest.raises(ValueError, match="changed task"):
        run(worker)
    assert finalization(worker) == "failed"


@pytest.mark.parametrize("receipt", ["{", "{}", '{"slug":"sample","handoff_passed":true,"candidate_commit":"old"}'])
def test_wrong_or_malformed_receipt_blocks_verification(worker, receipt):
    path = worker / "runs/sample/hiker/finalization.json"
    path.parent.mkdir(parents=True)
    path.write_text(receipt)
    assert finalization(worker) == "failed"
