"""New task clocks cannot extend old contracts, epochs or source reserves."""
import datetime as dt
import hashlib
import json
from pathlib import Path
from unittest import mock

import pytest
from orchestrate.campaign import dispatch, state, supervisor, task_budget

NOW = dt.datetime(2030, 1, 1, tzinfo=dt.timezone.utc)
SHA = "a" * 64


def campaign():
    st = state.CampaignState("bounded-new-task", created_utc="2030-01-01T00:00:00Z")
    st.budget.update(worker_timeout_hours=1.5, max_wall_hours=18)
    st.continuations = [{"start_utc": "2030-01-01T00:00:00Z",
                         "deadline_utc": "2030-01-02T00:00:00Z",
                         "source_search_cutoff_utc": "2030-01-01T22:30:00Z"}]
    return st


def running_task(st, tmp_path):
    raw = json.dumps({"source_sha256": SHA, "policy": {"worker_wall_minutes": 180}}).encode()
    snapshot = tmp_path / "contract.json"
    snapshot.write_bytes(raw)
    task = {"status": "running", "dispatched_utc": "2030-01-01T00:00:00Z",
            "worktree": str(tmp_path), "session": "", "gpu": None, "gpus": [],
            "change_class": "candidate",
            "worker_budget": task_budget.plan(st, 180, change_class="candidate", source_sha256=SHA, now=NOW),
            "task_material": {"task_sha256": SHA, "contract_snapshot": str(snapshot),
                              "contract_sha256": hashlib.sha256(raw).hexdigest()}}
    st.tasks["bounded"] = task
    return task


def test_absent_override_preserves_historical_budget():
    st = campaign()
    original = st.to_dict()
    assert task_budget.plan(st, None, change_class="candidate", source_sha256=SHA, now=NOW) is None
    assert task_budget.verify(st, {}) == (None, "")
    assert st.to_dict() == original


def test_new_duration_is_prospective_and_source_window_is_stricter():
    st = campaign()
    budget = task_budget.plan(st, 180, change_class="candidate", source_sha256=SHA, now=NOW)
    assert budget["deadline_utc"] == "2030-01-01T03:00:00Z"
    assert st.budget["worker_timeout_hours"] == 1.5
    late = NOW + dt.timedelta(hours=21)
    with pytest.raises(ValueError, match="does not fit"):
        task_budget.plan(st, 180, change_class="candidate", source_sha256=SHA, now=late)
    # Read-only final qualification can use the reserved end of the epoch.
    assert task_budget.plan(st, 180, change_class="measurement", source_sha256=SHA, now=late)["deadline_utc"] == "2030-01-02T00:00:00Z"
    with pytest.raises(ValueError, match="does not fit"):
        task_budget.plan(st, 181, change_class="measurement", source_sha256=SHA, now=late)


@pytest.mark.parametrize("value", [0, 1.5])
def test_noninteger_or_nonpositive_duration_is_rejected(value):
    with pytest.raises(ValueError, match="positive integer"):
        task_budget.plan(campaign(), value, change_class="candidate", source_sha256=SHA, now=NOW)


def test_before_window_and_huge_duration_fail_cleanly():
    st = campaign()
    for now, minutes, match in [(NOW - dt.timedelta(seconds=1), 1, "before active"), (NOW, 10**100, "does not fit")]:
        with pytest.raises(ValueError, match=match):
            task_budget.plan(st, minutes, change_class="candidate", source_sha256=SHA, now=now)


@pytest.mark.parametrize("tamper", ["duration", "deadline", "task-pin", "compiled-duration", "compiled-hash"])
def test_running_clock_requires_immutable_compiled_binding(tmp_path, tamper):
    st = campaign()
    task = running_task(st, tmp_path)
    assert task_budget.verify(st, task) == (task["worker_budget"], "")
    if tamper == "duration":
        task["worker_budget"]["wall_minutes"] = 240
    elif tamper == "deadline":
        task["worker_budget"]["deadline_utc"] = "2030-01-01T04:00:00Z"
    elif tamper == "task-pin":
        task["task_material"]["task_sha256"] = "b" * 64
    else:
        p = Path(task["task_material"]["contract_snapshot"])
        raw = json.loads(p.read_text()); raw["policy"]["worker_wall_minutes"] = 240
        p.write_text(json.dumps(raw))
        if tamper == "compiled-duration":
            task["task_material"]["contract_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    budget, error = task_budget.verify(st, task)
    assert budget is None and error


def test_preflight_refuses_unfittable_budget_before_vendor_or_gpu(tmp_path):
    st = campaign()
    source = tmp_path / "task.md"; source.write_text("TASK")
    with (mock.patch.object(dispatch, "compose_task", return_value=source),
          mock.patch.object(dispatch, "validate_task_contract", return_value={"direction_id": "bounded", "_worker_wall_minutes": 180, "_change_class": "candidate"}),
          mock.patch.object(dispatch.iteration, "require_dispatchable"),
          mock.patch.object(dispatch.task_budget, "plan", side_effect=ValueError("does not fit")),
          mock.patch.object(dispatch, "_require_vendor_closure") as vendor,
          mock.patch.object(dispatch.gpu, "lease") as lease):
        with pytest.raises(RuntimeError, match="worker budget preflight"):
            dispatch._prepare_dispatch_plan(st.name, st, "bounded", task_src=source, gpu_prefer=0,
                worker="codex", model="model", effort="high", dispatch_base=SHA[:40])
    vendor.assert_not_called(); lease.assert_not_called()


def test_successful_preflight_pins_new_clock_into_record_and_worker_env(tmp_path):
    st = state.CampaignState("new-clock")
    st.budget["worker_timeout_hours"] = 1.5
    st.set_direction("bounded", status="todo", reason="test")
    source = tmp_path / "task.md"; source.write_text("TASK")
    with (mock.patch.object(dispatch, "compose_task", return_value=source),
          mock.patch.object(dispatch, "validate_task_contract", return_value={"direction_id": "bounded", "floor_item": "0.2", "_worker_wall_minutes": 180, "_change_class": "candidate"}),
          mock.patch.object(dispatch, "_require_vendor_closure"),
          mock.patch.object(dispatch.gpu, "lease", return_value=0),
          mock.patch.object(dispatch, "worktree_path", return_value=tmp_path / "worker"),
          mock.patch.dict(dispatch.os.environ, {"ENGINETAILOR_PYTHON": dispatch.os.sys.executable}, clear=True)):
        plan = dispatch._prepare_dispatch_plan(st.name, st, "bounded", task_src=source, gpu_prefer=0,
            worker="codex", model="model", effort="high", dispatch_base=SHA[:40])
    budget = plan["task_record"]["worker_budget"]
    assert budget["wall_minutes"] == 180
    assert budget["task_sha256"] == plan["task_sha256"]
    assert plan["env"]["ENGINETAILOR_TASK_DEADLINE_UTC"] == budget["deadline_utc"]
    assert st.budget["worker_timeout_hours"] == 1.5


@pytest.mark.parametrize("explicit,elapsed,ready,expected", [
    (True, 2, False, "running"), (False, 2, False, "failed"),
    (True, 3, False, "failed"), (True, 3, True, "failed")])
def test_supervisor_enforces_new_clock_without_retiming_old_tasks(tmp_path, monkeypatch, explicit, elapsed, ready, expected):
    st = campaign(); task = running_task(st, tmp_path)
    if not explicit: task.pop("worker_budget")
    if ready: (tmp_path / "RESULT.md").write_text("TASK-DONE bounded\n")
    monkeypatch.setattr(supervisor._state, "load", lambda _: st)
    monkeypatch.setattr(supervisor._state, "save", lambda _: None)
    monkeypatch.setattr(supervisor.time, "time", lambda: (NOW + dt.timedelta(hours=elapsed)).timestamp())
    monkeypatch.setattr(supervisor, "_hours_since", lambda _: elapsed)
    monkeypatch.setattr(supervisor, "_finish_worker", lambda *a: None)
    monkeypatch.setattr(supervisor, "_check_stop_rules", lambda *a: None)
    monkeypatch.setattr(supervisor.events, "append", lambda *a: None)
    monkeypatch.setattr(supervisor.notify, "notify_event", lambda *a: None)
    monkeypatch.setattr(supervisor, "run_verify", lambda *a: pytest.fail("verification cannot start without on-time handoff"))
    supervisor._tick_locked(st.name)
    assert task["status"] == expected


def test_expired_new_clock_never_releases_an_unconfirmed_worker(tmp_path, monkeypatch):
    st = campaign(); task = running_task(st, tmp_path)
    task.update(session="unkillable", gpu=0, gpus=[0])
    monkeypatch.setattr(supervisor._state, "load", lambda _: st)
    monkeypatch.setattr(supervisor._state, "save", lambda _: None)
    monkeypatch.setattr(supervisor.time, "time", lambda: (NOW + dt.timedelta(hours=3)).timestamp())
    monkeypatch.setattr(supervisor, "_stop_finished_worker_session", lambda _: (False, "session remains"))
    monkeypatch.setattr(supervisor.gpu, "release_many", lambda *a, **k: pytest.fail("unconfirmed lease release"))
    monkeypatch.setattr(supervisor.events, "append", lambda *a: None)
    monkeypatch.setattr(supervisor.notify, "notify_event", lambda *a: None)
    supervisor._tick_locked(st.name)
    assert st.status == "escalated" and task["gpus"] == [0]


@pytest.mark.parametrize("failure", ["finalized", "hard_block", "waiting_hiker"])
@pytest.mark.parametrize("stopped", [True, False])
def test_early_failure_releases_only_confirmed_workers(tmp_path, failure, stopped):
    st = campaign()
    task = running_task(st, tmp_path)
    task.update(session="example", gpu=0, gpus=[0])
    history = []

    def record_event(name, event):
        history.append("append")
        append(name, event)

    append = supervisor.events.append
    with (
        mock.patch.object(state, "CAMPAIGNS_DIR", tmp_path / "campaigns"),
        mock.patch.object(state, "load", return_value=st),
        mock.patch.object(state, "save", side_effect=lambda _: history.append("save")),
        mock.patch.object(supervisor.time, "time", return_value=NOW.timestamp()),
        mock.patch.object(supervisor, "_worker_finalization",
                          return_value=({"finalized": "failed", "hard_block": "inspect",
                                         "waiting_hiker": "wait"}[failure], "no receipt")),
        mock.patch.object(supervisor, "_detect_worker_hard_block",
                          return_value=(True, "quota")),
        mock.patch.object(supervisor, "_stop_finished_worker_session",
                          return_value=(stopped, "still running")),
        mock.patch.object(supervisor.gpu, "release_many", side_effect=lambda *a, **k: history.append("release")),
        mock.patch.object(supervisor.events, "append", side_effect=record_event),
        mock.patch.object(supervisor.notify, "notify_event", side_effect=lambda *a: history.append("notify")),
        mock.patch.object(supervisor, "_check_stop_rules"),
    ):
        event, = supervisor._tick_locked(st.name)
        assert supervisor.events.read_all(st.name) == [{"id": 1, **event}]

    assert task["status"] == "failed"
    assert event["verdict"] == "FAIL"
    if stopped:
        assert history == ["release", "save", "append", "notify"]
        assert event["type"] == ("worker_timeout" if failure == "finalized" else "worker_hard_blocked")
        assert task["gpus"] == []
    else:
        assert history == ["save", "append", "notify"]
        assert event["type"] == st.status == "escalated"
        assert task["gpus"] == [0]
        assert "shutdown unconfirmed" in task["provenance_error"]
