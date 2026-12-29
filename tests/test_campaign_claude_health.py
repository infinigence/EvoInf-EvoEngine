import datetime as dt
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

from orchestrate.campaign import manager_health as health


SESSION = "12345678-1234-4234-8234-123456789abc"


def transcript(tmp_path, models, *, age=0):
    now = dt.datetime.now(dt.timezone.utc)
    binding = {"backend": "claude", "session_id": SESSION, "config_dir": str(tmp_path / "config"),
               "cwd": str(tmp_path / "project with spaces"), "created_after_ms": 0, "processes": []}
    path = health.claude_transcript(Path(binding["config_dir"]), Path(binding["cwd"]), SESSION)
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps({"type": "assistant", "sessionId": SESSION,
                                     "timestamp": (now - dt.timedelta(seconds=age)).isoformat(),
                                     "message": {"model": model, "content": "private transcript text"}}) + "\n"
                            for model in models))
    directory = tmp_path / "campaign"
    directory.mkdir()
    health.write_json(directory / "campaign_state.json", {
        "name": "health-test", "status": "running", "tasks": {},
        "created_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "budget": {"max_wall_hours": 1}})
    health.write_json(directory / "manager-launch.json", binding)
    return directory, binding, path, now


@pytest.mark.parametrize("models,age,reason", [
    (["model-a"], 0, "manager_active"),
    (["model-a"], 601, "manager_activity_stale"),
    (["model-a", "<synthetic>", "<synthetic>", "<synthetic>"], 0, "agent_api_failing"),
    (["<synthetic>", "<synthetic>", "<synthetic>", "model-a"], 0, "manager_active"),
])
def test_claude_health_uses_exact_transcript_and_shared_decisions(tmp_path, models, age, reason):
    directory, binding, path, now = transcript(tmp_path, models, age=age)
    before = (directory / "campaign_state.json").read_bytes()
    with patch.object(health, "manager_process", return_value={"session_present": True, "command": "claude"}), \
         patch.object(health, "exact_goal", side_effect=AssertionError("Claude must not read Codex goals")):
        report = health.inspect(directory, tmp_path / "missing.sqlite", now)
    assert report["reason"] == reason
    assert report["action"] == ("none" if reason == "manager_active" else "owner_required")
    assert "private transcript text" not in json.dumps(report)
    assert (directory / "campaign_state.json").read_bytes() == before


def test_partial_append_does_not_hide_prior_api_failure(tmp_path):
    directory, binding, path, now = transcript(tmp_path, ["<synthetic>"] * 3)
    with path.open("a") as handle:
        handle.write('{"type":')
    assert health.claude_activity(binding)["api_failing"] is True


def test_transcript_must_match_session_and_launch_time(tmp_path):
    directory, binding, path, now = transcript(tmp_path, ["model-a"])
    binding["created_after_ms"] = int(now.timestamp() * 1000) + 1
    with pytest.raises(ValueError, match="not been observed"):
        health.claude_activity(binding)
    binding["created_after_ms"] = 0
    path.write_text(path.read_text().replace(SESSION, "another-session"))
    with pytest.raises(ValueError, match="session mismatch"):
        health.claude_activity(binding)


def test_missing_transcript_requires_owner_review(tmp_path):
    directory, binding, path, now = transcript(tmp_path, ["model-a"])
    path.rename(path.with_suffix(".saved"))
    with patch.object(health, "manager_process", return_value={"session_present": True, "command": "claude"}):
        report = health.inspect(directory, tmp_path / "missing.sqlite", now)
    assert (report["action"], report["reason"]) == ("owner_required", "transcript_unreadable")


def test_api_failure_is_not_excused_by_active_workers():
    assert health.decision(status="running", window_open=True,
                           process={"session_present": True, "command": "claude"},
                           goal={"status": "active", "api_failing": True}, jobs=[],
                           active_tasks=["worker"], idle_seconds=0) == ("owner_required", "agent_api_failing")


def test_reusing_another_backend_session_does_not_certify_launch(tmp_path):
    directory, binding, path, now = transcript(tmp_path, ["model-a"])
    with patch.object(health, "manager_process", return_value={"session_present": True, "command": "claude"}):
        report = health.inspect(directory, tmp_path / "missing.sqlite", now, backend="codex")
    assert (report["action"], report["reason"]) == ("owner_required", "manager_backend_mismatch")


def test_bind_launch_records_exact_session_without_transcript_text(tmp_path, monkeypatch):
    config = tmp_path / "config"
    path = health.claude_transcript(config, tmp_path, SESSION)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"type": "assistant", "sessionId": SESSION,
                                "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
                                "message": {"model": "model-a", "content": "private transcript text"}}) + "\n")
    directory = tmp_path / "campaigns" / "health-test"
    directory.mkdir(parents=True)
    (directory / ".manager-goal.txt").write_text("Manage until terminal\n")
    monkeypatch.delenv("ENGINETAILOR_AGENT_PROFILE", raising=False)
    monkeypatch.setattr(health, "campaign_dir", lambda name: directory)
    monkeypatch.setattr(health, "manager_process", lambda session: {
        "session_present": True, "pane_pid": 123, "process_identity": "fixed-process", "descendants": []})
    monkeypatch.setattr(sys, "argv", ["manager_health", "bind-launch", "--name", "health-test",
                                    "--backend", "claude", "--session-id", SESSION,
                                    "--created-after-ms", "0", "--config-dir", str(config),
                                    "--model", "model-a", "--effort", "xhigh"])
    assert health.main() == 0
    binding = health.read_json(directory / "manager-launch.json")
    assert binding["backend"] == "claude"
    assert binding["session_id"] == SESSION
    assert binding["cwd"] == str(tmp_path.resolve())
    assert binding["agent"]["model"] == "model-a"
    assert "private transcript text" not in json.dumps(binding)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_claude_cmd(script: str, variables: dict[str, str], settings: str | None) -> str:
    import subprocess

    lines = (REPO_ROOT / script).read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if "DEFAULT_CLAUDE_SETTINGS=" in line)
    end = next(i for i in range(start, len(lines)) if "tmux send-keys" in lines[i])
    block = "\n".join(lines[start:end])
    env = {"PATH": "/usr/bin:/bin", **variables}
    if settings is not None:
        env["ENGINETAILOR_CLAUDE_SETTINGS"] = settings
    res = subprocess.run(
        ["/bin/bash", "-c", block + "\nprintf '%s' \"$CLAUDE_CMD\""],
        env=env, capture_output=True, text=True, check=True,
    )
    return res.stdout


@pytest.mark.parametrize(
    "script,variables",
    [
        ("orchestrate/spawn.sh", {"MODEL": "claude-opus-5-5[1m]", "EFFORT": "xhigh"}),
        ("orchestrate/campaign/manager_start.sh", {
            "CLAUDE_SESSION_ID": SESSION, "MANAGER_MODEL": "claude-opus-5-5[1m]", "MANAGER_EFFORT": "high",
        }),
    ],
)
def test_claude_launch_passes_automode_disable_settings_by_default(script, variables):
    import shlex

    cmd = _build_claude_cmd(script, variables, None)
    tokens = shlex.split(cmd)
    assert "--dangerously-skip-permissions" in tokens
    assert "--settings" in tokens
    payload = json.loads(tokens[tokens.index("--settings") + 1])
    assert payload == {
        "skipDangerousModePermissionPrompt": True,
        "permissions": {"disableAutoMode": "disable"},
    }

    custom = _build_claude_cmd(script, variables, "/tmp/custom claude/settings.json")
    custom_tokens = shlex.split(custom)
    assert custom_tokens[custom_tokens.index("--settings") + 1] == "/tmp/custom claude/settings.json"

    disabled = _build_claude_cmd(script, variables, "none")
    assert "--settings" not in shlex.split(disabled)


def test_claude_settings_forwarded_across_campaign_scripts():
    for script in (
        "orchestrate/campaign/loop.sh",
        "orchestrate/campaign/loop_start.sh",
        "orchestrate/campaign/manager_start.sh",
        "orchestrate/spawn.sh",
    ):
        assert "ENGINETAILOR_CLAUDE_SETTINGS" in (REPO_ROOT / script).read_text(encoding="utf-8")


@pytest.mark.parametrize("script", ["orchestrate/spawn.sh", "orchestrate/campaign/manager_start.sh"])
def test_claude_startup_loop_declines_auto_mode_modal_before_ready(tmp_path, script):
    import subprocess

    lines = (REPO_ROOT / script).read_text(encoding="utf-8").splitlines()
    anchor = next(i for i, line in enumerate(lines) if "Make auto mode your default" in line)
    start = max(i for i in range(anchor) if lines[i].strip() == "ready=false")
    end = next(i for i in range(anchor, len(lines)) if lines[i].strip() == "done")
    loop_block = "\n".join(lines[start:end + 1]).replace("sleep 2", ":").replace("sleep 0.3", ":")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    counter = tmp_path / "capture_count"
    sent = tmp_path / "sent_keys.log"
    fake_tmux = bin_dir / "tmux"
    fake_tmux.write_text(
        f"""#!/bin/bash
if [ "$1" = "capture-pane" ]; then
  n=0
  [ -f "{counter}" ] && n="$(cat "{counter}")"
  n=$((n + 1))
  printf '%s' "$n" > "{counter}"
  if [ "$n" -eq 1 ]; then
    cat <<'EOF'
Claude Code · API Usage Billing
Make auto mode your default permission mode?
Auto mode blocks mistakes like a stray force push, then Claude tries a safer way.
❯ 1. Yes, use auto mode next time too
  2. No, keep bypass and don't ask again
Enter to confirm · Esc to cancel
EOF
  else
    cat <<'EOF'
Claude Code · API Usage Billing
bypass permissions on (shift+tab to cycle)
EOF
  fi
elif [ "$1" = "send-keys" ]; then
  shift 3
  printf '%s\\n' "$*" >> "{sent}"
fi
""",
        encoding="utf-8",
    )
    fake_tmux.chmod(0o755)

    res = subprocess.run(
        ["/bin/bash", "-c", f"SESSION=test-claude\n{loop_block}\nprintf 'ready=%s' \"$ready\""],
        env={"PATH": f"{bin_dir}:/usr/bin:/bin"},
        capture_output=True, text=True, check=True,
    )
    assert res.stdout == "ready=true"
    assert int(counter.read_text()) == 2
    assert sent.read_text().splitlines() == ["Down Enter"]
