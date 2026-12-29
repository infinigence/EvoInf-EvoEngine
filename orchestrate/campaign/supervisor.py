"""Deterministic supervisor daemon (no LLM) — TASK §5.

One ``tick()`` per poll (~15-30s):

  1. running task with a ``RESULT.md`` -> collect compact summary
  2. write a ``task_done`` event
  3. run ``orchestrate/verify.sh <slug>`` (guard+smoke+gate+neg-control) on the
     task's leased GPU
  4. attach verify outcome as a ``verify_pass``/``verify_fail`` event
  5. on green -> ``merge.py`` applies the §3b auto-merge policy
  6. notify the manager tmux with one short line
  7. enforce resource rules: v1 consecutive stops -> ``replan_required``;
     wall/task budget -> ``stopped_incomplete``; legacy campaigns retain
     ``done``; integrity failures -> ``escalated``

The supervisor never plans and never dispatches — the manager owns that.  It
only turns worker completions into verified merges + compact events.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Literal

from . import (
    advisory,
    collect,
    commit_pin,
    coverage,
    direction_outcome,
    events,
    gpu,
    handoff,
    iteration,
    memory_hook,
    merge,
    notify,
    worker_handoff,
)
from . import broker, task_budget, state as _state

REPO = _state.REPO
VERIFY = REPO / "orchestrate" / "verify.sh"


_VERIFY_ENV_KEYS = frozenset(
    {
        "ENGINETAILOR_MODEL_DIR",
        "ENGINETAILOR_MODEL_REPO",
        "ENGINETAILOR_PYTHON",
        "ENGINETAILOR_CAMPAIGN_GPUS",
        "ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED", "ENGINETAILOR_SEMANTIC_BASELINE", "ENGINETAILOR_SEMANTIC_BASELINE_VARIANT",
        "ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT", "SDKROOT", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
        "ENGINETAILOR_SEMANTIC_REFERENCE", "ENGINETAILOR_SEMANTIC_RUNTIME", "ENGINETAILOR_SEMANTIC_SUITE",
        "ENGINETAILOR_WALLX_ROOT",
        "ENGINETAILOR_WALLOSS_VARIANT",
        "ENGINETAILOR_EXTERNAL_TARGET_ENGINE",
        "ENGINETAILOR_EXTERNAL_TARGET_REPO",
        "ENGINETAILOR_EXTERNAL_TARGET_BRANCH",
        "ENGINETAILOR_EXTERNAL_SOURCE_COMMIT",
        "CUDA_VISIBLE_DEVICES",
        "ENGINETAILOR_GPU_ALLOCATOR", "ENGINETAILOR_GPU_RUN", "ENGINETAILOR_BROKER_SOCKET", "ENGINETAILOR_BROKER_OWNER",
        "TMPDIR",
        # Optional: required on tip for smoke/gate when sgl_jit assets live
        # outside the `enginetailor` env (e.g. enginetailor-anchors site-packages).
        "ENGINETAILOR_SGL_JIT_ROOT",
    }
)
# Model/checkpoint pins are target-specific and therefore optional.  The GPU
# lease is universal; new dispatches also pin ENGINETAILOR_PYTHON and TMPDIR, while the
# verifier keeps its historical interpreter fallback for already-running jobs.
_VERIFY_ENV_REQUIRED = frozenset({"CUDA_VISIBLE_DEVICES"})


def _parse_ts(ts: str) -> _dt.datetime:
    return _dt.datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(
        tzinfo=_dt.timezone.utc
    )


def _hours_since(ts: str) -> float:
    now = _dt.datetime.now(_dt.timezone.utc)
    return (now - _parse_ts(ts)).total_seconds() / 3600.0


def trusted_verify_env(task: dict) -> tuple[dict[str, str] | None, str]:
    """Return the dispatch-pinned verifier environment, or fail closed."""
    raw = task.get("verify_env")
    if not isinstance(raw, dict):
        return (
            None,
            "legacy/untrusted task record has no dispatch-pinned verify_env; "
            "redispatch is required",
        )
    unknown = sorted(set(raw) - _VERIFY_ENV_KEYS)
    if unknown:
        return None, "verify_env contains non-allowlisted keys: " + ", ".join(unknown)
    missing = sorted(_VERIFY_ENV_REQUIRED - set(raw))
    if missing:
        return None, "verify_env is missing required keys: " + ", ".join(missing)

    resolved: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(value, str) or (
            not value and key not in {"ENGINETAILOR_MODEL_REPO", "ENGINETAILOR_SGL_JIT_ROOT"}
        ):
            return (
                None,
                f"verify_env[{key!r}] must be a non-empty string "
                "(ENGINETAILOR_MODEL_REPO may be explicitly empty; "
                "ENGINETAILOR_SGL_JIT_ROOT may be omitted)",
            )
        # Optional pin: absent/empty means do not override ambient at verify.
        if key == "ENGINETAILOR_SGL_JIT_ROOT" and not value:
            continue
        resolved[key] = value
    verify_python = resolved.get("ENGINETAILOR_PYTHON")
    if verify_python is not None:
        python_path = Path(verify_python)
        if (
            not python_path.is_absolute()
            or not python_path.is_file()
            or not os.access(python_path, os.X_OK)
        ):
            return (
                None,
                "dispatch-pinned ENGINETAILOR_PYTHON is not an executable absolute file",
            )
    leased_gpus = gpu.task_gpus(task)
    broker_mode = task.get("gpu_allocator") == "broker"
    lock_queued = task.get("gpu_sharing") == "lock-queued"
    if lock_queued:
        if not str(task.get("accelerator_lock") or "").strip():
            return None, "lock-queued verifier requires dispatch-pinned accelerator_lock"
        expected_visible = str(task.get("visible_devices") or "0")
    else:
        expected_visible = "-1" if broker_mode else ",".join(str(index) for index in leased_gpus)
    if (leased_gpus or lock_queued) and resolved["CUDA_VISIBLE_DEVICES"] != expected_visible:
        return (
            None,
            "dispatch-pinned CUDA_VISIBLE_DEVICES does not match the task GPU lease set",
        )
    if broker_mode:
        if resolved.get("ENGINETAILOR_GPU_ALLOCATOR") != "broker":
            return None, "broker verifier lacks dispatch-pinned allocator"
        try:
            broker.configuration(resolved)
        except broker.BrokerConfigError as exc:
            return None, str(exc)
    return resolved, ""


def worktree_clean(task: dict) -> tuple[bool, str]:
    """Require committed code inputs while allowing root/report run artifacts."""
    worktree = Path(task.get("worktree", ""))
    return handoff.worktree_inputs_clean(worktree)


def _campaign_deadline(st) -> float:
    return st.wall_window()[1].timestamp()


def _run_before_deadline(argv, *, env, deadline, stdout_path=None, stderr_path=None):
    """Bound the entire local verifier tree, including children holding locks."""
    remaining = deadline - time.time()
    if remaining <= 0:
        raise TimeoutError("campaign wall deadline reached before verification")
    with contextlib.ExitStack() as streams:
        stdout_target = streams.enter_context(open(stdout_path, "w")) if stdout_path else subprocess.PIPE
        stderr_target = streams.enter_context(open(stderr_path, "w")) if stderr_path else subprocess.PIPE
        process = subprocess.Popen(argv, env=env, text=True, stdout=stdout_target,
                                   stderr=stderr_target, start_new_session=True)
        expired = False
        try:
            stdout, stderr = process.communicate(timeout=remaining)
        except subprocess.TimeoutExpired:
            expired = True
            # Terminate the entire model/lock process group at the deadline.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                drained = process.communicate(timeout=2)
            except subprocess.TimeoutExpired:
                drained = None
            # Even if the leader exited, a child may still hold the lock.
            # Signal the group once, then drain any pipes that remained open.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = drained if drained is not None else process.communicate(timeout=2)
    if stdout_path:
        stdout = Path(stdout_path).read_text(errors="replace")
    if stderr_path:
        stderr = Path(stderr_path).read_text(errors="replace")
    if expired:
        raise TimeoutError("campaign wall deadline terminated verification process group\n"
                           + (stdout + stderr)[-2000:])
    return subprocess.CompletedProcess(argv, process.returncode, stdout, stderr)


def run_verify(slug: str, task: dict, *, evidence_root: Path | None = None) -> tuple[bool, str]:
    """Verify exactly the dispatch-pinned candidate in its pinned environment.

    On GPU boxes the candidate is verified under ``gpu.exclusive_locks`` so no
    cooperating process can race the gate. On macOS / single-Metal-device boxes
    the dispatch record carries an ``accelerator_lock`` flock path which is
    exported as ``ENGINETAILOR_ACCELERATOR_LOCK`` so ``verify.sh`` serializes Metal
    access (see ``run_on_accelerator`` there). The two are complementary and
    both apply when present.
    """
    if not VERIFY.exists():
        return False, "verify.sh missing"

    material_ok, material_error = commit_pin.validate_task_material(task)
    if not material_ok:
        return False, f"verify refused: {material_error}"
    candidate, commit_error = commit_pin.validate_candidate(task, slug)
    if candidate is None:
        return False, f"verify refused: {commit_error}"
    pinned_env, env_error = trusted_verify_env(task)
    if pinned_env is None:
        return False, f"verify refused: {env_error}"
    clean, clean_error = worktree_clean(task)
    if not clean:
        return False, f"verify refused: {clean_error}"
    leased_gpus = gpu.task_gpus(task)
    if not leased_gpus:
        return False, "verify refused: task has no retained GPU lease"

    env = dict(os.environ)
    for key in _VERIFY_ENV_KEYS:
        env.pop(key, None)
    env.update(pinned_env)
    # New dispatches pin the provider interpreter.  Keep the supervisor
    # interpreter only as a compatibility path for already-running historical
    # task records created before ENGINETAILOR_PYTHON became part of verify_env.
    env["ENGINETAILOR_PYTHON"] = pinned_env.get("ENGINETAILOR_PYTHON", sys.executable)
    # Mac / single-Metal-device: pass the dispatch-recorded accelerator lock
    # through so verify.sh flocks the device around the gate.
    accelerator_lock = task.get("accelerator_lock")
    if accelerator_lock:
        env["ENGINETAILOR_ACCELERATOR_LOCK"] = accelerator_lock
    capture = None
    if evidence_root is not None:
        from .verification_evidence import Capture
        try:
            capture = Capture(REPO, evidence_root, slug, task, candidate, pinned_env)
        except (OSError, ValueError) as exc:
            return False, f"verification evidence initialization failed: {exc}"

    def finish_capture(green: bool, reason: str) -> bool:
        if capture is None:
            return green
        try:
            task["verify_evidence"] = capture.finish(green, reason)
        except (OSError, ValueError) as exc:
            task["verify_evidence"] = {"green": False, "error": f"capture finalization failed: {exc}"}
            return False
        return task["verify_evidence"]["green"]
    skip_gpu_flock = bool(task.get('measurement_queue')) or task.get("gpu_sharing") == "lock-queued"
    try:
        with contextlib.nullcontext() if skip_gpu_flock else gpu.exclusive_locks(leased_gpus):
            # Re-check inside the lock: the worker session was stopped before
            # this call, and no cooperating GPU process can now race the gate.
            material_ok, material_error = commit_pin.validate_task_material(task)
            if not material_ok:
                finish_capture(False, f"task material changed at lock boundary: {material_error}")
                return False, f"verify refused at lock boundary: {material_error}"
            before, commit_error = commit_pin.validate_candidate(task, slug)
            if before != candidate:
                finish_capture(False, f"candidate moved at lock boundary: {commit_error}")
                return False, f"verify refused at lock boundary: {commit_error}"
            clean, clean_error = worktree_clean(task)
            if not clean:
                finish_capture(False, f"worktree changed at lock boundary: {clean_error}")
                return False, f"verify refused at lock boundary: {clean_error}"
            if task.get("gpu_allocator") == "broker":
                remaining = max(0, int(float(task.get("verification_deadline_unix", time.time() + 7200)) - time.time()))
                if remaining < 2:
                    finish_capture(False, "campaign wall deadline reached before broker verification")
                    return False, "campaign wall deadline reached before broker verification"
                r = broker.run(
                    env, label=f"enginetailor-{slug}-independent-verify",
                    mode="exclusive", queue_timeout=min(3600, max(1, remaining // 2)),
                    run_timeout=min(3600, max(1, remaining // 2)), cwd=REPO,
                    argv=["bash", str(VERIFY), slug],
                )
            elif task.get("verification_deadline_unix") is not None:
                r = _run_before_deadline(["bash", str(VERIFY), slug], env=env,
                                         deadline=float(task["verification_deadline_unix"]),
                                         stdout_path=capture.stdout if capture else None,
                                         stderr_path=capture.stderr if capture else None)
            else:
                r = subprocess.run(
                    ["bash", str(VERIFY), slug], env=env,
                    capture_output=True, text=True,
                )
            if capture:
                capture.persist(r)
            clean, clean_error = worktree_clean(task)
            if not clean:
                finish_capture(False, f"worktree changed: {clean_error}")
                return (
                    False,
                    f"verify invalidated because worktree changed during gate: "
                    f"{clean_error}",
                )
            material_ok, material_error = commit_pin.validate_task_material(task)
            if not material_ok:
                finish_capture(False, f"task material changed: {material_error}")
                return (
                    False,
                    f"verify invalidated because task inputs changed during gate: "
                    f"{material_error}",
                )
            after, commit_error = commit_pin.validate_candidate(task, slug)
            if after is None or after != candidate:
                finish_capture(False, f"candidate moved: {commit_error}")
                return (
                    False,
                    f"verify refused result because candidate moved during "
                    f"verification: "
                    f"{commit_error or f'{candidate[:12]} -> {after[:12]}'}",
                )
    except (gpu.GPUExclusiveLockError, broker.BrokerConfigError, ValueError, TypeError, TimeoutError, OSError) as exc:
        finish_capture(False, str(exc))
        return False, f"verify refused: {exc}"

    green = r.returncode == 0 and "ALL GREEN" in r.stdout
    output = (r.stdout + r.stderr).strip()
    tail = output.splitlines()[-8:]
    if task.get("gpu_allocator") == "broker":
        broker_receipt = broker.receipt(output)
        if broker_receipt is None:
            green = False
            tail.insert(0, "broker_receipt=missing")
        else:
            job_id, physical_gpus, terminal, exit_code = broker_receipt
            green = green and terminal == "completed" and exit_code == 0
            tail.insert(0, f"broker_job={job_id} physical_gpus={physical_gpus} state={terminal} exit={exit_code}")
    green = finish_capture(green, "verification ALL GREEN" if green else "verification failed")
    if capture:
        tail.append("independent_receipt=" + task["verify_evidence"].get("path", task["verify_evidence"].get("error", "missing")))
    return green, "\n".join(tail)


def completion_commit_ready(
    task: dict,
    slug: str,
) -> tuple[bool, str, str | None, bool]:
    """Require an immutable, scope-clean candidate before consuming TASK-DONE.

    Workers commonly write the literal marker into RESULT.md while they are
    still composing the report.  Treating that text as an atomic completion
    signal races the subsequent ``git commit`` and makes the oracle guard see
    an uncommitted protected-path edit.  The dispatch base is already recorded
    in ``.task-base``; candidate tasks must be ahead of that base, while a
    read-only measurement must remain exactly on it. A failed nomination may
    finish at the exact base with explicit STOP/FAIL/default-OFF and no
    acceptance claim, without manufacturing a source commit. No tracked/index change or
    undeclared source path may remain, and the candidate cannot commit
    orchestrator-owned RESULT/run evidence. Untracked RESULT/run artifacts are
    copied separately by archive.sh.

    Returns ``(ready, reason, candidate_commit, trust_failure)``.  A trust
    failure means waiting cannot make the record safe (for example, a legacy
    record with no dispatch pin or a branch that moved after being pinned).
    """
    material_ok, material_error = commit_pin.validate_task_material(task)
    if not material_ok:
        return False, material_error, None, True
    candidate, trust_error = commit_pin.current_candidate(task, slug)
    if candidate is None:
        return False, trust_error, None, True
    base = task["base_commit"]
    wt = Path(task["worktree"])

    ahead = subprocess.run(
        ["git", "-C", str(wt), "rev-list", "--count", f"{base}..{candidate}"],
        capture_output=True,
        text=True,
    )
    if ahead.returncode != 0:
        return (
            False,
            f"cannot compare worker HEAD to dispatch base: "
            f"{ahead.stderr.strip()[:160]}",
            None,
            True,
        )
    try:
        if (
            int(ahead.stdout.strip()) < 1
            and task.get("change_class") != "measurement"
            and not handoff.unchanged_candidate_stop(
                wt, slug, base, candidate, str(task.get("change_class", ""))
            )
        ):
            return (
                False,
                "TASK-DONE present but worker HEAD has no commit after .task-base",
                None,
                False,
            )
    except ValueError:
        return (
            False,
            f"invalid rev-list count: {ahead.stdout.strip()!r}",
            None,
            True,
        )

    boundary_ok, boundary_reason = handoff.artifact_boundary_clean(
        wt, base, candidate
    )
    if not boundary_ok:
        # The worker can repair this without rewriting history: remove the
        # report/evidence from the index and commit the resulting final diff.
        return False, boundary_reason, None, False
    scope_ok, scope_reason = handoff.change_scope_clean(
        wt,
        base,
        candidate,
        change_class=str(task.get("change_class", "")),
        source_change_paths=task.get("source_change_paths", []),
    )
    if not scope_ok:
        return False, scope_reason, None, False

    result = wt / "RESULT.md"
    if not result.is_file():
        return False, "RESULT.md is missing", None, False
    try:
        result_text = result.read_text(errors="strict")
    except (OSError, UnicodeError) as exc:
        return False, f"cannot read RESULT.md: {exc}", None, False
    recipes_ok, recipes_reason = worker_handoff.validate_recipe_outcomes(
        wt, result_text
    )
    if not recipes_ok:
        return False, recipes_reason, None, False
    direction_ok, direction_reason = worker_handoff.validate_direction_outcome(
        wt, result_text
    )
    if not direction_ok:
        return False, direction_reason, None, False
    current_result = subprocess.run(
        ["git", "-C", str(wt), "hash-object", "--", "RESULT.md"],
        capture_output=True,
        text=True,
    )
    if current_result.returncode != 0:
        return (
            False,
            f"cannot hash RESULT.md: {current_result.stderr.strip()[:160]}",
            None,
            False,
        )
    base_result = subprocess.run(
        ["git", "-C", str(wt), "rev-parse", "--verify", f"{base}:RESULT.md"],
        capture_output=True,
        text=True,
    )
    if (
        base_result.returncode == 0
        and base_result.stdout.strip() == current_result.stdout.strip()
    ):
        return False, "RESULT.md is unchanged from the dispatch base", None, False

    clean, clean_error = worktree_clean(task)
    if not clean:
        return False, f"{clean_error} after TASK-DONE", None, False
    return (
        True,
        "worker candidate is immutable, RESULT.md is fresh, source tree is "
        f"clean, {scope_reason}, and {recipes_reason}",
        candidate,
        False,
    )


def _set_waiting_reason(st, task: dict, reason: str) -> None:
    """Persist a compact, machine-readable explanation for a polling wait."""
    if task.get("waiting_reason") == reason:
        return
    task["waiting_reason"] = reason
    task["waiting_since_utc"] = _state.utcnow()
    _state.save(st)


def _clear_waiting_reason(task: dict) -> None:
    task.pop("waiting_reason", None)
    task.pop("waiting_since_utc", None)


def result_identity_ready(
    slug: str,
    task: dict,
    summary: dict,
) -> tuple[bool, str]:
    """Bind a collected report to the task that produced it.

    Every report needs an exact final ``TASK-DONE <slug>`` marker. Legacy task
    contracts may omit RESULT front matter, but if a slug is present it must
    match. Strict v1 task contracts require both independent slug witnesses.
    """
    marker_slug = summary.get("task_done_slug")
    if marker_slug != slug:
        return False, (
            f"final TASK-DONE slug {marker_slug!r} does not match task {slug!r}"
        )

    reported_slug = summary.get("slug")
    if reported_slug is not None and reported_slug != slug:
        return False, (
            f"RESULT front-matter slug {reported_slug!r} does not match task {slug!r}"
        )

    contract_version = None
    contract_path = Path(task.get("worktree", "")) / ".task-contract.json"
    if contract_path.is_file():
        try:
            contract_version = json.loads(
                contract_path.read_text(errors="strict")
            ).get("task_contract_version")
        except (OSError, UnicodeError, json.JSONDecodeError, AttributeError) as exc:
            return False, f"cannot validate task contract identity: {type(exc).__name__}"
    if contract_version == 1 and reported_slug != slug:
        return False, "strict v1 task requires matching RESULT front-matter slug"
    return True, "RESULT identity matches dispatched task"


def _finish_worker(st, task: dict) -> None:
    session = task.get("session")
    if session:
        with contextlib.suppress(Exception):
            subprocess.run(["tmux", "kill-session", "-t", session], capture_output=True)
    if task.get("gpu_sharing") != "lock-queued":
        gpu.release_many(gpu.task_gpus(task), owner=st.name)
    task["gpu"] = None
    task["gpus"] = []


_SLUG_PATH_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
)


def _worker_finalization(
    task: dict, slug: str,
) -> tuple[Literal["inspect", "wait", "failed"], str]:
    """Decide whether the supervisor can inspect RESULT.md yet.

    Hiker can leave a draft report between rounds. Native and Humanize workers
    allow normal report inspection unless a finalizer explicitly failed.
    """
    hiker = task.get("worker_executor") == "hiker"
    invalid = "failed" if hiker else "inspect"
    worktree = task.get("worktree")
    if not isinstance(worktree, str) or not worktree:
        return invalid, "task has no worktree"
    if (not isinstance(slug, str) or not slug or ".." in slug
            or any(char not in _SLUG_PATH_CHARS for char in slug)):
        return invalid, "task slug is not receipt-path safe"
    executor = "hiker" if hiker else "humanize"
    receipt = Path(worktree) / "runs" / slug / executor / "finalization.json"
    try:
        record = json.loads(receipt.read_text(errors="strict"))
    except FileNotFoundError:
        return ("wait" if hiker else "inspect"), "worker has not finalized"
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return invalid, f"cannot read worker finalization receipt: {type(exc).__name__}"
    if not isinstance(record, dict) or record.get("slug") != slug:
        return invalid, "finalization receipt does not belong to this task"
    if hiker:
        if record.get("handoff_passed") is not True:
            return "failed", str(record.get("handoff_reason") or "invalid Hiker handoff")[:120]
        candidate, error = commit_pin.current_candidate(task, slug)
        if not candidate or candidate != record.get("candidate_commit"):
            return "failed", error or "candidate differs from Hiker handoff"
        return "inspect", "Hiker handoff matches the candidate"
    if record.get("handoff_passed") is not False:
        return "inspect", "worker finalization passed its handoff"
    # ``hmz_executor resume`` relaunches only the host and never re-runs
    # ``finalize()``, so a receipt from before the current launch is stale.
    # ``start()`` rewrites launch.json ``started_at`` on every start/resume.
    launch = receipt.with_name("launch.json")
    try:
        started_at = float(json.loads(launch.read_text(errors="strict"))["started_at"])
    except FileNotFoundError:
        started_at = None
    except (OSError, UnicodeError, ValueError, TypeError, KeyError):
        return "inspect", "cannot read worker launch receipt"
    if started_at is not None and receipt.stat().st_mtime <= started_at:
        return "inspect", "finalization receipt predates the current worker launch"
    reason = str(record.get("handoff_reason") or "no reason recorded")[:120]
    return "failed", f"finalization handoff_passed=false: {reason}"


_HARD_BLOCK_PATTERNS: tuple[tuple[str, str], ...] = (
    ("cloudflare_403", "attention required! | cloudflare"),
    ("http_403", "code 403"),
    ("http_403_status", "http 403"),
    ("http_401", "code 401"),
    ("http_402", "code 402"),
    ("quota_exceeded", "quota exceeded"),
    ("insufficient_quota", "insufficient_quota"),
)


def _capture_worker_pane(session: str, lines: int = 80) -> str | None:
    """Best-effort read of the tail of a live worker tmux pane."""
    try:
        res = subprocess.run(
            ["tmux", "capture-pane", "-t", session, "-p", "-S", f"-{lines}"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    return res.stdout


def _detect_worker_hard_block(
    task: dict,
    slug: str,
    *,
    grace_minutes: float = 5.0,
    now_ts: float | None = None,
) -> tuple[bool, str]:
    """Detect persistent non-recoverable gateway blocks (401/402/403/Cloudflare/quota).

    Requires the hard-block marker to persist for at least ``grace_minutes``
    before tripping so transient errors never false-fire, while releasing the
    worker slot in minutes instead of burning an 8-hour worker timeout.
    """
    session = task.get("session")
    if not session:
        return False, "worker has no tmux session"
    pane = _capture_worker_pane(session)
    if not pane:
        return False, "pane unreadable"
    lowered = pane.lower()
    matched = [label for label, needle in _HARD_BLOCK_PATTERNS if needle in lowered]
    if not matched:
        task.pop("hard_block_first_seen_utc", None)
        return False, "no hard-block markers"
    now = time.time() if now_ts is None else float(now_ts)
    first_seen = task.get("hard_block_first_seen_utc")
    if not first_seen:
        task["hard_block_first_seen_utc"] = _dt.datetime.fromtimestamp(
            now, _dt.timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        if grace_minutes > 0:
            return False, f"hard-block marker {matched[0]} observed; awaiting grace window"
        elapsed_min = 0.0
    else:
        try:
            elapsed_min = max(0.0, (now - task_budget.parse_utc(first_seen).timestamp()) / 60.0)
        except (ValueError, TypeError):
            elapsed_min = grace_minutes
    if elapsed_min < grace_minutes:
        return False, f"hard-block marker {matched[0]} persisting ({elapsed_min:.1f}/{grace_minutes:.1f}m)"
    return True, f"persistent gateway hard-block ({', '.join(matched)}) for {elapsed_min:.1f}m on {slug}"


def _stop_finished_worker_session(task: dict) -> tuple[bool, str]:
    """Stop worker mutation while retaining its GPU reservation.

    A failed ``kill-session`` is not treated as success unless ``has-session``
    proves the session is already absent.  This keeps the next supervisor tick
    retrying instead of permanently wedging behind the worker's GPU flock.
    """
    if task.get("worker_stopped_utc"):
        return True, "worker session already stopped"
    session = task.get("session")
    if not session:
        task["worker_stopped_utc"] = _state.utcnow()
        return True, "worker has no tmux session"
    try:
        killed = subprocess.run(
            ["tmux", "kill-session", "-t", session],
            capture_output=True,
            text=True,
        )
        if killed.returncode != 0:
            present = subprocess.run(
                ["tmux", "has-session", "-t", session],
                capture_output=True,
                text=True,
            )
            if present.returncode == 0:
                return False, f"tmux session {session} is still running"
            if present.returncode not in (1,):
                return (
                    False,
                    f"cannot prove tmux session {session} stopped: "
                    f"{present.stderr.strip()[:160]}",
                )
    except OSError as exc:
        return False, f"cannot stop tmux session {session}: {exc}"
    task["worker_stopped_utc"] = _state.utcnow()
    task.pop("worker_stop_error", None)
    return True, f"tmux session {session} stopped"


def _emit(name: str, emitted: list[dict], event: dict) -> None:
    """Persist a new supervisor event before waking the manager."""
    events.append(name, event)
    notify.notify_event(name, event)
    emitted.append(event)


def _fail_provenance(
    name: str,
    st,
    slug: str,
    task: dict,
    reason: str,
    emitted: list[dict],
    *,
    finish_worker: bool = True,
) -> None:
    """Terminate a task whose immutable dispatch/commit identity is unusable."""
    task["status"] = "failed"
    task["provenance_error"] = reason
    if finish_worker:
        _finish_worker(st, task)
    else:
        # An unkillable worker may still own the physical GPU. Retain its
        # reservation and escalate the campaign rather than leasing that device
        # to another task under a false assumption of cleanup.
        st.status = "escalated"
    _state.save(st)
    event = events.make_event(
        type="escalated",
        slug=slug,
        verdict="FAIL",
        summary=f"campaign provenance refused task: {reason}",
    )
    _emit(name, emitted, event)


def _fail_worker(
    name: str, st, slug: str, emitted: list[dict], summary: str,
    *, stop_reason: str | None = None, event_type: str = "worker_timeout",
) -> None:
    """Release a failed worker, retaining its lease if required shutdown fails."""
    task = st.tasks[slug]
    if stop_reason is not None:
        stopped, error = _stop_finished_worker_session(task)
        if not stopped:
            _fail_provenance(
                name, st, slug, task, f"{stop_reason}; shutdown unconfirmed: {error}",
                emitted, finish_worker=False,
            )
            return
    task["status"] = "failed"
    _finish_worker(st, task)
    _state.save(st)
    event = events.make_event(type=event_type, slug=slug, verdict="FAIL", summary=summary)
    _emit(name, emitted, event)


def _wait_for_handoff(
    name: str, st, slug: str, emitted: list[dict], timeout_h: float,
    *, waiting: str, expired: str,
) -> None:
    task = st.tasks[slug]
    if _hours_since(task.get("dispatched_utc", st.created_utc)) > timeout_h:
        _fail_worker(name, st, slug, emitted, expired)
    else:
        _set_waiting_reason(st, task, waiting)


def tick(name: str, do_verify: bool = True, do_merge: bool = True) -> list[dict]:
    """One supervisor pass. Returns the events emitted (already persisted)."""
    with _state.campaign_lock(name):
        return _tick_locked(name, do_verify=do_verify, do_merge=do_merge)


def early_screening_stop_reason(name, slug, task, summary):
    """Evidence-only routing; never supplies a passing verification."""
    if task.get("task_intent") != "exploration":
        return None
    contract = json.loads((Path(task["worktree"]) / ".task-contract.json").read_text())
    policy = contract.get("policy", {})
    if (policy.get("task_intent") != "exploration"
            or policy.get("integration_policy") != "archive_only"
            or task.get("integration_policy") != "archive_only"):
        raise ValueError("exploration differs from its archive-only dispatch contract")
    return "exploration evidence only; independent acceptance not requested"


def _tick_locked(name: str, do_verify: bool = True, do_merge: bool = True) -> list[dict]:
    st = _state.load(name)
    emitted: list[dict] = []

    if st.status in coverage.TERMINAL_CAMPAIGN_STATUSES:
        return emitted

    # Do not enter another potentially long model verification after expiry.
    # This also handles a campaign waiting indefinitely in replan_required.
    if time.time() >= _campaign_deadline(st):
        _check_stop_rules(name, emitted)
        return emitted

    for slug in list(st.running_tasks()):
        task = st.tasks[slug]
        worker_timeout_h = float(st.budget.get("worker_timeout_hours", 8))
        bounded, budget_error = task_budget.verify(st, task)
        if budget_error:
            _fail_provenance(name, st, slug, task,
                             f"worker budget integrity failed: {budget_error}", emitted)
            continue
        if bounded is not None:
            worker_timeout_h = bounded["wall_minutes"] / 60
            if (time.time() >= task_budget.parse_utc(bounded["deadline_utc"]).timestamp()
                    and not task.get("worker_stopped_utc")):
                _fail_worker(
                    name, st, slug, emitted,
                    f"dispatch-pinned worker deadline {bounded['deadline_utc']} exceeded "
                    "before supervisor-confirmed handoff",
                    stop_reason="worker deadline expired",
                )
                continue

        # Finalized or persistently blocked workers cannot supply a handoff.
        # Confirm shutdown before releasing their reservations.
        if not task.get("worker_stopped_utc"):
            action, finalized_reason = _worker_finalization(task, slug)
            if action == "failed":
                _fail_worker(
                    name, st, slug, emitted,
                    f"worker finalized without a passable handoff ({finalized_reason}); "
                    f"released early instead of waiting for "
                    f"{task.get('worker_executor_deadline_utc') or 'the worker timeout'}",
                    stop_reason="worker finalized without a handoff",
                )
                continue
            grace_min = float(st.budget.get("hard_block_grace_minutes", 5.0))
            if grace_min >= 0:
                blocked, block_reason = _detect_worker_hard_block(
                    task, slug, grace_minutes=grace_min
                )
                if blocked:
                    _fail_worker(
                        name, st, slug, emitted,
                        f"circuit-breaker released worker early: {block_reason}",
                        stop_reason=f"worker hard-blocked ({block_reason})",
                        event_type="worker_hard_blocked",
                    )
                    continue
            if action == "wait":
                _wait_for_handoff(
                    name, st, slug, emitted, worker_timeout_h,
                    waiting=finalized_reason,
                    expired="Hiker worker did not finalize before timeout",
                )
                continue

        result = Path(task["worktree"]) / "RESULT.md"
        if not result.exists():
            if task.get("status") in ("running", "queued"):
                _wait_for_handoff(
                    name, st, slug, emitted, worker_timeout_h,
                    waiting="waiting for RESULT.md",
                    expired=f"worker exceeded {worker_timeout_h}h with no RESULT.md",
                )
            else:
                _set_waiting_reason(st, task, "waiting for RESULT.md")
            continue

        summary = collect.collect(result)
        if summary.get("task_done") is not True:
            _wait_for_handoff(
                name, st, slug, emitted, worker_timeout_h,
                waiting=f"RESULT.md exists; waiting for exact final TASK-DONE {slug}",
                expired=f"worker exceeded {worker_timeout_h}h; RESULT.md lacks TASK-DONE",
            )
            continue

        identity_ready, identity_reason = result_identity_ready(slug, task, summary)
        if not identity_ready:
            _wait_for_handoff(
                name, st, slug, emitted, worker_timeout_h,
                waiting=f"RESULT identity blocked: {identity_reason}",
                expired=f"worker exceeded {worker_timeout_h}h; RESULT.md does not "
                        f"belong to this task: {identity_reason}",
            )
            continue

        pinned_env, env_reason = trusted_verify_env(task)
        if pinned_env is None:
            _fail_provenance(name, st, slug, task, env_reason, emitted)
            continue

        (
            commit_ready,
            commit_reason,
            candidate_commit,
            trust_failure,
        ) = completion_commit_ready(task, slug)
        if not commit_ready:
            if trust_failure:
                _fail_provenance(
                    name, st, slug, task, commit_reason, emitted
                )
                continue
            # The marker can precede the final commit. Keep the reservation
            # until the commit arrives or the worker's own deadline passes.
            _wait_for_handoff(
                name, st, slug, emitted, worker_timeout_h,
                waiting=f"handoff blocked: {commit_reason}",
                expired=f"worker exceeded {worker_timeout_h}h; TASK-DONE is not "
                        f"commit-backed: {commit_reason}",
            )
            continue

        # Pin once, before any independent command reads the candidate.  The
        # commit_pin checks in run_verify() and merge.merge() refuse a later
        # force-push, commit, reset, detached HEAD, or branch/worktree split.
        if task.get("candidate_commit") not in (None, candidate_commit):
            _fail_provenance(
                name,
                st,
                slug,
                task,
                "candidate_commit changed while completion was being pinned",
                emitted,
            )
            continue
        task["candidate_commit"] = candidate_commit
        worker_stopped, stop_error = _stop_finished_worker_session(task)
        if not worker_stopped:
            task["worker_stop_error"] = stop_error
            task["waiting_reason"] = (
                f"handoff ready; waiting to stop worker session: {stop_error}"
            )
            task["waiting_since_utc"] = _state.utcnow()
            _state.save(st)
            if (
                _hours_since(task.get("dispatched_utc", st.created_utc))
                > worker_timeout_h
            ):
                _fail_provenance(
                    name,
                    st,
                    slug,
                    task,
                    f"cannot stop completed worker session: {stop_error}",
                    emitted,
                    finish_worker=False,
                )
            continue
        _state.save(st)

        # A reservation/flock prevents cooperating EngineTailor jobs, but legacy or
        # external users can still enter the physical GPU.  Never turn a
        # completed RESULT into an independently verified event while such a
        # process is present; the next tick retries after the device is idle.
        # This check also lets a just-finished worker release CUDA allocations
        # before verify starts its own model load.
        task_gpus = gpu.task_gpus(task)
        if task_gpus and task.get("gpu_sharing") != "lock-queued":
            device_busy = any(
                gpu._externally_held(index) or gpu._hardware_busy(index)
                for index in task_gpus
            )
            if device_busy:
                _set_waiting_reason(
                    st,
                    task,
                    "worker stopped; waiting for leased GPUs "
                    f"{list(task_gpus)} to become idle",
                )
                if (
                    _hours_since(task.get("dispatched_utc", st.created_utc))
                    > worker_timeout_h
                ):
                    _fail_provenance(
                        name,
                        st,
                        slug,
                        task,
                        "GPU remained busy/locked after the completed worker "
                        "session stopped",
                        emitted,
                        finish_worker=False,
                    )
                continue

        _clear_waiting_reason(task)
        task["result"] = {
            "verdict": summary.get("verdict"),
            "gate": summary.get("gate"),
            "collected_utc": _state.utcnow(),
            "candidate_commit": candidate_commit,
        }
        task["status"] = "collecting"
        _state.save(st)
        done_ev = events.make_event(
            type="task_done",
            slug=slug,
            verdict=summary.get("verdict", "UNKNOWN"),
            default_on=summary.get("default_on"),
            gate=summary.get("gate", "n/a"),
            metric_delta=summary.get("metric_delta"),
            summary=summary.get("summary", ""),
            artifacts=[f"enginetailor-{slug}/RESULT.md"],
        )
        _emit(name, emitted, done_ev)

        if not do_verify:
            continue

        try:
            exploration = early_screening_stop_reason(name, slug, task, summary)
        except (ValueError, OSError, KeyError) as exc:
            _fail_provenance(name, st, slug, task, str(exc), emitted)
            continue
        if exploration:
            task["verify"] = {"status": "not_run", "green": False, "gate": "n/a",
                              "reason": exploration, "candidate_commit": candidate_commit}
            _state.save(st)
            if do_merge:
                merge.merge(name, slug, verify_green=False)
                st = _state.load(name)
            continue

        # --- 3/4) verify -------------------------------------------
        task["status"] = "verify"
        task["verification_deadline_unix"] = _campaign_deadline(st)
        _state.save(st)
        green, log = run_verify(slug, task, evidence_root=_state.campaign_dir(name) / "independent-verification" / slug)
        task["verify"] = {
            "green": green,
            "log": log,
            "utc": _state.utcnow(),
            "candidate_commit": candidate_commit,
            "evidence": task.get("verify_evidence"),
        }
        _state.save(st)
        vev = events.make_event(
            type="verify_pass" if green else "verify_fail",
            slug=slug,
            verdict=summary.get("verdict", "UNKNOWN"),
            gate="PASS" if green else "FAIL",
            summary=("verify ALL GREEN" if green else f"verify RED: {log[-160:]}"),
        )
        # This is an advisory evidence/reflection hook, not a planner or gate.
        # Keep it best-effort even if a future implementation regresses and
        # raises: deterministic verification/merge must remain authoritative.
        try:
            memory_hook.attach_verification_note(name, vev, task=task)
        except Exception as exc:
            print(f"[memory-hook] WARN: {exc}", file=sys.stderr)
        _emit(name, emitted, vev)

        # --- 5) merge policy ---------------------------------------
        if do_merge:
            policy = merge.decide_for_task(
                summary,
                green,
                task,
                min_e2e_gain=float(st.budget.get("min_e2e_gain", 0.05)),
            )
            if policy["action"] == "merge" and not bool(st.budget.get("auto_merge", True)):
                task["status"] = "verified"
                task["merge"] = {
                    "action": "manual",
                    "reason": "auto_merge=false; independently verified and awaiting explicit CLI merge",
                }
                _finish_worker(st, task)
                _state.save(st)
                continue
            task["status"] = "merging"
            _state.save(st)
            out = merge.merge(name, slug, verify_green=green)
            # merge.merge emits its own event + updates state; re-read.
            st = _state.load(name)
            if out.get("action") == "merge" or (out.get("action") == "archive" and out.get("archived")):
                try:
                    direction_outcome.apply_archived(
                        st,
                        slug,
                        summary,
                        verify_green=green,
                        merge_action=out["action"],
                    )
                    _state.save(st)
                except ValueError as exc:
                    st.status = "escalated"
                    _state.save(st)
                    dev = events.make_event(
                        type="escalated",
                        slug=slug,
                        verdict="FAIL",
                        summary=f"direction outcome refused: {exc}",
                    )
                    _emit(name, emitted, dev)
                    return emitted
            mev = events.latest(name, 1)
            if mev:
                notify.notify_event(name, mev[-1])
                emitted.append(mev[-1])

    _check_stop_rules(name, emitted)
    return emitted


def _check_stop_rules(name: str, emitted: list[dict]) -> None:
    st = _state.load(name)
    if st.status in coverage.TERMINAL_CAMPAIGN_STATUSES:
        return
    stop_condition = iteration.campaign_stop_condition(st)
    if stop_condition:
        reason = stop_condition["reason"]
        kind = stop_condition["kind"]
        if kind == "replan" and st.status == "replan_required":
            return
        stop_errors = []
        if kind == "budget":
            for slug in list(st.running_tasks()):
                task = st.tasks[slug]
                stopped, error = _stop_finished_worker_session(task)
                if not stopped:
                    task["worker_stop_error"] = error
                    stop_errors.append(f"{slug}: {error}")
                    continue
                # Preserve all raw evidence/worktree bytes. Budget interruption
                # is not an independently verified candidate or automatic archive.
                task["status"] = "stopped"
                task["budget_stop_reason"] = reason
                if task.get("gpu_sharing") != "lock-queued":
                    gpu.release_many(gpu.task_gpus(task), owner=st.name)
                task["gpu"], task["gpus"] = None, []
            manager = {"session": f"enginetailor-mgr-{name.replace('.', '_')}"}
            manager_stopped, error = _stop_finished_worker_session(manager)
            if not manager_stopped:
                stop_errors.append(f"manager: {error}")
            # No dependency on an agent noticing a notification and stopping
            # itself after the human's wall-clock budget has elapsed.
            if stop_errors:
                st.status = "escalated"
                reason += "; shutdown unconfirmed: " + "; ".join(stop_errors)
        if stop_errors:
            pass
        elif st.direction_policy_version < 1:
            st.status = "done"
        elif kind == "replan":
            st.status = "replan_required"
        else:
            st.status = "stopped_incomplete"
        coverage_summary = coverage.summarize(st)
        _state.save(st)
        ev = events.make_event(
            type="replan_required" if kind == "replan" else "budget_hit",
            slug="-",
            verdict="UNKNOWN",
            summary=(
                f"campaign resource stop: {reason}; status={st.status}; "
                "unresolved directions="
                f"{len(coverage_summary['directions_unresolved'])}, memory="
                f"{len(coverage_summary['memory_unresolved'])}. "
                "This is not scientific completion."
            ),
        )
        _emit(name, emitted, ev)
        brief = advisory.write_advisory_brief(name, trigger=f"stop_rule:{kind}")
        if brief is not None:
            top = brief["reasons"][0] if brief.get("reasons") else ""
            notify.notify(
                name,
                f"ADVISORY {brief['recommendation']} ({brief['confidence']}) "
                f"[campaigns/{name}/ADVISORY.md]: {top}"[:240],
            )
        return

    # Proactive 25%-remaining-wall advisory (once per active deadline window).
    try:
        win_start, win_end = st.wall_window()
        total_s = (win_end - win_start).total_seconds()
        rem_s = (win_end - _dt.datetime.now(_dt.timezone.utc)).total_seconds()
        if total_s > 0 and 0 < rem_s <= 0.25 * total_s:
            marker = _state.campaign_dir(name) / ".advisory-wall25.done"
            deadline_tag = win_end.strftime("%Y-%m-%dT%H:%M:%SZ")
            prior = marker.read_text(encoding="utf-8").strip() if marker.is_file() else ""
            if prior != deadline_tag:
                brief = advisory.write_advisory_brief(name, trigger="wall_remaining_25pct")
                marker.write_text(deadline_tag + "\n", encoding="utf-8")
                if brief is not None:
                    notify.notify(
                        name,
                        f"ADVISORY wall<=25% ({rem_s / 3600.0:.1f}h left) -> "
                        f"{brief['recommendation']} [campaigns/{name}/ADVISORY.md]",
                    )
    except Exception:
        pass


def run(name: str, interval: float = 20.0, once: bool = False, max_ticks: int | None = None) -> None:
    """Poll loop. ``once``/``max_ticks`` bound it for tests."""
    n = 0
    while True:
        st = _state.load(name)
        if st.status in coverage.TERMINAL_CAMPAIGN_STATUSES:
            print(f"[supervisor] campaign '{name}' status={st.status}; exiting.")
            return
        evs = tick(name)
        for e in evs:
            print("[event]", events.one_line(e))
        n += 1
        if once or (max_ticks is not None and n >= max_ticks):
            return
        time.sleep(interval)
