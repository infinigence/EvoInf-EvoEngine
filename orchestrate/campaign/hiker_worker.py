"""Run a native Hiker schedule in one dispatched EvoEngine worktree."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "orchestrate.campaign"

from orchestrate.canonical import atomic_write_bytes, canonical_json_bytes, sha256_file

from . import (
    agent_profile,
    collect,
    commit_pin,
    handoff,
    state,
    task_budget,
    worker_access,
    worker_handoff,
)


def _roster(policy, default):
    profile = agent_profile.load_profile()
    if bindings := policy.get("hiker_agents"):
        if profile is None:
            raise ValueError("hiker_agents requires an agent profile")
        agents = {role: profile.member(member) for role, member in bindings.items()}
    elif profile:
        agents = {"agent": profile.bound("worker", agent_profile.member_override("worker"))}
    else:
        agents = {"agent": default}
    for agent in agents.values():
        if agent.backend != "codex":
            raise ValueError("Hiker workers require a Codex Goal profile")
    environments = {role: agent.environment(dict(os.environ)) if profile else dict(os.environ)
                    for role, agent in agents.items()}
    return agents, environments


def _source(workspace: Path, paths: list[str]) -> dict[str, bytes]:
    """Measure activity in the declared files and subtrees, including new files."""
    if not paths:
        return {}
    names = subprocess.check_output(
        ["git", "--literal-pathspecs", "ls-files", "-z", "--cached", "--others",
         "--exclude-standard", "--", *paths], cwd=workspace,
    )
    contents = {}
    for name in os.fsdecode(names).split("\0")[:-1]:
        path = workspace / name
        if not path.resolve().is_relative_to(workspace) or path.is_symlink():
            raise ValueError("candidate source must stay in the task workspace")
        if path.is_file():
            contents[name] = path.read_bytes()
    return contents


def _handoff(workspace, slug):
    report = workspace / "RESULT.md"
    if report.is_symlink() or not report.is_file():
        return False, "no task report"
    summary = collect.collect(report)
    if (summary["slug"] != slug or summary["task_done_slug"] != slug
            or summary["verdict"] not in {"WIN", "ENABLE", "STOP", "FAIL"}):
        return False, "task report is incomplete or belongs to another worker"
    return worker_handoff.validate(workspace, slug)


def run_worker(workspace: Path, slug: str, deadline: str, default: agent_profile.Agent,
               *, check: bool = False) -> int:
    try:
        from hiker.flow import embedded
    except ImportError as exc:
        raise RuntimeError("Install EvoKernel with embedded flow support in ENGINETAILOR_HIKER_PYTHON") from exc
    from .codex_round import run_goal

    workspace = workspace.resolve()
    state.validate_name(slug, "task slug")
    expires = task_budget.parse_utc(deadline).timestamp()
    contract_path = workspace / ".task-contract.json"
    compiled = contract_path.read_bytes()
    contract = json.loads(compiled)
    policy = contract["policy"]
    if policy.get("worker_executor") != "hiker":
        raise ValueError("task does not select Hiker")
    if sha256_file(workspace / "TASK.md") != contract["source_sha256"]:
        raise ValueError("TASK.md differs from the compiled task")
    base = (workspace / ".task-base").read_text().strip()
    task = {"base_commit": base, "worktree": str(workspace)}
    head, reason = commit_pin.current_candidate(task, slug)
    if head != base:
        raise ValueError(reason or "worker must start at the dispatch base")
    directory = workspace / "runs" / slug / "hiker"
    if directory.resolve() != directory:
        raise ValueError("Hiker evidence must stay in the task workspace")
    if directory.exists() or (workspace / "RESULT.md").exists():
        raise ValueError("previous worker evidence exists, dispatch a new task")
    clean, reason = handoff.worktree_inputs_clean(workspace)
    if not clean:
        raise ValueError(reason)
    worker_access.accelerator_lock()
    agents, environments = _roster(policy, default)
    labels = {role: agent.spec() for role, agent in agents.items()}
    flow = policy["hiker_flow"]
    source = embedded.validate(flow, labels)
    revision, reason = commit_pin.resolve_commit(source, "HEAD")
    if not revision:
        raise ValueError(f"cannot identify the installed EvoKernel checkout: {reason}")
    directive = (workspace / ".worker-prompt.txt").read_text()
    if expires <= time.time():
        raise ValueError("worker deadline expired before launch")
    if check:
        return 0

    directory.mkdir(parents=True)
    receipt = {"slug": slug, "flow": flow, "agents": labels, "hiker_commit": revision,
               "deadline_utc": deadline, "pid": os.getpid(), "status": "running"}
    atomic_write_bytes(directory / "worker-host.json", canonical_json_bytes(receipt))
    paths = policy["source_change_paths"]
    final = {"slug": slug, "handoff_passed": False}

    def turn(step):
        agent = agents[step.role]
        notes = step.state_dir.relative_to(workspace)
        before = _source(workspace, paths)
        objective = (f"Complete round {step.number} of task {slug} as {step.role}. "
                     f"{step.purpose} Append evidence to {notes}/JOURNAL.md and update "
                     f"{notes}/STATE.md with the next action. "
                     "End this round after one bounded action or a valid final worker handoff.")
        prompt = (f"{directive}\n\nHiker schedules this task one round at a time. "
                  f"Read {notes}/STATE.md. Follow the compiled contract throughout. "
                  "Keep all work in the foreground. Only finish RESULT.md and TASK-DONE "
                  "when the entire task has a valid conclusion.")
        remaining = min(step.timeout, expires - time.time())
        if remaining <= 0:
            raise TimeoutError("worker deadline expired")
        timed_out = False
        try:
            rc = run_goal(workspace=workspace, model=agent.model, effort=agent.effort,
                          env=environments[step.role], objective=objective, prompt=prompt,
                          timeout=remaining, log=directory / f"turn-{step.number}.json")
        except TimeoutError:
            rc, timed_out = 124, True
        if (contract_path.read_bytes() != compiled
                or sha256_file(workspace / "TASK.md") != contract["source_sha256"]):
            raise ValueError("worker changed task material")
        head, reason = commit_pin.current_candidate(task, slug)
        if not head:
            raise ValueError(reason)
        ready, reason = _handoff(workspace, slug)
        if ready and rc:
            raise ValueError("failed round left a terminal report")
        final.update(candidate_commit=head, handoff_reason=reason)
        return embedded.Outcome(changed=before != _source(workspace, paths), rc=rc,
                                timed_out=timed_out, stop=ready)

    def interrupt(signum, _frame):
        raise InterruptedError(f"signal {signum}")

    handlers = {sig: signal.signal(sig, interrupt)
                for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
    try:
        result = embedded.run_flow(flow, workspace=workspace, run_dir=directory, agents=labels,
                                   budget_seconds=expires - time.time(), run_round=turn)
        atomic_write_bytes(directory / "flow_result.json", canonical_json_bytes(result))
        expired = time.time() >= expires
        passed = result["exit_reason"] == "host_stop" and not expired
        if passed and final["candidate_commit"] != result["head"]:
            raise ValueError("candidate changed after handoff")
        final["handoff_passed"] = passed
        if expired:
            final["handoff_reason"] = "worker deadline expired"
        receipt.update(status="returned", exit_reason=result["exit_reason"])
    except BaseException as exc:
        receipt.update(status="failed", error=type(exc).__name__)
        final.update(handoff_passed=False, handoff_reason=type(exc).__name__)
        raise
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        atomic_write_bytes(directory / "worker-host.json", canonical_json_bytes(receipt))
        atomic_write_bytes(directory / "finalization.json", canonical_json_bytes(final))
    if passed:
        print(f"TASK-DONE {slug}")
    return 0 if passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--effort", required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    return run_worker(args.workspace, args.slug, args.deadline,
                      agent_profile.Agent(args.backend, args.model, args.effort), check=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
