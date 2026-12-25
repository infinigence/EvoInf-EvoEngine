"""Dispatch a worker: bookkeeping + GPU lease + wrap ``orchestrate/spawn.sh``.

We do NOT fork a second spawn path (TASK §7).  We lease a GPU, compose the
final ``TASK.md`` (task draft + the WORKER_ADDENDUM that grants vendor-edit and
the ENABLE verdict to every worker), then invoke the existing ``spawn.sh``
with ``CUDA_VISIBLE_DEVICES`` in its environment.  The task record lands in
campaign state; the supervisor picks it up from there.

``--dry-run`` does everything except launch tmux — used for smoke tests and
when the box is busy.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from orchestrate.task_contract import (
    TaskContractError,
    compile_task_contract,
    has_explicit_acceptance_rule,
    verify_compiled_contract,
)

from . import broker, commit_pin, ecosystem, events, external_worktree, gpu, iteration, lifecycle, task_budget
from . import state as _state
from .collect import parse_front_matter
from .agent_profile import load_profile

REPO = _state.REPO
SPAWN = REPO / "orchestrate" / "spawn.sh"
ADDENDUM = REPO / "orchestrate" / "campaign" / "templates" / "WORKER_ADDENDUM.md"

_DEFAULT_WORKER = "codex"
_DEFAULT_MODEL = {
    "codex": "gpt-6.1-sol",
    "claude": "claude-opus-5-5[1m]",
    "agy": "gemini-4-neon-high",
}
_DEFAULT_EFFORT = {
    "codex": "xhigh",
    "claude": "xhigh",
    "agy": "",
}
_DEFAULT_TASK_TMPDIR = os.environ.get("TMPDIR", "/tmp")


def _shell_setup() -> str:
    """The env activation spawn.sh will use, so the probe sees the worker's env."""
    explicit = os.environ.get("ENGINETAILOR_SHELL_SETUP", "").strip()
    if explicit:
        return f"export PYTHONNOUSERSITE=1 && {explicit}"
    venv = os.environ.get("ENGINETAILOR_VENV", "").strip()
    if venv:
        return f'export PYTHONNOUSERSITE=1 && source "{venv}/bin/activate"'
    conda = os.environ.get("ENGINETAILOR_CONDA_ENV", "sglang").strip() or "sglang"
    return (
        'export PYTHONNOUSERSITE=1 && '
        'source "$HOME/miniconda3/etc/profile.d/conda.sh" '
        f"&& conda activate '{conda}'"
    )


def _require_vendor_closure(name: str, slug: str) -> None:
    """Fail closed on an incomplete vendor stack, before a GPU lease is spent.

    Every recorded Phase-0 failure on a new target in this repo was a vendor
    closure failure discovered *after* the worker had the accelerator --
    flash_attn, qwen_vl_utils, torchdiffeq, flashinfer, and a PYTHONPATH that
    omitted the repository root.  The probe is cheap and the lease is not.

    Set ENGINETAILOR_REQUIRE_VENDOR_CLOSURE=0 to waive (Metal/Mac lines have no CUDA
    tip-critical stack); the waiver is recorded in the report path either way.
    """

    if os.environ.get("ENGINETAILOR_REQUIRE_VENDOR_CLOSURE", "1").strip() == "0":
        return
    out = _state.campaign_dir(name) / f"vendor-env-{slug}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = (
        f"{_shell_setup()} && python scripts/probe_vendor_env.py "
        f"--require --out {out.as_posix()}"
    )
    proc = subprocess.run(
        ["bash", "-lc", cmd],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        detail = tail[-1] if tail else f"exit {proc.returncode}"
        raise RuntimeError(
            f"vendor closure probe failed before dispatching {slug}: {detail}. "
            f"Fix the shared env (do not pip install per task) or waive with "
            f"ENGINETAILOR_REQUIRE_VENDOR_CLOSURE=0. Report: {out.as_posix()}"
        )


def _repository_evidence_exists(path: str) -> bool:
    candidate = Path(path)
    if candidate.is_absolute():
        return False
    resolved = (REPO / candidate).resolve()
    try:
        resolved.relative_to(REPO.resolve())
    except ValueError:
        return False
    return resolved.is_file()


def _capture_task_material(
    name: str,
    slug: str,
    worktree: Path,
    source_path: Path,
    trusted_task_bytes: bytes,
    *,
    gate_source_commit: str,
) -> dict[str, str]:
    """Validate and snapshot the two gitignored inputs handed to a worker."""
    worker_task = worktree / "TASK.md"
    worker_contract = worktree / ".task-contract.json"
    try:
        worker_task_bytes = worker_task.read_bytes()
    except OSError as exc:
        raise RuntimeError(f"cannot read spawned TASK.md: {exc}") from exc
    if worker_task_bytes != trusted_task_bytes:
        raise RuntimeError("spawned TASK.md differs from the dispatch source bytes")

    try:
        verify_compiled_contract(
            worker_task,
            worker_contract,
            repo_root=REPO,
            gate_source_commit=gate_source_commit,
        )
        contract_bytes = worker_contract.read_bytes()
    except (TaskContractError, OSError) as exc:
        raise RuntimeError(f"spawned task contract is not trustworthy: {exc}") from exc

    task_sha = hashlib.sha256(trusted_task_bytes).hexdigest()
    contract_sha = hashlib.sha256(contract_bytes).hexdigest()
    snapshot_dir = (
        _state.campaign_dir(name)
        / "dispatch-snapshots"
        / f"{slug}-{task_sha[:12]}-{contract_sha[:12]}"
    )
    snapshots = (
        (snapshot_dir / "TASK.md", trusted_task_bytes),
        (snapshot_dir / "task-contract.json", contract_bytes),
    )
    try:
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        for path, content in snapshots:
            if path.exists():
                if path.read_bytes() != content:
                    raise RuntimeError(f"dispatch snapshot collision at {path}")
            else:
                path.write_bytes(content)
    except OSError as exc:
        raise RuntimeError(
            f"cannot persist dispatch snapshots under {snapshot_dir}: {exc}"
        ) from exc

    return {
        "task_sha256": task_sha,
        "contract_sha256": contract_sha,
        "task_snapshot": str(snapshots[0][0]),
        "contract_snapshot": str(snapshots[1][0]),
        "source_path": str(source_path.resolve()),
    }


def resolve_worker_model_effort(
    worker: str | None,
    *,
    model: str | None = None,
    effort: str | None = None,
    member: str | None = None,
    environ: dict[str, str] | None = None,
) -> tuple[str, str, str]:
    """Resolve ``(worker, model, effort)`` for spawn.sh.

    A profile fixes the role; conflicting explicit overrides are rejected. When
    the profile has a pool, a named member selects the binding instead, so a
    manager can match a task's difficulty to a model without editing the profile.
    Without a profile, priority (model/effort) is:
      explicit arg > ENGINETAILOR_CAMPAIGN_WORKER_{MODEL,EFFORT} > ENGINETAILOR_MODEL /
      ENGINETAILOR_REASONING_EFFORT|ENGINETAILOR_EFFORT > worker-family default.
    """
    env = environ if environ is not None else os.environ
    profile = load_profile(environ=env)
    if profile:
        named = (member or env.get("ENGINETAILOR_AGENT_MEMBER") or "").strip()
        agent = profile.bound("worker", named)
        if any(value is not None and value != expected for value, expected in (
                (worker, agent.backend), (model, agent.model), (effort, agent.effort))):
            label = f"pool member {named!r}" if named else "selected profile role"
            raise ValueError(f"worker overrides differ from the {label}")
        return agent.backend, agent.model, agent.effort
    w = (worker or env.get("ENGINETAILOR_CAMPAIGN_WORKER") or env.get("ENGINETAILOR_WORKER") or _DEFAULT_WORKER).strip()
    if w not in ("codex", "claude", "agy"):
        raise ValueError(f"worker must be 'codex', 'claude', or 'agy' (got: {w})")
    resolved_model = (
        model
        or env.get("ENGINETAILOR_CAMPAIGN_WORKER_MODEL")
        or env.get("ENGINETAILOR_MODEL")
        or _DEFAULT_MODEL[w]
    )
    resolved_effort = (
        effort
        or env.get("ENGINETAILOR_CAMPAIGN_WORKER_EFFORT")
        or env.get("ENGINETAILOR_REASONING_EFFORT")
        or env.get("ENGINETAILOR_EFFORT")
        or _DEFAULT_EFFORT[w]
    )
    return w, resolved_model, resolved_effort


def worktree_path(slug: str) -> Path:
    return REPO.parent / f"enginetailor-{slug}"


def compose_task(name: str, slug: str, task_src: str | Path) -> Path:
    """Write ``campaigns/<name>/tasks/<slug>.md`` = task_src + WORKER_ADDENDUM.

    Returns the composed path (what we hand to spawn.sh).  Idempotent: the
    addendum is appended once.  When ``task_src`` is already
    ``campaigns/<name>/tasks/<slug>.md`` (the immutable draft hashed by a
    pre-dispatch prospective plan), write the composed file to
    ``<slug>.composed.md`` instead of mutating the draft in place.
    """
    src = Path(task_src)
    if not src.exists():
        raise FileNotFoundError(f"task source not found: {src}")
    body = src.read_text()
    add = ADDENDUM.read_text() if ADDENDUM.exists() else ""
    marker = "<!-- WORKER_ADDENDUM -->"
    needs_addendum = bool(add and marker not in body)
    if needs_addendum:
        body = body.rstrip() + f"\n\n{marker}\n\n" + add
    out_dir = _state.tasks_dir(name)
    out_dir.mkdir(parents=True, exist_ok=True)
    default_out = out_dir / f"{slug}.md"
    if needs_addendum and src.resolve() == default_out.resolve():
        out = out_dir / f"{slug}.composed.md"
    else:
        out = default_out
    out.write_text(body)
    return out


def validate_task_contract(st, task_path: Path, *, gate_source_commit: str | None = None) -> dict[str, Any]:
    """Fail closed on the orchestrator prerequisites from AGENTS A4."""
    text = task_path.read_text(errors="replace")
    try:
        compiled = compile_task_contract(task_path, repo_root=REPO, gate_source_commit=gate_source_commit)
    except TaskContractError as exc:
        raise RuntimeError(f"invalid task contract: {exc}") from exc
    policy = compiled.get("policy", {})
    if policy.get("change_class") == "protected_infrastructure":
        raise RuntimeError(
            "ordinary campaign dispatch cannot run protected infrastructure "
            "changes; use the owner-review workflow"
        )
    if policy.get("integration_policy") == "owner_review":
        raise RuntimeError(
            "ordinary campaign dispatch cannot use integration_policy=owner_review"
        )
    fm = parse_front_matter(text)
    required = (
        "campaign_phase",
        "campaign_cell_status",
        "backlog_id",
        "backlog_status",
        "win_bar",
        "headroom_citation",
        "budget_limit",
        "gate_module",
        "precision",
        "floor_item",
        "recipe_ids",
        "direction_id",
    )
    if st.direction_policy_version >= 1:
        required = (*required, "direction_policy_version")
    if st.ecosystem_policy_version >= 1:
        required = (
            *required,
            "ecosystem_policy_version",
            "optimization_intake_path",
            "optimization_intake_sha256",
            "ecosystem_candidate_ids",
        )
    if st.lifecycle_policy_version >= 1:
        required = (*required, "lifecycle_policy_version", "target_id")
    missing = [key for key in required if not fm.get(key) or "{{" in fm[key]]
    if missing:
        raise RuntimeError(f"task contract missing/unfilled front-matter: {', '.join(missing)}")
    if fm["campaign_cell_status"].upper() != "OPEN":
        raise RuntimeError("dispatch requires campaign_cell_status: OPEN")
    if fm["backlog_status"].upper() != "ELIGIBLE":
        raise RuntimeError("dispatch requires backlog_status: ELIGIBLE")
    current = st.current_phase()
    if fm["campaign_phase"] != current:
        raise RuntimeError(
            f"task phase {fm['campaign_phase']!r} does not match current phase {current!r}"
        )
    missing_floor = st.missing_floor_prerequisites()
    if missing_floor:
        raise RuntimeError(
            "dispatch blocked: earlier optimization-floor phases lack recorded "
            "complete/measured-skip evidence: "
            + ", ".join(missing_floor)
        )
    stale_floor = []
    for phase in st.phases[: st.phase_index]:
        paths = st.floor_progress.get(phase, {}).get("evidence_paths", [])
        if not paths or any(
            not _repository_evidence_exists(evidence_path)
            for evidence_path in paths
        ):
            stale_floor.append(phase)
    if stale_floor:
        raise RuntimeError(
            "dispatch blocked: floor evidence artifacts are missing for: "
            + ", ".join(stale_floor)
        )
    expected_floor = _state.FLOOR_ITEM_PREFIX.get(current)
    if expected_floor is None:
        raise RuntimeError(
            f"campaign phase {current!r} has no owner-reviewed floor-item mapping"
        )
    if "." in expected_floor:
        floor_match = re.fullmatch(r"(8\.[1-4])(?:[a-z]|\.\d+)?", fm["floor_item"])
        if not floor_match:
            raise RuntimeError(
                "Stage-8 floor_item must be an exact checklist id such as 8.1, 8.2, 8.3a, or 8.4"
            )
    else:
        floor_match = re.fullmatch(r"([0-6])(?:\.\d+[a-z]?)?", fm["floor_item"])
        if not floor_match:
            raise RuntimeError(
                "floor_item must be one exact checklist id such as 0.2, 1.3, or 4.1"
            )
    if floor_match.group(1) != expected_floor:
        raise RuntimeError(
            f"floor_item {fm['floor_item']!r} does not belong to current phase "
            f"{current!r} (expected Phase {expected_floor})"
        )
    recipe_ids = compiled.get("policy", {}).get("recipe_ids", [])
    direction_id = fm["direction_id"]
    try:
        _state.validate_name(direction_id, "direction id")
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    if direction_id not in st.directions:
        raise RuntimeError(
            f"direction {direction_id!r} is not registered; use "
            "`cli set-direction` before dispatch"
        )
    direction = st.directions[direction_id]
    direction_blockers = iteration.direction_dispatch_blockers(st, direction_id)
    if direction_blockers:
        raise RuntimeError(
            f"direction {direction_id!r} cannot dispatch: "
            + "; ".join(direction_blockers)
        )
    task_policy_version = int(
        compiled.get("policy", {}).get("direction_policy_version", 0)
    )
    if task_policy_version != st.direction_policy_version:
        raise RuntimeError(
            "TASK direction_policy_version does not match campaign: "
            f"{task_policy_version} != {st.direction_policy_version}"
        )
    try:
        task_lifecycle_policy = int(fm.get("lifecycle_policy_version", "0"))
    except ValueError as exc:
        raise RuntimeError("TASK lifecycle_policy_version must be an integer") from exc
    if task_lifecycle_policy != st.lifecycle_policy_version:
        raise RuntimeError(
            "TASK lifecycle_policy_version does not match campaign: "
            f"{task_lifecycle_policy} != {st.lifecycle_policy_version}"
        )
    if st.lifecycle_policy_version >= 1:
        expected_target_id = st.target_identity.get("id", "")
        if fm.get("target_id") != expected_target_id:
            raise RuntimeError(
                f"TASK target_id {fm.get('target_id')!r} does not match campaign "
                f"target {expected_target_id!r}"
            )
        compiled_lifecycle = compiled.get("lifecycle")
        if not isinstance(compiled_lifecycle, dict) or (
            compiled_lifecycle.get("policy_version") != st.lifecycle_policy_version
            or compiled_lifecycle.get("target_id") != expected_target_id
        ):
            raise RuntimeError("compiled TASK lifecycle binding does not match campaign")
    task_ecosystem_policy = int(
        compiled.get("policy", {}).get("ecosystem_policy_version", 0)
    )
    if task_ecosystem_policy != st.ecosystem_policy_version:
        raise RuntimeError(
            "TASK ecosystem_policy_version does not match campaign: "
            f"{task_ecosystem_policy} != {st.ecosystem_policy_version}"
        )
    if st.ecosystem_policy_version >= 1:
        try:
            ecosystem.verify(st, repo_root=REPO)
        except ValueError as exc:
            raise RuntimeError(f"invalid campaign optimization intake: {exc}") from exc
        campaign_binding = ecosystem.binding(st)
        task_binding = compiled.get("optimization_intake")
        if campaign_binding is None or not isinstance(task_binding, dict):
            raise RuntimeError("task is missing the campaign optimization-intake binding")
        if (
            task_binding.get("path") != campaign_binding["path"]
            or task_binding.get("sha256") != campaign_binding["sha256"]
        ):
            raise RuntimeError(
                "TASK optimization intake does not match the registered campaign intake"
            )
        fm["_ecosystem_candidate_ids"] = list(
            task_binding.get("selected_candidate_ids", [])
        )
    compiled_target = compiled.get("target")
    if not isinstance(compiled_target, dict):
        raise RuntimeError("compiled TASK target is missing")
    try:
        accelerator_count = int(compiled_target.get("accelerator_count", 1))
    except (TypeError, ValueError) as exc:
        raise RuntimeError("compiled TASK accelerator_count is invalid") from exc
    if accelerator_count < 1:
        raise RuntimeError("compiled TASK accelerator_count must be positive")
    if st.ecosystem_policy_version >= 1:
        intake_target = st.optimization_intake.get("target", {})
        try:
            expected_accelerator_count = int(intake_target["accelerator_count"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "registered optimization intake lacks accelerator_count"
            ) from exc
        if accelerator_count != expected_accelerator_count:
            raise RuntimeError(
                "TASK accelerator_count does not match the registered campaign "
                f"intake: {accelerator_count} != {expected_accelerator_count}"
            )
    fm["_accelerator_count"] = accelerator_count
    if not recipe_ids and (
        st.direction_policy_version < 1
        or direction.get("origin")
        not in _state.AUTONOMOUS_DIRECTION_ORIGINS
    ):
        raise RuntimeError(
            "recipe_ids may be `none` only for a v1 autonomous "
            "manager/worker-generated direction"
        )
    # A bare `}}` is not a placeholder: single-line nested JSON (such as
    # workload_coverage) legitimately contains `}}`. An unfilled marker always
    # carries `{{`, and front matter is checked field by field above.
    if "{{" in text:
        raise RuntimeError("task still contains unfilled {{placeholders}}")
    if not has_explicit_acceptance_rule(fm["win_bar"]):
        raise RuntimeError(
            "win_bar must state an explicit acceptance rule (for example a "
            "stable paired positive-gain anchor or a numeric/external SLA); "
            ">=5% is optional"
        )
    fm["_change_class"] = str(policy.get("change_class", ""))
    fm["_task_intent"] = policy.get("task_intent", "evaluation")
    fm["_integration_policy"] = str(policy.get("integration_policy", ""))
    fm["_source_change_paths"] = list(policy.get("source_change_paths", []))
    fm["_worker_executor"] = policy.get("worker_executor", "spawn")
    if "measurement_queue" in policy:
        fm["_measurement_queue"] = policy["measurement_queue"]
    if "worker_wall_minutes" in policy:
        fm["_worker_wall_minutes"] = policy["worker_wall_minutes"]
    try:
        lifecycle.bind_task_target(st, fm)
    except lifecycle.LifecycleError as exc:
        raise RuntimeError(f"campaign target invariant failed: {exc}") from exc
    return fm


def _prepare_dispatch_plan(
    name: str,
    st,
    slug: str,
    *,
    task_src: str | Path | None,
    gpu_prefer: int | None,
    worker: str,
    model: str,
    effort: str,
    member: str = "",
    dispatch_base: str | None = None,
    excluded_gpus: set[int] | None = None,
) -> dict[str, Any]:
    """Build the one spawn/provenance plan used by single and batch dispatch."""
    if task_src is None:
        candidate = _state.tasks_dir(name) / f"{slug}.md"
        if not candidate.exists():
            candidate = REPO / "tasks" / f"{slug}.md"
        task_src = candidate

    try:
        dispatch_base_ref = lifecycle.dispatch_ref(st, repo=REPO)
    except lifecycle.LifecycleError as exc:
        raise RuntimeError(f"cannot resolve campaign dispatch lane: {exc}") from exc
    if dispatch_base is None:
        dispatch_base, base_error = commit_pin.resolve_commit(
            REPO, dispatch_base_ref
        )
        if dispatch_base is None:
            raise RuntimeError(f"cannot pin dispatch base: {base_error}")

    composed = compose_task(name, slug, task_src)
    task_front_matter = validate_task_contract(st, composed, gate_source_commit=dispatch_base)
    iteration.require_dispatchable(
        st, [task_front_matter["direction_id"]]
    )
    trusted_task_bytes = composed.read_bytes()
    try:
        worker_budget = task_budget.plan(
            st, task_front_matter.get("_worker_wall_minutes"),
            change_class=task_front_matter.get("_change_class", ""),
            source_sha256=hashlib.sha256(trusted_task_bytes).hexdigest(),
        )
    except ValueError as exc:
        raise RuntimeError(f"worker budget preflight failed: {exc}") from exc

    from orchestrate.experiment_target import queued_target
    queue_target = queued_target(st, repository=REPO)
    if queue_target is not None and not task_front_matter.get("_measurement_queue"):
        raise RuntimeError("queue target requires a prospective compiled measurement_plan")
    if queue_target is None and task_front_matter.get("_measurement_queue"):
        raise RuntimeError("measurement_plan requires explicit queue-mediated target access")
    worker_executor = task_front_matter.get("_worker_executor", "spawn")
    executor_deadline = None
    if worker_executor != "spawn" or queue_target is not None:
        if worker_budget is not None:
            executor_deadline = worker_budget["deadline_utc"]
        else:
            now = dt.datetime.now(dt.timezone.utc)
            ceiling = min(st.wall_window()[1], now + dt.timedelta(hours=float(st.budget.get("worker_timeout_hours", 8))))
            if task_front_matter.get("_change_class") == "candidate" and st.source_search_cutoff():
                ceiling = min(ceiling, task_budget.parse_utc(st.source_search_cutoff()))
            if ceiling <= now:
                raise RuntimeError("Humanize worker has no remaining dispatch budget")
            executor_deadline = ceiling.strftime("%Y-%m-%dT%H:%M:%SZ")

    _require_vendor_closure(name, slug)
    accelerator_count = int(task_front_matter.get("_accelerator_count", 1))
    broker_mode = gpu.broker_managed()
    lock_queued = gpu.is_lock_queued(st)
    if broker_mode:
        if lock_queued:
            raise RuntimeError("gpu_sharing=lock-queued cannot be combined with broker allocator")
        if accelerator_count != 1:
            raise RuntimeError("broker campaign currently supports one accelerator per task")
        broker.configuration(os.environ)
    if lock_queued:
        if queue_target is not None:
            raise RuntimeError("gpu_sharing=lock-queued cannot be combined with queue-mediated targets")
        if accelerator_count != 1:
            raise RuntimeError("gpu_sharing=lock-queued currently supports single-accelerator tasks")
        if not os.environ.get("ENGINETAILOR_ACCELERATOR_LOCK", "").strip():
            raise RuntimeError(
                "gpu_sharing=lock-queued requires ENGINETAILOR_ACCELERATOR_LOCK to serialize accelerator runs"
            )
    if queue_target is not None:
        if broker_mode or accelerator_count != 1 or gpu_prefer not in (None, queue_target.gpu_index):
            raise RuntimeError("queue target requires its declared single lock-mode accelerator")
        leased_gpus = ()
    elif accelerator_count == 1:
        lease_kw: dict[str, Any] = {"prefer": gpu_prefer}
        if excluded_gpus:
            lease_kw["exclude"] = excluded_gpus
        leased_gpus = (gpu.lease(st, **lease_kw),)
    else:
        lease_kw = {"count": accelerator_count, "prefer": gpu_prefer}
        if excluded_gpus:
            lease_kw["exclude"] = excluded_gpus
        leased_gpus = gpu.lease_many(st, **lease_kw)
    leased = leased_gpus[0] if leased_gpus else None
    if queue_target is not None:
        visible_devices = str(queue_target.gpu_index)
    elif lock_queued:
        phys_gpus = gpu.campaign_gpus()
        visible_devices = str(phys_gpus[0]) if phys_gpus else "0"
    else:
        visible_devices = ",".join(str(index) for index in leased_gpus)
    session = f"enginetailor-{slug}"
    wt = worktree_path(slug)

    env = dict(os.environ)
    if queue_target is not None:
        env["ENGINETAILOR_ACCELERATOR_LOCK"] = queue_target.lock
    env.pop("ENGINETAILOR_TASK_DEADLINE_UTC", None)
    if worker_budget is not None:
        env["ENGINETAILOR_TASK_DEADLINE_UTC"] = worker_budget["deadline_utc"]
    if executor_deadline is not None:
        env["ENGINETAILOR_TASK_DEADLINE_UTC"] = executor_deadline
    env["CUDA_VISIBLE_DEVICES"] = "-1" if broker_mode or queue_target is not None else visible_devices
    accelerator_kind = env.get("ENGINETAILOR_ACCELERATOR_KIND", "cuda").strip().lower() or "cuda"
    from enginetailor.accelerator import ACCELERATOR_BACKENDS, device_visibility_exports
    if accelerator_kind in ACCELERATOR_BACKENDS:
        env.update(
            device_visibility_exports(
                accelerator_kind,
                visible_devices,
                shield=broker_mode or queue_target is not None,
            )
        )
    # This is the physical lease authority, while CUDA_VISIBLE_DEVICES also
    # remaps those devices inside the worker process.  Gates that enforce a
    # particular physical board must see both values from the same SSOT.
    env["ENGINETAILOR_CAMPAIGN_GPUS"] = visible_devices
    no_session_lock = broker_mode or queue_target is not None or lock_queued
    env["ENGINETAILOR_GPU_LOCK"] = "" if no_session_lock else gpu.LOCK_TMPL.format(i=leased)
    env["ENGINETAILOR_GPU_LOCKS"] = "" if no_session_lock else ":".join(
        gpu.LOCK_TMPL.format(i=index) for index in leased_gpus
    )
    # Always pin: ambient manager knobs must not override campaign worker
    # selection or the verifier's model/GPU/temp inputs.
    env["ENGINETAILOR_WORKER"] = worker
    env["ENGINETAILOR_CAMPAIGN_WORKER"] = worker
    env["ENGINETAILOR_MODEL"] = model
    env["ENGINETAILOR_CAMPAIGN_WORKER_MODEL"] = model
    env["ENGINETAILOR_REASONING_EFFORT"] = effort
    env["ENGINETAILOR_EFFORT"] = effort
    env["ENGINETAILOR_CAMPAIGN_WORKER_EFFORT"] = effort
    if member:
        env["ENGINETAILOR_AGENT_MEMBER"] = member
        env["ENGINETAILOR_WORKER_MEMBER"] = member
    else:
        env.pop("ENGINETAILOR_AGENT_MEMBER", None)
        env.pop("ENGINETAILOR_WORKER_MEMBER", None)
    # spawn.sh creates the task branch from this exact immutable commit. The
    # symbolic ref is provenance only; it may advance when sibling workers
    # merge, while every member of this dispatch remains pinned.
    env["ENGINETAILOR_TASK_BASE_REF"] = dispatch_base_ref
    env["ENGINETAILOR_TASK_BASE_COMMIT"] = dispatch_base
    ext_worktree_plan = external_worktree.plan_isolation(st, slug)
    if st.external_target:
        if st.external_target.get("engine"):
            env["ENGINETAILOR_EXTERNAL_TARGET_ENGINE"] = str(st.external_target["engine"])
        if ext_worktree_plan is not None:
            env["ENGINETAILOR_EXTERNAL_TARGET_REPO"] = ext_worktree_plan["repo_path"]
            env["ENGINETAILOR_EXTERNAL_TARGET_BRANCH"] = ext_worktree_plan["branch"]
        else:
            if st.external_target.get("repo_path"):
                env["ENGINETAILOR_EXTERNAL_TARGET_REPO"] = str(st.external_target["repo_path"])
            if st.external_target.get("branch"):
                env["ENGINETAILOR_EXTERNAL_TARGET_BRANCH"] = str(st.external_target["branch"])
        if st.external_target.get("source_commit"):
            env["ENGINETAILOR_EXTERNAL_SOURCE_COMMIT"] = str(st.external_target["source_commit"])
    # Model artifacts are optional target facts, not controller defaults.
    # A weight-free operator campaign must not silently inherit Qwen weights.
    model_dir = env.get("ENGINETAILOR_MODEL_DIR", "").strip()
    model_repo = env.get("ENGINETAILOR_MODEL_REPO", "").strip()
    task_tmpdir = env.get("ENGINETAILOR_TMPDIR") or _DEFAULT_TASK_TMPDIR
    verify_python = env.get("ENGINETAILOR_PYTHON", "").strip() or os.path.abspath(
        os.sys.executable
    )
    verify_python_path = Path(verify_python)
    if not verify_python_path.is_absolute():
        raise RuntimeError("ENGINETAILOR_PYTHON must be an absolute interpreter path")
    if not verify_python_path.is_file() or not os.access(verify_python_path, os.X_OK):
        raise RuntimeError(
            f"ENGINETAILOR_PYTHON is not an executable file: {verify_python_path}"
        )
    verify_python = str(verify_python_path)
    for key, value in (
        ("ENGINETAILOR_MODEL_DIR", model_dir),
        ("ENGINETAILOR_MODEL_REPO", model_repo),
    ):
        if value:
            env[key] = value
        else:
            env.pop(key, None)
    env["ENGINETAILOR_TMPDIR"] = task_tmpdir
    env["ENGINETAILOR_PYTHON"] = verify_python
    verify_env = {
        # The long-lived deterministic supervisor is intentionally allowed to
        # run in a small controller environment.  Verification, however, must
        # use the provider interpreter selected at dispatch, not the
        # supervisor's own Python or an ambient PATH lookup.
        "ENGINETAILOR_PYTHON": verify_python,
        "ENGINETAILOR_CAMPAIGN_GPUS": visible_devices,
        "CUDA_VISIBLE_DEVICES": "-1" if broker_mode else visible_devices,
        "TMPDIR": task_tmpdir,
    }
    if accelerator_kind in ACCELERATOR_BACKENDS:
        verify_env.update(
            device_visibility_exports(
                accelerator_kind,
                visible_devices,
                shield=broker_mode,
            )
        )
    if model_dir:
        verify_env["ENGINETAILOR_MODEL_DIR"] = model_dir
    for key in ("ENGINETAILOR_ACCELERATOR_KIND", "ENGINETAILOR_VISIBLE_DEVICES_ENV",
                "ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED", "ENGINETAILOR_SEMANTIC_BASELINE", "ENGINETAILOR_SEMANTIC_BASELINE_VARIANT",
                "ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT", "ENGINETAILOR_SEMANTIC_REFERENCE", "ENGINETAILOR_SEMANTIC_RUNTIME", "ENGINETAILOR_SEMANTIC_SUITE",
                "ENGINETAILOR_EXTERNAL_TARGET_ENGINE", "ENGINETAILOR_EXTERNAL_TARGET_REPO",
                "ENGINETAILOR_EXTERNAL_TARGET_BRANCH", "ENGINETAILOR_EXTERNAL_SOURCE_COMMIT",
                "SDKROOT", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if env.get(key):
            verify_env[key] = env[key]
    if model_repo:
        verify_env["ENGINETAILOR_MODEL_REPO"] = model_repo
    # Wall-OSS has target-specific source pins (Thor and SM100 live at different
    # roots). Preserve an explicit dispatch root so independent verification
    # cannot inherit a stale root from the long-lived supervisor process.
    wallx_root = env.get("ENGINETAILOR_WALLX_ROOT", "").strip()
    if wallx_root:
        verify_env["ENGINETAILOR_WALLX_ROOT"] = wallx_root
        env["ENGINETAILOR_WALLX_ROOT"] = wallx_root
    # Wall-OSS keeps every experimental executor explicit/default-off and
    # selects it through this candidate kill switch.  Pin the selector into the
    # verifier environment just like the model directory so an independent
    # family gate judges the dispatched candidate rather than silently falling
    # back to fused_rmsnorm.
    walloss_variant = env.get("ENGINETAILOR_WALLOSS_VARIANT", "").strip()
    if walloss_variant:
        verify_env["ENGINETAILOR_WALLOSS_VARIANT"] = walloss_variant
        env["ENGINETAILOR_WALLOSS_VARIANT"] = walloss_variant
    jit_root = env.get("ENGINETAILOR_SGL_JIT_ROOT", "").strip()
    if jit_root:
        verify_env["ENGINETAILOR_SGL_JIT_ROOT"] = jit_root
        env["ENGINETAILOR_SGL_JIT_ROOT"] = jit_root
    if broker_mode:
        verify_env.update({key: env[key] for key in (
            "ENGINETAILOR_GPU_ALLOCATOR", "ENGINETAILOR_GPU_RUN", "ENGINETAILOR_BROKER_SOCKET", "ENGINETAILOR_BROKER_OWNER"
        )})

    queue_registration = None
    if queue_target is not None:
        compiled = compile_task_contract(composed, repo_root=REPO, gate_source_commit=dispatch_base)
        queue_registration = dict(
            directory=_state.campaign_dir(name) / "measurement-queue" / slug,
            campaign=name,
            slug=slug,
            repository=REPO,
            worktree=wt,
            base_commit=dispatch_base,
            task_bytes=trusted_task_bytes,
            contract=compiled,
            locks=[queue_target.lock, gpu.LOCK_TMPL.format(i=queue_target.gpu_index)],
            deadline=task_budget.parse_utc(executor_deadline).timestamp(),
            verification_deadline=st.wall_window()[1].timestamp(),
            environment=verify_env,
        )

    return {
        "name": name,
        "queue_registration": queue_registration,
        "external_worktree_plan": ext_worktree_plan,
        "slug": slug,
        "gpu": leased,
        "gpus": list(leased_gpus),
        "session": session,
        "worker": worker,
        "model": model,
        "effort": effort,
        **({"agent_member": member} if member else {}),
        "direction_id": task_front_matter["direction_id"],
        "worktree": str(wt),
        "composed_task": str(composed),
        "trusted_task_bytes": trusted_task_bytes,
        "task_sha256": hashlib.sha256(trusted_task_bytes).hexdigest(),
        "base_commit": dispatch_base,
        "dispatch_ref": dispatch_base_ref,
        "verify_env": verify_env,
        "task_record": {
            "worker_executor": worker_executor,
            **({"worker_executor_deadline_utc": executor_deadline} if executor_deadline else {}),
            **({"worker_budget": worker_budget} if worker_budget is not None else {}),
            "worker": worker,
            "model": model,
            "effort": effort,
            **({"agent_member": member} if member else {}),
            "direction_id": task_front_matter["direction_id"],
            "direction_policy_version": st.direction_policy_version,
            "direction_snapshot_sha256": st.direction_snapshot_sha256(
                task_front_matter["direction_id"]
            ),
            "ecosystem_policy_version": st.ecosystem_policy_version,
            "optimization_intake_sha256": (
                st.optimization_intake.get("sha256", "")
                if st.ecosystem_policy_version >= 1
                else ""
            ),
            "ecosystem_candidate_ids": task_front_matter.get(
                "_ecosystem_candidate_ids", []
            ),
            "floor_item": task_front_matter["floor_item"],
            "change_class": task_front_matter.get("_change_class", ""),
            "task_intent": task_front_matter.get("_task_intent", "evaluation"),
            "integration_policy": task_front_matter.get(
                "_integration_policy", ""
            ),
            "source_change_paths": task_front_matter.get(
                "_source_change_paths", []
            ),
            "lifecycle_policy_version": st.lifecycle_policy_version,
            "target_id": st.target_identity.get("id", ""),
            "dispatch_ref": dispatch_base_ref,
            "merge_destination": (
                st.integration_branch
                if st.lifecycle_policy_version >= 1
                else "main"
            ),
            "accelerator_lock": env.get("ENGINETAILOR_ACCELERATOR_LOCK", ""),
            "base_commit": dispatch_base,
            "accelerator_count": accelerator_count,
            "gpus": list(leased_gpus),
            "gpu_allocator": "broker" if broker_mode else "local",
            **({"gpu_sharing": "lock-queued", "visible_devices": visible_devices} if lock_queued else {}),
            "verify_env": verify_env,
        },
        "cmd": ["bash", str(SPAWN), slug, str(composed)] + ([worker_executor] if worker_executor != "spawn" else []),
        "env": env,
    }


def _finalize_spawned_task(st, plan: dict[str, Any]) -> dict:
    """Capture immutable worker inputs and advance one prepared task to running."""
    slug = plan["slug"]
    task = st.tasks[slug]
    task["ecosystem_material_paths"] = ecosystem.materialize(
        st,
        Path(plan["worktree"]),
        repo_root=REPO,
    )
    task["task_material"] = _capture_task_material(
        plan["name"],
        slug,
        Path(plan["worktree"]),
        Path(plan["composed_task"]),
        plan["trusted_task_bytes"],
        gate_source_commit=plan["base_commit"],
    )
    trusted_base, trust_error = commit_pin.validate_base(task)
    if trusted_base is None:
        raise RuntimeError(trust_error)
    material_ok, material_error = commit_pin.validate_task_material(task)
    if not material_ok:
        raise RuntimeError(material_error)

    task["status"] = "running"
    direction = st.directions[task["direction_id"]]
    if direction.get("status") in {"eligible", "todo", "queued"}:
        direction["status"] = "in_progress"
        direction["updated_utc"] = _state.utcnow()
    if slug not in direction.setdefault("task_slugs", []):
        direction["task_slugs"].append(slug)
    st.invalidate_frontier()
    return task


def _activate_queue(plan: dict[str, Any]) -> None:
    registration = plan.get("queue_registration")
    if registration is None:
        return
    from orchestrate import measurement_queue
    reference = measurement_queue.register(**registration)
    plan["task_record"]["measurement_queue"] = reference
    plan["task_record"]["device_access"] = "queue"
    plan["env"].update(
        ENGINETAILOR_DEVICE_ACCESS="queue",
        ENGINETAILOR_MEASUREMENT_BINDING=reference["binding"],
        ENGINETAILOR_MEASUREMENT_BINDING_SHA256=reference["sha256"],
    )


def _activate_external_worktree(plan: dict[str, Any]) -> None:
    ext_plan = plan.get("external_worktree_plan")
    if not isinstance(ext_plan, dict):
        return
    info = external_worktree.provision(
        ext_plan["parent_repo"],
        ext_plan["parent_branch"],
        plan["slug"],
    )
    plan["external_worktree"] = info
    plan["task_record"]["external_worktree"] = info
    plan["env"]["ENGINETAILOR_EXTERNAL_TARGET_REPO"] = info["repo_path"]
    plan["env"]["ENGINETAILOR_EXTERNAL_TARGET_BRANCH"] = info["branch"]
    plan["verify_env"]["ENGINETAILOR_EXTERNAL_TARGET_REPO"] = info["repo_path"]
    plan["verify_env"]["ENGINETAILOR_EXTERNAL_TARGET_BRANCH"] = info["branch"]


def _release_plan_lease(plan: dict[str, Any], *, owner: str) -> None:
    reference = plan.get("task_record", {}).get("measurement_queue")
    if reference:
        from orchestrate import measurement_queue
        measurement_queue.seal(reference, terminal=True)
    if plan.get("external_worktree"):
        external_worktree.rollback_provision(plan["external_worktree"])
    lock_queued = plan.get("task_record", {}).get("gpu_sharing") == "lock-queued"
    if not lock_queued:
        gpu.release_many(plan["gpus"], owner=owner)


def _reserve_task(st: _state.CampaignState, plan: dict[str, Any]) -> None:
    _activate_queue(plan)
    _activate_external_worktree(plan)
    task = st.new_task(
        plan["slug"], gpu=plan["gpu"], session=plan["session"],
        worktree=plan["worktree"], gpus=plan["gpus"],
    )
    task.update(plan["task_record"])
    st.counters["dispatched"] += 1


def dispatch(
    name: str,
    slug: str,
    task_src: str | Path | None = None,
    gpu_prefer: int | None = None,
    worker: str | None = None,
    model: str | None = None,
    effort: str | None = None,
    dry_run: bool = False,
    member: str | None = None,
) -> dict:
    """Lease a GPU, compose TASK, spawn a worker; record it in state."""
    with _state.campaign_lock(name):
        return _dispatch_locked(
            name, slug, task_src, gpu_prefer, worker, model, effort, dry_run, member
        )


def _dispatch_locked(
    name: str,
    slug: str,
    task_src: str | Path | None,
    gpu_prefer: int | None,
    worker: str | None,
    model: str | None,
    effort: str | None,
    dry_run: bool,
    member: str | None = None,
) -> dict:
    _state.validate_name(slug, "task slug")
    st = _state.load(name)

    if slug in st.tasks and st.tasks[slug].get("status") not in _state.TERMINAL_STATES:
        raise RuntimeError(f"task '{slug}' already active (status={st.tasks[slug]['status']})")

    worker, resolved_model, resolved_effort = resolve_worker_model_effort(
        worker, model=model, effort=effort, member=member
    )
    named_member = (member or os.environ.get("ENGINETAILOR_AGENT_MEMBER") or "").strip()
    plan = _prepare_dispatch_plan(
        name,
        st,
        slug,
        task_src=task_src,
        gpu_prefer=gpu_prefer,
        worker=worker,
        model=resolved_model,
        effort=resolved_effort,
        member=named_member,
    )
    if dry_run:
        _release_plan_lease(plan, owner=st.name)
        return _dry_run_result(plan)

    try:
        _reserve_task(st, plan)
        _state.save(st)
    except Exception:
        _release_plan_lease(plan, owner=st.name)
        raise
    return _record_spawn(plan, _spawn_worker(plan))


def dispatch_many(
    name: str,
    requests: list[dict[str, Any]],
    *,
    worker: str | None = None,
    model: str | None = None,
    effort: str | None = None,
    dry_run: bool = False,
) -> dict:
    """Atomically reserve a batch, then launch every worker concurrently.

    ``requests`` entries accept ``slug`` plus optional ``task_src`` and
    ``gpu_prefer``. Preflight is all-or-nothing: no worker is launched unless
    every task contract, budget slot, and accelerator lease is valid. Spawn
    failures are isolated and reported together after all launchers finish.
    """
    if not requests:
        raise ValueError("dispatch_many requires at least one request")
    prepared = _prepare_dispatches(
        name,
        requests,
        worker=worker,
        model=model,
        effort=effort,
        dry_run=dry_run,
    )
    if dry_run:
        return {
            "dry_run": True,
            "prepared": [_dry_run_result(plan) for plan in prepared],
            "launched": [],
            "failed": [],
        }

    launched: list[dict] = []
    failed: list[dict] = []
    with ThreadPoolExecutor(
        max_workers=len(prepared),
        thread_name_prefix=f"enginetailor-dispatch-{name}",
    ) as pool:
        futures = {pool.submit(_launch_prepared, plan): plan for plan in prepared}
        for future in as_completed(futures):
            plan = futures[future]
            try:
                launched.append(future.result())
            except Exception as exc:  # each failure is already recorded in state/events
                failed.append({"slug": plan["slug"], "error": str(exc)})

    order = {request["slug"]: i for i, request in enumerate(requests)}
    launched.sort(key=lambda item: order[item["slug"]])
    failed.sort(key=lambda item: order[item["slug"]])
    return {
        "dry_run": False,
        "launched": launched,
        "failed": failed,
    }


def _prepare_dispatches(
    name: str,
    requests: list[dict[str, Any]],
    *,
    worker: str | None,
    model: str | None,
    effort: str | None,
    dry_run: bool,
) -> list[dict[str, Any]]:
    """Validate and reserve a batch under one short campaign-state lock."""
    with _state.campaign_lock(name):
        st = _state.load(name)
        slugs = [str(request.get("slug", "")) for request in requests]
        if len(set(slugs)) != len(slugs):
            raise RuntimeError("dispatch batch contains duplicate slugs")
        for slug in slugs:
            _state.validate_name(slug, "task slug")
            if (
                slug in st.tasks
                and st.tasks[slug].get("status") not in _state.TERMINAL_STATES
            ):
                raise RuntimeError(
                    f"task '{slug}' already active (status={st.tasks[slug]['status']})"
                )

        batch_size = len(requests)
        campaign_blockers = iteration.campaign_dispatch_blockers(
            st, task_count=batch_size
        )
        if campaign_blockers:
            raise RuntimeError("dispatch blocked: " + "; ".join(campaign_blockers))

        # Every member of one atomic batch starts from the same immutable base.
        try:
            dispatch_base_ref = lifecycle.dispatch_ref(st, repo=REPO)
        except lifecycle.LifecycleError as exc:
            raise RuntimeError(f"cannot resolve campaign dispatch lane: {exc}") from exc
        dispatch_base, base_error = commit_pin.resolve_commit(REPO, dispatch_base_ref)
        if dispatch_base is None:
            raise RuntimeError(f"cannot pin dispatch base: {base_error}")

        batch_member = (os.environ.get("ENGINETAILOR_AGENT_MEMBER") or "").strip()
        prepared: list[dict[str, Any]] = []
        excluded_gpus: set[int] = set()
        try:
            for request, slug in zip(requests, slugs, strict=True):
                member = str(request.get("member") or batch_member).strip()
                member_worker, member_model, member_effort = resolve_worker_model_effort(
                    worker, model=model, effort=effort, member=member or None
                )
                plan_kw: dict[str, Any] = {}
                if excluded_gpus:
                    plan_kw["excluded_gpus"] = excluded_gpus
                plan = _prepare_dispatch_plan(
                    name,
                    st,
                    slug,
                    task_src=request.get("task_src"),
                    gpu_prefer=request.get("gpu_prefer"),
                    worker=member_worker,
                    model=member_model,
                    effort=member_effort,
                    member=member,
                    dispatch_base=dispatch_base,
                    **plan_kw,
                )
                prepared.append(plan)
                excluded_gpus.update(plan["gpus"])

            iteration.require_dispatchable(
                st, [plan["direction_id"] for plan in prepared]
            )

            if not dry_run:
                for plan in prepared:
                    _reserve_task(st, plan)
                _state.save(st)
        except Exception:
            for plan in prepared:
                _release_plan_lease(plan, owner=st.name)
            raise
        if dry_run:
            for plan in prepared:
                _release_plan_lease(plan, owner=st.name)
        return prepared


def _dry_run_result(plan: dict[str, Any]) -> dict:
    return {
        "slug": plan["slug"],
        "gpu": plan["gpu"],
        "gpus": plan["gpus"],
        "dry_run": True,
        "cmd": plan["cmd"],
        "worker": plan["worker"],
        "model": plan["model"],
        "effort": plan["effort"],
        **({"agent_member": plan["agent_member"]} if plan.get("agent_member") else {}),
        "worktree": plan["worktree"],
        **({"external_worktree_plan": plan["external_worktree_plan"]} if plan.get("external_worktree_plan") else {}),
        "composed_task": plan["composed_task"],
        "base_commit": plan["base_commit"],
        "task_sha256": plan["task_sha256"],
        "task_source_path": str(Path(plan["composed_task"]).resolve()),
        "verify_env": plan["verify_env"],
        "env": {
            "ENGINETAILOR_WORKER": plan["worker"],
            "ENGINETAILOR_MODEL": plan["model"],
            "ENGINETAILOR_REASONING_EFFORT": plan["effort"],
            **({"ENGINETAILOR_AGENT_MEMBER": plan["agent_member"]}
               if plan.get("agent_member") else {}),
        },
    }


def _spawn_worker(plan: dict[str, Any]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        plan["cmd"], env=plan["env"], cwd=str(REPO), capture_output=True, text=True,
    )


def _launch_prepared(plan: dict[str, Any]) -> dict:
    """Batch workers start concurrently; only the state update takes the lock."""
    proc = _spawn_worker(plan)
    with _state.campaign_lock(plan["name"]):
        result = _record_spawn(plan, proc)
    if plan.get("agent_member"):
        result["agent_member"] = plan["agent_member"]
    return result


def _fail_spawn(st: _state.CampaignState, plan: dict[str, Any], summary: str) -> None:
    _release_plan_lease(plan, owner=st.name)
    slug = plan["slug"]
    st.tasks[slug].update(status="failed", gpu=None, gpus=[])
    _state.save(st)
    events.append(st.name, events.make_event(
        type="escalated", slug=slug, verdict="FAIL", summary=summary,
    ))


def _record_spawn(plan: dict[str, Any], proc: subprocess.CompletedProcess[str]) -> dict:
    """Validate the worker and record its outcome under the campaign lock."""
    name = plan["name"]
    slug = plan["slug"]
    st = _state.load(name)
    if proc.returncode != 0:
        error = proc.stderr.strip()
        _fail_spawn(st, plan, f"spawn.sh failed (rc={proc.returncode}): {error[:200]}")
        raise RuntimeError(f"spawn.sh failed for {slug}: {error[:400]}")

    try:
        task = _finalize_spawned_task(st, plan)
    except RuntimeError as exc:
        subprocess.run(
            ["tmux", "kill-session", "-t", plan["session"]],
            capture_output=True, text=True,
        )
        st.tasks[slug]["provenance_error"] = str(exc)
        _fail_spawn(st, plan, f"spawn provenance validation failed: {exc}")
        raise RuntimeError(f"spawn provenance validation failed for {slug}: {exc}") from exc

    _state.save(st)
    events.append(
        name,
        events.make_event(
            type="dispatched",
            slug=slug,
            summary=(
                f"worker={plan['worker']}/{plan['model']}/{plan['effort']} "
                + (f"member={plan['agent_member']} " if plan.get("agent_member") else "")
                + f"on GPUs {plan['gpus']} (session {plan['session']})"
            ),
            artifacts=[plan["composed_task"]],
        ),
    )
    return {
        "slug": slug,
        "gpu": plan["gpu"],
        "gpus": plan["gpus"],
        "dry_run": False,
        "session": plan["session"],
        "worker": plan["worker"],
        "model": plan["model"],
        "effort": plan["effort"],
        "worktree": plan["worktree"],
        "base_commit": plan["base_commit"],
        "task_material": task["task_material"],
        "verify_env": plan["verify_env"],
        "stdout": proc.stdout,
    }
