"""Argument declarations for campaign commands. No campaign I/O or command execution."""

from __future__ import annotations

import argparse
import math

from . import state as _state


def _positive_hours(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("hours must be finite and positive")
    return value


# Setup and reporting
def init(p):
    p.add_argument("--objective", required=True)
    p.add_argument("--floor", default="docs/OPTIMIZATION-FLOOR-checklist.md")
    p.add_argument("--max-parallel-workers", type=int)
    p.add_argument("--max-tasks", type=int)
    p.add_argument("--max-wall-hours", type=float)
    p.add_argument(
        "--worker-timeout-hours",
        type=_positive_hours,
        help="Supervisor hard wall limit per worker awaiting a valid terminal report (default: 8)",
    )
    p.add_argument("--min-e2e-gain", type=float)
    p.add_argument("--max-consecutive-stops", type=int)
    p.add_argument("--no-auto-merge", action="store_true")
    p.add_argument(
        "--phase-profile",
        choices=sorted(_state.PHASE_PROFILES),
        default="default",
        help="phase list profile: default (Stages 0-6) or serving (Stage-8 post-migration)",
    )
    p.add_argument("--external-target-engine", help="downstream serving engine name (e.g. apxinf)")
    p.add_argument("--external-target-repo", help="path to downstream serving-engine git worktree")
    p.add_argument("--external-target-branch", help="branch inside the external target repo")
    p.add_argument("--external-source-commit", help="frozen EngineTailor source commit being migrated")
    p.add_argument(
        "--external-worktree-isolation",
        choices=["auto", "always", "never"],
        default="auto",
        help="isolate external target repo per task worktree: auto (when max_parallel_workers>1), always, or never",
    )
    p.add_argument(
        "--gpu-sharing",
        choices=list(_state.GPU_SHARING_MODES),
        help=(
            "GPU leasing mode: exclusive (default, 1 physical GPU per worker) or "
            "lock-queued (N concurrent workers sharing 1 accelerator via ENGINETAILOR_ACCELERATOR_LOCK)"
        ),
    )
    p.add_argument("--port-manifest", help="JSON manifest of proven mechanisms for Stage-8 batch porting")
    p.add_argument(
        "--lifecycle-policy",
        choices=["target", "legacy-main"],
        default="target",
        help=(
            "target (default) pins base -> campaign integration -> strict target; "
            "legacy-main is compatibility-only"
        ),
    )
    p.add_argument("--target-id", help="stable target id; defaults to the campaign name")
    p.add_argument(
        "--substrate-ref",
        default="base",
        help="minimal substrate ref pinned once at campaign initialization",
    )
    p.add_argument(
        "--existing-target-ref",
        help="exact trusted-main commit containing a previously qualified target engine",
    )
    p.add_argument(
        "--integration-branch",
        help="target integration branch; defaults to campaign/<name>",
    )
    p.add_argument(
        "--integration-worktree",
        help="persistent clean merge worktree; defaults beside the main checkout",
    )
    p.add_argument(
        "--target-branch",
        help="strict published target branch; defaults to target/<target-id>",
    )
    p.add_argument(
        "--resume-integration",
        action="store_true",
        help="bind an audited existing integration branch instead of refusing it",
    )
    p.add_argument(
        "--ecosystem-policy",
        choices=["required", "optional"],
        default="required",
        help="new default requires a generic reviewed intake before dispatch",
    )
    p.add_argument(
        "--optimization-intake",
        help="repo-relative intake JSON to register during initialization",
    )
    p.add_argument("--force", action="store_true")


def register_intake(p):
    p.add_argument("--path", required=True)
    p.add_argument("--sha256")
    p.add_argument("--replace", action="store_true")


def status(p):
    status_format = p.add_mutually_exclusive_group()
    status_format.add_argument("--json", action="store_true")
    status_format.add_argument(
        "--manager-json",
        action="store_true",
        help="print the compact deterministic manager read model",
    )
    p.add_argument("--events", type=int, default=5)


def advise(p):
    p.add_argument("--campaigns-dir", help="optional read-only override for campaigns directory")
    p.add_argument("--headroom", help="optional headroom_ledger.json or headroom report JSON path")
    p.add_argument(
        "--noise-floor-pct",
        type=float,
        help="calibrated A/A noise floor in percent (e.g. 0.5)",
    )
    p.add_argument(
        "--roi-floor-pct",
        type=float,
        default=3.0,
        help="minimum actionable e2e gain percent before flagging diminishing returns (default 3.0)",
    )
    p.add_argument(
        "--saturation-pct",
        type=float,
        default=85.0,
        help="attainable-roofline percentage considered near hardware saturation (default 85.0)",
    )
    p.add_argument(
        "--window",
        type=int,
        default=5,
        help="sliding window of recent terminal tasks for marginal ROI (default 5)",
    )
    p.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    p.add_argument("--lang", choices=["zh", "en"], default="zh", help="Markdown output language")
    p.add_argument("--out", help="optional file path to write the brief")


def experiment_record(p):
    p.add_argument("--path", required=True, help="JSON document; see docs/AGENT-OPTIMIZATION.md")


# Workers and task results
def _worker(p):
    p.add_argument(
        "--worker",
        choices=["claude", "codex", "agy"],
        help="worker backend (default: $ENGINETAILOR_CAMPAIGN_WORKER or codex)",
    )
    p.add_argument("--model", help="worker model (overrides $ENGINETAILOR_CAMPAIGN_WORKER_MODEL)")
    p.add_argument("--effort", help="reasoning effort (overrides $ENGINETAILOR_CAMPAIGN_WORKER_EFFORT)")
    p.add_argument("--dry-run", action="store_true")


_TASK_LOOKUP = "Look first in campaigns/<name>/tasks/<slug>.md, then in tasks/<slug>.md."


def dispatch(p):
    _worker(p)
    p.add_argument("--slug", required=True)
    p.add_argument("--task", help=f"task source file. If omitted: {_TASK_LOOKUP}")
    p.add_argument("--gpu", type=int, help="preferred GPU index")
    p.add_argument("--member", help="agent-pool member to bind for this worker (default: the worker role)")


def dispatch_many(p):
    _worker(p)
    p.add_argument("--slug", action="append", required=True, help=f"repeat once per worker. {_TASK_LOOKUP}")
    p.add_argument(
        "--member", action="append", metavar="[SLUG=]NAME",
        help="agent-pool member for the batch, or for one slug; repeat per slug",
    )


def collect(p):
    p.add_argument("--slug")
    p.add_argument("--path", help="explicit RESULT.md path")


def supervisor(p):
    p.add_argument("--interval", type=float, default=20.0)
    p.add_argument("--once", action="store_true", help="single tick then exit")
    p.add_argument("--max-ticks", type=int)


def notify(p):
    p.add_argument("--message", required=True)


def reason_and_evidence(p):
    p.add_argument("--reason", required=True)
    p.add_argument("--evidence-path", required=True)


def reverify(p):
    p.add_argument("--slug", required=True)
    p.add_argument("--wall-minutes", type=int, required=True)
    p.add_argument("--reason", required=True)


def merge(p):
    p.add_argument("--slug", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--assume-red", action="store_true", help="treat verify as RED (test)")


def cleanup_task(p):
    p.add_argument("--slug", required=True)


# Source promotion and delivery
def promote_target(p):
    p.add_argument("--qualification-task", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--no-refresh-base",
        action="store_true",
        help="owner-recovery only: leave the minimal substrate refresh pending",
    )


def bind_existing_source(p):
    p.add_argument("--qualification-task", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--reviewed-main-commit", required=True)
    p.add_argument("--evidence-path", required=True)
    p.add_argument("--dry-run", action="store_true")


def recover_promotion_base(p):
    p.add_argument("--evidence-path", action="append", required=True)
    p.add_argument("--dry-run", action="store_true")


def spec_and_dry_run(p):
    p.add_argument("--spec", required=True)
    p.add_argument("--dry-run", action="store_true")


def finalize_source_search(p):
    p.add_argument("--qualification-task", required=True)
    p.add_argument("--evidence-path", action="append", required=True)
    p.add_argument(
        "--reserve-spec",
        help="committed additive earlier delivery reserve; original owner clocks remain unchanged",
    )
    p.add_argument("--dry-run", action="store_true")


def publish_target(p):
    p.add_argument(
        "--spec",
        help=(
            "schema-v3 target delivery spec; defaults to the previous strict "
            "target branch's target-spec.json"
        ),
    )
    p.add_argument("--dry-run", action="store_true")


def qualify_target(p):
    p.add_argument("--snapshot", required=True)
    p.add_argument("--auxiliary-snapshot", "--draft-snapshot", dest="auxiliary_snapshot")
    p.add_argument("--benchmark-review", help="full output review bound to joint benchmark records")
    p.add_argument("--resume-receipt", help="exact-target staged receipt awaiting semantic or benchmark review")
    p.add_argument("--timeout", type=int, default=1800, help="per-command wall timeout in seconds")
    p.add_argument("--deadline", help="absolute timestamp with timezone; bounds all commands and cleanup")
    p.add_argument("--semantic-review", help="agent full-answer review; version2 requires every advertised mode")


def deliver_target(p):
    p.add_argument("--qualification-task", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--snapshot", required=True)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--deadline", help="absolute timestamp with timezone; bounds all commands and cleanup")
    p.add_argument("--semantic-review")
    p.add_argument("--auxiliary-snapshot", "--draft-snapshot", dest="auxiliary_snapshot")
    p.add_argument("--benchmark-review")
    p.add_argument("--resume-receipt")


# Coverage and owner decisions
def record_floor(p):
    p.add_argument("--phase", help="phase name (default: current; future phases are rejected)")
    p.add_argument("--status", required=True, choices=["complete", "skipped"])
    p.add_argument(
        "--evidence-path",
        action="append",
        required=True,
        help="existing repo-relative evidence file; repeat as needed",
    )
    p.add_argument("--note", default="")
    p.add_argument(
        "--mechanism",
        default="",
        help="required for skipped: concrete incompatibility mechanism",
    )


def set_direction(p):
    p.add_argument("--id", required=True)
    p.add_argument("--status", required=True, choices=sorted(_state.DIRECTION_STATUSES))
    p.add_argument("--reason", required=True)
    p.add_argument(
        "--origin",
        choices=sorted(_state.DIRECTION_ORIGINS),
        default="",
        help="required for every new v1 direction",
    )
    p.add_argument(
        "--reason-code",
        choices=sorted(_state.DIRECTION_REASON_CODES),
        default="",
        help="structured terminal/skip reason",
    )
    p.add_argument("--source-ref", action="append")
    p.add_argument("--hypothesis", default="")
    p.add_argument("--falsifier", default="")
    p.add_argument("--headroom-citation", default="")
    p.add_argument("--evaluated-against-commit", default="")
    dependency_edit = p.add_mutually_exclusive_group()
    dependency_edit.add_argument("--depends-on", action="append")
    dependency_edit.add_argument(
        "--clear-dependencies",
        action="store_true",
        help="remove every dependency from an existing direction",
    )
    p.add_argument("--subsumed-by", default="")
    p.add_argument(
        "--mechanism",
        default="",
        help="required for abandoned: why the direction cannot help here",
    )
    p.add_argument(
        "--reopen-trigger",
        default="",
        help="required for parked/blocked and reopening parked/blocked/abandoned",
    )
    p.add_argument(
        "--evidence-path",
        action="append",
        help="existing repo-relative terminal/mechanism/reopen evidence file",
    )


def triage_memory(p):
    from enginetailor.accelerator import TRIAGE_BACKENDS

    p.add_argument("--backend", required=True, choices=list(TRIAGE_BACKENDS))
    p.add_argument("--modality", choices=["llm", "diffusion", "vla", "audio"])
    p.add_argument("--dry-run", action="store_true")


def classify_memory(p):
    p.add_argument("--id", required=True)
    p.add_argument("--status", required=True, choices=["relevant", "not_applicable", "subsumed"])
    p.add_argument("--reason-code", required=True, choices=sorted(_state.DIRECTION_REASON_CODES))
    p.add_argument("--reason", required=True)
    p.add_argument("--direction-id", default="")
    p.add_argument("--subsumed-by", default="")
    p.add_argument("--evidence-path", action="append", required=True)


def close_frontier(p):
    p.add_argument("--summary", required=True)
    p.add_argument("--evidence-path", action="append", required=True)


def resume_replan(p):
    p.add_argument("--reason", required=True)
    p.add_argument(
        "--evidence-path",
        action="append",
        required=True,
        help="current profile/PLAN artifact supporting the replan",
    )


def migrate_direction_policy(p):
    p.add_argument("--reason", required=True)
    p.add_argument(
        "--evidence-path",
        action="append",
        required=True,
        help="PLAN/audit artifact justifying migration",
    )


def owner_reopen(p):
    p.add_argument("--reason", required=True)
    p.add_argument("--wins", type=int)
    p.add_argument("--enables", type=int)
    p.add_argument("--stops", type=int)
    p.add_argument("--consecutive-stops", type=int, required=True)


def resync_integration_head(p):
    p.add_argument("--reason", required=True)
