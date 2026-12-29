#!/usr/bin/env python3
"""Compile a TASK.md into a deterministic, agent-readable execution contract.

New quantization tasks use the strict v3 contract, which pins a training-free
artifact, quality SLA, backend family, and hardware-only resource policy.  The
v2 contract continues to describe ordinary source-change scope and integration
policy. Historical v1 and prose-only tasks remain compilable.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import PurePosixPath
import re
import shlex
import sys
import subprocess
from pathlib import Path
from typing import Any

from orchestrate.change_policy import is_whole_file_protected
from orchestrate.campaign.agent_profile import NAME_RE as MEMBER_NAME
from orchestrate.campaign.collect import _strip_inline_comment, parse_front_matter
from orchestrate.gate_registry import GATES, GateCapability, capability, validate_invocation

CONTRACT_VERSION = 3
SUPPORTED_CONTRACT_VERSIONS = {1, 2, 3}
# A gate module is either substrate-level (``enginetailor.models.qwen3.gate*``) or the gate of one
# model lane (``enginetailor.models.<lane>.gate*``). Nothing deeper qualifies, so a
# gate still cannot be reached through an arbitrary import chain. A capability registered
# in the owner-reviewed registry may name a module outside this pattern; unregistered
# modules stay pattern-gated.
_MODULE_RE = re.compile(
    r"enginetailor\.(?:models\.[A-Za-z0-9_]+\.)?gate(?:_[A-Za-z0-9_]+)?\Z"
)
_ATTR_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_ENV_ASSIGNMENT_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=(.*)\Z")
_PLACEHOLDER_RE = re.compile(r"\{\{[^{}]+\}\}")
_RECIPE_ID_RE = re.compile(r"[a-z0-9][a-z0-9-]*\Z")
_ECOSYSTEM_ID_RE = re.compile(r"[a-z0-9][a-z0-9._-]*\Z")
_TARGET_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")
_DIRECTIONS = {"lower", "higher"}
_PRECISIONS = {"bf16", "fp8", "fp16", "q4_k_m", "mlx_affine_q4_mixed_bf16", "mlx_affine_q4_g64"}
_EXPLICIT_ACCEPTANCE_RE = re.compile(
    r"(?:"
    r"\b(?:sla|anchor)\b|"
    r"\bstable\b[\s\S]{0,160}\bpaired\b|"
    r"\bpaired\b[\s\S]{0,160}\bstable\b|"
    r"(?:>=|<=|>|<)\s*\d+(?:\.\d+)?\s*"
    r"(?:%|ms|us|µs|s|tokens?/s|tok/s)"
    r")",
    re.IGNORECASE,
)
_CHANGE_CLASSES = {"candidate", "measurement", "protected_infrastructure"}
_INTEGRATION_POLICIES = {"automated", "archive_only", "external_commit", "owner_review"}

_V1_REQUIRED = (
    "model",
    "hardware",
    "workload",
    "primary_metric",
    "metric_direction",
    "benchmark_command",
    "benchmark_repeats",
    "win_bar",
    "headroom_citation",
    "budget_limit",
    "gate_module",
    "gate_command",
    "precision",
)
_V2_REQUIRED = (
    "change_class",
    "source_change_paths",
    "integration_policy",
)
_V3_REQUIRED = (
    "quant_artifact_path",
    "quality_contract_path",
    "execution_platform",
    "resource_policy",
    "execution_oracle",
    "quality_oracle",
)
_ECOSYSTEM_BINDING_FIELDS = (
    "ecosystem_policy_version",
    "optimization_intake_path",
    "optimization_intake_sha256",
    "ecosystem_candidate_ids",
)
_LIFECYCLE_BINDING_FIELDS = ("lifecycle_policy_version", "target_id")


class TaskContractError(ValueError):
    """The task cannot be dispatched safely."""


def has_explicit_acceptance_rule(win_bar: str) -> bool:
    """Return whether ``win_bar`` states a falsifiable acceptance rule."""

    return bool(_EXPLICIT_ACCEPTANCE_RE.search(win_bar.strip()))


HMZ_FIELDS = ("hmz_flow", "hmz_agents", "hmz_max_cost", "hmz_protect")


def _agent_bindings(field: str, value: str) -> dict[str, str]:
    agents = {}
    for item in value.split(","):
        role, separator, member = (part.strip() for part in item.partition("="))
        if (not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", role)
                or not MEMBER_NAME.fullmatch(member) or role in agents):
            raise TaskContractError(f"{field} takes role=member[,role=member]")
        agents[role] = member
    return agents


def _resolve_hiker_policy(front_matter: dict, worker_executor: str | None) -> dict:
    fields = {key for key in front_matter if key.startswith("hiker_")}
    if worker_executor != "hiker":
        if fields:
            raise TaskContractError("hiker_* fields require worker_executor: hiker")
        return {}
    unknown = fields - {"hiker_flow", "hiker_agents"}
    if unknown:
        raise TaskContractError(f"unknown Hiker fields: {', '.join(sorted(unknown))}")
    flow = front_matter.get("hiker_flow", "ralph_loop_variants/basic").strip()
    if not re.fullmatch(r"[a-z][a-z0-9_-]*(/[a-z][a-z0-9_-]*)*", flow):
        raise TaskContractError("hiker_flow requires a built-in flow name")
    policy: dict = {"hiker_flow": flow}
    if "hiker_agents" in front_matter:
        policy["hiker_agents"] = _agent_bindings("hiker_agents", front_matter["hiker_agents"])
    return policy


def _resolve_hmz_policy(front_matter: dict, worker_executor: str | None,
                        source_change_paths: list[str] | None) -> dict:
    """The manager's own Humanize flow for ``worker_executor: hmz``."""
    present = [name for name in HMZ_FIELDS if name in front_matter]
    if worker_executor != "hmz":
        if present:
            raise TaskContractError("hmz_* fields require worker_executor: hmz")
        return {}
    flow = front_matter.get("hmz_flow", "").strip()
    if not flow:
        raise TaskContractError("worker_executor: hmz requires hmz_flow")
    if flow.endswith(".py"):
        path = PurePosixPath(flow)
        if path.is_absolute() or ".." in path.parts or str(path) != flow:
            raise TaskContractError("hmz_flow must be a normalized repository-relative path")
        if flow in (source_change_paths or []):
            raise TaskContractError("hmz_flow must not be a writable source path")
    elif not re.fullmatch(r"[a-z][a-z0-9_]*", flow):
        raise TaskContractError("hmz_flow must be a builtin flow name or a .py path")
    policy: dict = {"hmz_flow": flow}
    if front_matter.get("hmz_agents", "").strip():
        policy["hmz_agents"] = _agent_bindings("hmz_agents", front_matter["hmz_agents"])
    elif flow.endswith(".py"):
        raise TaskContractError("a package hmz_flow must bind its roles with hmz_agents")
    if "hmz_max_cost" in front_matter:
        try:
            cost = float(front_matter["hmz_max_cost"].strip())
        except ValueError as exc:
            raise TaskContractError("hmz_max_cost must be a positive number") from exc
        if not 0 < cost < float("inf"):
            raise TaskContractError("hmz_max_cost must be a positive number")
        policy["hmz_max_cost"] = cost
    if front_matter.get("hmz_protect", "").strip():
        paths = [part.strip() for part in front_matter["hmz_protect"].split(",")]
        if any(not part or not PurePosixPath(part).is_absolute() or ".." in PurePosixPath(part).parts
               for part in paths):
            raise TaskContractError("hmz_protect takes absolute file paths")
        policy["hmz_protect"] = paths
    return policy


def _parse_source_change_paths(value: str) -> list[str]:
    """Parse a scalar CSV of exact repository-relative POSIX paths."""

    if not value.strip():
        return []
    paths: list[str] = []
    for raw_path in value.split(","):
        path = raw_path.strip()
        if not path:
            raise TaskContractError("source_change_paths contains an empty entry")
        if "\\" in path or any(character in path for character in "*?[]"):
            raise TaskContractError(
                "source_change_paths accepts exact POSIX paths only; "
                f"globs/backslashes are forbidden: {path!r}"
            )
        parsed = PurePosixPath(path)
        if parsed.is_absolute() or ".." in parsed.parts or "." in parsed.parts:
            raise TaskContractError(
                f"source_change_paths must be normalized repository-relative paths: {path!r}"
            )
        normalized = parsed.as_posix()
        if normalized != path or not parsed.parts:
            raise TaskContractError(
                f"source_change_paths path is not normalized: {path!r}"
            )
        if path in paths:
            raise TaskContractError(f"duplicate source_change_paths entry: {path!r}")
        paths.append(path)
    return paths


def _parse_contract_path(value: str, field: str) -> str:
    paths = _parse_source_change_paths(value)
    if len(paths) != 1:
        raise TaskContractError(f"{field} must be one exact repository-relative path")
    if not paths[0].endswith(".json"):
        raise TaskContractError(f"{field} must name a JSON file")
    return paths[0]


def _resolve_change_intent(
    front_matter: dict[str, str],
    *,
    version: int,
) -> tuple[str | None, list[str], str | None]:
    """Validate the v2 mutation declaration without granting a guard bypass."""

    if version < 2:
        if "task_intent" in front_matter:
            raise TaskContractError("task_intent requires task_contract_version >= 2")
        return None, [], None

    change_class = front_matter.get("change_class", "").strip().lower()
    integration_policy = (
        front_matter.get("integration_policy", "").strip().lower()
    )
    paths = _parse_source_change_paths(
        front_matter.get("source_change_paths", "")
    )
    if change_class not in _CHANGE_CLASSES:
        raise TaskContractError(
            "change_class must be one of "
            f"{sorted(_CHANGE_CLASSES)}, got {change_class!r}"
        )
    if integration_policy not in _INTEGRATION_POLICIES:
        raise TaskContractError(
            "integration_policy must be one of "
            f"{sorted(_INTEGRATION_POLICIES)}, got {integration_policy!r}"
        )

    intent = front_matter.get("task_intent", "evaluation").strip().lower()
    if intent not in {"exploration", "evaluation", "final_qualification"}:
        raise TaskContractError("task_intent must be exploration, evaluation, or final_qualification")
    if intent == "exploration" and integration_policy != "archive_only":
        raise TaskContractError("exploration requires integration_policy=archive_only")
    if intent == "final_qualification":
        raise TaskContractError("final_qualification is not supported by this task protocol; use target delivery qualification")

    protected = [path for path in paths if is_whole_file_protected(path)]
    if change_class == "candidate":
        if not paths:
            raise TaskContractError(
                "change_class=candidate requires at least one source_change_paths entry"
            )
        if protected:
            raise TaskContractError(
                "candidate task declares protected infrastructure paths: "
                + ", ".join(protected)
            )
        if integration_policy == "owner_review":
            raise TaskContractError(
                "candidate task cannot use integration_policy=owner_review"
            )
    elif change_class == "measurement":
        if paths:
            raise TaskContractError(
                "change_class=measurement is read-only and requires empty "
                "source_change_paths"
            )
        if integration_policy not in {"archive_only", "external_commit"}:
            raise TaskContractError(
                "change_class=measurement requires integration_policy=archive_only or external_commit"
            )
    else:
        if integration_policy != "owner_review":
            raise TaskContractError(
                "change_class=protected_infrastructure requires "
                "integration_policy=owner_review"
            )
        if not protected:
            raise TaskContractError(
                "protected_infrastructure task must declare at least one "
                "whole-file protected source path"
            )
    return change_class, paths, integration_policy


def parse_recipe_ids(value: str) -> list[str]:
    """Parse the campaign's comma-separated recipe consultation contract."""
    if value.strip().lower() in {"none", "n/a", "-"}:
        return []
    ids = [item.strip() for item in value.split(",") if item.strip()]
    duplicates = sorted({item for item in ids if ids.count(item) > 1})
    if duplicates:
        raise TaskContractError(
            "recipe_ids contains duplicates: " + ", ".join(duplicates)
        )
    invalid = [item for item in ids if not _RECIPE_ID_RE.fullmatch(item)]
    if invalid:
        raise TaskContractError(
            "invalid recipe id(s): " + ", ".join(sorted(invalid))
        )
    return ids


def validate_recipe_ids(value: str, repo_root: str | Path) -> list[str]:
    """Require every declared recipe to exist and be present in INDEX.md."""
    ids = parse_recipe_ids(value)
    root = Path(repo_root).resolve()
    index_path = root / "recipes" / "INDEX.md"
    if not index_path.is_file():
        raise TaskContractError(f"recipe index does not exist: {index_path}")
    index = index_path.read_text(errors="replace")
    missing_files = [
        recipe_id
        for recipe_id in ids
        if not (root / "recipes" / f"{recipe_id}.md").is_file()
    ]
    if missing_files:
        raise TaskContractError(
            "recipe_ids references missing files: " + ", ".join(missing_files)
        )
    missing_index = [
        recipe_id
        for recipe_id in ids
        if f"[{recipe_id}]({recipe_id}.md)" not in index
    ]
    if missing_index:
        raise TaskContractError(
            "recipe_ids not present in recipes/INDEX.md: "
            + ", ".join(missing_index)
        )
    return ids


def parse_ecosystem_candidate_ids(value: str) -> list[str]:
    """Parse a task's explicit selection from the admitted intake candidates."""
    if value.strip().lower() in {"none", "n/a", "-"}:
        return []
    ids = [item.strip() for item in value.split(",") if item.strip()]
    duplicates = sorted({item for item in ids if ids.count(item) > 1})
    if duplicates:
        raise TaskContractError(
            "ecosystem_candidate_ids contains duplicates: " + ", ".join(duplicates)
        )
    invalid = [item for item in ids if not _ECOSYSTEM_ID_RE.fullmatch(item)]
    if invalid:
        raise TaskContractError(
            "invalid ecosystem candidate id(s): " + ", ".join(sorted(invalid))
        )
    return ids


def _markdown_field(text: str, *names: str) -> str:
    alternatives = "|".join(re.escape(name) for name in names)
    match = re.search(
        rf"(?im)^\s*-\s*(?:\*\*)?(?:{alternatives})(?:\*\*)?\s*:\s*(.+?)\s*$",
        text,
    )
    return match.group(1).strip() if match else ""


def _legacy_l1_command(text: str) -> str:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        match = re.match(r"^(\s*)l1_command:\s*\|\s*$", line)
        if not match:
            continue
        base_indent = len(match.group(1))
        physical: list[str] = []
        for candidate in lines[index + 1 :]:
            if not candidate.strip():
                break
            indent = len(candidate) - len(candidate.lstrip())
            if indent <= base_indent:
                break
            physical.append(candidate.strip())

        logical: list[str] = []
        current = ""
        for candidate in physical:
            if candidate.endswith("\\"):
                current += candidate[:-1].rstrip() + " "
                continue
            logical.append((current + candidate).strip())
            current = ""
        if current:
            logical.append(current.strip())
        return "\n".join(logical)
    match = re.search(r"(?m)^\s*(scripts/tip_board\.sh[^\n]*)$", text)
    return match.group(1).strip() if match else ""


def _legacy_scalar(text: str, name: str) -> str:
    match = re.search(rf"(?im)^\s*{re.escape(name)}:\s*(.+?)\s*$", text)
    if not match:
        return ""
    value = _strip_inline_comment(match.group(1).strip())
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        value = value[1:-1]
    return value


def _parse_positive_int(value: str, field: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise TaskContractError(f"{field} must be an integer, got {value!r}") from exc
    if parsed < 1:
        raise TaskContractError(f"{field} must be >=1, got {parsed}")
    return parsed


def _command_argv(command: str, field: str) -> list[str]:
    if not command.strip():
        return []
    if "\n" in command or "\r" in command:
        raise TaskContractError(f"{field} must be one shell-command line")
    try:
        argv = shlex.split(command, comments=True)
    except ValueError as exc:
        raise TaskContractError(f"{field} is not shell-parseable: {exc}") from exc
    if not argv:
        raise TaskContractError(f"{field} must not be empty")
    return argv


def _split_command_environment(
    argv: list[str],
    field: str,
) -> tuple[list[str], dict[str, str]]:
    if not argv:
        return [], {}
    index = 1 if argv[0] == "env" else 0
    environment: dict[str, str] = {}
    while index < len(argv):
        match = _ENV_ASSIGNMENT_RE.fullmatch(argv[index])
        if not match:
            break
        environment[match.group(1)] = match.group(2)
        index += 1
    command_argv = argv[index:]
    if environment and not command_argv:
        raise TaskContractError(f"{field} sets environment but has no executable")
    return command_argv, environment


def _validate_gate_argv(
    argv: list[str],
    module: str,
    precision: str,
    fp8_baseline_attr: str,
) -> None:
    """Require a direct Python module invocation for the trusted gate.

    The verifier executes this argv without a shell.  Keeping the executable
    shape narrow prevents a task from smuggling a wrapper/interpreter into the
    acceptance slot while still allowing workload arguments after the module.
    """
    try:
        validate_invocation(
            module,
            argv,
            precision=precision,
            fp8_baseline_attr=fp8_baseline_attr,
        )
    except ValueError as exc:
        raise TaskContractError(str(exc)) from exc


def _resolve_gate(
    front_matter: dict[str, str],
    text: str,
    *,
    strict_v1: bool,
    warnings: list[str],
) -> tuple[str, str, str, GateCapability]:
    module = front_matter.get("gate_module", "").strip()
    if not module:
        mentioned = set(
            re.findall(
                r"python(?:3)?\s+-m\s+(enginetailor\.gate(?:_[A-Za-z0-9_]+)?)",
                text,
            )
        )
        if len(mentioned) > 1:
            raise TaskContractError(
                f"ambiguous gate modules in task: {', '.join(sorted(mentioned))}; "
                "declare gate_module"
            )
        module = next(iter(mentioned), "enginetailor.models.qwen3.gate")
        warnings.append(f"gate_module inferred as {module}; declare it in front matter")

    precision = front_matter.get("precision", "").strip().lower()
    precision_explicit = bool(precision)
    if not precision:
        precision = (
            "fp8"
            if re.search(r"(?:ENGINETAILOR_PREFILL_GEMM=|--dtype\s+)fp8\b", text)
            else "bf16"
        )
        warnings.append(f"precision inferred as {precision}; declare it in front matter")

    attr = front_matter.get("fp8_baseline_attr", "").strip()
    if module not in GATES and not _MODULE_RE.fullmatch(module):
        raise TaskContractError(f"invalid gate_module {module!r}")
    if precision not in _PRECISIONS:
        raise TaskContractError(
            f"invalid precision {precision!r}; expected one of {sorted(_PRECISIONS)}"
        )
    if attr and not _ATTR_RE.fullmatch(attr):
        raise TaskContractError(f"invalid fp8_baseline_attr {attr!r}")
    try:
        registered = capability(module)
    except ValueError as exc:
        if strict_v1:
            raise TaskContractError(str(exc)) from exc
        registered = GateCapability(
            precisions=frozenset({precision}),
            allowed_flags=frozenset({"--strict"}),
        )
    if strict_v1 and precision in {"bf16", "fp16"} and attr:
        raise TaskContractError(
            f"precision={precision} must leave fp8_baseline_attr blank"
        )
    if precision == "fp8" and not attr:
        message = "precision=fp8 requires fp8_baseline_attr for the dual gate"
        if strict_v1 or precision_explicit:
            raise TaskContractError(message)
        warnings.append(message)
    if precision not in registered.precisions:
        raise TaskContractError(
            f"{module} does not support precision={precision!r} as an "
            "acceptance authority"
        )
    if registered.precision_policy == "same_quant" and attr:
        raise TaskContractError(
            f"precision={precision} must leave fp8_baseline_attr blank"
        )
    return module, precision, attr, registered


def compile_task_contract(
    task_path: str | Path,
    *,
    strict: bool = False,
    repo_root: str | Path | None = None,
    gate_source_commit: str | None = None,
) -> dict[str, Any]:
    """Validate and compile *task_path* into a stable JSON-compatible mapping."""
    from enginetailor.quantization import load_quality_contract, load_quant_artifact
    from orchestrate.optimization_intake import OptimizationIntakeError, load_intake

    path = Path(task_path).expanduser().resolve()
    if not path.is_file():
        raise TaskContractError(f"task file does not exist: {path}")

    raw = path.read_bytes()
    text = raw.decode(errors="replace")
    front_matter = parse_front_matter(text)
    warnings: list[str] = []

    raw_version = front_matter.get("task_contract_version", "").strip()
    if raw_version:
        try:
            version = int(raw_version)
        except ValueError as exc:
            raise TaskContractError(
                f"task_contract_version must be an integer, got {raw_version!r}"
            ) from exc
        if version not in SUPPORTED_CONTRACT_VERSIONS:
            raise TaskContractError(
                "unsupported task_contract_version "
                f"{version}; expected one of {sorted(SUPPORTED_CONTRACT_VERSIONS)}"
            )
        mode = f"v{version}"
    else:
        if strict:
            raise TaskContractError(
                "missing task_contract_version: 1, 2, or 3 "
                "(strict mode rejects legacy tasks)"
            )
        version = 0
        mode = "legacy"
        warnings.append(
            "legacy prose task: add task_contract_version: 2 and exact "
            "target/benchmark/change-intent fields"
        )
        # A Stage-1 bring-up must use the legacy contract (its gate cannot be
        # registered before the family exists), and legacy mode does not carry
        # the v2 change-intent block. Declaring protected_infrastructure /
        # owner_review here therefore buys nothing machine-enforced -- it stays
        # prose the worker may or may not honour. Say so instead of dropping it
        # silently, which is how the Oasis bring-up shipped an owner_review
        # claim that nothing checked.
        dropped = [
            key
            for key in ("change_class", "integration_policy", "source_change_paths")
            if front_matter.get(key, "").strip()
        ]
        if dropped:
            warnings.append(
                "legacy mode does NOT enforce " + ", ".join(dropped) + ": these "
                "are v2 change-intent fields and are dropped from the compiled "
                "contract. They remain prose for the worker; the owner, not the "
                "machinery, is the integration authority for this task"
            )

    placeholders = sorted(set(_PLACEHOLDER_RE.findall(text)))
    if placeholders:
        preview = ", ".join(placeholders[:5])
        extra = f" (+{len(placeholders) - 5} more)" if len(placeholders) > 5 else ""
        raise TaskContractError(f"task contains unfilled placeholders: {preview}{extra}")

    if version >= 1:
        required = (
            _V1_REQUIRED
            + (_V2_REQUIRED if version >= 2 else ())
            + (_V3_REQUIRED if version >= 3 else ())
        )
        missing = [key for key in required if key not in front_matter]
        missing += [
            key
            for key in required
            if key != "source_change_paths"
            and not front_matter.get(key, "").strip()
            and key not in missing
        ]
        if missing:
            raise TaskContractError(
                f"v{version} task contract missing front-matter fields: "
                + ", ".join(missing)
            )

    change_class, source_change_paths, integration_policy = _resolve_change_intent(
        front_matter,
        version=version,
    )

    worker_wall_minutes = None
    if "worker_wall_minutes" in front_matter:
        raw_minutes = front_matter["worker_wall_minutes"].strip()
        if version < 2 or not re.fullmatch(r"[1-9][0-9]*", raw_minutes):
            raise TaskContractError("worker_wall_minutes requires v2+ and a positive integer")
        try:
            worker_wall_minutes = int(raw_minutes)
        except ValueError as exc:
            raise TaskContractError("invalid worker_wall_minutes integer") from exc

    worker_executor = None
    if "worker_executor" in front_matter:
        worker_executor = front_matter["worker_executor"].strip()
        if version < 2 or worker_executor not in {"spawn", "hiker", "hmz", "hmz_ralph_loop", "hmz_flame_chase"}:
            raise TaskContractError("worker_executor requires v2+ and spawn, hiker, hmz, hmz_ralph_loop, or hmz_flame_chase")
    hiker_policy = _resolve_hiker_policy(front_matter, worker_executor)
    hmz_policy = _resolve_hmz_policy(front_matter, worker_executor, source_change_paths)

    module, precision, fp8_attr, gate_capability = _resolve_gate(
        front_matter,
        text,
        strict_v1=version >= 1,
        warnings=warnings,
    )

    model = front_matter.get("model", "").strip() or _markdown_field(text, "Model")
    hardware = front_matter.get("hardware", "").strip() or _markdown_field(text, "Hardware")
    workload = front_matter.get("workload", "").strip() or _markdown_field(text, "Workload")
    accelerator_count_value = front_matter.get("accelerator_count", "").strip()
    accelerator_count = _parse_positive_int(
        accelerator_count_value or "1",
        "accelerator_count",
    )
    primary_metric = (
        front_matter.get("primary_metric", "").strip()
        or _legacy_scalar(text, "primary_metric")
        or _markdown_field(text, "Success metric", "Primary metric", "Metric")
    )
    direction = (
        front_matter.get("metric_direction", "").strip()
        or _legacy_scalar(text, "metric_direction")
    ).lower()
    benchmark_command = (
        front_matter.get("benchmark_command", "").strip() or _legacy_l1_command(text)
    )
    guardrail_command = front_matter.get("guardrail_command", "").strip()
    gate_command = front_matter.get("gate_command", "").strip()

    if version >= 1 and direction not in _DIRECTIONS:
        raise TaskContractError(
            f"metric_direction must be one of {sorted(_DIRECTIONS)}, got {direction!r}"
        )
    if mode == "legacy" and not direction:
        warnings.append("metric_direction is unknown; declare lower or higher")

    repeats_value = front_matter.get("benchmark_repeats", "").strip()
    if version >= 1:
        repeats = _parse_positive_int(repeats_value, "benchmark_repeats")
    elif repeats_value:
        repeats = _parse_positive_int(repeats_value, "benchmark_repeats")
    else:
        match = re.search(r"(?im)^\s*repeats:\s*(\d+)", text)
        repeats = int(match.group(1)) if match else None
        if repeats is None:
            warnings.append("benchmark_repeats is unknown")

    if mode == "legacy" and "\n" in benchmark_command:
        benchmark_argv = []
        warnings.append(
            "legacy l1_command contains multiple commands; migrate to one benchmark wrapper"
        )
    else:
        benchmark_argv = _command_argv(benchmark_command, "benchmark_command")
    benchmark_argv, benchmark_environment = _split_command_environment(
        benchmark_argv,
        "benchmark_command",
    )
    guardrail_argv, guardrail_environment = _split_command_environment(
        _command_argv(guardrail_command, "guardrail_command"),
        "guardrail_command",
    )
    gate_command_argv, gate_command_environment = _split_command_environment(
        _command_argv(gate_command, "gate_command"),
        "gate_command",
    )
    if mode == "legacy" and not benchmark_command:
        warnings.append("exact benchmark_command could not be inferred")

    if version >= 1:
        win_bar = front_matter["win_bar"].strip()
        if not has_explicit_acceptance_rule(win_bar):
            raise TaskContractError(
                "win_bar must state an explicit acceptance rule (for example "
                "a stable paired positive-gain anchor or a numeric/external SLA); "
                ">=5% is optional"
            )
    else:
        win_bar = front_matter.get("win_bar", "").strip()

    if repo_root:
        root = Path(repo_root).resolve()
    else:
        root = next(
            (
                parent
                for parent in path.parents
                if (parent / "enginetailor").is_dir() and (parent / "orchestrate").is_dir()
            ),
            path.parent,
        )

    measurement_plan = None
    if "measurement_plan" in front_matter:
        if version < 2:
            raise TaskContractError("measurement_plan requires a v2/v3 task")
        from orchestrate.measurement_plan import compile_plan
        try:
            measurement_plan = compile_plan(Path(front_matter["measurement_plan"].strip()), root=root)
        except (OSError, ValueError, TypeError) as exc:
            raise TaskContractError(f"invalid measurement_plan: {exc}") from exc

    declared_ecosystem_fields = [
        key for key in _ECOSYSTEM_BINDING_FIELDS if key in front_matter
    ]
    optimization_intake_contract: dict[str, Any] | None = None
    ecosystem_policy_version = 0
    if declared_ecosystem_fields:
        missing_ecosystem = [
            key
            for key in _ECOSYSTEM_BINDING_FIELDS
            if key not in front_matter or not front_matter.get(key, "").strip()
        ]
        if missing_ecosystem:
            raise TaskContractError(
                "optimization-intake binding is all-or-nothing; missing: "
                + ", ".join(missing_ecosystem)
            )
        try:
            ecosystem_policy_version = int(
                front_matter["ecosystem_policy_version"].strip()
            )
        except ValueError as exc:
            raise TaskContractError(
                "ecosystem_policy_version must be an integer"
            ) from exc
        if ecosystem_policy_version != 1:
            raise TaskContractError(
                "a declared optimization-intake binding requires "
                "ecosystem_policy_version: 1"
            )
        intake_name = _parse_contract_path(
            front_matter["optimization_intake_path"],
            "optimization_intake_path",
        )
        intake_digest = front_matter["optimization_intake_sha256"].strip()
        if not _HEX64_RE.fullmatch(intake_digest):
            raise TaskContractError(
                "optimization_intake_sha256 must be lowercase 64-hex"
            )
        intake_path = root / intake_name
        if not intake_path.is_file():
            raise TaskContractError(
                f"optimization_intake_path does not exist: {intake_path}"
            )
        try:
            intake = load_intake(intake_path, expected_sha256=intake_digest)
        except (OSError, OptimizationIntakeError) as exc:
            raise TaskContractError(str(exc)) from exc
        selected_ids = parse_ecosystem_candidate_ids(
            front_matter["ecosystem_candidate_ids"]
        )
        unknown = sorted(set(selected_ids) - set(intake.admitted))
        if unknown:
            raise TaskContractError(
                "ecosystem_candidate_ids are not admitted by the pinned intake: "
                + ", ".join(unknown)
            )
        optimization_intake_contract = {
            "path": intake_name,
            "sha256": intake_digest,
            "target": intake.target.to_dict(),
            "reviewed_at": intake.reviewed_at,
            "snapshots": [item.to_dict() for item in intake.snapshots],
            "admitted_candidates": {
                candidate_id: candidate.to_dict()
                for candidate_id, candidate in sorted(intake.admitted.items())
            },
            "selected_candidate_ids": selected_ids,
        }

    declared_lifecycle_fields = [
        key for key in _LIFECYCLE_BINDING_FIELDS if key in front_matter
    ]
    lifecycle_contract: dict[str, Any] | None = None
    if declared_lifecycle_fields:
        missing_lifecycle = [
            key
            for key in _LIFECYCLE_BINDING_FIELDS
            if key not in front_matter or not front_matter.get(key, "").strip()
        ]
        if missing_lifecycle:
            raise TaskContractError(
                "target lifecycle binding is all-or-nothing; missing: "
                + ", ".join(missing_lifecycle)
            )
        try:
            lifecycle_policy_version = int(
                front_matter["lifecycle_policy_version"].strip()
            )
        except ValueError as exc:
            raise TaskContractError(
                "lifecycle_policy_version must be an integer"
            ) from exc
        if lifecycle_policy_version != 1:
            raise TaskContractError(
                "a declared target lifecycle binding requires "
                "lifecycle_policy_version: 1"
            )
        target_id = front_matter["target_id"].strip()
        if not _TARGET_ID_RE.fullmatch(target_id) or ".." in target_id:
            raise TaskContractError(f"invalid target_id {target_id!r}")
        lifecycle_contract = {
            "policy_version": lifecycle_policy_version,
            "target_id": target_id,
        }

    quantization_contract: dict[str, Any] | None = None
    if version >= 3:
        from enginetailor.accelerator import EXECUTION_PLATFORMS

        execution_platform = front_matter["execution_platform"].strip().lower()
        if execution_platform not in EXECUTION_PLATFORMS:
            allowed = ", ".join(sorted(EXECUTION_PLATFORMS))
            raise TaskContractError(f"execution_platform must be one of: {allowed}")
        resource_policy = front_matter["resource_policy"].strip().lower()
        if resource_policy != "hardware-envelope":
            raise TaskContractError(
                "resource_policy must be hardware-envelope; policy haircuts are forbidden"
            )
        execution_oracle = front_matter["execution_oracle"].strip().lower()
        if execution_oracle != "same-quant-reference":
            raise TaskContractError(
                "execution_oracle must be same-quant-reference"
            )
        quality_oracle = front_matter["quality_oracle"].strip().lower()
        if quality_oracle not in {"base-model", "absolute-floor"}:
            raise TaskContractError(
                "quality_oracle must be base-model or absolute-floor"
            )

        artifact_name = _parse_contract_path(
            front_matter["quant_artifact_path"], "quant_artifact_path"
        )
        quality_name = _parse_contract_path(
            front_matter["quality_contract_path"], "quality_contract_path"
        )
        artifact_path = root / artifact_name
        quality_path = root / quality_name
        if not artifact_path.is_file():
            raise TaskContractError(
                f"quant_artifact_path does not exist: {artifact_path}"
            )
        if not quality_path.is_file():
            raise TaskContractError(
                f"quality_contract_path does not exist: {quality_path}"
            )
        try:
            artifact = load_quant_artifact(artifact_path)
            quality = load_quality_contract(quality_path)
        except ValueError as exc:
            raise TaskContractError(str(exc)) from exc
        if quality_oracle == "base-model" and quality.reference is None:
            raise TaskContractError(
                "quality_oracle=base-model requires quality contract reference"
            )
        if quality_oracle == "base-model":
            assert quality.reference is not None
            expected_model = str(
                artifact.source.get("base_model")
                or artifact.source.get("model")
                or ""
            )
            expected_revision = str(
                artifact.source.get("base_revision")
                or artifact.source.get("revision")
                or ""
            )
            observed_model = str(quality.reference.get("model") or "")
            observed_revision = str(quality.reference.get("revision") or "")
            if (observed_model, observed_revision) != (
                expected_model,
                expected_revision,
            ):
                raise TaskContractError(
                    "quality base-model reference does not match the quant "
                    "artifact base model/revision"
                )
        if quality_oracle == "absolute-floor" and quality.profile != "absolute-floor":
            raise TaskContractError(
                "quality_oracle=absolute-floor requires profile=absolute-floor"
            )
        quantization_contract = {
            "artifact": {
                "path": artifact_name,
                "sha256": hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
                "artifact_id": artifact.artifact_id,
                "format": artifact.format,
                "source": dict(artifact.source),
                "method": {
                    "name": artifact.method.name,
                    "training_free": artifact.method.training_free,
                    "uses_gradients": artifact.method.uses_gradients,
                    "optimizer_steps": artifact.method.optimizer_steps,
                    "calibration": dict(artifact.method.calibration),
                    "search": dict(artifact.method.search),
                },
                "quantization": asdict(artifact.quantization),
            },
            "quality": {
                "path": quality_name,
                "sha256": hashlib.sha256(quality_path.read_bytes()).hexdigest(),
                "profile": quality.profile,
                "reference": dict(quality.reference) if quality.reference else None,
                "limits": [asdict(limit) for limit in quality.limits],
                "report_only": list(quality.report_only),
            },
            "execution_platform": execution_platform,
            "resource_policy": resource_policy,
            "execution_oracle": execution_oracle,
            "quality_oracle": quality_oracle,
        }

    # Registry-owned trusted entries compile against controller knowledge.
    # An immutable runtime seed can predate a declared, reviewed recipe. Keep
    # all other repository material bound to root, including the task's intake;
    # never let a worker supply or repair the trusted recipe/index authority.
    gate_root = Path(__file__).resolve().parents[1] if gate_capability.trusted_entry else root
    recipe_ids_value = front_matter.get("recipe_ids", "").strip()
    recipe_ids = (
        validate_recipe_ids(recipe_ids_value, gate_root)
        if recipe_ids_value
        else []
    )
    try:
        direction_policy_version = int(
            front_matter.get("direction_policy_version", "0").strip() or "0"
        )
    except ValueError as exc:
        raise TaskContractError(
            "direction_policy_version must be an integer"
        ) from exc
    if direction_policy_version not in {0, 1}:
        raise TaskContractError(
            "direction_policy_version must be 0 or 1"
        )
    module_path = gate_root / (module.replace(".", "/") + ".py")
    if version >= 1:
        if gate_source_commit is None or gate_capability.trusted_entry:
            # Trusted entries execute from the protected controller, not from
            # an immutable target seed that may predate the reviewed gate.
            if not module_path.is_file():
                raise TaskContractError(f"gate module does not exist: {module_path}")
        else:
            if not re.fullmatch(r"[0-9a-f]{40}", gate_source_commit):
                raise TaskContractError("gate source must be one exact full commit SHA")
            kind = subprocess.run(["git", "cat-file", "-t", gate_source_commit], cwd=root, capture_output=True, text=True)
            if kind.returncode or kind.stdout.strip() != "commit":
                raise TaskContractError("gate source SHA does not name a commit")
            relative = module.replace(".", "/") + ".py"
            tree = subprocess.run(
                ["git", "ls-tree", gate_source_commit, "--", relative],
                cwd=root, capture_output=True, text=True,
            )
            fields = tree.stdout.strip().split()
            if tree.returncode or len(fields) != 4 or fields[0] not in {"100644", "100755"} or fields[1] != "blob" or fields[3] != relative:
                raise TaskContractError(f"gate module is not a regular file at pinned source {gate_source_commit}: {relative}")

    canonical_gate_argv = ["python", "-m", module]
    gate_environment: dict[str, str] = {}
    if precision == "fp8":
        gate_environment["ENGINETAILOR_PREFILL_GEMM"] = "fp8"
        if fp8_attr:
            canonical_gate_argv.append(f"--fp8-baseline-attr={fp8_attr}")

    if version >= 1:
        if module not in gate_command_argv:
            raise TaskContractError(
                f"gate_command must invoke declared gate_module {module!r}"
            )
        if precision == "fp8":
            if gate_command_environment.get("ENGINETAILOR_PREFILL_GEMM") != "fp8":
                raise TaskContractError(
                    "fp8 gate_command must set ENGINETAILOR_PREFILL_GEMM=fp8"
                )
        elif gate_capability.precision_policy == "same_quant" and (
            "ENGINETAILOR_PREFILL_GEMM" in gate_command_environment
        ):
            raise TaskContractError(
                "same_quant gate_command must not set ENGINETAILOR_PREFILL_GEMM"
            )
        elif gate_command_environment.get("ENGINETAILOR_PREFILL_GEMM") == "fp8":
            raise TaskContractError(
                "precision=bf16 gate_command must not set ENGINETAILOR_PREFILL_GEMM=fp8"
            )
        _validate_gate_argv(
            gate_command_argv,
            module,
            precision,
            fp8_attr,
        )

    try:
        source_name = str(path.relative_to(root))
    except ValueError:
        source_name = str(path)

    acceptance_contract: dict[str, Any] = {
        "gate_module": module,
        "precision": precision,
        "fp8_baseline_attr": fp8_attr or None,
        "environment": gate_command_environment or gate_environment,
        "shell_command": gate_command or None,
        "argv": gate_command_argv or canonical_gate_argv,
        "canonical_argv": canonical_gate_argv,
    }
    if module == "enginetailor.models.mlx.gate_agent_text":
        from enginetailor.models.mlx.agent_text_protocol import METRIC, PROTOCOL, TARGET_ID, canonical_hash, round_case_ids
        if front_matter.get("target_id", "").strip() != TARGET_ID:
            raise TaskContractError("text-agent gate requires its separately identified target")
        if primary_metric != METRIC or direction != "lower" or repeats != 6:
            raise TaskContractError("text-agent gate requires its fixed perf8 metric, lower direction and six pairs")
        modes = [arg.split("=", 1)[1] for arg in acceptance_contract["argv"] if arg.startswith("--mode=")]
        if len(modes) != 1 or (change_class == "candidate" and modes != ["gain"]):
            raise TaskContractError("text-agent candidate source requires explicit gain mode")
        if change_class != "candidate" and (change_class != "measurement"
                or integration_policy != "archive_only" or source_change_paths
                or modes[0] not in {"calibrate", "qualify"}):
            raise TaskContractError("text-agent calibration/qualification requires read-only archive-only measurement")
        pins = {"protocol_sha256": canonical_hash(PROTOCOL)}
        def text_evidence_path(name):
            local = root / name
            if local.is_file():
                return local
            # Immutable existing-target task seeds need not carry experiment
            # corpora. The trusted compiler can read its controller's evidence.
            return Path(__file__).resolve().parents[1] / name
        for label, field, suffix in (("manifest", "text_agent_manifest", ""),
                ("reference", "text_agent_reference", "/receipt.json"),
                ("numerical", "text_agent_numerical", "/receipt.json")):
            raw_name = front_matter.get(field + "_path", "").strip()
            parsed = _parse_contract_path(raw_name + suffix, field + "_path")
            name = parsed[:-len(suffix)] if suffix else parsed
            digest_field = field + ("_receipt_sha256" if suffix else "_sha256")
            digest = front_matter.get(digest_field, "").strip()
            bound = text_evidence_path(name + suffix)
            allowed_roots = (root, Path(__file__).resolve().parents[1])
            if (not name.startswith(("campaigns/", "targets/")) or not _HEX64_RE.fullmatch(digest)
                    or not bound.is_file() or bound.is_symlink()
                    or not any(bound.resolve().is_relative_to(parent) for parent in allowed_roots)
                    or hashlib.sha256(bound.read_bytes()).hexdigest() != digest):
                raise TaskContractError(f"{field} requires existing experiment-owned evidence and exact SHA256")
            pins[label] = {"path": name, "sha256": digest}
        review_name = front_matter.get("text_agent_oracle_review_path", "").strip()
        review_sha = front_matter.get("text_agent_oracle_review_sha256", "").strip()
        if review_name or review_sha:
            review_name = _parse_contract_path(review_name, "text_agent_oracle_review_path")
            review_path = text_evidence_path(review_name)
            if (not review_name.startswith("campaigns/") or not _HEX64_RE.fullmatch(review_sha)
                    or not review_path.is_file() or review_path.is_symlink()
                    or not any(review_path.resolve().is_relative_to(parent) for parent in allowed_roots)
                    or hashlib.sha256(review_path.read_bytes()).hexdigest() != review_sha):
                raise TaskContractError("text-agent adapted oracle requires exact reviewed evidence")
            pins["oracle_review"] = {"path": review_name, "sha256": review_sha}
        try:
            materialized = json.loads(text_evidence_path(pins["manifest"]["path"]).read_text())
            full_ids = [row["id"] for row in materialized["rows"]]
            selected_ids = round_case_ids(full_ids)
            bindings = {}
            for label, role, selection, ids in (
                    ("reference", "behavioral_reference", "public", full_ids),
                    ("numerical", "numerical_reference", "pytorch_mps", selected_ids)):
                directory = pins[label]["path"]
                manifest_path = text_evidence_path(directory + "/manifest.json")
                receipt = json.loads(text_evidence_path(directory + "/receipt.json").read_text())
                manifest_bytes = manifest_path.read_bytes()
                binding = json.loads(manifest_bytes)["binding"]
                if (receipt.get("status") != "completed"
                        or receipt["artifacts"]["manifest.json"] != hashlib.sha256(manifest_bytes).hexdigest()
                        or binding["role"] != role or binding["selection"] != selection
                        or binding["case_ids"] != ids
                        or binding["materialized"]["manifest.json"] != pins["manifest"]["sha256"]):
                    raise ValueError("frozen reference role, complete receipt or fixed case scope differs")
                bindings[label] = binding
            pins["round_case_ids"] = selected_ids
            oracle_strategy = bindings["numerical"]["oracle_prefill"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise TaskContractError("text-agent dispatch requires completed public212 originals and fixed numerical32 references") from exc
        if oracle_strategy not in ({"strategy": "full_prompt", "chunk_size": None},
                                   {"strategy": "fixed_chunks", "chunk_size": 512}):
            raise TaskContractError("text-agent numerical oracle strategy is unsupported")
        if oracle_strategy != {"strategy": "full_prompt", "chunk_size": None} and "oracle_review" not in pins:
            raise TaskContractError("adapted text-agent numerical reference requires a pinned oracle review")
        try:
            from enginetailor.models.mlx.gate_agent_text import (
                load_numerical_collection, validate_collector_binding, validate_oracle_approval)
            validate_collector_binding(bindings["reference"], "behavioral_reference")
            validate_collector_binding(bindings["numerical"], "numerical_reference")
            numerical = {"manifest": {"binding": bindings["numerical"]}}
            if "oracle_lifetime" in bindings["numerical"]:
                numerical_path = text_evidence_path(pins["numerical"]["path"] + "/manifest.json").parent
                numerical = load_numerical_collection(numerical_path)
                if any(bindings["reference"][key] != bindings["numerical"][key]
                       for key in ("source", "snapshot", "materialized")):
                    raise ValueError("numerical originals differ from the frozen behavioral experiment")
            if "oracle_review" in pins:
                review_path = text_evidence_path(pins["oracle_review"]["path"])
                evidence_root = root if review_path.is_relative_to(root) else Path(__file__).resolve().parents[1]
                validate_oracle_approval(numerical, {"oracle_review": review_path}, control_root=evidence_root)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise TaskContractError("text-agent dispatch requires the exact reviewed collector proof") from exc
        acceptance_contract["text_agent"] = pins
    if gate_capability.precision_policy == "same_quant":
        acceptance_contract["precision_policy"] = "same_quant"

    contract: dict[str, Any] = {
        "task_contract_version": version,
        "mode": mode,
        "source": source_name,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "target": {
            "model": model or None,
            "hardware": hardware or None,
            "accelerator_count": accelerator_count,
            "workload": workload or None,
        },
        "benchmark": {
            "primary_metric": primary_metric or None,
            "direction": direction or None,
            "shell_command": benchmark_command or None,
            "environment": benchmark_environment,
            "argv": benchmark_argv or None,
            "repeats": repeats,
            "noise_budget": front_matter.get("noise_budget", "").strip() or None,
            "guardrail_shell_command": guardrail_command or None,
            "guardrail_environment": guardrail_environment,
            "guardrail_argv": guardrail_argv or None,
        },
        "acceptance": acceptance_contract,
        "policy": {
            "win_bar": win_bar or None,
            "headroom_citation": front_matter.get("headroom_citation", "").strip() or None,
            "budget_limit": front_matter.get("budget_limit", "").strip() or None,
            "change_class": change_class,
            "source_change_paths": source_change_paths,
            "integration_policy": integration_policy,
            **({"task_intent": front_matter["task_intent"].strip().lower()} if "task_intent" in front_matter else {}),
            "floor_item": front_matter.get("floor_item", "").strip() or None,
            "recipe_ids": recipe_ids,
            "direction_id": front_matter.get("direction_id", "").strip() or None,
        },
        "campaign": {
            key: front_matter.get(key, "").strip() or None
            for key in (
                "campaign_phase",
                "campaign_cell_status",
                "backlog_id",
                "backlog_status",
                "cell",
                "metric_level",
            )
        },
        "warnings": warnings,
    }
    if quantization_contract is not None:
        contract["quantization"] = quantization_contract
    if worker_wall_minutes is not None:
        contract["policy"]["worker_wall_minutes"] = worker_wall_minutes
    if worker_executor is not None:
        contract["policy"]["worker_executor"] = worker_executor
    contract["policy"].update(hiker_policy)
    contract["policy"].update(hmz_policy)
    if measurement_plan is not None:
        contract["policy"]["measurement_queue"] = measurement_plan
    if optimization_intake_contract is not None:
        contract["optimization_intake"] = optimization_intake_contract
    if lifecycle_contract is not None:
        contract["lifecycle"] = lifecycle_contract
    if "direction_policy_version" in front_matter:
        contract["policy"]["direction_policy_version"] = direction_policy_version
    if "ecosystem_policy_version" in front_matter:
        contract["policy"]["ecosystem_policy_version"] = ecosystem_policy_version
    return contract


def verify_compiled_contract(
    task_path: str | Path,
    compiled_path: str | Path,
    *,
    repo_root: str | Path | None = None,
    gate_source_commit: str | None = None,
) -> dict[str, Any]:
    """Ensure a compiled brief still matches TASK.md byte-for-byte and semantically."""
    compiled = Path(compiled_path)
    if not compiled.is_file():
        raise TaskContractError(f"compiled contract does not exist: {compiled}")
    try:
        stored = json.loads(compiled.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise TaskContractError(f"cannot read compiled contract {compiled}: {exc}") from exc
    if not isinstance(stored, dict):
        raise TaskContractError("compiled contract must be a JSON object")

    current = compile_task_contract(task_path, repo_root=repo_root, gate_source_commit=gate_source_commit)
    stored_comparable = dict(stored)
    current_comparable = dict(current)
    # The source task is copied from the orchestrator into the worktree, so its
    # absolute path changes while its bytes and every executable field must not.
    stored_comparable.pop("source", None)
    current_comparable.pop("source", None)
    if stored_comparable != current_comparable:
        if stored.get("source_sha256") != current.get("source_sha256"):
            raise TaskContractError("TASK.md changed after dispatch (source hash mismatch)")
        raise TaskContractError(
            ".task-contract.json is stale or changed; re-dispatch from the source task"
        )
    return current


def _summary(contract: dict[str, Any]) -> str:
    target = contract["target"]
    benchmark = contract["benchmark"]
    identity = target["model"] or "unknown-model"
    metric = benchmark["primary_metric"] or "unknown-metric"
    direction = benchmark["direction"] or "unknown-direction"
    return (
        f"task contract: PASS ({contract['mode']}) "
        f"model={identity!r} metric={metric!r} direction={direction}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate TASK.md and compile its agent-readable contract."
    )
    parser.add_argument("task", type=Path)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="reject legacy tasks without task_contract_version: 1, 2, or 3",
    )
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--gate-source-commit", help="check registered gate existence in the exact task-base commit")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument(
        "--check-compiled",
        type=Path,
        help="verify an existing compiled JSON brief matches TASK.md",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="print the compiled contract to stdout",
    )
    args = parser.parse_args(argv)

    try:
        contract = compile_task_contract(
            args.task,
            strict=args.strict,
            repo_root=args.repo_root,
            gate_source_commit=args.gate_source_commit,
        )
        if args.check_compiled:
            contract = verify_compiled_contract(
                args.task,
                args.check_compiled,
                repo_root=args.repo_root,
                gate_source_commit=args.gate_source_commit,
            )
    except TaskContractError as exc:
        print(f"task contract: FAIL — {exc}", file=sys.stderr)
        return 1

    rendered = json.dumps(contract, indent=2, sort_keys=True) + "\n"
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered)
    if args.print_json:
        print(rendered, end="")
    else:
        print(_summary(contract))
        for warning in contract["warnings"]:
            print(f"task contract: WARN — {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
