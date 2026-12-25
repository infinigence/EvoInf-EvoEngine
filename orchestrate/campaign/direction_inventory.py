"""Snapshot and classify the historical recipe memory for one campaign.

The inventory is deliberately separate from ``memory_hook``.  Hooks are
advisory context; this module provides the deterministic accounting surface
that prevents a manager from silently omitting target-relevant experience.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from . import state as _state

_INDEX_ROW = re.compile(
    r"^\|\s*\[([A-Za-z0-9][A-Za-z0-9._-]*)\]\(([^)]+\.md)\)\s*\|"
)


def indexed_recipes(repo_root: Path | None = None) -> dict[str, dict[str, str]]:
    """Return the current recipes/INDEX.md entries keyed by stable recipe id."""
    root = (repo_root or _state.REPO).resolve()
    index = root / "recipes" / "INDEX.md"
    if not index.is_file():
        return {}
    entries: dict[str, dict[str, str]] = {}
    for raw in index.read_text(errors="replace").splitlines():
        match = _INDEX_ROW.match(raw)
        if not match:
            continue
        recipe_id, filename = match.groups()
        source = Path("recipes") / filename
        source_path = root / source
        source_sha = (
            hashlib.sha256(source_path.read_bytes()).hexdigest()
            if source_path.is_file()
            else ""
        )
        entries[recipe_id] = {
            "source_path": str(source),
            "source_sha256": source_sha,
        }
    return entries


def _snapshot_sha256(entries: dict[str, dict[str, str]]) -> str:
    raw = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def sync(st: _state.CampaignState, repo_root: Path | None = None) -> dict[str, Any]:
    """Refresh the memory snapshot without erasing prior classifications."""
    indexed = indexed_recipes(repo_root)
    previous = st.memory_inventory
    inventory: dict[str, Any] = {}
    added = []
    changed = []
    for recipe_id, source in indexed.items():
        old = previous.get(recipe_id, {})
        record = {
            "status": old.get("status", "unassessed"),
            "reason_code": old.get("reason_code"),
            "reason": old.get("reason"),
            "direction_id": old.get("direction_id"),
            "subsumed_by": old.get("subsumed_by"),
            "evidence_paths": list(old.get("evidence_paths", [])),
            "source_path": source["source_path"],
            "source_sha256": source["source_sha256"],
            "updated_utc": old.get("updated_utc") or _state.utcnow(),
        }
        inventory[recipe_id] = record
        if not old:
            added.append(recipe_id)
        elif old.get("source_sha256") != source["source_sha256"]:
            # A changed recipe must be reassessed against the target.
            record.update(
                status="unassessed",
                reason_code=None,
                reason="recipe changed since the prior campaign snapshot",
                direction_id=None,
                subsumed_by=None,
                evidence_paths=[],
                updated_utc=_state.utcnow(),
            )
            changed.append(recipe_id)

    removed = sorted(set(previous) - set(indexed))
    for recipe_id in removed:
        old = previous[recipe_id]
        if old.get("source_missing"):
            inventory[recipe_id] = old
            continue
        inventory[recipe_id] = {
            **old,
            "status": "unassessed",
            "reason_code": None,
            "reason": "recipe disappeared from the current index; reassess explicitly",
            "direction_id": None,
            "subsumed_by": None,
            "evidence_paths": [],
            "source_missing": True,
            "updated_utc": _state.utcnow(),
        }
    st.memory_inventory = inventory
    new_snapshot = _snapshot_sha256(indexed)
    material_changed = (
        new_snapshot != st.memory_snapshot_sha256
        or inventory != previous
    )
    st.memory_snapshot_sha256 = new_snapshot
    if material_changed:
        st.invalidate_frontier()
    return {
        "total": len(inventory),
        "added": sorted(added),
        "changed": sorted(changed),
        "removed": removed,
        "snapshot_sha256": new_snapshot,
    }


_FRONTMATTER_KV = re.compile(r"^([A-Za-z0-9_-]+):\s*(.*)$")

_CUDA_BACKEND_RE = re.compile(
    r"(?<![a-z0-9])(?:cuda|sm90|sm100|sm103|h[128]00|a100|rtx\s*\d{4}|"
    r"sm_\d{2,3}|blackwell|hopper|orin|thor|jetson|triton|flashinfer|"
    r"deepgemm|cutlass|cublas|cubin|nvcc|nsys|ncu|sgl-kernel|sglang|vllm|pdl)(?![a-z0-9])",
    re.IGNORECASE,
)
_METAL_BACKEND_RE = re.compile(
    r"(?<![a-z0-9])(?:metal|mlx|msl|apple\s*silicon|applegpu|m[1-5]\s*(?:pro|max|ultra)?|"
    r"core\s*ml|coreml|ane|xctrace|simdgroup|threadgroup|mpsgraph|omlx)(?![a-z0-9])",
    re.IGNORECASE,
)
_MODALITY_PATTERNS = {
    "diffusion": re.compile(
        r"(?<![a-z0-9])(?:diffusion|video\s+dit|dit|vae|h3\.c|minimax-h3|denoise|fl2va|image\s+gen)(?![a-z0-9])",
        re.IGNORECASE,
    ),
    "vla": re.compile(
        r"(?<![a-z0-9])(?:vla|pi0\.?5|wall-?oss|walloss|action\s+chunk|robotics|openpi)(?![a-z0-9])",
        re.IGNORECASE,
    ),
    "audio": re.compile(
        r"(?<![a-z0-9])(?:tts|asr|speech|vocoder|qwen3-tts|qwen3-asr|whisper|audio-only)(?![a-z0-9])",
        re.IGNORECASE,
    ),
    "llm": re.compile(
        r"(?<![a-z0-9])(?:autoregressive|llm|prefill|decode|kv[\s-]*cache|mtp|speculative|lm_head|token-identical)(?![a-z0-9])",
        re.IGNORECASE,
    ),
}


def extract_recipe_metadata(path: Path) -> dict[str, Any]:
    """Parse optional YAML frontmatter and detect explicit backend/modality locks."""
    meta: dict[str, str] = {}
    if not path.is_file():
        return {"fields": meta, "backends": [], "modalities": [], "is_general_method": False}
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if lines and lines[0].strip() == "---":
        for line in lines[1:]:
            if line.strip() == "---":
                break
            m = _FRONTMATTER_KV.match(line)
            if m:
                meta[m.group(1).strip().lower()] = m.group(2).strip()

    op_val = meta.get("op", "").lower()
    is_general = op_val.startswith("campaign.") or op_val in {"methodology", "measurement"}
    hw_blob = " ".join(
        meta.get(k, "") for k in ("backend", "hardware", "preconditions", "id")
    )
    if not hw_blob.strip():
        hw_blob = path.stem + " " + " ".join(lines[:30])

    backends: list[str] = []
    explicit_backend = meta.get("backend", "").strip().lower()
    if explicit_backend in {"cuda", "metal", "gcu"}:
        backends = [explicit_backend]
    else:
        has_cuda = bool(_CUDA_BACKEND_RE.search(hw_blob))
        has_metal = bool(_METAL_BACKEND_RE.search(hw_blob))
        if has_cuda:
            backends.append("cuda")
        if has_metal:
            backends.append("metal")

    scope_blob = " ".join(meta.get(k, "") for k in ("modality", "model-scope", "regime"))
    scope_lower = meta.get("model-scope", "").strip().lower()
    modalities: list[str] = []
    explicit_mod = meta.get("modality", "").strip().lower()
    if explicit_mod in _MODALITY_PATTERNS:
        modalities = [explicit_mod]
    elif scope_lower not in {"any", "all", "*"} and scope_blob.strip():
        for mod, rx in _MODALITY_PATTERNS.items():
            if rx.search(scope_blob):
                modalities.append(mod)

    return {
        "fields": meta,
        "backends": sorted(backends),
        "modalities": sorted(modalities),
        "is_general_method": is_general,
    }


_SERVING_RELEVANT_PATTERN = re.compile(
    r"\b(apxinf|serving|migration|port|prefix.?cache|ring.?kv|continuous.?batch|"
    r"ragged.?batch|sampling|gumbel|top.?p|top.?k|parity|bit.?exact|reduction.?order|"
    r"compile.?boundar|foreign.?provider|swap|phys_footprint|long.?context|"
    r"certified.?quant|exact.?fusion|row.?local|ablation|tpot|ttft)\b",
    re.I,
)


def triage_unassessed(
    st: _state.CampaignState,
    *,
    backend: str,
    modality: str | None = None,
    profile: str | None = None,
    dry_run: bool = False,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Conservatively pre-classify unambiguously target-mismatched unassessed recipes.

    Only recipes whose frontmatter/hardware lock belongs exclusively to another
    backend or another modality are marked ``not_applicable (TARGET_MISMATCH)``.
    When ``profile == 'serving'`` (or auto-detected from a Stage-8 serving
    campaign), kernel-search recipes that carry no migration,
    parity, serving, or memory/fusion relevance are also pre-closed as
    ``not_applicable (DEFERRED_OUT_OF_SCOPE)`` so Stage-8 startup does not spend
    manager budget triaging internal kernel-search history.
    """
    target_backend = backend.strip().lower()
    if target_backend not in {"cuda", "metal", "gcu"}:
        raise ValueError("backend must be 'cuda', 'metal' or 'gcu'")
    target_modality = modality.strip().lower() if modality else None
    if target_modality is not None and target_modality not in _MODALITY_PATTERNS:
        raise ValueError("modality must be one of: " + ", ".join(sorted(_MODALITY_PATTERNS)))
    effective_profile = (
        profile.strip().lower()
        if profile
        else ("serving" if list(st.phases) == list(_state.SERVING_PHASES) else "default")
    )

    root = (repo_root or _state.REPO).resolve()
    triaged: list[dict[str, str]] = []
    kept_unassessed: list[str] = []
    already_classified = 0

    for recipe_id, record in sorted(st.memory_inventory.items()):
        if record.get("status", "unassessed") != "unassessed":
            already_classified += 1
            continue
        source_rel = str(record.get("source_path") or f"recipes/{recipe_id}.md")
        source_file = root / source_rel
        meta = extract_recipe_metadata(source_file)
        if meta["is_general_method"]:
            kept_unassessed.append(recipe_id)
            continue

        reason = None
        reason_code = "TARGET_MISMATCH"
        if meta["backends"] and target_backend not in meta["backends"]:
            other = "/".join(meta["backends"])
            reason = f"auto-triage: {other}-only recipe on {target_backend} target"
        elif (
            target_modality is not None
            and meta["modalities"]
            and target_modality not in meta["modalities"]
        ):
            other_m = "/".join(meta["modalities"])
            reason = f"auto-triage: {other_m}-only recipe on {target_modality} target"
        elif effective_profile == "serving":
            text = source_file.read_text(errors="replace") if source_file.is_file() else ""
            if not _SERVING_RELEVANT_PATTERN.search(f"{recipe_id}\n{text[:2000]}"):
                reason = "auto-triage: internal search recipe out of scope for Stage-8 serving/migration profile"
                reason_code = "DEFERRED_OUT_OF_SCOPE"

        if reason is None:
            kept_unassessed.append(recipe_id)
            continue

        if not dry_run:
            classify(
                st,
                recipe_id,
                status="not_applicable",
                reason_code=reason_code,
                reason=reason,
                evidence_paths=[source_rel],
            )
        triaged.append({"recipe_id": recipe_id, "reason": reason, "source_path": source_rel})

    return {
        "backend": target_backend,
        "modality": target_modality,
        "profile": effective_profile,
        "dry_run": dry_run,
        "already_classified": already_classified,
        "triaged_count": len(triaged),
        "remaining_unassessed_count": len(kept_unassessed),
        "triaged": triaged,
        "remaining_unassessed_preview": kept_unassessed[:20],
    }


def classify(
    st: _state.CampaignState,
    recipe_id: str,
    *,
    status: str,
    reason_code: str,
    reason: str,
    evidence_paths: list[str],
    direction_id: str = "",
    subsumed_by: str = "",
) -> dict[str, Any]:
    """Give one memory item an auditable target-specific disposition."""
    if recipe_id not in st.memory_inventory:
        raise ValueError(
            f"recipe {recipe_id!r} is not in the campaign memory snapshot; "
            "run sync-memory"
        )
    normalized = status.strip().lower()
    if normalized not in _state.MEMORY_STATUSES - {"unassessed"}:
        raise ValueError("memory status must be relevant, not_applicable, or subsumed")
    if not reason.strip():
        raise ValueError("memory classification requires a reason")
    code = reason_code.strip().upper()
    if code not in _state.DIRECTION_REASON_CODES:
        raise ValueError(
            "memory reason code must be one of "
            + ", ".join(sorted(_state.DIRECTION_REASON_CODES))
        )
    if not evidence_paths:
        raise ValueError("memory classification requires repository evidence")
    allowed_codes = {
        "relevant": {
            "PRECONDITION_MATCH",
            "PROFILE_HYPOTHESIS",
            "SOURCE_HYPOTHESIS",
        },
        "not_applicable": {
            "TARGET_MISMATCH",
            "PRECONDITION_FALSE",
            "CEILING_BELOW_BAR",
            "CONTRACT_FORBIDDEN",
            "DEFERRED_OUT_OF_SCOPE",
        },
        "subsumed": {"SUBSUMED", "DUPLICATE"},
    }[normalized]
    if code not in allowed_codes:
        raise ValueError(
            f"memory status {normalized} requires reason code in "
            + ", ".join(sorted(allowed_codes))
        )
    linked_direction = direction_id.strip()
    linked_subsuming = subsumed_by.strip()
    if normalized == "relevant":
        if not linked_direction:
            raise ValueError("relevant memory requires --direction-id")
        if linked_direction not in st.directions:
            raise ValueError(f"unknown linked direction {linked_direction!r}")
    if normalized == "subsumed":
        if not linked_subsuming:
            raise ValueError("subsumed memory requires --subsumed-by")
        if linked_subsuming not in st.directions:
            raise ValueError(f"unknown subsuming direction {linked_subsuming!r}")

    old = st.memory_inventory[recipe_id]
    record = {
        **old,
        "status": normalized,
        "reason_code": code,
        "reason": reason.strip(),
        "direction_id": linked_direction or None,
        "subsumed_by": linked_subsuming or None,
        "evidence_paths": list(evidence_paths),
        "updated_utc": _state.utcnow(),
    }
    st.memory_inventory[recipe_id] = record
    st.invalidate_frontier()
    return record
