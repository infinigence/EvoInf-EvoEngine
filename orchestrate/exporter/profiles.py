"""Explicit runtime dependency descriptors.

Static imports are not sufficient for enginetailor: model modules dynamically import
selected backends and several backends load CUDA source files at runtime.  The
profile is therefore an explicit, reviewable lower bound.  It is packaging
metadata, not a rule for choosing which target the manager should optimize.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from orchestrate.gate_registry import GATES
from enginetailor.models import _manifest


@dataclass(frozen=True)
class RuntimeProfile:
    name: str
    arch: str
    source_files: tuple[str, ...]
    required_distributions: tuple[str, ...]
    observed_distributions: tuple[str, ...]
    source_swiglu_distributions: tuple[str, ...]
    capabilities: tuple[str, ...]
    gate_modules: tuple[str, ...]
    model_types: tuple[str, ...]
    execution_mode: str = "local-engine"
    model_module: str | None = None
    plan_module: str | None = None
    target_adapter: str | None = None
    pre_extraction_sources: tuple[str, ...] = ()


_PROVIDER_COMMON = (
    "enginetailor/__init__.py",
    "enginetailor/accelerator.py",
    "enginetailor/engine_plan.py",
    # model_registry registers families from these manifests at import time.
    "enginetailor/models/_manifest.py",
)

_RUNTIME_ABI_SOURCES = (
    "enginetailor/versioned_snapshot_http.py",
    "enginetailor/runtime/__init__.py",
    "enginetailor/plugin_sdk.py",
    "enginetailor/runtime/abi.py",
    "enginetailor/runtime/contracts.py",
    "enginetailor/runtime/flashinfer_paged.py",
    "enginetailor/runtime/generation.py",
    "enginetailor/runtime/host.py",
    "enginetailor/runtime/model_registry.py",
    "enginetailor/runtime/observability.py",
    "enginetailor/runtime/paged_attention.py",
    "enginetailor/runtime/paged_kv.py",
    "enginetailor/runtime/paged_scheduler.py",
    "enginetailor/runtime/providers.py",
    "enginetailor/runtime/requests.py",
    "enginetailor/runtime/scheduler.py",
    "enginetailor/runtime/admission.py",
    "enginetailor/runtime/service_control.py",
    "enginetailor/runtime/structured_output.py",
    "enginetailor/runtime/torch_paged_kv.py",
    "enginetailor/artifacts/__init__.py",
    "enginetailor/artifacts/capsule.py",
    "enginetailor/artifacts/catalog.py",
    "enginetailor/artifacts/catalog_http.py",
    "enginetailor/artifacts/compiler_specialization.py",
    "enginetailor/artifacts/plugin_package.py",
    "enginetailor/artifacts/plan_envelope.py",
    "enginetailor/artifacts/supply_chain.py",
)

_OPTIONAL_MODEL_REGISTRY_SOURCE = "enginetailor/runtime/model_registry.py"

_V1_OPTIONAL_PLAN_SOURCES = frozenset(
    {
        "enginetailor/accelerator.py",
        "enginetailor/engine_plan.py",
        "enginetailor/models/qwen3/plan.py",
        "enginetailor/models/llama/plan.py",
    }
)

_CORE_DISTRIBUTIONS = (
    "torch",
    "safetensors",
    "tokenizers",
    "fastapi",
    "uvicorn",
)

_OPENAI_CAPABILITIES = (
    "GET /health",
    "GET /v1/models",
    "POST /v1/completions",
    "POST /v1/chat/completions",
    "SSE streaming",
    "greedy decoding only",
)

def _profile_from_manifest(spec: _manifest.ExporterProfile) -> RuntimeProfile:
    return RuntimeProfile(
        name=spec.name,
        arch=spec.arch,
        source_files=spec.source_files,
        required_distributions=spec.required_distributions,
        observed_distributions=spec.observed_distributions,
        source_swiglu_distributions=spec.source_swiglu_distributions,
        capabilities=spec.capabilities,
        gate_modules=spec.gate_modules,
        model_types=spec.model_types,
        execution_mode=spec.execution_mode,
        model_module=spec.model_module,
        plan_module=spec.plan_module,
        target_adapter=spec.target_adapter,
        pre_extraction_sources=spec.pre_extraction_sources,
    )


_FAMILY_PROFILES: dict[str, RuntimeProfile] = {
    spec.name: _profile_from_manifest(spec)
    for spec in _manifest.exporter_profiles()
}

PROFILES: dict[str, RuntimeProfile] = {
    **_FAMILY_PROFILES,
    # An external-provider lane has no local family: the target implementation
    # lives in its bound provider wheel.  Qualification may use any
    # owner-reviewed gate, so the profile freezes the whole registry and the
    # strict task contract names the selected module.
    "engine-provider": RuntimeProfile(
        name="engine-provider",
        arch="external-provider",
        source_files=_PROVIDER_COMMON,
        required_distributions=_CORE_DISTRIBUTIONS,
        observed_distributions=(),
        source_swiglu_distributions=(),
        capabilities=_OPENAI_CAPABILITIES
        + (
            "external EngineProvider",
            "provider-declared parallel topology",
            "Host-leased accelerators only",
        ),
        gate_modules=tuple(sorted(GATES)),
        model_types=("*",),
        execution_mode="engine-provider",
    ),
}


def profile(name: str) -> RuntimeProfile:
    try:
        return PROFILES[name]
    except KeyError as exc:
        choices = ", ".join(sorted(PROFILES))
        raise ValueError(f"unknown runtime profile {name!r}; choose {choices}") from exc


def profile_for_source(
    name: str,
    *,
    schema_version: int,
    source_exists: Callable[[str], bool],
) -> RuntimeProfile:
    """Resolve the source closure without rewriting an issued V1 schema.

    Plan modules became mandatory with export schema V2. Historical V1 source
    commits predate those files, so their frozen descriptor must omit only
    those known additions. The checkpoint/decode extraction and target adapter
    are separately detected source-layout additions (all schema versions).
    Once a target adapter is present, every file in its closure is mandatory.
    Issued descriptors remain frozen. Other missing files remain hard errors;
    normal generated-bundle import checks still reject a broken source tree.
    """
    selected = profile(name)
    pre_extraction = set()
    if not source_exists("enginetailor/sequence.py"):
        pre_extraction.add("enginetailor/sequence.py")
    if not source_exists("enginetailor/checkpoint.py"):
        pre_extraction.add("enginetailor/checkpoint.py")
    if not source_exists("enginetailor/backends/decode_graph.py"):
        pre_extraction.add("enginetailor/backends/decode_graph.py")
    if selected.target_adapter and not source_exists(selected.target_adapter):
        pre_extraction.update(
            path for path in selected.source_files
            if path in selected.pre_extraction_sources
        )
    if pre_extraction:
        selected = replace(selected, source_files=tuple(
            path for path in selected.source_files if path not in pre_extraction
        ))
    if source_exists(_OPTIONAL_MODEL_REGISTRY_SOURCE):
        selected = replace(
            selected,
            source_files=selected.source_files + (_OPTIONAL_MODEL_REGISTRY_SOURCE,),
        )
    if schema_version == 3:
        return replace(
            selected,
            source_files=selected.source_files
            + tuple(
                source
                for source in _RUNTIME_ABI_SOURCES
                if source != _OPTIONAL_MODEL_REGISTRY_SOURCE
            ),
        )
    if schema_version == 2:
        return selected
    if schema_version != 1:
        raise ValueError(f"unsupported runtime profile schema {schema_version}")
    source_files = tuple(
        path
        for path in selected.source_files
        if path not in _V1_OPTIONAL_PLAN_SOURCES or source_exists(path)
    )
    return replace(selected, source_files=source_files)


def profile_descriptor(selected: RuntimeProfile) -> dict[str, Any]:
    """Freeze the profile semantics so old artifacts outlive registry growth."""
    from orchestrate.gate_registry import capability

    descriptor = {
        "schema_version": (
            2 if selected.execution_mode != "local-engine" else 1
        ),
        "name": selected.name,
        "arch": selected.arch,
        "source_files": list(selected.source_files),
        "required_distributions": list(selected.required_distributions),
        "observed_distributions": list(selected.observed_distributions),
        "source_swiglu_distributions": list(selected.source_swiglu_distributions),
        "capabilities": list(selected.capabilities),
        "gates": [
            {
                "module": module,
                "faithful_marker": capability(module).faithful_marker,
                "control_argv_suffix": list(
                    capability(module).control.argv_suffix
                ),
                "control_marker": capability(module).control.expected_marker,
            }
            for module in selected.gate_modules
        ],
        "model_types": list(selected.model_types),
    }
    if selected.execution_mode != "local-engine":
        descriptor["execution_mode"] = selected.execution_mode
    return descriptor
