"""Target compilation contracts for one-model-one-engine runtimes.

The research substrate intentionally keeps every oracle, candidate variant, and
experiment.  A running engine must be much smaller conceptually: one immutable
description of the target and one immutable set of already-made execution
choices.

``TargetSpec`` says *what* must be served.  ``ExecutionPlan`` says *how* this
process will serve it.  Environment variables are accepted only by the legacy
adapter at the boundary; model, graph, and serving objects consume plan objects.
Backend seams that have not yet gained typed arguments receive an exact
compatibility projection from the plan rather than inheriting ambient policy.

The schema family covers the Qwen3/Llama OpenAI-serving vertical slice. Other
model families can add tagged model-plan types without turning this module into
a nullable, all-model mega-config.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import re
from collections.abc import Mapping, MutableMapping
from dataclasses import InitVar, dataclass, field, replace
from typing import Any, Protocol, runtime_checkable

PLAN_SCHEMA_VERSION = 5
SUPPORTED_PLAN_SCHEMA_VERSIONS = frozenset({1, 2, 3, 4, PLAN_SCHEMA_VERSION})
PLAN_KIND = "enginetailor.execution-plan"
DEEPGEMM_FP8_FEATURE = "feature.deepgemm_fp8"
DEEPGEMM_SOURCE_SWIGLU_FEATURE = "feature.deepgemm_source_swiglu"
DEEPGEMM_FEATURES = frozenset({DEEPGEMM_FP8_FEATURE, DEEPGEMM_SOURCE_SWIGLU_FEATURE})

_FALSE = frozenset({"0", "false", "off", "no"})
_TRUE = frozenset({"1", "true", "on", "yes"})
# Architectures that can be expressed as a TargetSpec and compiled into a model
# plan.  This was a frozen literal, which made it the hard wall for any new
# model family: a target could not even be *described* before its plan module
# existed, so bring-up could never start from the plan side.  It is now a
# registry.  The two built-ins keep their exact previous behaviour and their
# lazy import (base-branch checkouts may not carry plan_qwen3.py).
#
# Registering an arch does NOT make it servable or exportable: enginetailor/serve_openai.py
# still needs a model class and a chat template for it, and
# orchestrate/exporter/profiles.py still needs a source closure.  Those are real
# per-family code, not a lookup.  What the registry removes is the artificial
# block on expressing the target at all.
_BUILTIN_ARCHES = ("qwen3", "llama")
_REGISTERED_ARCH_PLANS: dict[str, Any] = {}
_REGISTERED_ARCH_READERS: dict[str, Any] = {}


@runtime_checkable
class ModelPlanPlugin(Protocol):
    """Public codec/compiler boundary for one non-built-in model plan."""

    arch: str

    def compile(
        self,
        *,
        capabilities: CapabilitySnapshot,
        options: RuntimeOptions,
        precision: str,
    ) -> Any: ...

    def from_dict(self, value: Mapping[str, Any]) -> Any: ...


def register_arch(arch: str, compile_plan, parse_plan=None) -> None:
    """Make `arch` expressible as a TargetSpec, compiled by `compile_plan`.

    `compile_plan(capabilities=..., options=..., precision=...)` must return a
    frozen model-plan object whose `.kind` equals `arch`.
    """

    if not isinstance(arch, str) or not arch.strip():
        raise PlanError("arch must be a non-empty string")
    if arch in _BUILTIN_ARCHES:
        raise PlanError(f"arch {arch!r} is built in and cannot be re-registered")
    if not callable(compile_plan):
        raise PlanError(f"compile_plan for {arch!r} must be callable")
    if parse_plan is not None and not callable(parse_plan):
        raise PlanError(f"parse_plan for {arch!r} must be callable")
    if arch in _REGISTERED_ARCH_PLANS:
        raise PlanError(f"arch {arch!r} is already registered")
    _REGISTERED_ARCH_PLANS[arch] = compile_plan
    if parse_plan is not None:
        _REGISTERED_ARCH_READERS[arch] = parse_plan


def register_model_plan_plugin(plugin: ModelPlanPlugin) -> None:
    """Register one target-family planner and canonical JSON reader at startup."""
    if not isinstance(plugin, ModelPlanPlugin):
        raise PlanError("model-plan plugin does not implement ModelPlanPlugin")
    register_arch(plugin.arch, plugin.compile, plugin.from_dict)


def known_arches() -> frozenset[str]:
    return frozenset(_BUILTIN_ARCHES) | frozenset(_REGISTERED_ARCH_PLANS)


_PRECISIONS = frozenset({"bf16", "fp8"})
_DEVICE_KINDS = frozenset({"cuda", "metal", "cpu", "ascend", "metax", "gcu", "other"})
_ENV_NAME = re.compile(r"ENGINETAILOR_[A-Z0-9_]+\Z")
_MISSING = object()


class PlanError(ValueError):
    """A target cannot be compiled into an unambiguous execution plan."""


# Runtime selectors currently consumed by the Qwen3/Llama serving closure.
# This is deliberately an allow-list: orchestration variables such as
# ENGINETAILOR_WORKER and deployment inputs such as ENGINETAILOR_MODEL_DIR must never leak into a
# portable execution plan.
RUNTIME_OPTION_NAMES = frozenset(
    {
        "ENGINETAILOR_ATTN_BACKEND",
        "ENGINETAILOR_B1_FP8_DG_LAYERS",
        "ENGINETAILOR_B1_FP8_DG_ROLES",
        "ENGINETAILOR_B1_FUSED_NORM_QUANT",
        "ENGINETAILOR_B1_QK_FUSE",
        "ENGINETAILOR_BATCHED_ATTN",
        "ENGINETAILOR_BATCHED_PREFILL",
        "ENGINETAILOR_BATCHED_PREFILL_GRAPH",
        "ENGINETAILOR_BATCHED_SWIGLU",
        "ENGINETAILOR_BP_FUSED_NORM_QUANT",
        "ENGINETAILOR_BP_FUSED_SWIGLU_QUANT",
        "ENGINETAILOR_BP_KV_OVERLAP",
        "ENGINETAILOR_BP_MERGED_QKV",
        "ENGINETAILOR_BP_SGL_ADD_NORM",
        "ENGINETAILOR_BP_SGL_FP8",
        "ENGINETAILOR_BP_SGL_MODE",
        "ENGINETAILOR_BP_SGL_QK_FUSE",
        "ENGINETAILOR_BP_SGL_QK_ROPE_STORE",
        "ENGINETAILOR_BP_SGL_REF_RESIDUAL",
        "ENGINETAILOR_BP_SPLIT_QKV",
        "ENGINETAILOR_BP_SRC_SWIGLU",
        "ENGINETAILOR_BP_SRC_SWIGLU_IMPL",
        "ENGINETAILOR_DECODE_ATTN_SCALE_SIZES",
        "ENGINETAILOR_DECODE_BUCKETS",
        "ENGINETAILOR_DECODE_BUCKET_SIZES",
        "ENGINETAILOR_DECODE_EXACT",
        "ENGINETAILOR_FP8_ACT_QUANT",
        "ENGINETAILOR_FP8_DG_MIN_FREE_GB",
        "ENGINETAILOR_FP8_GEMM",
        "ENGINETAILOR_FP8_GEMM_STRICT",
        "ENGINETAILOR_GEMM_BACKEND",
        "ENGINETAILOR_IDENTICAL_BATCH_FASTPATH",
        "ENGINETAILOR_KV_COMBINED",
        "ENGINETAILOR_KV_ATTENTION_BACKEND",
        "ENGINETAILOR_KV_LAYOUT",
        "ENGINETAILOR_KV_PAGE_SIZE",
        "ENGINETAILOR_KV_PREFIX_CACHE",
        "ENGINETAILOR_LLAMA_BATCH_ROPE_FUSED",
        "ENGINETAILOR_LLAMA_DECODE",
        "ENGINETAILOR_LLAMA_DECODE_ATTN_SCALE",
        "ENGINETAILOR_LLAMA_DECODE_FP8_BACKEND",
        "ENGINETAILOR_LLAMA_DECODE_GEMM_FP8",
        "ENGINETAILOR_LLAMA_DECODE_NONGEMM_FUSION",
        "ENGINETAILOR_LLAMA_NORM",
        "ENGINETAILOR_LLAMA_PP_LMHEAD_SLICE",
        "ENGINETAILOR_LLAMA_PP_ROPE_FUSED",
        "ENGINETAILOR_LLAMA_PP_SRC_SWIGLU",
        "ENGINETAILOR_MLP_BACKEND",
        "ENGINETAILOR_NGF_ADDNORM",
        "ENGINETAILOR_NGF_KV",
        "ENGINETAILOR_NGF_SWIGLU",
        "ENGINETAILOR_NORM_BACKEND",
        "ENGINETAILOR_OVERLAP_DEBUG",
        "ENGINETAILOR_PP_SRC_SWIGLU",
        "ENGINETAILOR_PREFILL_EAGER",
        "ENGINETAILOR_PREFILL_FP8_KV",
        "ENGINETAILOR_PREFILL_FP8_LM_HEAD",
        "ENGINETAILOR_PREFILL_FP8_MIN_T",
        "ENGINETAILOR_PREFILL_GEMM",
        "ENGINETAILOR_PREFILL_MLP_BACKEND",
        "ENGINETAILOR_PREFILL_ORACLE",
        "ENGINETAILOR_QK_BACKEND",
        "ENGINETAILOR_QWEN35_BATCHED_ATTENTION",
        "ENGINETAILOR_RAGGED_WS_MB",
        "ENGINETAILOR_ROPE_BACKEND",
        "ENGINETAILOR_SERVE_ADMIT_GATHER_MS",
        "ENGINETAILOR_SERVE_BATCHED_PREFILL",
        "ENGINETAILOR_SERVE_CBATCH",
        "ENGINETAILOR_SERVE_DECODE_RETIRE_OVERLAP",
        "ENGINETAILOR_SERVE_LLAMA_G1_PREFILL",
        "ENGINETAILOR_SERVE_PAD_BUCKET",
        "ENGINETAILOR_SERVE_PAD_MAX_RATIO",
        "ENGINETAILOR_SERVE_QWEN_TWO_GRAPH",
        "ENGINETAILOR_SERVE_SSE_ASYNC_DELIVERY",
        "ENGINETAILOR_UNIFORM_INDEX",
        # Candidate-native compatibility seams. These are not new policy:
        # they already affect the selected Qwen runtime below sgl_jit_ops and
        # must therefore be frozen/cleared with the ENGINETAILOR_* snapshot instead of
        # leaking in from the parent process.
        "ENGINETAILOR_KVSTORE_NATIVE",
        "ENGINETAILOR_KVSTORE_NATIVE_SO",
        "ENGINETAILOR_QKNORM_NATIVE",
        "ENGINETAILOR_QKNORM_NATIVE_SO",
        "ENGINETAILOR_RMSNORM_NATIVE_A",
        "ENGINETAILOR_RMSNORM_NATIVE_A_SO",
        "ENGINETAILOR_RMSNORM_NATIVE_B",
        "ENGINETAILOR_ROPE_STORE_NATIVE",
        "ENGINETAILOR_ROPE_STORE_NATIVE_SO",
        "ENGINETAILOR_SGL_JIT_AOT",
        "ENGINETAILOR_SGL_JIT_AOT_SO",
        "ENGINETAILOR_SGL_JIT_ROOT",
        "ENGINETAILOR_SWIGLU_NATIVE_SO",
    }
)


def _canonical_bytes(value: Mapping[str, Any]) -> bytes:
    try:
        encoded = json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise PlanError(
            f"execution plan is not canonical-JSON encodable: {exc}"
        ) from exc
    return (encoded + "\n").encode()


def _field(
    value: Mapping[str, Any],
    name: str,
    *,
    owner: str,
    default: Any = _MISSING,
) -> Any:
    if name in value:
        return value[name]
    if default is not _MISSING:
        return default
    raise PlanError(f"{owner}.{name} is required")


def _reject_unknown_fields(
    value: Mapping[str, Any],
    allowed: set[str] | frozenset[str],
    *,
    owner: str,
) -> None:
    unknown = sorted(set(value) - set(allowed))
    if unknown:
        raise PlanError(f"{owner} contains unknown field(s): {', '.join(unknown)}")


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise PlanError(f"{name} must be a string")
    return value


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise PlanError(f"{name} must be a boolean")
    return value


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PlanError(f"{name} must be an integer")
    return value


def _number_value(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PlanError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise PlanError(f"{name} must be finite")
    return result


def _module_available(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except Exception:  # noqa: BLE001 - a broken optional backend is unavailable
        return False


def _deepgemm_fp8_prerequisites_available() -> bool:
    """Probe the FP8 closure without binding the backend's global cache."""
    try:
        fp8_gemm = importlib.import_module("enginetailor.backends.fp8_gemm")
        return fp8_gemm.deepgemm_fp8_prerequisites_available()
    except Exception:  # noqa: BLE001 - optional backend probes fail closed
        return False


def _deepgemm_source_swiglu_prerequisites_available() -> bool:
    """Probe the source-SwiGLU closure without building/loading its package."""
    try:
        dg_swiglu = importlib.import_module("enginetailor.backends.dg_swiglu")
        return dg_swiglu.source_swiglu_prerequisites_available()
    except Exception:  # noqa: BLE001 - optional backend probes fail closed
        return False


def _sglang_jit_prerequisites_available() -> bool:
    """Probe the actual JIT source/loader closure without compiling a kernel."""
    try:
        runtime = importlib.import_module("enginetailor.backends.sgl_jit_runtime")
        return runtime.prerequisites_available()
    except Exception:  # noqa: BLE001 - optional backend probes fail closed
        return False


def deepgemm_feature_available(
    capabilities: CapabilitySnapshot,
    feature: str,
) -> bool:
    """Resolve a feature marker, falling back only for old schema-v1 plans.

    Early schema-v1 plans recorded one coarse ``deepgemm`` bit.  A missing
    feature marker therefore retains that historical meaning; once a marker is
    present its explicit ``0``/``1`` value is authoritative.
    """
    if feature not in DEEPGEMM_FEATURES:
        raise PlanError(f"unsupported DeepGEMM feature {feature!r}")
    value = dict(capabilities.attributes).get(feature)
    if value is None:
        return capabilities.deepgemm
    return value == "1"


def _decode_graph_enabled(options: RuntimeOptions) -> bool:
    """Parse the historical graph/eager selector without treating it as bool."""
    raw = options.get("ENGINETAILOR_LLAMA_DECODE", "graph").strip().lower()
    if raw in {"eager", *_FALSE}:
        return False
    if raw in {"graph", "auto", "", *_TRUE}:
        return True
    raise PlanError(f"ENGINETAILOR_LLAMA_DECODE must select graph or eager; got {raw!r}")


def _hardware_identity_key(value: str) -> str:
    generic = {
        "accelerator",
        "amd",
        "apple",
        "ascend",
        "cuda",
        "device",
        "enflame",
        "gcu",
        "gpu",
        "huawei",
        "metax",
        "nvidia",
        "npu",
    }
    return "".join(
        token
        for token in re.findall(r"[a-z0-9]+", value.casefold())
        if token not in generic
    )


def _validate_target_capability_identity(
    target: TargetSpec,
    capabilities: CapabilitySnapshot,
) -> None:
    """Bind the requested hardware label to observed accelerator identity."""
    attributes = dict(capabilities.attributes)
    device_name = attributes.get("device_name", "").strip()
    if device_name:
        requested = _hardware_identity_key(target.hardware)
        observed = _hardware_identity_key(device_name)
        if (
            requested
            and observed
            and requested not in observed
            and observed not in requested
        ):
            raise PlanError(
                "target hardware disagrees with capability device_name "
                f"({target.hardware!r} != {device_name!r})"
            )

    sm_match = re.search(r"\bsm[_ -]?(\d{2,3})\b", target.hardware.casefold())
    compute_capability = attributes.get("compute_capability", "").strip()
    if sm_match and compute_capability:
        parts = compute_capability.split(".", 1)
        if len(parts) == 2 and all(part.isdigit() for part in parts):
            observed_sm = f"{int(parts[0])}{int(parts[1])}"
            if sm_match.group(1).lstrip("0") != observed_sm.lstrip("0"):
                raise PlanError(
                    "target hardware SM disagrees with capability "
                    f"compute_capability ({sm_match.group(1)!r} != "
                    f"{compute_capability!r})"
                )


@dataclass(frozen=True)
class RuntimeOptions:
    """One immutable snapshot of explicitly supplied runtime options.

    Values are stored as a sorted tuple so equality, serialization, and hashing
    do not depend on dictionary insertion order.  Defaults are resolved by the
    planner into typed plan fields; this collection remains only for candidate
    sub-levers that have not yet earned a first-class schema field.
    """

    values: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        names = [name for name, _value in self.values]
        if names != sorted(names) or len(names) != len(set(names)):
            raise PlanError("runtime options must be unique and sorted")
        for name, value in self.values:
            if name not in RUNTIME_OPTION_NAMES or not _ENV_NAME.fullmatch(name):
                raise PlanError(f"unknown runtime option {name!r}")
            if not isinstance(value, str):
                raise PlanError(f"runtime option {name} must be a string")

    @classmethod
    def from_environment(
        cls,
        environ: Mapping[str, str] | None = None,
    ) -> RuntimeOptions:
        source = os.environ if environ is None else environ
        return cls(
            tuple(
                sorted(
                    (name, source[name])
                    for name in RUNTIME_OPTION_NAMES
                    if name in source
                )
            )
        )

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> RuntimeOptions:
        if not isinstance(values, Mapping):
            raise PlanError("runtime_options must be an object")
        for name, value in values.items():
            if not isinstance(name, str) or not isinstance(value, str):
                raise PlanError("runtime_options names and values must be strings")
        return cls(tuple(sorted(values.items())))

    def to_dict(self) -> dict[str, str]:
        return dict(self.values)

    def explicit(self, name: str) -> bool:
        return any(candidate == name for candidate, _value in self.values)

    def get(self, name: str, default: str = "") -> str:
        for candidate, value in self.values:
            if candidate == name:
                return value
        return default

    def enabled(self, name: str, default: bool) -> bool:
        if not self.explicit(name):
            return bool(default)
        value = self.get(name).strip().lower()
        if value in _FALSE:
            return False
        if value in _TRUE:
            return True
        if value in {"", "auto"}:
            return bool(default)
        raise PlanError(
            f"{name} must be one of 0|1|false|true|off|on|no|yes|auto, "
            f"got {self.get(name)!r}"
        )

    def choice(
        self,
        name: str,
        default: str,
        choices: frozenset[str] | set[str] | tuple[str, ...],
        *,
        aliases: Mapping[str, str] | None = None,
    ) -> str:
        raw = self.get(name, default).strip().lower()
        value = (aliases or {}).get(raw, raw)
        if value not in choices:
            expected = ", ".join(sorted(choices))
            raise PlanError(f"{name} must be one of {expected}; got {raw!r}")
        return value

    def integer(self, name: str, default: int, *, minimum: int = 0) -> int:
        raw = self.get(name, str(default)).strip()
        try:
            value = int(raw)
        except ValueError as exc:
            raise PlanError(f"{name} must be an integer; got {raw!r}") from exc
        if value < minimum:
            raise PlanError(f"{name} must be >= {minimum}; got {value}")
        return value

    def number(
        self,
        name: str,
        default: float,
        *,
        minimum: float | None = None,
    ) -> float:
        raw = self.get(name, str(default)).strip()
        try:
            value = float(raw)
        except ValueError as exc:
            raise PlanError(f"{name} must be numeric; got {raw!r}") from exc
        if not math.isfinite(value):
            raise PlanError(f"{name} must be finite; got {raw!r}")
        if minimum is not None and value < minimum:
            raise PlanError(f"{name} must be >= {minimum}; got {value}")
        return value

    def integer_list(
        self,
        name: str,
        default: tuple[int, ...],
        *,
        minimum: int = 1,
    ) -> tuple[int, ...]:
        raw = self.get(name, ",".join(str(value) for value in default)).strip()
        values: list[int] = []
        for item in raw.split(","):
            item = item.strip()
            if not item:
                continue
            try:
                value = int(item)
            except ValueError as exc:
                raise PlanError(f"{name} contains non-integer {item!r}") from exc
            if value < minimum:
                raise PlanError(f"{name} entries must be >= {minimum}; got {value}")
            if value not in values:
                values.append(value)
        if not values:
            raise PlanError(f"{name} must contain at least one integer")
        return tuple(values)


def project_runtime_environment(
    options: RuntimeOptions,
    environ: MutableMapping[str, str] | None = None,
) -> None:
    """Project one plan snapshot for backend seams that are not typed yet.

    This is a migration adapter, not a planner.  It first removes every
    allow-listed runtime selector and then writes exactly the values recorded in
    the plan.  Deployment inputs such as ``ENGINETAILOR_MODEL_DIR`` and unrelated process
    variables are untouched.
    """
    target = os.environ if environ is None else environ
    for name in RUNTIME_OPTION_NAMES:
        target.pop(name, None)
    target.update(options.to_dict())


def assert_runtime_environment(
    options: RuntimeOptions,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Fail if a plan-aware process has drifted from its backend projection.

    Typed model/graph/serve choices do not need this guard.  The remaining
    backend-local compatibility seams still read their historical selectors,
    though, and some cache those decisions.  Until those seams accept typed
    bindings, a request must never silently run after another component mutates
    the projected environment.
    """
    source = os.environ if environ is None else environ
    expected = options.to_dict()
    actual = {name: source[name] for name in RUNTIME_OPTION_NAMES if name in source}
    if actual != expected:
        changed = sorted(
            name
            for name in RUNTIME_OPTION_NAMES
            if actual.get(name, _MISSING) != expected.get(name, _MISSING)
        )
        raise PlanError(
            "runtime selector environment drifted from the execution plan: "
            + ", ".join(changed)
        )


@dataclass(frozen=True)
class SLAEnvelope:
    """Numeric workload acceptance limits, independent of deployment policy.

    Queue limits and timeouts that operators may tune remain in
    ``DeploymentPolicy``.  This object records the target's qualification
    thresholds: it says whether an engine is good enough for the workload, not
    how a particular Runtime Host should queue traffic.
    """

    max_queue_depth: int | None = None
    max_queue_wait_ms: float | None = None
    max_ttft_ms: float | None = None
    max_itl_ms: float | None = None
    min_generation_tps: float | None = None
    min_request_throughput: float | None = None
    max_timeout_rate: float | None = None
    max_kv_cache_utilization: float | None = None
    max_accelerator_memory_bytes: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_queue_depth", "max_accelerator_memory_bytes"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise PlanError(f"SLA {name} must be an integer >= 0")
        for name in (
            "max_queue_wait_ms",
            "max_ttft_ms",
            "max_itl_ms",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or value < 0
            ):
                raise PlanError(f"SLA {name} must be finite and >= 0")
        for name in (
            "min_generation_tps",
            "min_request_throughput",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or value <= 0
            ):
                raise PlanError(f"SLA {name} must be finite and > 0")
        if self.max_timeout_rate is not None and (
            isinstance(self.max_timeout_rate, bool)
            or not isinstance(self.max_timeout_rate, (int, float))
            or not math.isfinite(float(self.max_timeout_rate))
            or not 0 <= self.max_timeout_rate <= 1
        ):
            raise PlanError("SLA max_timeout_rate must be between 0 and 1")
        if self.max_kv_cache_utilization is not None and (
            isinstance(self.max_kv_cache_utilization, bool)
            or not isinstance(self.max_kv_cache_utilization, (int, float))
            or not math.isfinite(float(self.max_kv_cache_utilization))
            or not 0 <= self.max_kv_cache_utilization <= 1
        ):
            raise PlanError("SLA max_kv_cache_utilization must be between 0 and 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_queue_depth": self.max_queue_depth,
            "max_queue_wait_ms": self.max_queue_wait_ms,
            "max_ttft_ms": self.max_ttft_ms,
            "max_itl_ms": self.max_itl_ms,
            "min_generation_tps": self.min_generation_tps,
            "min_request_throughput": self.min_request_throughput,
            "max_timeout_rate": self.max_timeout_rate,
            "max_kv_cache_utilization": self.max_kv_cache_utilization,
            "max_accelerator_memory_bytes": self.max_accelerator_memory_bytes,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> SLAEnvelope:
        if not isinstance(value, Mapping):
            raise PlanError("target_spec.sla must be an object")
        fields = {
            "max_queue_depth",
            "max_queue_wait_ms",
            "max_ttft_ms",
            "max_itl_ms",
            "min_generation_tps",
            "min_request_throughput",
            "max_timeout_rate",
            "max_kv_cache_utilization",
            "max_accelerator_memory_bytes",
        }
        _reject_unknown_fields(value, fields, owner="target_spec.sla")
        return cls(**{name: value.get(name) for name in fields})


@dataclass(frozen=True)
class TargetSpec:
    """The requested model/hardware/workload contract, without kernel choices."""

    model: str
    hardware: str
    workload: str
    arch: str
    precision: str
    device_kind: str
    capacity: int
    max_len: int
    served_model_name: str = ""
    revision: str = ""
    sla: SLAEnvelope = field(default_factory=SLAEnvelope)
    accelerator_count: int = 1
    external_arch: InitVar[str | None] = None

    def __post_init__(self, external_arch: str | None) -> None:
        for label in (
            "model",
            "hardware",
            "workload",
            "arch",
            "precision",
            "device_kind",
            "served_model_name",
            "revision",
        ):
            value = getattr(self, label)
            if not isinstance(value, str):
                raise PlanError(f"target {label} must be a string")
        for label in ("model", "hardware", "workload"):
            if not getattr(self, label).strip():
                raise PlanError(f"target {label} must not be empty")
        if self.arch not in known_arches() and self.arch != external_arch:
            raise PlanError(f"unsupported target arch {self.arch!r}")
        if self.precision not in _PRECISIONS:
            raise PlanError(f"unsupported target precision {self.precision!r}")
        if self.device_kind not in _DEVICE_KINDS:
            raise PlanError(f"unsupported target device_kind {self.device_kind!r}")
        if isinstance(self.capacity, bool) or not isinstance(self.capacity, int):
            raise PlanError("target capacity must be an integer")
        if isinstance(self.max_len, bool) or not isinstance(self.max_len, int):
            raise PlanError("target max_len must be an integer")
        if self.capacity < 1:
            raise PlanError("target capacity must be >= 1")
        if self.max_len < 1:
            raise PlanError("target max_len must be >= 1")
        if (
            isinstance(self.accelerator_count, bool)
            or not isinstance(self.accelerator_count, int)
            or self.accelerator_count < 1
        ):
            raise PlanError("target accelerator_count must be an integer >= 1")
        if not isinstance(self.sla, SLAEnvelope):
            raise PlanError("target sla must be an SLAEnvelope")

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "revision": self.revision,
            "hardware": self.hardware,
            "workload": self.workload,
            "arch": self.arch,
            "precision": self.precision,
            "device_kind": self.device_kind,
            "capacity": self.capacity,
            "max_len": self.max_len,
            "served_model_name": self.served_model_name,
            "sla": self.sla.to_dict(),
            "accelerator_count": self.accelerator_count,
        }

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, Any],
        *,
        external_arch: str | None = None,
    ) -> TargetSpec:
        if not isinstance(value, Mapping):
            raise PlanError("target_spec must be an object")
        _reject_unknown_fields(
            value,
            {
                "model",
                "revision",
                "hardware",
                "workload",
                "arch",
                "precision",
                "device_kind",
                "capacity",
                "max_len",
                "served_model_name",
                "sla",
                "accelerator_count",
            },
            owner="target_spec",
        )
        return cls(
            model=_string(
                _field(value, "model", owner="target_spec"),
                "target_spec.model",
            ),
            revision=_string(
                _field(value, "revision", owner="target_spec", default=""),
                "target_spec.revision",
            ),
            hardware=_string(
                _field(value, "hardware", owner="target_spec"),
                "target_spec.hardware",
            ),
            workload=_string(
                _field(value, "workload", owner="target_spec"),
                "target_spec.workload",
            ),
            arch=_string(
                _field(value, "arch", owner="target_spec"),
                "target_spec.arch",
            ),
            precision=_string(
                _field(value, "precision", owner="target_spec"),
                "target_spec.precision",
            ),
            device_kind=_string(
                _field(value, "device_kind", owner="target_spec"),
                "target_spec.device_kind",
            ),
            capacity=_integer(
                _field(value, "capacity", owner="target_spec"),
                "target_spec.capacity",
            ),
            max_len=_integer(
                _field(value, "max_len", owner="target_spec"),
                "target_spec.max_len",
            ),
            served_model_name=_string(
                _field(
                    value,
                    "served_model_name",
                    owner="target_spec",
                    default="",
                ),
                "target_spec.served_model_name",
            ),
            sla=SLAEnvelope.from_dict(
                _field(value, "sla", owner="target_spec", default={})
            ),
            accelerator_count=_integer(
                _field(
                    value,
                    "accelerator_count",
                    owner="target_spec",
                    default=1,
                ),
                "target_spec.accelerator_count",
            ),
            external_arch=external_arch,
        )


@dataclass(frozen=True)
class CapabilitySnapshot:
    """The runtime capabilities used as deterministic planner input."""

    device_kind: str
    flashinfer: bool = False
    sgl_kernel: bool = False
    sglang_jit: bool = False
    triton: bool = False
    fa4: bool = False
    deepgemm: bool = False
    attributes: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.device_kind, str):
            raise PlanError("capability device_kind must be a string")
        if self.device_kind not in _DEVICE_KINDS:
            raise PlanError(f"unsupported capability device_kind {self.device_kind!r}")
        for name in (
            "flashinfer",
            "sgl_kernel",
            "sglang_jit",
            "triton",
            "fa4",
            "deepgemm",
        ):
            if not isinstance(getattr(self, name), bool):
                raise PlanError(f"capability {name} must be a boolean")
        if list(self.attributes) != sorted(self.attributes):
            raise PlanError("capability attributes must be sorted")
        names = [name for name, _value in self.attributes]
        if len(names) != len(set(names)):
            raise PlanError("capability attribute names must be unique")
        if any(
            not isinstance(name, str) or not isinstance(value, str)
            for name, value in self.attributes
        ):
            raise PlanError("capability attribute names and values must be strings")
        attribute_map = dict(self.attributes)
        for feature in DEEPGEMM_FEATURES:
            value = attribute_map.get(feature)
            if value is not None and value not in {"0", "1"}:
                raise PlanError(
                    f"capability attribute {feature} must be the string '0' or '1'"
                )
        if (
            any(attribute_map.get(feature) == "1" for feature in DEEPGEMM_FEATURES)
            and not self.deepgemm
        ):
            raise PlanError(
                "a DeepGEMM feature cannot be available when the generic "
                "DeepGEMM capability is false"
            )

    @classmethod
    def detect(cls, device_kind: str) -> CapabilitySnapshot:
        """Probe importable libraries once, before an engine is constructed."""
        deepgemm_fp8 = device_kind == "cuda" and _deepgemm_fp8_prerequisites_available()
        deepgemm_source_swiglu = (
            device_kind == "cuda" and _deepgemm_source_swiglu_prerequisites_available()
        )
        deepgemm = (
            _module_available("deep_gemm")
            or _module_available("deep_gemm_enginetailor")
            or deepgemm_fp8
            or deepgemm_source_swiglu
        )
        return cls(
            device_kind=device_kind,
            flashinfer=_module_available("flashinfer"),
            sgl_kernel=_module_available("sgl_kernel"),
            sglang_jit=(
                device_kind == "cuda" and _sglang_jit_prerequisites_available()
            ),
            triton=_module_available("triton"),
            fa4=_module_available("flash_attn.cute"),
            deepgemm=deepgemm,
            attributes=(
                (DEEPGEMM_FP8_FEATURE, "1" if deepgemm_fp8 else "0"),
                (
                    DEEPGEMM_SOURCE_SWIGLU_FEATURE,
                    "1" if deepgemm_source_swiglu else "0",
                ),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_kind": self.device_kind,
            "flashinfer": self.flashinfer,
            "sgl_kernel": self.sgl_kernel,
            "sglang_jit": self.sglang_jit,
            "triton": self.triton,
            "fa4": self.fa4,
            "deepgemm": self.deepgemm,
            "attributes": dict(self.attributes),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CapabilitySnapshot:
        if not isinstance(value, Mapping):
            raise PlanError("capability_snapshot must be an object")
        _reject_unknown_fields(
            value,
            {
                "device_kind",
                "flashinfer",
                "sgl_kernel",
                "sglang_jit",
                "triton",
                "fa4",
                "deepgemm",
                "attributes",
            },
            owner="capability_snapshot",
        )
        attributes = _field(
            value,
            "attributes",
            owner="capability_snapshot",
            default={},
        )
        if not isinstance(attributes, Mapping):
            raise PlanError("capability attributes must be an object")
        if any(
            not isinstance(name, str) or not isinstance(item, str)
            for name, item in attributes.items()
        ):
            raise PlanError("capability attribute names and values must be strings")
        return cls(
            device_kind=_string(
                _field(value, "device_kind", owner="capability_snapshot"),
                "capability_snapshot.device_kind",
            ),
            flashinfer=_boolean(
                _field(
                    value,
                    "flashinfer",
                    owner="capability_snapshot",
                    default=False,
                ),
                "capability_snapshot.flashinfer",
            ),
            sgl_kernel=_boolean(
                _field(
                    value,
                    "sgl_kernel",
                    owner="capability_snapshot",
                    default=False,
                ),
                "capability_snapshot.sgl_kernel",
            ),
            sglang_jit=_boolean(
                _field(
                    value,
                    "sglang_jit",
                    owner="capability_snapshot",
                    default=False,
                ),
                "capability_snapshot.sglang_jit",
            ),
            triton=_boolean(
                _field(
                    value,
                    "triton",
                    owner="capability_snapshot",
                    default=False,
                ),
                "capability_snapshot.triton",
            ),
            fa4=_boolean(
                _field(value, "fa4", owner="capability_snapshot", default=False),
                "capability_snapshot.fa4",
            ),
            deepgemm=_boolean(
                _field(
                    value,
                    "deepgemm",
                    owner="capability_snapshot",
                    default=False,
                ),
                "capability_snapshot.deepgemm",
            ),
            attributes=tuple(sorted(attributes.items())),
        )


@dataclass(frozen=True)
class GraphExecutionPlan:
    prefill_mode: str
    batched_attention_backend: str
    use_decode_buckets: bool
    use_exact_decode: bool
    use_combined_kv: bool
    allow_identical_fastpath: bool
    use_attention_scale: bool
    batched_prefill: bool
    uniform_index: bool
    batched_prefill_graph: bool
    decode_bucket_sizes: tuple[int, ...]
    attention_scale_bucket_sizes: tuple[int, ...]
    ragged_workspace_mb: int | None
    prefill_graph_cache_limit: int
    overlap_debug: bool

    def __post_init__(self) -> None:
        if not isinstance(self.prefill_mode, str):
            raise PlanError("prefill_mode must be a string")
        if not isinstance(self.batched_attention_backend, str):
            raise PlanError("batched_attention_backend must be a string")
        if self.prefill_mode not in {"graph", "eager", "oracle"}:
            raise PlanError(f"invalid prefill mode {self.prefill_mode!r}")
        if self.batched_attention_backend not in {"sdpa", "fa4", "flashinfer"}:
            raise PlanError(
                f"invalid batched attention backend {self.batched_attention_backend!r}"
            )
        for name in (
            "use_decode_buckets",
            "use_exact_decode",
            "use_combined_kv",
            "allow_identical_fastpath",
            "use_attention_scale",
            "batched_prefill",
            "uniform_index",
            "batched_prefill_graph",
            "overlap_debug",
        ):
            if not isinstance(getattr(self, name), bool):
                raise PlanError(f"{name} must be a boolean")
        for name, values in (
            ("decode_bucket_sizes", self.decode_bucket_sizes),
            ("attention_scale_bucket_sizes", self.attention_scale_bucket_sizes),
        ):
            if not isinstance(values, tuple):
                raise PlanError(f"{name} must be a tuple")
            if not values or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 1
                for value in values
            ):
                raise PlanError(f"{name} must contain positive integers")
            if len(values) != len(set(values)):
                raise PlanError(f"{name} must not contain duplicates")
        if self.ragged_workspace_mb is not None and (
            isinstance(self.ragged_workspace_mb, bool)
            or not isinstance(self.ragged_workspace_mb, int)
            or self.ragged_workspace_mb < 1
        ):
            raise PlanError("ragged_workspace_mb must be >= 1 when supplied")
        if (
            isinstance(self.prefill_graph_cache_limit, bool)
            or not isinstance(self.prefill_graph_cache_limit, int)
            or self.prefill_graph_cache_limit < 0
        ):
            raise PlanError("prefill_graph_cache_limit must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "prefill_mode": self.prefill_mode,
            "batched_attention_backend": self.batched_attention_backend,
            "use_decode_buckets": self.use_decode_buckets,
            "use_exact_decode": self.use_exact_decode,
            "use_combined_kv": self.use_combined_kv,
            "allow_identical_fastpath": self.allow_identical_fastpath,
            "use_attention_scale": self.use_attention_scale,
            "batched_prefill": self.batched_prefill,
            "uniform_index": self.uniform_index,
            "batched_prefill_graph": self.batched_prefill_graph,
            "decode_bucket_sizes": list(self.decode_bucket_sizes),
            "attention_scale_bucket_sizes": list(self.attention_scale_bucket_sizes),
            "ragged_workspace_mb": self.ragged_workspace_mb,
            "prefill_graph_cache_limit": self.prefill_graph_cache_limit,
            "overlap_debug": self.overlap_debug,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> GraphExecutionPlan:
        if not isinstance(value, Mapping):
            raise PlanError("graph must be an object")
        _reject_unknown_fields(
            value,
            {
                "prefill_mode",
                "batched_attention_backend",
                "use_decode_buckets",
                "use_exact_decode",
                "use_combined_kv",
                "allow_identical_fastpath",
                "use_attention_scale",
                "batched_prefill",
                "uniform_index",
                "batched_prefill_graph",
                "decode_bucket_sizes",
                "attention_scale_bucket_sizes",
                "ragged_workspace_mb",
                "prefill_graph_cache_limit",
                "overlap_debug",
            },
            owner="graph",
        )
        workspace = _field(
            value,
            "ragged_workspace_mb",
            owner="graph",
            default=None,
        )
        decode_sizes = _field(value, "decode_bucket_sizes", owner="graph")
        attention_sizes = _field(
            value,
            "attention_scale_bucket_sizes",
            owner="graph",
        )
        if not isinstance(decode_sizes, list) or not isinstance(attention_sizes, list):
            raise PlanError("graph bucket sizes must be arrays")
        return cls(
            prefill_mode=_string(
                _field(value, "prefill_mode", owner="graph"),
                "graph.prefill_mode",
            ),
            batched_attention_backend=_string(
                _field(value, "batched_attention_backend", owner="graph"),
                "graph.batched_attention_backend",
            ),
            use_decode_buckets=_boolean(
                _field(value, "use_decode_buckets", owner="graph"),
                "graph.use_decode_buckets",
            ),
            use_exact_decode=_boolean(
                _field(value, "use_exact_decode", owner="graph"),
                "graph.use_exact_decode",
            ),
            use_combined_kv=_boolean(
                _field(value, "use_combined_kv", owner="graph"),
                "graph.use_combined_kv",
            ),
            allow_identical_fastpath=_boolean(
                _field(value, "allow_identical_fastpath", owner="graph"),
                "graph.allow_identical_fastpath",
            ),
            use_attention_scale=_boolean(
                _field(value, "use_attention_scale", owner="graph"),
                "graph.use_attention_scale",
            ),
            batched_prefill=_boolean(
                _field(value, "batched_prefill", owner="graph"),
                "graph.batched_prefill",
            ),
            uniform_index=_boolean(
                _field(value, "uniform_index", owner="graph"),
                "graph.uniform_index",
            ),
            batched_prefill_graph=_boolean(
                _field(value, "batched_prefill_graph", owner="graph"),
                "graph.batched_prefill_graph",
            ),
            decode_bucket_sizes=tuple(
                _integer(item, "graph.decode_bucket_sizes[]") for item in decode_sizes
            ),
            attention_scale_bucket_sizes=tuple(
                _integer(item, "graph.attention_scale_bucket_sizes[]")
                for item in attention_sizes
            ),
            ragged_workspace_mb=(
                None
                if workspace is None
                else _integer(workspace, "graph.ragged_workspace_mb")
            ),
            prefill_graph_cache_limit=_integer(
                _field(value, "prefill_graph_cache_limit", owner="graph"),
                "graph.prefill_graph_cache_limit",
            ),
            overlap_debug=_boolean(
                _field(value, "overlap_debug", owner="graph"),
                "graph.overlap_debug",
            ),
        )


@dataclass(frozen=True)
class ServeExecutionPlan:
    continuous_batch: bool
    batched_prefill: bool
    llama_g1_prefill: bool
    qwen_two_graph_mode: str
    pad_bucket: bool
    pad_max_ratio: float
    admit_gather_ms: float
    retire_overlap: bool
    sse_async_delivery: bool
    serialized_decode_graph: bool

    def __post_init__(self) -> None:
        if not isinstance(self.qwen_two_graph_mode, str):
            raise PlanError("qwen_two_graph_mode must be a string")
        for name in (
            "continuous_batch",
            "batched_prefill",
            "llama_g1_prefill",
            "pad_bucket",
            "retire_overlap",
            "sse_async_delivery",
            "serialized_decode_graph",
        ):
            if not isinstance(getattr(self, name), bool):
                raise PlanError(f"{name} must be a boolean")
        if self.qwen_two_graph_mode not in {"0", "1", "auto"}:
            raise PlanError(
                "qwen_two_graph_mode must be one of 0|1|auto; "
                f"got {self.qwen_two_graph_mode!r}"
            )
        for name in ("pad_max_ratio", "admit_gather_ms"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise PlanError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise PlanError(f"{name} must be finite")
        if self.pad_max_ratio < 1.0:
            raise PlanError("pad_max_ratio must be >= 1.0")
        if self.admit_gather_ms < 0.0:
            raise PlanError("admit_gather_ms must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "continuous_batch": self.continuous_batch,
            "batched_prefill": self.batched_prefill,
            "llama_g1_prefill": self.llama_g1_prefill,
            "qwen_two_graph_mode": self.qwen_two_graph_mode,
            "pad_bucket": self.pad_bucket,
            "pad_max_ratio": self.pad_max_ratio,
            "admit_gather_ms": self.admit_gather_ms,
            "retire_overlap": self.retire_overlap,
            "sse_async_delivery": self.sse_async_delivery,
            "serialized_decode_graph": self.serialized_decode_graph,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ServeExecutionPlan:
        if not isinstance(value, Mapping):
            raise PlanError("serve must be an object")
        _reject_unknown_fields(
            value,
            {
                "continuous_batch",
                "batched_prefill",
                "llama_g1_prefill",
                "qwen_two_graph_mode",
                "pad_bucket",
                "pad_max_ratio",
                "admit_gather_ms",
                "retire_overlap",
                "sse_async_delivery",
                "serialized_decode_graph",
            },
            owner="serve",
        )
        return cls(
            continuous_batch=_boolean(
                _field(value, "continuous_batch", owner="serve"),
                "serve.continuous_batch",
            ),
            batched_prefill=_boolean(
                _field(value, "batched_prefill", owner="serve"),
                "serve.batched_prefill",
            ),
            llama_g1_prefill=_boolean(
                _field(value, "llama_g1_prefill", owner="serve"),
                "serve.llama_g1_prefill",
            ),
            qwen_two_graph_mode=_string(
                _field(value, "qwen_two_graph_mode", owner="serve"),
                "serve.qwen_two_graph_mode",
            ),
            pad_bucket=_boolean(
                _field(value, "pad_bucket", owner="serve"),
                "serve.pad_bucket",
            ),
            pad_max_ratio=_number_value(
                _field(value, "pad_max_ratio", owner="serve"),
                "serve.pad_max_ratio",
            ),
            admit_gather_ms=_number_value(
                _field(value, "admit_gather_ms", owner="serve"),
                "serve.admit_gather_ms",
            ),
            retire_overlap=_boolean(
                _field(value, "retire_overlap", owner="serve"),
                "serve.retire_overlap",
            ),
            sse_async_delivery=_boolean(
                _field(value, "sse_async_delivery", owner="serve"),
                "serve.sse_async_delivery",
            ),
            serialized_decode_graph=_boolean(
                _field(value, "serialized_decode_graph", owner="serve"),
                "serve.serialized_decode_graph",
            ),
        )


@dataclass(frozen=True)
class KVCacheExecutionPlan:
    """Immutable cache-layout and paged-attention decisions."""

    layout: str = "contiguous"
    page_size: int = 0
    total_pages: int = 0
    prefix_cache: bool = False
    attention_backend: str = "contiguous"

    def __post_init__(self) -> None:
        if self.layout not in {"contiguous", "paged"}:
            raise PlanError(f"invalid KV cache layout {self.layout!r}")
        if self.attention_backend not in {
            "contiguous",
            "compatibility",
            "reference",
            "flashinfer",
        }:
            raise PlanError(f"invalid KV attention backend {self.attention_backend!r}")
        for name in ("page_size", "total_pages"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise PlanError(f"KV {name} must be an integer >= 0")
        if not isinstance(self.prefix_cache, bool):
            raise PlanError("KV prefix_cache must be a boolean")
        if self.layout == "contiguous":
            if (
                self.page_size != 0
                or self.total_pages != 0
                or self.prefix_cache
                or self.attention_backend != "contiguous"
            ):
                raise PlanError(
                    "contiguous KV cannot carry paged allocation or backend policy"
                )
        elif (
            self.page_size not in {16, 32, 64}
            or self.total_pages < 1
            or self.attention_backend == "contiguous"
        ):
            raise PlanError(
                "paged KV requires page_size 16|32|64, positive total_pages, "
                "and a paged attention backend"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "layout": self.layout,
            "page_size": self.page_size,
            "total_pages": self.total_pages,
            "prefix_cache": self.prefix_cache,
            "attention_backend": self.attention_backend,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> KVCacheExecutionPlan:
        if not isinstance(value, Mapping):
            raise PlanError("kv_cache must be an object")
        expected = {
            "layout",
            "page_size",
            "total_pages",
            "prefix_cache",
            "attention_backend",
        }
        _reject_unknown_fields(value, expected, owner="kv_cache")
        return cls(
            layout=_string(
                _field(value, "layout", owner="kv_cache"), "kv_cache.layout"
            ),
            page_size=_integer(
                _field(value, "page_size", owner="kv_cache"),
                "kv_cache.page_size",
            ),
            total_pages=_integer(
                _field(value, "total_pages", owner="kv_cache"),
                "kv_cache.total_pages",
            ),
            prefix_cache=_boolean(
                _field(value, "prefix_cache", owner="kv_cache"),
                "kv_cache.prefix_cache",
            ),
            attention_backend=_string(
                _field(value, "attention_backend", owner="kv_cache"),
                "kv_cache.attention_backend",
            ),
        )


@dataclass(frozen=True)
class ParallelExecutionPlan:
    """Target-bound scale-out decision delegated to one engine provider."""

    provider: str = "local"
    provider_api: str = "enginetailor.engine-provider/1.0"
    world_size: int = 1
    tensor_parallel_size: int = 1
    collective_backend: str = "none"

    def __post_init__(self) -> None:
        for name in ("provider", "provider_api", "collective_backend"):
            value = getattr(self, name)
            if (
                not isinstance(value, str)
                or not value
                or value != value.strip()
                or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", value) is None
            ):
                raise PlanError(f"parallel {name} must be a canonical identifier")
        if self.provider_api != "enginetailor.engine-provider/1.0":
            raise PlanError(f"unsupported engine provider API {self.provider_api!r}")
        for name in ("world_size", "tensor_parallel_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise PlanError(f"parallel {name} must be an integer >= 1")
        if self.world_size % self.tensor_parallel_size != 0:
            raise PlanError("tensor_parallel_size must divide world_size")
        if self.provider == "local" and (
            self.world_size != 1
            or self.tensor_parallel_size != 1
            or self.collective_backend != "none"
        ):
            raise PlanError("the local provider supports only single-rank execution")
        if self.world_size == 1 and self.collective_backend != "none":
            raise PlanError("single-rank execution cannot select a collective backend")
        if self.world_size > 1 and self.collective_backend == "none":
            raise PlanError("multi-rank execution requires a collective backend")

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "provider_api": self.provider_api,
            "world_size": self.world_size,
            "tensor_parallel_size": self.tensor_parallel_size,
            "collective_backend": self.collective_backend,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ParallelExecutionPlan:
        if not isinstance(value, Mapping):
            raise PlanError("parallel must be an object")
        expected = {
            "provider",
            "provider_api",
            "world_size",
            "tensor_parallel_size",
            "collective_backend",
        }
        _reject_unknown_fields(value, expected, owner="parallel")
        return cls(
            provider=_string(_field(value, "provider", owner="parallel"), "parallel.provider"),
            provider_api=_string(
                _field(value, "provider_api", owner="parallel"),
                "parallel.provider_api",
            ),
            world_size=_integer(
                _field(value, "world_size", owner="parallel"),
                "parallel.world_size",
            ),
            tensor_parallel_size=_integer(
                _field(value, "tensor_parallel_size", owner="parallel"),
                "parallel.tensor_parallel_size",
            ),
            collective_backend=_string(
                _field(value, "collective_backend", owner="parallel"),
                "parallel.collective_backend",
            ),
        )


@dataclass(frozen=True)
class ExecutionPlan:
    """A canonical, replayable set of runtime decisions."""

    target: TargetSpec
    capabilities: CapabilitySnapshot
    model: Any
    graph: GraphExecutionPlan
    serve: ServeExecutionPlan
    kv_cache: KVCacheExecutionPlan = field(default_factory=KVCacheExecutionPlan)
    parallel: ParallelExecutionPlan = field(default_factory=ParallelExecutionPlan)
    schema_version: int = PLAN_SCHEMA_VERSION
    planner_name: str = "enginetailor"
    planner_version: int = 1
    compatibility_mode: str = "legacy-env-adapter"
    model_plan_plugin: InitVar[ModelPlanPlugin | None] = None

    def __post_init__(self, model_plan_plugin: ModelPlanPlugin | None) -> None:
        if not isinstance(self.target, TargetSpec):
            raise PlanError("execution plan target must be a TargetSpec")
        if not isinstance(self.capabilities, CapabilitySnapshot):
            raise PlanError("execution plan capabilities must be a CapabilitySnapshot")
        if not isinstance(self.graph, GraphExecutionPlan):
            raise PlanError("execution plan graph must be a GraphExecutionPlan")
        if not isinstance(self.serve, ServeExecutionPlan):
            raise PlanError("execution plan serve must be a ServeExecutionPlan")
        if not isinstance(self.kv_cache, KVCacheExecutionPlan):
            raise PlanError("execution plan kv_cache must be a KVCacheExecutionPlan")
        if not isinstance(self.parallel, ParallelExecutionPlan):
            raise PlanError("execution plan parallel must be a ParallelExecutionPlan")
        if isinstance(self.schema_version, bool) or not isinstance(
            self.schema_version,
            int,
        ):
            raise PlanError("execution-plan schema_version must be an integer")
        if self.schema_version not in SUPPORTED_PLAN_SCHEMA_VERSIONS:
            raise PlanError(f"unsupported execution-plan schema {self.schema_version}")
        if self.target.arch != self.model.kind:
            raise PlanError(
                f"target arch {self.target.arch!r} != model plan {self.model.kind!r}"
            )
        if not isinstance(getattr(self.model, "options", None), RuntimeOptions):
            raise PlanError("model plan must carry immutable legacy options")
        if self.target.device_kind != self.capabilities.device_kind:
            raise PlanError("target and capability device kinds differ")
        if self.schema_version >= 2:
            _validate_target_capability_identity(self.target, self.capabilities)
        if self.parallel.world_size != self.target.accelerator_count:
            raise PlanError(
                "parallel world_size must equal target accelerator_count"
            )
        if self.schema_version < 5 and (
            self.target.accelerator_count != 1
            or self.parallel != ParallelExecutionPlan()
        ):
            raise PlanError("legacy execution plans cannot carry scale-out decisions")
        if not isinstance(self.planner_name, str) or not self.planner_name.strip():
            raise PlanError("planner_name must be a non-empty string")
        if isinstance(self.planner_version, bool) or not isinstance(
            self.planner_version, int
        ):
            raise PlanError("planner_version must be an integer")
        if self.planner_version < 1:
            raise PlanError("planner_version must be >= 1")
        if not isinstance(self.compatibility_mode, str):
            raise PlanError("compatibility_mode must be a string")
        if self.compatibility_mode != "legacy-env-adapter":
            raise PlanError(
                f"unsupported compatibility_mode {self.compatibility_mode!r}"
            )
        _validate_execution_plan_semantics(
            self,
            model_plan_plugin=model_plan_plugin,
        )

    def semantic_dict(self) -> dict[str, Any]:
        model_value = self.model.to_dict()
        target_value = self.target.to_dict()
        if self.schema_version < 4:
            # SLAEnvelope was introduced in schema v4.  Omitting it here keeps
            # historical V1/V2/V3 canonical bytes and plan hashes stable.
            target_value.pop("sla", None)
        if self.schema_version < 5:
            target_value.pop("accelerator_count", None)
        if self.schema_version == 1 and self.model.kind == "qwen3":
            # Plan schema v1 predates the explicit source-SwiGLU shape
            # portfolio. Preserve its exact canonical bytes/hash while the
            # in-memory model receives the historical constants.
            model_value.pop("source_swiglu_min_tokens", None)
            model_value.pop("source_swiglu_shape_fallback", None)
        value = {
            "schema_version": self.schema_version,
            "kind": PLAN_KIND,
            "planner": {
                "name": self.planner_name,
                "version": self.planner_version,
            },
            "target_spec": target_value,
            "capability_snapshot": self.capabilities.to_dict(),
            "model": model_value,
            "graph": self.graph.to_dict(),
            "serve": self.serve.to_dict(),
            "compatibility": {
                "mode": self.compatibility_mode,
                "runtime_environment": self.model.options.to_dict(),
            },
        }
        if self.schema_version >= 3:
            value["kv_cache"] = self.kv_cache.to_dict()
        if self.schema_version >= 5:
            value["parallel"] = self.parallel.to_dict()
        return value

    @property
    def plan_hash(self) -> str:
        return hashlib.sha256(_canonical_bytes(self.semantic_dict())).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        value = self.semantic_dict()
        value["plan_hash"] = self.plan_hash
        return value

    def to_json_bytes(self) -> bytes:
        return _canonical_bytes(self.to_dict())

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, Any],
        *,
        model_plan_plugin: ModelPlanPlugin | None = None,
    ) -> ExecutionPlan:
        if not isinstance(value, Mapping):
            raise PlanError("execution plan must be an object")
        _reject_unknown_fields(
            value,
            {
                "schema_version",
                "kind",
                "planner",
                "target_spec",
                "capability_snapshot",
                "model",
                "graph",
                "serve",
                "kv_cache",
                "parallel",
                "compatibility",
                "plan_hash",
            },
            owner="execution_plan",
        )
        schema_version = _integer(
            _field(value, "schema_version", owner="execution_plan"),
            "execution_plan.schema_version",
        )
        if schema_version not in SUPPORTED_PLAN_SCHEMA_VERSIONS:
            raise PlanError("unsupported execution-plan schema")
        if schema_version < 3 and "kv_cache" in value:
            raise PlanError("execution-plan schemas v1/v2 cannot carry kv_cache")
        target_value = _field(value, "target_spec", owner="execution_plan")
        if not isinstance(target_value, Mapping):
            raise PlanError("execution-plan target_spec must be an object")
        if schema_version < 4 and "sla" in target_value:
            raise PlanError("execution-plan schemas v1/v2/v3 cannot carry SLA")
        if schema_version >= 4 and "sla" not in target_value:
            raise PlanError("execution-plan schema v4 requires target_spec.sla")
        if schema_version < 5 and "accelerator_count" in target_value:
            raise PlanError(
                "execution-plan schemas v1/v2/v3/v4 cannot carry accelerator_count"
            )
        if schema_version >= 5 and "accelerator_count" not in target_value:
            raise PlanError(
                "execution-plan schema v5 requires target_spec.accelerator_count"
            )
        if schema_version < 5 and "parallel" in value:
            raise PlanError("execution-plan schemas v1/v2/v3/v4 cannot carry parallel")
        if schema_version >= 5 and "parallel" not in value:
            raise PlanError("execution-plan schema v5 requires parallel")
        kind = _string(
            _field(value, "kind", owner="execution_plan"),
            "execution_plan.kind",
        )
        if kind != PLAN_KIND:
            raise PlanError("execution-plan kind is invalid")
        planner = _field(value, "planner", owner="execution_plan")
        if not isinstance(planner, Mapping):
            raise PlanError("execution-plan planner must be an object")
        _reject_unknown_fields(
            planner,
            {"name", "version"},
            owner="execution_plan.planner",
        )
        model_value = _field(value, "model", owner="execution_plan")
        if not isinstance(model_value, Mapping):
            raise PlanError("execution-plan model must be an object")
        if model_value.get("kind") == "qwen3":
            from enginetailor.models.qwen3.plan import Qwen3ModelPlan

            model = Qwen3ModelPlan.from_dict(model_value)
        elif model_value.get("kind") == "llama":
            from enginetailor.models.llama.plan import LlamaModelPlan

            model = LlamaModelPlan.from_dict(model_value)
        else:
            model_kind = model_value.get("kind")
            if model_plan_plugin is not None:
                if not isinstance(model_plan_plugin, ModelPlanPlugin):
                    raise PlanError(
                        "explicit model-plan plugin does not implement ModelPlanPlugin"
                    )
                if model_plan_plugin.arch != model_kind:
                    raise PlanError(
                        "explicit model-plan plugin arch differs from the plan"
                    )
                reader = model_plan_plugin.from_dict
            else:
                reader = _REGISTERED_ARCH_READERS.get(model_kind)
            if reader is None:
                if model_kind in _REGISTERED_ARCH_PLANS:
                    raise PlanError(
                        f"model-plan kind {model_kind!r} has no registered JSON reader"
                    )
                raise PlanError(f"unknown model-plan kind {model_kind!r}")
            try:
                model = reader(model_value)
            except PlanError:
                raise
            except Exception as exc:
                raise PlanError(
                    f"model-plan reader for {model_kind!r} failed: {exc}"
                ) from exc
            if getattr(model, "kind", None) != model_kind:
                raise PlanError(
                    f"model-plan reader for {model_kind!r} returned a different kind"
                )
            if not isinstance(getattr(model, "options", None), RuntimeOptions):
                raise PlanError(
                    f"model-plan reader for {model_kind!r} returned invalid options"
                )
            to_dict = getattr(model, "to_dict", None)
            if not callable(to_dict) or to_dict() != dict(model_value):
                raise PlanError(
                    f"model-plan reader for {model_kind!r} is not canonical"
                )
        compatibility = _field(
            value,
            "compatibility",
            owner="execution_plan",
        )
        if not isinstance(compatibility, Mapping):
            raise PlanError("execution-plan compatibility must be an object")
        _reject_unknown_fields(
            compatibility,
            {"mode", "runtime_environment"},
            owner="execution_plan.compatibility",
        )
        compatibility_options = RuntimeOptions.from_dict(
            _field(
                compatibility,
                "runtime_environment",
                owner="execution_plan.compatibility",
            )
        )
        if compatibility_options != model.options:
            raise PlanError(
                "compatibility runtime_environment disagrees with model runtime_options"
            )
        plan = cls(
            target=TargetSpec.from_dict(
                target_value,
                external_arch=(
                    model_plan_plugin.arch
                    if model_plan_plugin is not None
                    else None
                ),
            ),
            capabilities=CapabilitySnapshot.from_dict(
                _field(value, "capability_snapshot", owner="execution_plan")
            ),
            model=model,
            graph=GraphExecutionPlan.from_dict(
                _field(value, "graph", owner="execution_plan")
            ),
            serve=ServeExecutionPlan.from_dict(
                _field(value, "serve", owner="execution_plan")
            ),
            kv_cache=(
                KVCacheExecutionPlan.from_dict(
                    _field(value, "kv_cache", owner="execution_plan")
                )
                if schema_version >= 3
                else KVCacheExecutionPlan()
            ),
            parallel=(
                ParallelExecutionPlan.from_dict(
                    _field(value, "parallel", owner="execution_plan")
                )
                if schema_version >= 5
                else ParallelExecutionPlan()
            ),
            schema_version=schema_version,
            planner_name=_string(
                _field(planner, "name", owner="execution_plan.planner"),
                "execution_plan.planner.name",
            ),
            planner_version=_integer(
                _field(planner, "version", owner="execution_plan.planner"),
                "execution_plan.planner.version",
            ),
            compatibility_mode=_string(
                _field(
                    compatibility,
                    "mode",
                    owner="execution_plan.compatibility",
                ),
                "execution_plan.compatibility.mode",
            ),
            model_plan_plugin=model_plan_plugin,
        )
        recorded = value.get("plan_hash")
        if recorded is not None:
            recorded = _string(recorded, "execution_plan.plan_hash")
        if recorded is not None and recorded != plan.plan_hash:
            raise PlanError(
                f"execution-plan hash mismatch: expected {recorded}, "
                f"computed {plan.plan_hash}"
            )
        return plan

    @classmethod
    def from_json_bytes(
        cls,
        raw: bytes,
        *,
        model_plan_plugin: ModelPlanPlugin | None = None,
    ) -> ExecutionPlan:
        try:
            value = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PlanError(f"invalid execution-plan JSON: {exc}") from exc
        if not isinstance(value, Mapping):
            raise PlanError("execution-plan JSON must contain an object")
        plan = cls.from_dict(value, model_plan_plugin=model_plan_plugin)
        if raw != plan.to_json_bytes():
            raise PlanError("execution-plan JSON is not canonical")
        return plan


def compile_model_plan(
    arch: str,
    *,
    capabilities: CapabilitySnapshot,
    options: RuntimeOptions,
    precision: str = "bf16",
    model_plan_plugin: ModelPlanPlugin | None = None,
) -> Any:
    """Resolve model-family implementation bindings before model construction."""
    if arch == "qwen3":
        from enginetailor.models.qwen3.plan import compile_qwen3_model_plan

        return compile_qwen3_model_plan(
            capabilities=capabilities,
            options=options,
            precision=precision,
        )
    if arch == "llama":
        from enginetailor.models.llama.plan import compile_llama_model_plan

        return compile_llama_model_plan(
            capabilities=capabilities,
            options=options,
            precision=precision,
        )
    if model_plan_plugin is not None:
        if not isinstance(model_plan_plugin, ModelPlanPlugin):
            raise PlanError(
                "explicit model-plan plugin does not implement ModelPlanPlugin"
            )
        if model_plan_plugin.arch != arch:
            raise PlanError("explicit model-plan plugin arch differs from target arch")
        compile_plan = model_plan_plugin.compile
    else:
        compile_plan = _REGISTERED_ARCH_PLANS.get(arch)
    if compile_plan is not None:
        try:
            plan = compile_plan(
                capabilities=capabilities,
                options=options,
                precision=precision,
            )
        except PlanError:
            raise
        except Exception as exc:
            raise PlanError(f"registered plan compiler for {arch!r} failed: {exc}") from exc
        kind = getattr(plan, "kind", None)
        if kind != arch:
            raise PlanError(
                f"registered plan for {arch!r} returned kind {kind!r}; "
                "a model plan must be tagged with its own arch"
            )
        if not isinstance(getattr(plan, "options", None), RuntimeOptions):
            raise PlanError(
                f"registered plan for {arch!r} must carry immutable legacy options"
            )
        if not callable(getattr(plan, "to_dict", None)):
            raise PlanError(f"registered plan for {arch!r} must implement to_dict()")
        return plan
    raise PlanError(f"unsupported model arch {arch!r}")


def compile_graph_plan(
    target: TargetSpec,
    *,
    capabilities: CapabilitySnapshot,
    model: Any,
    options: RuntimeOptions,
    serving: bool,
) -> GraphExecutionPlan:
    """Resolve graph/capture/memory choices for the target service shape."""
    if options.enabled("ENGINETAILOR_PREFILL_ORACLE", False):
        prefill_mode = "oracle"
    elif options.enabled("ENGINETAILOR_PREFILL_EAGER", False):
        prefill_mode = "eager"
    else:
        prefill_mode = "graph"

    fp8_prefill = getattr(model, "kind", None) == "qwen3" and getattr(
        model, "prefill_gemm", "bf16"
    ) in {"fp8", "auto"}
    default_attn = (
        "sdpa"
        if fp8_prefill
        else (
            "fa4" if capabilities.fa4 and capabilities.device_kind == "cuda" else "sdpa"
        )
    )
    batched_attn = options.choice(
        "ENGINETAILOR_BATCHED_ATTN",
        default_attn,
        {"sdpa", "fa4", "flashinfer"},
        aliases={
            "auto": default_attn,
            "cudnn": "sdpa",
            "cute": "fa4",
            "flash_attn_cute": "fa4",
            "ragged": "flashinfer",
        },
    )
    if batched_attn == "fa4" and not capabilities.fa4:
        raise PlanError("ENGINETAILOR_BATCHED_ATTN=fa4 requires the FA4 capability")
    if batched_attn == "flashinfer" and not capabilities.flashinfer:
        raise PlanError(
            "ENGINETAILOR_BATCHED_ATTN=flashinfer requires the FlashInfer capability"
        )

    exact = options.enabled("ENGINETAILOR_DECODE_EXACT", False)
    bucket_requested = options.enabled("ENGINETAILOR_DECODE_BUCKETS", True)
    use_buckets = (
        bucket_requested and target.capacity >= 64 and (target.max_len <= 512 or exact)
    )
    default_identical = not serving
    default_uniform = not serving
    # An explicitly supplied per-Capsule model-plan plugin is intentionally not
    # installed in the process-global arch registry.  The compiled model slice
    # is the authority here: once it is tagged with the target arch, it is just
    # as valid as a built-in or globally registered model plan.
    attention_scale_default = serving and (
        target.arch in known_arches() or getattr(model, "kind", None) == target.arch
    )
    workspace = (
        options.integer("ENGINETAILOR_RAGGED_WS_MB", 0, minimum=1)
        if options.explicit("ENGINETAILOR_RAGGED_WS_MB")
        else None
    )
    batched_prefill_graph = options.enabled(
        "ENGINETAILOR_BATCHED_PREFILL_GRAPH",
        not serving,
    )
    return GraphExecutionPlan(
        prefill_mode=prefill_mode,
        batched_attention_backend=batched_attn,
        use_decode_buckets=use_buckets,
        use_exact_decode=exact,
        use_combined_kv=options.enabled("ENGINETAILOR_KV_COMBINED", True),
        allow_identical_fastpath=options.enabled(
            "ENGINETAILOR_IDENTICAL_BATCH_FASTPATH", default_identical
        ),
        use_attention_scale=options.enabled(
            "ENGINETAILOR_LLAMA_DECODE_ATTN_SCALE", attention_scale_default
        ),
        batched_prefill=options.enabled("ENGINETAILOR_BATCHED_PREFILL", True),
        uniform_index=options.enabled("ENGINETAILOR_UNIFORM_INDEX", default_uniform),
        batched_prefill_graph=batched_prefill_graph,
        decode_bucket_sizes=options.integer_list(
            "ENGINETAILOR_DECODE_BUCKET_SIZES",
            (96, 128, 160, 192, 224, 256, 288),
        ),
        attention_scale_bucket_sizes=options.integer_list(
            "ENGINETAILOR_DECODE_ATTN_SCALE_SIZES",
            (256, 512, 1024),
        ),
        ragged_workspace_mb=workspace,
        prefill_graph_cache_limit=8 if prefill_mode == "graph" else 0,
        overlap_debug=options.enabled("ENGINETAILOR_OVERLAP_DEBUG", False),
    )


def compile_serve_plan(
    target: TargetSpec,
    *,
    model: Any,
    graph: GraphExecutionPlan,
    options: RuntimeOptions,
) -> ServeExecutionPlan:
    continuous = target.capacity > 1 and options.enabled("ENGINETAILOR_SERVE_CBATCH", True)
    requested_batched_prefill = options.enabled(
        "ENGINETAILOR_SERVE_BATCHED_PREFILL",
        True,
    )
    if graph.prefill_mode == "oracle" and requested_batched_prefill:
        if options.explicit("ENGINETAILOR_SERVE_BATCHED_PREFILL"):
            raise PlanError(
                "ENGINETAILOR_SERVE_BATCHED_PREFILL conflicts with ENGINETAILOR_PREFILL_ORACLE"
            )
        batched_prefill = False
    else:
        batched_prefill = requested_batched_prefill
    requested_two_graph = (
        options.choice("ENGINETAILOR_SERVE_QWEN_TWO_GRAPH", "auto", {"0", "1", "auto"})
        if target.arch == "qwen3"
        else "0"
    )
    two_graph_supported = (
        continuous
        and target.arch == "qwen3"
        and target.precision == "bf16"
        and target.capacity == 16
        and target.max_len == 2048
        and graph.prefill_mode == "graph"
        and graph.use_attention_scale
        and 256 in graph.attention_scale_bucket_sizes
    )
    if requested_two_graph == "1" and not two_graph_supported:
        raise PlanError(
            "ENGINETAILOR_SERVE_QWEN_TWO_GRAPH=1 requires Qwen3/BF16/c16/max_len=2048 "
            "with continuous batching, graph prefill, and the 256-token "
            "attention-scale bucket"
        )
    two_graph = (
        "1"
        if requested_two_graph == "1"
        or (requested_two_graph == "auto" and two_graph_supported)
        else "0"
    )
    serialized_graph = (
        bool(model.decode_graph)
        if getattr(model, "kind", None) == "llama"
        else _decode_graph_enabled(options)
    )
    pad_bucket = batched_prefill and options.enabled("ENGINETAILOR_SERVE_PAD_BUCKET", True)
    return ServeExecutionPlan(
        continuous_batch=continuous,
        batched_prefill=batched_prefill,
        llama_g1_prefill=(
            target.arch == "llama"
            and options.enabled("ENGINETAILOR_SERVE_LLAMA_G1_PREFILL", True)
        ),
        qwen_two_graph_mode=two_graph,
        pad_bucket=pad_bucket,
        pad_max_ratio=options.number("ENGINETAILOR_SERVE_PAD_MAX_RATIO", 2.0, minimum=1.0),
        admit_gather_ms=options.number("ENGINETAILOR_SERVE_ADMIT_GATHER_MS", 0.0, minimum=0.0),
        retire_overlap=options.enabled("ENGINETAILOR_SERVE_DECODE_RETIRE_OVERLAP", True),
        sse_async_delivery=options.enabled("ENGINETAILOR_SERVE_SSE_ASYNC_DELIVERY", True),
        serialized_decode_graph=serialized_graph,
    )


def compile_kv_cache_plan(
    target: TargetSpec,
    *,
    capabilities: CapabilitySnapshot,
    options: RuntimeOptions,
) -> KVCacheExecutionPlan:
    """Bind cache layout and attention compatibility without runtime replanning."""
    layout = options.choice(
        "ENGINETAILOR_KV_LAYOUT",
        "contiguous",
        {"contiguous", "paged"},
        aliases={"legacy": "contiguous", "page": "paged"},
    )
    if layout == "contiguous":
        if options.explicit("ENGINETAILOR_KV_PAGE_SIZE"):
            raise PlanError("ENGINETAILOR_KV_PAGE_SIZE requires ENGINETAILOR_KV_LAYOUT=paged")
        if options.enabled("ENGINETAILOR_KV_PREFIX_CACHE", False):
            raise PlanError("ENGINETAILOR_KV_PREFIX_CACHE requires ENGINETAILOR_KV_LAYOUT=paged")
        backend = options.choice(
            "ENGINETAILOR_KV_ATTENTION_BACKEND",
            "contiguous",
            {"contiguous", "compatibility", "reference", "flashinfer"},
        )
        if backend != "contiguous":
            raise PlanError("a paged KV attention backend requires ENGINETAILOR_KV_LAYOUT=paged")
        return KVCacheExecutionPlan()

    page_size = options.integer("ENGINETAILOR_KV_PAGE_SIZE", 16, minimum=1)
    if page_size not in {16, 32, 64}:
        raise PlanError("ENGINETAILOR_KV_PAGE_SIZE must be one of 16|32|64")
    backend = options.choice(
        "ENGINETAILOR_KV_ATTENTION_BACKEND",
        "compatibility",
        {"compatibility", "reference", "flashinfer"},
        aliases={"gather": "compatibility", "paged": "flashinfer"},
    )
    if backend == "flashinfer" and not capabilities.flashinfer:
        raise PlanError(
            "ENGINETAILOR_KV_ATTENTION_BACKEND=flashinfer requires the FlashInfer capability"
        )
    pages_per_request = (target.max_len + page_size - 1) // page_size
    return KVCacheExecutionPlan(
        layout="paged",
        page_size=page_size,
        total_pages=pages_per_request * target.capacity,
        prefix_cache=options.enabled("ENGINETAILOR_KV_PREFIX_CACHE", True),
        attention_backend=backend,
    )


def _validate_execution_plan_semantics(
    plan: ExecutionPlan,
    *,
    model_plan_plugin: ModelPlanPlugin | None = None,
) -> None:
    """Recompile every slice and reject a cross-object contradiction.

    Canonical JSON and a hash prove byte integrity, not semantic validity.
    Schema-v1's compatibility mode is deterministic only when its typed slices
    are exactly the result of compiling the recorded target, capabilities, and
    validated legacy snapshot.
    """
    expected_model = compile_model_plan(
        plan.target.arch,
        capabilities=plan.capabilities,
        options=plan.model.options,
        precision=plan.target.precision,
        model_plan_plugin=model_plan_plugin,
    )
    if plan.model != expected_model:
        raise PlanError(
            "execution-plan model slice disagrees with target/capabilities/options"
        )
    expected_graph = compile_graph_plan(
        plan.target,
        capabilities=plan.capabilities,
        model=expected_model,
        options=plan.model.options,
        serving=True,
    )
    if plan.graph != expected_graph:
        raise PlanError(
            "execution-plan graph slice disagrees with target/capabilities/options"
        )
    expected_serve = compile_serve_plan(
        plan.target,
        model=expected_model,
        graph=expected_graph,
        options=plan.model.options,
    )
    expected_kv_cache = compile_kv_cache_plan(
        plan.target,
        capabilities=plan.capabilities,
        options=plan.model.options,
    )
    if expected_kv_cache.layout == "paged":
        expected_serve = replace(
            expected_serve,
            serialized_decode_graph=False,
        )
    if plan.serve != expected_serve:
        raise PlanError(
            "execution-plan serve slice disagrees with target/capabilities/options"
        )
    if plan.schema_version >= 3 and plan.kv_cache != expected_kv_cache:
        raise PlanError(
            "execution-plan kv_cache slice disagrees with target/capabilities/options"
        )
    if plan.schema_version < 3 and plan.kv_cache != KVCacheExecutionPlan():
        raise PlanError("legacy execution plans must use contiguous KV")


def compile_execution_plan(
    target: TargetSpec,
    capabilities: CapabilitySnapshot,
    *,
    environ: Mapping[str, str] | None = None,
    options: RuntimeOptions | None = None,
    parallel: ParallelExecutionPlan | None = None,
) -> ExecutionPlan:
    """Compile a target and capability snapshot into one immutable plan."""
    if target.device_kind != capabilities.device_kind:
        raise PlanError("target and capabilities refer to different device kinds")
    selected_parallel = parallel or ParallelExecutionPlan()
    if selected_parallel.world_size != target.accelerator_count:
        raise PlanError(
            "parallel world_size must equal target accelerator_count"
        )
    selected = options or RuntimeOptions.from_environment(environ)
    model = compile_model_plan(
        target.arch,
        capabilities=capabilities,
        options=selected,
        precision=target.precision,
    )
    effective_options = model.options
    graph = compile_graph_plan(
        target,
        capabilities=capabilities,
        model=model,
        options=effective_options,
        serving=True,
    )
    serve = compile_serve_plan(
        target,
        model=model,
        graph=graph,
        options=effective_options,
    )
    kv_cache = compile_kv_cache_plan(
        target,
        capabilities=capabilities,
        options=effective_options,
    )
    if kv_cache.layout == "paged":
        serve = replace(serve, serialized_decode_graph=False)
    return ExecutionPlan(
        target=target,
        capabilities=capabilities,
        model=model,
        graph=graph,
        serve=serve,
        kv_cache=kv_cache,
        parallel=selected_parallel,
    )


def runtime_model_plan(
    arch: str,
    device_kind: str,
    *,
    capabilities: CapabilitySnapshot | None = None,
    environ: Mapping[str, str] | None = None,
) -> Any:
    """Compatibility constructor for direct model users outside ``Engine``."""
    snapshot = capabilities or CapabilitySnapshot.detect(device_kind)
    options = RuntimeOptions.from_environment(environ)
    precision = (
        "fp8"
        if options.get("ENGINETAILOR_PREFILL_GEMM", "bf16").strip().lower() in {"fp8", "auto"}
        else "bf16"
    )
    return compile_model_plan(
        arch,
        capabilities=snapshot,
        options=options,
        precision=precision,
    )


def runtime_graph_plan(
    model: Any,
    batch_size: int,
    max_len: int,
    *,
    capabilities: CapabilitySnapshot | None = None,
    environ: Mapping[str, str] | None = None,
    serving: bool = False,
) -> GraphExecutionPlan:
    """Compatibility constructor for benchmark/gate decoder call sites."""
    device = str(getattr(model, "device", "cpu"))
    device_kind = (
        "cuda"
        if device.startswith("cuda")
        else ("metal" if device.startswith("mps") else "cpu")
    )
    snapshot = capabilities or CapabilitySnapshot.detect(device_kind)
    options = RuntimeOptions.from_environment(environ)
    model_plan = getattr(
        model,
        "model_plan",
        getattr(model, "execution_plan", None),
    )
    if getattr(model_plan, "kind", None) not in known_arches():
        family = "llama" if type(model).__name__ == "Llama" else "qwen3"
        model_plan = compile_model_plan(
            family,
            capabilities=snapshot,
            options=options,
            precision=(
                "fp8"
                if options.get("ENGINETAILOR_PREFILL_GEMM", "bf16").strip().lower()
                in {"fp8", "auto"}
                else "bf16"
            ),
        )
    target = TargetSpec(
        model=type(model).__name__,
        hardware=device_kind,
        workload="legacy direct decoder",
        arch=model_plan.kind,
        precision=(
            "fp8"
            if model_plan.kind == "qwen3"
            and getattr(model_plan, "prefill_gemm", "bf16") == "fp8"
            else "bf16"
        ),
        device_kind=device_kind,
        capacity=batch_size,
        max_len=max_len,
    )
    return compile_graph_plan(
        target,
        capabilities=snapshot,
        model=model_plan,
        options=options,
        serving=serving,
    )
