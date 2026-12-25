from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace

import pytest

from enginetailor.engine_plan import (
    DEEPGEMM_FP8_FEATURE,
    DEEPGEMM_SOURCE_SWIGLU_FEATURE,
    CapabilitySnapshot,
    ExecutionPlan,
    KVCacheExecutionPlan,
    RuntimeOptions,
    ParallelExecutionPlan,
    PlanError,
    SLAEnvelope,
    TargetSpec,
    assert_runtime_environment,
    compile_execution_plan,
    compile_graph_plan,
    compile_model_plan,
    project_runtime_environment,
    register_arch,
)
from enginetailor.models.llama.plan import LlamaModelPlan
from enginetailor.models.qwen3.plan import Qwen3ModelPlan


def _refresh_plan_hash(value: dict[str, object]) -> None:
    """Re-sign a tampered plan so tests exercise semantics, not hash integrity."""
    semantic = dict(value)
    semantic.pop("plan_hash", None)
    raw = (
        json.dumps(
            semantic,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode()
    value["plan_hash"] = hashlib.sha256(raw).hexdigest()


def _target(
    *,
    arch: str = "qwen3",
    capacity: int = 64,
    max_len: int = 512,
    precision: str = "bf16",
    device_kind: str = "cuda",
) -> TargetSpec:
    return TargetSpec(
        model="Qwen3-4B" if arch == "qwen3" else "Llama-3.1-8B",
        revision="0123456789abcdef",
        hardware="1x NVIDIA SM100",
        workload="OpenAI serving, concurrency=64",
        arch=arch,
        precision=precision,
        device_kind=device_kind,
        capacity=capacity,
        max_len=max_len,
        served_model_name="test-model",
    )


def test_registered_model_plan_codec_round_trips_external_provider_plan() -> None:
    @dataclass(frozen=True)
    class FixturePlan:
        options: RuntimeOptions
        kind: str = "fixture_external_codec"
        marker: str = "provider-owned"

        def to_dict(self):
            return {
                "kind": self.kind,
                "marker": self.marker,
                "runtime_options": self.options.to_dict(),
            }

        @classmethod
        def from_dict(cls, value):
            if set(value) != {"kind", "marker", "runtime_options"}:
                raise PlanError("fixture model plan has an invalid schema")
            if value["kind"] != "fixture_external_codec":
                raise PlanError("fixture model plan kind differs")
            return cls(
                options=RuntimeOptions.from_dict(value["runtime_options"]),
                marker=value["marker"],
            )

    def compile_fixture(*, capabilities, options, precision):
        assert capabilities.device_kind == "cuda"
        assert precision == "fp8"
        return FixturePlan(options=options)

    register_arch(
        "fixture_external_codec",
        compile_fixture,
        FixturePlan.from_dict,
    )
    target = TargetSpec(
        model="Fixture/External-MoE",
        revision="0123456789abcdef",
        hardware="2x NVIDIA SM100",
        workload="external TP2 serving",
        arch="fixture_external_codec",
        precision="fp8",
        device_kind="cuda",
        capacity=8,
        max_len=32768,
        accelerator_count=2,
    )
    options = RuntimeOptions.from_dict({})
    plan = compile_execution_plan(
        target,
        CapabilitySnapshot(device_kind="cuda"),
        options=options,
        parallel=ParallelExecutionPlan(
            provider="fixture-provider",
            world_size=2,
            tensor_parallel_size=2,
            collective_backend="nccl",
        ),
    )

    assert ExecutionPlan.from_json_bytes(plan.to_json_bytes()) == plan
    with pytest.raises(PlanError, match="already registered"):
        register_arch("fixture_external_codec", compile_fixture, FixturePlan.from_dict)


def test_target_and_capability_snapshots_round_trip() -> None:
    target = _target()
    capabilities = CapabilitySnapshot(
        device_kind="cuda",
        flashinfer=True,
        sgl_kernel=True,
        sglang_jit=True,
        fa4=True,
        deepgemm=True,
        attributes=(("compute_capability", "10.0"), ("gpu", "SM100")),
    )

    assert TargetSpec.from_dict(target.to_dict()) == target
    assert CapabilitySnapshot.from_dict(capabilities.to_dict()) == capabilities


def test_target_hardware_must_match_observed_capability_identity() -> None:
    with pytest.raises(PlanError, match="hardware disagrees.*device_name"):
        compile_execution_plan(
            _target(),
            CapabilitySnapshot(
                device_kind="cuda",
                attributes=(
                    ("compute_capability", "9.0"),
                    ("device_name", "NVIDIA SM90"),
                ),
            ),
            options=RuntimeOptions(),
        )

    plan = compile_execution_plan(
        _target(),
        CapabilitySnapshot(
            device_kind="cuda",
            attributes=(
                ("compute_capability", "10.0"),
                ("device_name", "NVIDIA SM100"),
            ),
        ),
        options=RuntimeOptions(),
    )
    assert plan.target.hardware == "1x NVIDIA SM100"


def test_schema_v1_round_trip_preserves_its_canonical_wire_hash() -> None:
    current = compile_execution_plan(
        _target(),
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions(),
    )
    legacy = replace(current, schema_version=1)
    raw = legacy.to_json_bytes()
    wire = json.loads(raw)

    assert current.schema_version == 5
    assert wire["schema_version"] == 1
    assert "source_swiglu_min_tokens" not in wire["model"]
    assert "source_swiglu_shape_fallback" not in wire["model"]

    loaded = ExecutionPlan.from_json_bytes(raw)
    assert loaded.schema_version == 1
    assert loaded.model.source_swiglu_min_tokens == 2048
    assert loaded.model.source_swiglu_shape_fallback is True
    assert loaded.to_json_bytes() == raw
    assert loaded.plan_hash == legacy.plan_hash

    current_wire = json.loads(current.to_json_bytes())
    assert current_wire["model"]["source_swiglu_min_tokens"] == 2048
    assert current_wire["model"]["source_swiglu_shape_fallback"] is True
    assert current_wire["kv_cache"] == KVCacheExecutionPlan().to_dict()
    assert current_wire["target_spec"]["sla"] == SLAEnvelope().to_dict()
    assert current_wire["target_spec"]["accelerator_count"] == 1
    assert current_wire["parallel"] == ParallelExecutionPlan().to_dict()


def test_schema_v2_round_trip_remains_byte_stable_and_kv_free() -> None:
    current = compile_execution_plan(
        _target(),
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions(),
    )
    legacy = replace(current, schema_version=2)
    raw = legacy.to_json_bytes()
    wire = json.loads(raw)

    assert "kv_cache" not in wire
    loaded = ExecutionPlan.from_json_bytes(raw)
    assert loaded == legacy
    assert loaded.to_json_bytes() == raw


def test_schema_v3_binds_paged_kv_capacity_and_round_trips() -> None:
    plan = compile_execution_plan(
        _target(capacity=4, max_len=130),
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions.from_dict(
            {
                "ENGINETAILOR_KV_LAYOUT": "paged",
                "ENGINETAILOR_KV_PAGE_SIZE": "32",
                "ENGINETAILOR_KV_PREFIX_CACHE": "1",
                "ENGINETAILOR_SERVE_CBATCH": "0",
            }
        ),
    )

    assert plan.kv_cache == KVCacheExecutionPlan(
        layout="paged",
        page_size=32,
        total_pages=20,
        prefix_cache=True,
        attention_backend="compatibility",
    )
    assert plan.serve.serialized_decode_graph is False
    assert ExecutionPlan.from_json_bytes(plan.to_json_bytes()) == plan

    direct = compile_execution_plan(
        _target(capacity=1, max_len=64),
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions.from_dict(
            {
                "ENGINETAILOR_KV_LAYOUT": "paged",
                "ENGINETAILOR_KV_ATTENTION_BACKEND": "reference",
                "ENGINETAILOR_SERVE_CBATCH": "0",
            }
        ),
    )
    assert direct.kv_cache.attention_backend == "reference"


def test_schema_v4_binds_typed_sla_and_preserves_v3_wire_bytes() -> None:
    sla = SLAEnvelope(
        max_queue_depth=8,
        max_queue_wait_ms=25,
        max_ttft_ms=100,
        max_itl_ms=20,
        min_generation_tps=2_000,
        min_request_throughput=10,
        max_timeout_rate=0.01,
        max_kv_cache_utilization=0.9,
        max_accelerator_memory_bytes=80_000_000_000,
    )
    plan = compile_execution_plan(
        replace(_target(), sla=sla),
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions(),
    )
    schema_v4 = replace(plan, schema_version=4)
    wire = json.loads(schema_v4.to_json_bytes())
    assert wire["schema_version"] == 4
    assert wire["target_spec"]["sla"] == sla.to_dict()
    assert "accelerator_count" not in wire["target_spec"]
    assert "parallel" not in wire
    assert ExecutionPlan.from_json_bytes(schema_v4.to_json_bytes()) == schema_v4

    legacy = replace(schema_v4, schema_version=3)
    legacy_wire = json.loads(legacy.to_json_bytes())
    assert "sla" not in legacy_wire["target_spec"]
    assert ExecutionPlan.from_json_bytes(legacy.to_json_bytes()) == replace(
        legacy,
        target=replace(legacy.target, sla=SLAEnvelope()),
    )


def test_schema_v5_binds_target_driven_tensor_parallel_provider() -> None:
    target = replace(
        _target(),
        hardware="2x NVIDIA SM100",
        accelerator_count=2,
    )
    parallel = ParallelExecutionPlan(
        provider="sglang",
        world_size=2,
        tensor_parallel_size=2,
        collective_backend="nccl",
    )
    plan = compile_execution_plan(
        target,
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions(),
        parallel=parallel,
    )
    wire = json.loads(plan.to_json_bytes())
    assert wire["schema_version"] == 5
    assert wire["target_spec"]["accelerator_count"] == 2
    assert wire["parallel"] == parallel.to_dict()
    assert ExecutionPlan.from_json_bytes(plan.to_json_bytes()) == plan

    with pytest.raises(PlanError, match="world_size"):
        compile_execution_plan(
            replace(target, accelerator_count=4),
            CapabilitySnapshot(device_kind="cuda"),
            options=RuntimeOptions(),
            parallel=parallel,
        )
    with pytest.raises(PlanError, match="local provider"):
        ParallelExecutionPlan(world_size=2, tensor_parallel_size=2)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_queue_depth", -1),
        ("max_ttft_ms", float("inf")),
        ("min_generation_tps", 0),
        ("max_timeout_rate", 1.1),
        ("max_kv_cache_utilization", 1.1),
        ("max_accelerator_memory_bytes", True),
    ],
)
def test_sla_envelope_rejects_invalid_numeric_gates(
    field: str,
    value: object,
) -> None:
    with pytest.raises(PlanError, match="SLA"):
        SLAEnvelope(**{field: value})


def test_paged_kv_plan_fails_closed_for_unqualified_runtime_paths() -> None:
    scheduled = compile_execution_plan(
        _target(capacity=4),
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions.from_dict({"ENGINETAILOR_KV_LAYOUT": "paged"}),
    )
    assert scheduled.serve.continuous_batch
    assert scheduled.kv_cache.total_pages > 0

    with pytest.raises(PlanError, match="FlashInfer capability"):
        compile_execution_plan(
            _target(capacity=1),
            CapabilitySnapshot(device_kind="cuda"),
            options=RuntimeOptions.from_dict(
                {
                    "ENGINETAILOR_KV_LAYOUT": "paged",
                    "ENGINETAILOR_KV_ATTENTION_BACKEND": "flashinfer",
                    "ENGINETAILOR_SERVE_CBATCH": "0",
                }
            ),
        )

    flashinfer = compile_execution_plan(
        _target(capacity=1),
        CapabilitySnapshot(device_kind="cuda", flashinfer=True),
        options=RuntimeOptions.from_dict(
            {
                "ENGINETAILOR_KV_LAYOUT": "paged",
                "ENGINETAILOR_KV_ATTENTION_BACKEND": "flashinfer",
                "ENGINETAILOR_SERVE_CBATCH": "0",
            }
        ),
    )
    assert flashinfer.kv_cache.attention_backend == "flashinfer"

    llama = compile_execution_plan(
        _target(arch="llama", capacity=1),
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions.from_dict(
            {
                "ENGINETAILOR_KV_LAYOUT": "paged",
                "ENGINETAILOR_SERVE_CBATCH": "0",
            }
        ),
    )
    assert llama.kv_cache.layout == "paged"
    assert not llama.serve.serialized_decode_graph


def test_schema_v1_reader_preserves_historical_hardware_label_semantics() -> None:
    current = compile_execution_plan(
        _target(),
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions(),
    )
    legacy = replace(
        current,
        schema_version=1,
        target=replace(current.target, hardware="historical free-form label"),
        capabilities=replace(
            current.capabilities,
            attributes=(("device_name", "NVIDIA SM100"),),
        ),
    )

    assert ExecutionPlan.from_json_bytes(legacy.to_json_bytes()) == legacy


@pytest.mark.parametrize(
    ("path", "field"),
    [
        ((), "unknown_policy"),
        (("planner",), "unknown_policy"),
        (("target_spec",), "unknown_policy"),
        (("capability_snapshot",), "unknown_policy"),
        (("model",), "unknown_policy"),
        (("graph",), "unknown_policy"),
        (("serve",), "unknown_policy"),
        (("kv_cache",), "unknown_policy"),
        (("compatibility",), "unknown_policy"),
    ],
)
def test_from_dict_rejects_unknown_plan_fields(
    path: tuple[str, ...],
    field: str,
) -> None:
    plan = compile_execution_plan(
        _target(),
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions(),
    )
    value = plan.to_dict()
    owner = value
    for component in path:
        owner = owner[component]
    owner[field] = True

    with pytest.raises(PlanError, match="unknown field"):
        ExecutionPlan.from_dict(value)


def test_qwen_source_swiglu_is_a_typed_capability_binding() -> None:
    target = _target(capacity=16, max_len=2048)

    unavailable = compile_execution_plan(
        target,
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions(),
    )
    assert unavailable.model.source_swiglu_enabled is False

    available = compile_execution_plan(
        target,
        CapabilitySnapshot(device_kind="cuda", deepgemm=True),
        options=RuntimeOptions(),
    )
    assert available.model.source_swiglu_enabled is True
    assert available.model.source_swiglu_min_tokens == 2048
    assert available.model.source_swiglu_shape_fallback is True

    with pytest.raises(PlanError, match="requires the DeepGEMM capability"):
        compile_execution_plan(
            target,
            CapabilitySnapshot(device_kind="cuda"),
            options=RuntimeOptions.from_dict({"ENGINETAILOR_BP_SRC_SWIGLU": "1"}),
        )


def test_qwen_auto_binds_source_swiglu_only_for_a_reachable_shape_arm() -> None:
    capabilities = CapabilitySnapshot(
        device_kind="cuda",
        deepgemm=True,
    )
    automatic = compile_execution_plan(
        _target(precision="fp8"),
        capabilities,
        options=RuntimeOptions.from_dict({"ENGINETAILOR_PREFILL_GEMM": "auto"}),
    )
    assert not automatic.model.source_swiglu_enabled
    assert automatic.model.options.get("ENGINETAILOR_BP_SRC_SWIGLU") == "0"

    reachable = compile_execution_plan(
        _target(precision="fp8"),
        capabilities,
        options=RuntimeOptions.from_dict(
            {
                "ENGINETAILOR_PREFILL_GEMM": "auto",
                "ENGINETAILOR_PREFILL_FP8_MIN_T": "4096",
            }
        ),
    )
    assert reachable.model.source_swiglu_enabled
    assert reachable.model.options.get("ENGINETAILOR_BP_SRC_SWIGLU") == "1"

    forced_fp8 = compile_execution_plan(
        _target(precision="fp8"),
        capabilities,
        options=RuntimeOptions(),
    )
    assert not forced_fp8.model.source_swiglu_enabled
    with pytest.raises(PlanError, match="requires a reachable bf16 prefill shape"):
        compile_execution_plan(
            _target(precision="fp8"),
            capabilities,
            options=RuntimeOptions.from_dict({"ENGINETAILOR_BP_SRC_SWIGLU": "1"}),
        )


def test_qwen_deepgemm_features_bind_independently() -> None:
    fp8_unavailable = CapabilitySnapshot(
        device_kind="cuda",
        deepgemm=True,
        attributes=(
            (DEEPGEMM_FP8_FEATURE, "0"),
            (DEEPGEMM_SOURCE_SWIGLU_FEATURE, "1"),
        ),
    )
    source_unavailable = CapabilitySnapshot(
        device_kind="cuda",
        deepgemm=True,
        attributes=(
            (DEEPGEMM_FP8_FEATURE, "1"),
            (DEEPGEMM_SOURCE_SWIGLU_FEATURE, "0"),
        ),
    )

    bf16 = compile_execution_plan(
        _target(),
        fp8_unavailable,
        options=RuntimeOptions(),
    )
    fp8 = compile_execution_plan(
        _target(precision="fp8"),
        fp8_unavailable,
        options=RuntimeOptions(),
    )
    assert bf16.model.source_swiglu_enabled
    assert fp8.model.prefill_fp8_gemm_backend == "rowwise"

    bf16 = compile_execution_plan(
        _target(),
        source_unavailable,
        options=RuntimeOptions(),
    )
    fp8 = compile_execution_plan(
        _target(precision="fp8"),
        source_unavailable,
        options=RuntimeOptions(),
    )
    assert not bf16.model.source_swiglu_enabled
    assert fp8.model.prefill_fp8_gemm_backend == "deepgemm"


def test_qwen_explicit_deepgemm_features_fail_closed() -> None:
    no_fp8 = CapabilitySnapshot(
        device_kind="cuda",
        deepgemm=True,
        attributes=(
            (DEEPGEMM_FP8_FEATURE, "0"),
            (DEEPGEMM_SOURCE_SWIGLU_FEATURE, "1"),
        ),
    )
    with pytest.raises(PlanError, match="DeepGEMM capability for FP8"):
        compile_execution_plan(
            _target(precision="fp8"),
            no_fp8,
            options=RuntimeOptions.from_dict({"ENGINETAILOR_FP8_GEMM": "deepgemm"}),
        )

    no_source = CapabilitySnapshot(
        device_kind="cuda",
        deepgemm=True,
        attributes=(
            (DEEPGEMM_FP8_FEATURE, "1"),
            (DEEPGEMM_SOURCE_SWIGLU_FEATURE, "0"),
        ),
    )
    with pytest.raises(PlanError, match="source-SwiGLU"):
        compile_execution_plan(
            _target(),
            no_source,
            options=RuntimeOptions.from_dict({"ENGINETAILOR_BP_SRC_SWIGLU": "1"}),
        )


def test_deepgemm_feature_attributes_are_internally_consistent() -> None:
    with pytest.raises(PlanError, match="string '0' or '1'"):
        CapabilitySnapshot(
            device_kind="cuda",
            deepgemm=True,
            attributes=((DEEPGEMM_FP8_FEATURE, "true"),),
        )
    with pytest.raises(PlanError, match="generic DeepGEMM capability is false"):
        CapabilitySnapshot(
            device_kind="cuda",
            attributes=((DEEPGEMM_SOURCE_SWIGLU_FEATURE, "1"),),
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("model", "", "model"),
        ("arch", "unknown", "arch"),
        ("precision", "int4", "precision"),
        ("device_kind", "tpu", "device_kind"),
        ("capacity", 0, "capacity"),
        ("capacity", True, "integer"),
        ("max_len", 0, "max_len"),
    ],
)
def test_target_rejects_invalid_contract_fields(
    field: str,
    value: object,
    message: str,
) -> None:
    values = _target().to_dict()
    values[field] = value

    with pytest.raises(PlanError, match=message):
        TargetSpec.from_dict(values)


def test_target_accepts_gcu_device_kind() -> None:
    target = _target(device_kind="gcu")
    assert TargetSpec.from_dict(target.to_dict()).device_kind == "gcu"


def test_runtime_options_are_an_allowlisted_immutable_snapshot() -> None:
    environment = {
        "ENGINETAILOR_PREFILL_GEMM": "fp8",
        "ENGINETAILOR_NORM_BACKEND": "reference",
        "ENGINETAILOR_MODEL_DIR": "/deployment/input/is/not/a/runtime-choice",
        "UNRELATED": "ignored",
    }
    options = RuntimeOptions.from_environment(environment)
    environment["ENGINETAILOR_PREFILL_GEMM"] = "bf16"

    assert options.values == (
        ("ENGINETAILOR_NORM_BACKEND", "reference"),
        ("ENGINETAILOR_PREFILL_GEMM", "fp8"),
    )
    assert options.to_dict() == {
        "ENGINETAILOR_NORM_BACKEND": "reference",
        "ENGINETAILOR_PREFILL_GEMM": "fp8",
    }
    assert options.explicit("ENGINETAILOR_PREFILL_GEMM")
    assert options.get("ENGINETAILOR_PREFILL_GEMM") == "fp8"
    assert not options.explicit("ENGINETAILOR_MODEL_DIR")

    with pytest.raises(PlanError, match="unknown runtime option"):
        RuntimeOptions.from_dict({"ENGINETAILOR_MODEL_DIR": "/tmp/model"})
    with pytest.raises(PlanError, match="unique and sorted"):
        RuntimeOptions(
            (
                ("ENGINETAILOR_PREFILL_GEMM", "fp8"),
                ("ENGINETAILOR_NORM_BACKEND", "reference"),
            )
        )


def test_runtime_environment_projection_is_exact_and_scoped() -> None:
    environment = {
        "ENGINETAILOR_PREFILL_GEMM": "ambient-conflict",
        "ENGINETAILOR_SERVE_CBATCH": "0",
        "ENGINETAILOR_QKNORM_NATIVE": "1",
        "ENGINETAILOR_SGL_JIT_AOT": "1",
        "ENGINETAILOR_MODEL_DIR": "/models/qwen",
        "UNRELATED": "preserved",
    }
    options = RuntimeOptions.from_dict(
        {
            "ENGINETAILOR_PREFILL_GEMM": "fp8",
            "ENGINETAILOR_NORM_BACKEND": "reference",
            "ENGINETAILOR_QKNORM_NATIVE": "0",
        }
    )

    project_runtime_environment(options, environment)

    assert environment == {
        "ENGINETAILOR_PREFILL_GEMM": "fp8",
        "ENGINETAILOR_NORM_BACKEND": "reference",
        "ENGINETAILOR_QKNORM_NATIVE": "0",
        "ENGINETAILOR_MODEL_DIR": "/models/qwen",
        "UNRELATED": "preserved",
    }
    assert_runtime_environment(options, environment)

    environment["ENGINETAILOR_PREFILL_GEMM"] = "bf16"
    with pytest.raises(PlanError, match="environment drifted.*ENGINETAILOR_PREFILL_GEMM"):
        assert_runtime_environment(options, environment)

    project_runtime_environment(options, environment)
    environment["ENGINETAILOR_SERVE_CBATCH"] = "1"
    with pytest.raises(PlanError, match="environment drifted.*ENGINETAILOR_SERVE_CBATCH"):
        assert_runtime_environment(options, environment)


def test_legacy_option_typed_parsers_fail_closed() -> None:
    invalid_bool = RuntimeOptions.from_dict({"ENGINETAILOR_SERVE_CBATCH": "sometimes"})
    with pytest.raises(PlanError, match="ENGINETAILOR_SERVE_CBATCH"):
        invalid_bool.enabled("ENGINETAILOR_SERVE_CBATCH", True)

    invalid_choice = RuntimeOptions.from_dict({"ENGINETAILOR_PREFILL_GEMM": "int4"})
    with pytest.raises(PlanError, match="ENGINETAILOR_PREFILL_GEMM"):
        invalid_choice.choice(
            "ENGINETAILOR_PREFILL_GEMM",
            "bf16",
            {"bf16", "fp8", "auto"},
        )

    invalid_integer = RuntimeOptions.from_dict({"ENGINETAILOR_RAGGED_WS_MB": "1.5"})
    with pytest.raises(PlanError, match="integer"):
        invalid_integer.integer("ENGINETAILOR_RAGGED_WS_MB", 0)

    below_minimum = RuntimeOptions.from_dict({"ENGINETAILOR_SERVE_PAD_MAX_RATIO": "0.5"})
    with pytest.raises(PlanError, match=">= 1"):
        below_minimum.number(
            "ENGINETAILOR_SERVE_PAD_MAX_RATIO",
            2.0,
            minimum=1.0,
        )

    invalid_list = RuntimeOptions.from_dict({"ENGINETAILOR_DECODE_BUCKET_SIZES": "96,nope,128"})
    with pytest.raises(PlanError, match="non-integer"):
        invalid_list.integer_list("ENGINETAILOR_DECODE_BUCKET_SIZES", (96, 128))

    nonfinite = RuntimeOptions.from_dict({"ENGINETAILOR_SERVE_PAD_MAX_RATIO": "nan"})
    with pytest.raises(PlanError, match="finite"):
        nonfinite.number("ENGINETAILOR_SERVE_PAD_MAX_RATIO", 2.0)


def test_explicit_options_take_precedence_over_environment_snapshot() -> None:
    target = _target(capacity=8)
    capabilities = CapabilitySnapshot(device_kind="cuda")
    environment = {
        "ENGINETAILOR_PREFILL_GEMM": "fp8",
        "ENGINETAILOR_SERVE_CBATCH": "0",
    }
    explicit = RuntimeOptions.from_dict(
        {
            "ENGINETAILOR_PREFILL_GEMM": "bf16",
            "ENGINETAILOR_SERVE_CBATCH": "1",
        }
    )

    plan = compile_execution_plan(
        target,
        capabilities,
        environ=environment,
        options=explicit,
    )

    assert isinstance(plan.model, Qwen3ModelPlan)
    assert plan.model.prefill_gemm == "bf16"
    assert plan.serve.continuous_batch
    assert plan.model.options.get("ENGINETAILOR_PREFILL_GEMM") == "bf16"
    assert plan.model.options.get("ENGINETAILOR_SERVE_CBATCH") == "1"
    # The compiler preserves the explicit snapshot and then adds normalized
    # residual defaults, so replay no longer depends on model.py defaults.
    assert set(explicit.values).issubset(set(plan.model.options.values))

    defaulted = compile_execution_plan(
        target,
        capabilities,
        environ=environment,
        options=RuntimeOptions(),
    )
    assert isinstance(defaulted.model, Qwen3ModelPlan)
    assert defaulted.model.prefill_gemm == "bf16"
    assert defaulted.serve.continuous_batch


def test_execution_plan_round_trip_and_hash_are_canonical_and_stable() -> None:
    target = _target(precision="fp8")
    capabilities = CapabilitySnapshot(
        device_kind="cuda",
        flashinfer=True,
        sgl_kernel=True,
        fa4=True,
        attributes=(("compute_capability", "10.0"),),
    )
    first_options = RuntimeOptions.from_dict(
        {
            "ENGINETAILOR_SERVE_QWEN_TWO_GRAPH": "auto",
            "ENGINETAILOR_PREFILL_GEMM": "fp8",
            "ENGINETAILOR_DECODE_BUCKET_SIZES": "64,96,128",
        }
    )
    second_options = RuntimeOptions.from_dict(
        {
            "ENGINETAILOR_DECODE_BUCKET_SIZES": "64,96,128",
            "ENGINETAILOR_PREFILL_GEMM": "fp8",
            "ENGINETAILOR_SERVE_QWEN_TWO_GRAPH": "auto",
        }
    )

    first = compile_execution_plan(
        target,
        capabilities,
        options=first_options,
    )
    second = compile_execution_plan(
        target,
        capabilities,
        options=second_options,
    )
    raw = first.to_json_bytes()

    assert first == second
    assert first.plan_hash == second.plan_hash
    assert len(first.plan_hash) == 64
    assert raw.endswith(b"\n")
    assert ExecutionPlan.from_json_bytes(raw) == first
    assert ExecutionPlan.from_dict(first.to_dict()) == first
    assert json.loads(raw)["plan_hash"] == first.plan_hash

    tampered = first.to_dict()
    tampered["target_spec"]["workload"] = "different workload"
    with pytest.raises(PlanError, match="hash mismatch"):
        ExecutionPlan.from_dict(tampered)

    noncanonical = json.dumps(first.to_dict()).encode()
    with pytest.raises(PlanError, match="not canonical"):
        ExecutionPlan.from_json_bytes(noncanonical)

    invalid_bool = first.to_dict()
    invalid_bool.pop("plan_hash")
    invalid_bool["serve"]["continuous_batch"] = "false"
    with pytest.raises(PlanError, match="boolean"):
        ExecutionPlan.from_dict(invalid_bool)

    conflicting_compatibility = first.to_dict()
    conflicting_compatibility.pop("plan_hash")
    conflicting_compatibility["compatibility"]["runtime_environment"] = {}
    with pytest.raises(PlanError, match="disagrees"):
        ExecutionPlan.from_dict(conflicting_compatibility)


def test_capability_attributes_are_lossless_and_unique() -> None:
    with pytest.raises(PlanError, match="unique"):
        CapabilitySnapshot(
            device_kind="cuda",
            attributes=(("gpu", "SM100"), ("gpu", "SM90")),
        )


def test_qwen_capabilities_drive_default_model_and_graph_bindings() -> None:
    target = _target(max_len=1024)
    capabilities = CapabilitySnapshot(
        device_kind="cuda",
        flashinfer=True,
        sgl_kernel=True,
        fa4=True,
    )

    plan = compile_execution_plan(target, capabilities, options=RuntimeOptions())

    assert isinstance(plan.model, Qwen3ModelPlan)
    assert plan.model.norm_backend == "flashinfer"
    assert plan.model.rope_backend == "flashinfer"
    assert plan.model.qk_backend == "sgl-fused"
    assert plan.model.mlp_backend == "flashinfer-swiglu"
    assert plan.model.prefill_mlp_backend == "flashinfer-swiglu"
    assert plan.graph.batched_attention_backend == "fa4"
    assert not plan.graph.use_decode_buckets
    assert not plan.graph.allow_identical_fastpath
    assert not plan.graph.uniform_index
    assert plan.graph.use_attention_scale
    assert plan.serve.continuous_batch


def test_qwen_explicit_fp8_and_exact_decode_change_derived_graph_plan() -> None:
    target = _target(max_len=2048, precision="fp8")
    capabilities = CapabilitySnapshot(
        device_kind="cuda",
        flashinfer=True,
        sgl_kernel=True,
        fa4=True,
    )
    options = RuntimeOptions.from_dict(
        {
            "ENGINETAILOR_ROPE_BACKEND": "reference",
            "ENGINETAILOR_PREFILL_GEMM": "fp8",
            "ENGINETAILOR_DECODE_EXACT": "1",
            "ENGINETAILOR_DECODE_BUCKET_SIZES": "64,96,64,128",
            "ENGINETAILOR_SERVE_BATCHED_PREFILL": "0",
            "ENGINETAILOR_SERVE_QWEN_TWO_GRAPH": "0",
        }
    )

    plan = compile_execution_plan(target, capabilities, options=options)

    assert isinstance(plan.model, Qwen3ModelPlan)
    assert plan.model.rope_backend == "reference"
    assert plan.model.qk_backend == "separate"
    assert plan.model.prefill_gemm == "fp8"
    assert plan.graph.batched_attention_backend == "sdpa"
    assert plan.graph.use_exact_decode
    assert plan.graph.use_decode_buckets
    assert plan.graph.decode_bucket_sizes == (64, 96, 128)
    assert plan.serve.qwen_two_graph_mode == "0"
    assert not plan.serve.batched_prefill
    assert not plan.serve.pad_bucket


def test_target_precision_drives_qwen_precision_without_legacy_flag() -> None:
    plan = compile_execution_plan(
        _target(precision="fp8"),
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions(),
    )

    assert isinstance(plan.model, Qwen3ModelPlan)
    assert plan.model.prefill_gemm == "fp8"
    assert plan.model.prefill_fp8_gemm_backend == "rowwise"
    assert plan.model.fp8_act_quant_backend == "torch"
    assert plan.graph.batched_attention_backend == "sdpa"


def test_qwen_fp8_backend_bindings_are_resolved_from_capabilities() -> None:
    deepgemm_sgl = compile_execution_plan(
        _target(precision="fp8"),
        CapabilitySnapshot(
            device_kind="cuda",
            deepgemm=True,
            sgl_kernel=True,
            triton=True,
        ),
        options=RuntimeOptions(),
    )
    assert deepgemm_sgl.model.prefill_fp8_gemm_backend == "deepgemm"
    assert deepgemm_sgl.model.fp8_act_quant_backend == "sgl"

    rowwise_triton = compile_execution_plan(
        _target(precision="fp8"),
        CapabilitySnapshot(device_kind="cuda", triton=True),
        options=RuntimeOptions(),
    )
    assert rowwise_triton.model.prefill_fp8_gemm_backend == "rowwise"
    assert rowwise_triton.model.fp8_act_quant_backend == "triton"


@pytest.mark.parametrize(
    ("precision", "legacy_precision"),
    [("bf16", "fp8"), ("fp8", "bf16")],
)
def test_target_precision_rejects_conflicting_legacy_selector(
    precision: str,
    legacy_precision: str,
) -> None:
    with pytest.raises(PlanError, match="TargetSpec precision"):
        compile_execution_plan(
            _target(precision=precision),
            CapabilitySnapshot(device_kind="cuda"),
            options=RuntimeOptions.from_dict({"ENGINETAILOR_PREFILL_GEMM": legacy_precision}),
        )


def test_qwen_explicit_backend_must_exist_in_capability_snapshot() -> None:
    with pytest.raises(PlanError, match="FlashInfer"):
        compile_execution_plan(
            _target(),
            CapabilitySnapshot(device_kind="cuda"),
            options=RuntimeOptions.from_dict({"ENGINETAILOR_NORM_BACKEND": "flashinfer"}),
        )

    with pytest.raises(PlanError, match="sgl-kernel"):
        compile_execution_plan(
            _target(),
            CapabilitySnapshot(device_kind="cuda"),
            options=RuntimeOptions.from_dict({"ENGINETAILOR_QK_BACKEND": "sgl-fused"}),
        )


def test_qwen_sgl_fused_qk_requires_flashinfer_rope() -> None:
    with pytest.raises(
        PlanError,
        match="ENGINETAILOR_QK_BACKEND=sgl-fused requires ENGINETAILOR_ROPE_BACKEND=flashinfer",
    ):
        compile_execution_plan(
            _target(),
            CapabilitySnapshot(device_kind="cuda", sgl_kernel=True),
            options=RuntimeOptions.from_dict(
                {
                    "ENGINETAILOR_QK_BACKEND": "sgl-fused",
                    "ENGINETAILOR_ROPE_BACKEND": "reference",
                }
            ),
        )


def test_qwen_model_plan_intrinsics_fail_closed() -> None:
    with pytest.raises(PlanError, match="requires rope_backend=flashinfer"):
        Qwen3ModelPlan(
            qk_backend="sgl-fused",
            rope_backend="reference",
        )

    for field_name in ("mlp_backend", "prefill_mlp_backend"):
        with pytest.raises(PlanError, match=f"rejected {field_name}"):
            Qwen3ModelPlan(**{field_name: "native-swiglu"})


@pytest.mark.parametrize(
    "selector",
    [
        "ENGINETAILOR_BATCHED_SWIGLU",
        "ENGINETAILOR_BP_SPLIT_QKV",
        "ENGINETAILOR_BP_KV_OVERLAP",
        "ENGINETAILOR_PREFILL_FP8_KV",
        "ENGINETAILOR_PREFILL_FP8_LM_HEAD",
        "ENGINETAILOR_BP_FUSED_SWIGLU_QUANT",
        "ENGINETAILOR_BP_FUSED_NORM_QUANT",
        "ENGINETAILOR_PP_SRC_SWIGLU",
        "ENGINETAILOR_BP_SGL_QK_ROPE_STORE",
        "ENGINETAILOR_BP_SGL_FP8",
        "ENGINETAILOR_BP_SGL_REF_RESIDUAL",
        "ENGINETAILOR_BP_SGL_ADD_NORM",
        "ENGINETAILOR_BP_MERGED_QKV",
        "ENGINETAILOR_BP_SGL_QK_FUSE",
        "ENGINETAILOR_B1_QK_FUSE",
        "ENGINETAILOR_B1_FUSED_NORM_QUANT",
        "ENGINETAILOR_BP_SRC_SWIGLU",
        "ENGINETAILOR_FP8_GEMM_STRICT",
    ],
)
def test_qwen_residual_boolean_options_fail_during_compilation(
    selector: str,
) -> None:
    with pytest.raises(PlanError, match=selector):
        compile_execution_plan(
            _target(),
            CapabilitySnapshot(
                device_kind="cuda",
                flashinfer=True,
                sgl_kernel=True,
                sglang_jit=True,
                deepgemm=True,
            ),
            options=RuntimeOptions.from_dict({selector: "bogus"}),
        )


@pytest.mark.parametrize(
    ("selector", "value"),
    [
        ("ENGINETAILOR_BP_SGL_MODE", "bogus"),
        ("ENGINETAILOR_BP_SRC_SWIGLU_IMPL", "not-an-integer"),
        ("ENGINETAILOR_BP_SRC_SWIGLU_IMPL", "3"),
        ("ENGINETAILOR_FP8_ACT_QUANT", "cublas"),
        ("ENGINETAILOR_FP8_GEMM", "cublas"),
        ("ENGINETAILOR_FP8_DG_MIN_FREE_GB", "not-a-number"),
        ("ENGINETAILOR_FP8_DG_MIN_FREE_GB", "-0.1"),
        ("ENGINETAILOR_FP8_DG_MIN_FREE_GB", "nan"),
    ],
)
def test_qwen_residual_enums_and_numbers_fail_during_compilation(
    selector: str,
    value: str,
) -> None:
    with pytest.raises(PlanError, match=selector):
        compile_execution_plan(
            _target(),
            CapabilitySnapshot(
                device_kind="cuda",
                flashinfer=True,
                sgl_kernel=True,
                sglang_jit=True,
                deepgemm=True,
            ),
            options=RuntimeOptions.from_dict({selector: value}),
        )


@pytest.mark.parametrize(
    ("selector", "value"),
    [
        ("ENGINETAILOR_B1_FP8_DG_ROLES", "unknown"),
        ("ENGINETAILOR_B1_FP8_DG_ROLES", "down@:"),
        ("ENGINETAILOR_B1_FP8_DG_ROLES", "down@12:"),
        ("ENGINETAILOR_B1_FP8_DG_ROLES", "down@18:12"),
        ("ENGINETAILOR_B1_FP8_DG_LAYERS", ":"),
        ("ENGINETAILOR_B1_FP8_DG_LAYERS", "12:"),
        ("ENGINETAILOR_B1_FP8_DG_LAYERS", "unknown"),
        ("ENGINETAILOR_B1_FP8_DG_LAYERS", "-1:12"),
        ("ENGINETAILOR_B1_FP8_DG_LAYERS", "18:12"),
    ],
)
def test_qwen_b1_role_and_layer_grammars_fail_during_compilation(
    selector: str,
    value: str,
) -> None:
    with pytest.raises(PlanError, match=selector):
        compile_execution_plan(
            _target(precision="fp8"),
            CapabilitySnapshot(device_kind="cuda", deepgemm=True),
            options=RuntimeOptions.from_dict(
                {
                    "ENGINETAILOR_PREFILL_GEMM": "fp8",
                    selector: value,
                }
            ),
        )


@pytest.mark.parametrize(
    "options",
    [
        {
            "ENGINETAILOR_PREFILL_ORACLE": "1",
            "ENGINETAILOR_PREFILL_EAGER": "bogus",
        },
        {
            "ENGINETAILOR_SERVE_BATCHED_PREFILL": "0",
            "ENGINETAILOR_SERVE_PAD_BUCKET": "bogus",
        },
    ],
)
def test_qwen_short_circuit_does_not_hide_invalid_options(
    options: dict[str, str],
) -> None:
    invalid_selector = next(
        selector for selector, value in options.items() if value == "bogus"
    )
    with pytest.raises(PlanError, match=invalid_selector):
        compile_execution_plan(
            _target(),
            CapabilitySnapshot(device_kind="cuda"),
            options=RuntimeOptions.from_dict(options),
        )


@pytest.mark.parametrize(
    ("selector", "value"),
    [
        ("ENGINETAILOR_LLAMA_BATCH_ROPE_FUSED", "1"),
        ("ENGINETAILOR_LLAMA_DECODE_FP8_BACKEND", "rowwise"),
        ("ENGINETAILOR_LLAMA_DECODE_GEMM_FP8", "0"),
        ("ENGINETAILOR_LLAMA_DECODE_NONGEMM_FUSION", "0"),
        ("ENGINETAILOR_LLAMA_NORM", "reference"),
        ("ENGINETAILOR_LLAMA_PP_LMHEAD_SLICE", "1"),
        ("ENGINETAILOR_LLAMA_PP_ROPE_FUSED", "1"),
        ("ENGINETAILOR_LLAMA_PP_SRC_SWIGLU", "1"),
        ("ENGINETAILOR_NGF_ADDNORM", "1"),
        ("ENGINETAILOR_NGF_KV", "1"),
        ("ENGINETAILOR_NGF_SWIGLU", "1"),
        ("ENGINETAILOR_SERVE_LLAMA_G1_PREFILL", "1"),
    ],
)
def test_qwen_rejects_llama_only_runtime_options(
    selector: str,
    value: str,
) -> None:
    with pytest.raises(PlanError, match=selector):
        compile_execution_plan(
            _target(),
            CapabilitySnapshot(device_kind="cuda"),
            options=RuntimeOptions.from_dict({selector: value}),
        )


def test_qwen_two_graph_auto_resolves_and_explicit_miss_fails() -> None:
    supported = compile_execution_plan(
        _target(capacity=16, max_len=2048),
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions(),
    )
    assert supported.serve.qwen_two_graph_mode == "1"

    unsupported = compile_execution_plan(
        _target(capacity=64, max_len=512),
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions(),
    )
    assert unsupported.serve.qwen_two_graph_mode == "0"

    disabled_continuous_batch = compile_execution_plan(
        _target(capacity=16, max_len=2048),
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions.from_dict({"ENGINETAILOR_SERVE_CBATCH": "0"}),
    )
    assert not disabled_continuous_batch.serve.continuous_batch
    assert disabled_continuous_batch.serve.qwen_two_graph_mode == "0"

    with pytest.raises(PlanError, match="QWEN_TWO_GRAPH=1 requires"):
        compile_execution_plan(
            _target(capacity=64, max_len=512),
            CapabilitySnapshot(device_kind="cuda"),
            options=RuntimeOptions.from_dict({"ENGINETAILOR_SERVE_QWEN_TWO_GRAPH": "1"}),
        )

    with pytest.raises(PlanError, match="continuous batching"):
        compile_execution_plan(
            _target(capacity=16, max_len=2048),
            CapabilitySnapshot(device_kind="cuda"),
            options=RuntimeOptions.from_dict(
                {
                    "ENGINETAILOR_SERVE_CBATCH": "0",
                    "ENGINETAILOR_SERVE_QWEN_TWO_GRAPH": "1",
                }
            ),
        )


def test_execution_plan_rejects_cross_slice_semantic_tampering() -> None:
    plan = compile_execution_plan(
        _target(capacity=16, max_len=2048),
        CapabilitySnapshot(device_kind="cuda", flashinfer=True),
        options=RuntimeOptions(),
    )

    capability_conflict = plan.to_dict()
    capability_conflict.pop("plan_hash")
    capability_conflict["capability_snapshot"]["flashinfer"] = False
    with pytest.raises(PlanError, match="model slice"):
        ExecutionPlan.from_dict(capability_conflict)

    serve_conflict = plan.to_dict()
    serve_conflict.pop("plan_hash")
    serve_conflict["serve"]["continuous_batch"] = False
    with pytest.raises(PlanError, match="serve slice"):
        ExecutionPlan.from_dict(serve_conflict)


@pytest.mark.parametrize(
    ("slice_name", "field", "value", "message"),
    [
        ("model", "norm_backend", "reference", "model slice"),
        ("graph", "use_exact_decode", True, "graph slice"),
        ("serve", "continuous_batch", False, "serve slice"),
    ],
)
def test_rehashed_plan_still_rejects_semantic_slice_tampering(
    slice_name: str,
    field: str,
    value: object,
    message: str,
) -> None:
    plan = compile_execution_plan(
        _target(capacity=16, max_len=2048),
        CapabilitySnapshot(device_kind="cuda", flashinfer=True),
        options=RuntimeOptions(),
    )
    tampered = plan.to_dict()
    tampered_slice = tampered[slice_name]
    assert isinstance(tampered_slice, dict)
    tampered_slice[field] = value
    _refresh_plan_hash(tampered)

    with pytest.raises(PlanError, match=message):
        ExecutionPlan.from_dict(tampered)


@pytest.mark.parametrize(
    ("selector", "expected"),
    [("graph", True), ("eager", False), ("0", False), ("1", True)],
)
def test_qwen_serialized_decode_selector_accepts_graph_and_eager(
    selector: str,
    expected: bool,
) -> None:
    plan = compile_execution_plan(
        _target(capacity=1),
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions.from_dict({"ENGINETAILOR_LLAMA_DECODE": selector}),
    )

    assert plan.serve.serialized_decode_graph is expected


def test_qwen_auto_prefill_accepts_zero_token_threshold() -> None:
    plan = compile_execution_plan(
        _target(precision="fp8"),
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions.from_dict(
            {
                "ENGINETAILOR_PREFILL_GEMM": "auto",
                "ENGINETAILOR_PREFILL_FP8_MIN_T": "0",
            }
        ),
    )

    assert isinstance(plan.model, Qwen3ModelPlan)
    assert plan.model.prefill_fp8_min_tokens == 0


def test_graph_backend_selection_requires_declared_capability() -> None:
    target = _target()
    capabilities = CapabilitySnapshot(device_kind="cuda")
    options = RuntimeOptions.from_dict({"ENGINETAILOR_BATCHED_ATTN": "cute"})
    model = compile_model_plan(
        "qwen3",
        capabilities=capabilities,
        options=options,
    )

    with pytest.raises(PlanError, match="FA4 capability"):
        compile_graph_plan(
            target,
            capabilities=capabilities,
            model=model,
            options=options,
            serving=True,
        )


def test_llama_compile_resolves_aliases_and_disables_nested_fusions() -> None:
    target = _target(arch="llama", capacity=8)
    capabilities = CapabilitySnapshot(
        device_kind="cuda",
        flashinfer=True,
        deepgemm=True,
    )
    options = RuntimeOptions.from_dict(
        {
            "ENGINETAILOR_LLAMA_DECODE": "eager",
            "ENGINETAILOR_LLAMA_NORM": "reference",
            "ENGINETAILOR_LLAMA_DECODE_FP8_BACKEND": "scaled_mm",
            "ENGINETAILOR_LLAMA_DECODE_NONGEMM_FUSION": "0",
            "ENGINETAILOR_NGF_KV": "1",
            "ENGINETAILOR_NGF_SWIGLU": "1",
            "ENGINETAILOR_NGF_ADDNORM": "1",
            "ENGINETAILOR_SERVE_LLAMA_G1_PREFILL": "1",
        }
    )

    plan = compile_execution_plan(target, capabilities, options=options)

    assert isinstance(plan.model, LlamaModelPlan)
    assert plan.model.norm_backend == "reference"
    assert not plan.model.decode_graph
    assert not plan.model.decode_gemm_fp8
    assert plan.model.decode_fp8_backend == "rowwise"
    assert not plan.model.decode_nongemm_fusion
    assert not plan.model.nongemm_combined_kv
    assert not plan.model.nongemm_swiglu
    assert not plan.model.nongemm_add_norm
    assert plan.serve.llama_g1_prefill
    assert plan.serve.qwen_two_graph_mode == "0"
    assert not plan.serve.serialized_decode_graph


def test_llama_target_precision_binds_decode_precision_policy() -> None:
    fp8_plan = compile_execution_plan(
        _target(arch="llama", precision="fp8"),
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions(),
    )
    assert isinstance(fp8_plan.model, LlamaModelPlan)
    assert fp8_plan.model.decode_gemm_fp8
    assert fp8_plan.model.decode_fp8_backend == "rowwise"

    with pytest.raises(PlanError, match="TargetSpec precision"):
        compile_execution_plan(
            _target(arch="llama", precision="bf16"),
            CapabilitySnapshot(device_kind="cuda"),
            options=RuntimeOptions.from_dict({"ENGINETAILOR_LLAMA_DECODE_GEMM_FP8": "1"}),
        )
