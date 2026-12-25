"""Qwen3 family registration: gates, oracle, protection, loader, exporter."""

from __future__ import annotations

from enginetailor.models._manifest import (
    ExporterProfile,
    FamilyManifest,
    GateCapability,
    ModelFamilySpec,
)

_CORE_DISTRIBUTIONS = ("torch", "safetensors", "tokenizers", "fastapi", "uvicorn")
_QWEN3_OBSERVED = (
    "flashinfer-python",
    "flashinfer-cubin",
    "flashinfer-jit-cache",
    "nvidia-cutlass-dsl-libs-cu13",
    "sglang-kernel",
    "sglang",
    "sgl-deep-gemm",
    "flash-attn-4",
    "triton",
)
_QWEN3_MINIMAL_OBSERVED = tuple(
    name for name in _QWEN3_OBSERVED if name != "sglang"
)
_SGL_JIT_RUNTIME_DISTRIBUTIONS = ("apache-tvm-ffi", "ninja")
_SOURCE_SWIGLU_DISTRIBUTIONS = (
    "sgl-deep-gemm",
    "apache-tvm-ffi",
    "ninja",
    "packaging",
    "cuda-python",
    "cuda-toolkit",
)
_OPENAI_CAPABILITIES = (
    "GET /health",
    "GET /v1/models",
    "POST /v1/completions",
    "POST /v1/chat/completions",
    "SSE streaming",
    "greedy decoding only",
)

_COMMON = (
    "enginetailor/__init__.py",
    "enginetailor/checkpoint.py",
    "enginetailor/sequence.py",
    "enginetailor/backends/decode_graph.py",
    "enginetailor/accelerator.py",
    "enginetailor/engine_plan.py",
    "enginetailor/serve_openai.py",
    "enginetailor/models/qwen3/loader.py",
    "enginetailor/kv_cache.py",
    "enginetailor/models/qwen3/graph_decode.py",
    "enginetailor/harness.py",
    "enginetailor/ops/__init__.py",
    "enginetailor/ops/rmsnorm.py",
    "enginetailor/ops/rope.py",
    "enginetailor/backends/__init__.py",
)

_QWEN3 = _COMMON + (
    "enginetailor/models/_manifest.py",
    "enginetailor/models/qwen3/family.py",
    "enginetailor/models/qwen3/target_adapter.py",
    "enginetailor/models/qwen3/standalone_b1.py",
    "enginetailor/models/qwen3/sm103_bf16_b1/__init__.py",
    "enginetailor/models/qwen3/sm103_bf16_b1/weights.py",
    "enginetailor/models/qwen3/sm103_bf16_b1/forward.py",
    "enginetailor/models/qwen3/sm103_bf16_b1/engine.py",
    "enginetailor/models/qwen3/sm103_bf16_b1/generate.py",
    "enginetailor/models/qwen3/plan.py",
    "enginetailor/models/qwen3/model.py",
    "enginetailor/backends/attention.py",
    "enginetailor/backends/dg_swiglu.py",
    "enginetailor/backends/fp8_gemm.py",
    "enginetailor/backends/fused_add_rmsnorm_quant.py",
    "enginetailor/backends/gemm.py",
    "enginetailor/backends/mlp.py",
    "enginetailor/backends/native_kvstore.py",
    "enginetailor/backends/native_qknorm.py",
    "enginetailor/backends/native_rmsnorm_a.py",
    "enginetailor/backends/native_rope_store.py",
    "enginetailor/backends/native_swiglu.py",
    "enginetailor/backends/norm.py",
    "enginetailor/backends/rmsnorm_native_b.py",
    "enginetailor/backends/rope.py",
    "enginetailor/backends/sgl_fused_qknorm_rope_store.py",
    "enginetailor/backends/sgl_jit_ops.py",
    "enginetailor/backends/sgl_jit_aot.py",
    "enginetailor/backends/sgl_jit_runtime.py",
    "enginetailor/kernels/deepgemm_swiglu/sm100_store_cd_swiglu.cuh",
    "enginetailor/kernels/fused_add_rmsnorm_quant/fused_add_rmsnorm_group_quant.cuh",
    "enginetailor/kernels/qknorm_rope_store/fused_qknorm_rope_store.cuh",
)

_PRE_EXTRACTION = (
    "enginetailor/models/qwen3/target_adapter.py",
    "enginetailor/models/qwen3/standalone_b1.py",
    "enginetailor/models/qwen3/sm103_bf16_b1/__init__.py",
    "enginetailor/models/qwen3/sm103_bf16_b1/weights.py",
    "enginetailor/models/qwen3/sm103_bf16_b1/forward.py",
    "enginetailor/models/qwen3/sm103_bf16_b1/engine.py",
    "enginetailor/models/qwen3/sm103_bf16_b1/generate.py",
)


def load_model_family(cfg, weights, device: str, execution_plan):
    """Build the Qwen3 model; the runtime registry wraps the result."""
    from enginetailor.models.qwen3.model import Qwen3

    model = Qwen3(
        cfg,
        weights,
        device,
        model_plan=(execution_plan.model if execution_plan is not None else None),
    )
    return model, (151645, 151643)


MANIFEST = FamilyManifest(
    name="qwen3",
    gates=(
        (
            "enginetailor.models.qwen3.gate",
            GateCapability(
                precisions=frozenset({"bf16", "fp8"}),
                allowed_flags=frozenset({"--strict", "--fp8-baseline-attr"}),
            ),
        ),
    ),
    oracles=(
        (
            "enginetailor/models/qwen3/model.py",
            ("linear", "Qwen3._cos_sin", "Qwen3._attn", "Qwen3.forward"),
        ),
    ),
    protected_paths=("enginetailor/models/qwen3/reference_generation.py",),
    model_family=ModelFamilySpec(
        name="qwen3", loader="enginetailor.models.qwen3.family:load_model_family"
    ),
    exporter_profiles=(
        ExporterProfile(
            name="qwen3",
            arch="qwen3",
            source_files=_QWEN3,
            required_distributions=_CORE_DISTRIBUTIONS,
            observed_distributions=_QWEN3_OBSERVED,
            source_swiglu_distributions=_SOURCE_SWIGLU_DISTRIBUTIONS,
            capabilities=_OPENAI_CAPABILITIES,
            gate_modules=("enginetailor.models.qwen3.gate",),
            model_types=("qwen3",),
            model_module="enginetailor.models.qwen3.model",
            plan_module="enginetailor.models.qwen3.plan",
            target_adapter="enginetailor/models/qwen3/target_adapter.py",
            pre_extraction_sources=_PRE_EXTRACTION,
        ),
        ExporterProfile(
            name="qwen3-bf16-c16",
            arch="qwen3",
            source_files=_QWEN3,
            required_distributions=_CORE_DISTRIBUTIONS + _SGL_JIT_RUNTIME_DISTRIBUTIONS,
            observed_distributions=_QWEN3_MINIMAL_OBSERVED,
            source_swiglu_distributions=_SOURCE_SWIGLU_DISTRIBUTIONS,
            capabilities=_OPENAI_CAPABILITIES,
            gate_modules=("enginetailor.models.qwen3.gate",),
            model_types=("qwen3",),
            model_module="enginetailor.models.qwen3.model",
            plan_module="enginetailor.models.qwen3.plan",
            target_adapter="enginetailor/models/qwen3/target_adapter.py",
            pre_extraction_sources=_PRE_EXTRACTION,
        ),
    ),
)
