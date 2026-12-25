"""Llama family registration: gate, oracle, loader, exporter."""

from __future__ import annotations

from enginetailor.models._manifest import (
    ExporterProfile,
    FamilyManifest,
    GateCapability,
    ModelFamilySpec,
)

_CORE_DISTRIBUTIONS = ("torch", "safetensors", "tokenizers", "fastapi", "uvicorn")
_LLAMA_OBSERVED = (
    "flashinfer-python",
    "flashinfer-cubin",
    "flashinfer-jit-cache",
    "nvidia-cutlass-dsl-libs-cu13",
    "flash-attn-4",
)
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

_LLAMA = _COMMON + (
    "enginetailor/models/_manifest.py",
    "enginetailor/models/llama/family.py",
    "enginetailor/models/llama/target_adapter.py",
    "enginetailor/models/llama/sm103_bf16_b1/__init__.py",
    "enginetailor/models/llama/sm103_bf16_b1/weights.py",
    "enginetailor/models/llama/sm103_bf16_b1/forward.py",
    "enginetailor/models/llama/sm103_bf16_b1/engine.py",
    "enginetailor/models/llama/sm103_bf16_b1/generate.py",
    "enginetailor/models/llama/plan.py",
    "enginetailor/models/llama/model.py",
    "enginetailor/backends/dg_swiglu.py",
    "enginetailor/backends/rope.py",
    "enginetailor/kernels/deepgemm_swiglu/sm100_store_cd_swiglu.cuh",
)

_PRE_EXTRACTION = (
    "enginetailor/models/llama/target_adapter.py",
    "enginetailor/models/llama/sm103_bf16_b1/__init__.py",
    "enginetailor/models/llama/sm103_bf16_b1/weights.py",
    "enginetailor/models/llama/sm103_bf16_b1/forward.py",
    "enginetailor/models/llama/sm103_bf16_b1/engine.py",
    "enginetailor/models/llama/sm103_bf16_b1/generate.py",
)


def load_model_family(cfg, weights, device: str, execution_plan):
    """Build the Llama model; the runtime registry wraps the result."""
    from enginetailor.models.llama.model import Llama

    model = Llama(
        cfg,
        weights,
        device,
        model_plan=(execution_plan.model if execution_plan is not None else None),
        graph_plan=(execution_plan.graph if execution_plan is not None else None),
    )
    return model, (128001, 128008, 128009)


MANIFEST = FamilyManifest(
    name="llama",
    gates=(
        (
            "enginetailor.models.llama.gate",
            GateCapability(
                precisions=frozenset({"bf16"}),
                allowed_flags=frozenset(),
            ),
        ),
    ),
    oracles=(
        (
            "enginetailor/models/llama/model.py",
            (
                "linear",
                "_llama_rmsnorm",
                "_llama3_inv_freq",
                "Llama.__init__",
                "Llama._cos_sin",
                "Llama._attn",
                "Llama.forward",
                "Llama.forward_batched",
            ),
        ),
    ),
    model_family=ModelFamilySpec(
        name="llama", loader="enginetailor.models.llama.family:load_model_family"
    ),
    exporter_profiles=(
        ExporterProfile(
            name="llama",
            arch="llama",
            source_files=_LLAMA,
            required_distributions=_CORE_DISTRIBUTIONS,
            observed_distributions=_LLAMA_OBSERVED,
            source_swiglu_distributions=_SOURCE_SWIGLU_DISTRIBUTIONS,
            capabilities=_OPENAI_CAPABILITIES,
            gate_modules=("enginetailor.models.llama.gate",),
            model_types=("llama",),
            model_module="enginetailor.models.llama.model",
            plan_module="enginetailor.models.llama.plan",
            target_adapter="enginetailor/models/llama/target_adapter.py",
            pre_extraction_sources=_PRE_EXTRACTION,
        ),
    ),
)
