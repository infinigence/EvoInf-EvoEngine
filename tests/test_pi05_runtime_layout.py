"""CPU-only structure and public-entry contracts; no model weights required."""

# Frozen digests translated from the verified pre-migration source to the
# canonical namespace; full functions remain frozen, including environment keys.

import ast
import copy
import inspect
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch

from tests.reference_ast import ast_digest

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "enginetailor/models/pi05/model.py"
RUNTIME = ROOT / "enginetailor/models/pi05/runtime.py"
# Baseline: immutable dispatch HEAD 9cab589, AST digests (no Git needed in CI).
EXPECTED = {
    "candidate": {
        "_candidate_attn_impl": "1c50695048deccceaf69056c372a42631eb192952ccd69eccbb8366b4da43b51",
        "_denoise_compile_forward": "d69d3545158d06ec3ebbb39e07625fa8fee6c1a317d1cfc85039f02e512eafdb",
        "_denoise_graph_forward": "26112824f9ed85eecd5b9b57258ef02b01f2f66127d59ce294d7c48eb04de26f",
        "_embed_prefix_candidate": "7bc25c64cb5068ab71cd3520090f8e81df882be5e936f9debc6e1c29b5ff5b05",
        "_embed_prefix_compiled": "4096dd9b4aeb6ec68b5882894ed598425280c7d945e7c4500202da64f1226790",
        "forward_candidate": "a4d20bb70ac7bfda0d3d6d3bac314dc2218f12860e1932b6f5a0025e12a9e404",
    },
    "frozen": {
        "Pi0Network._all_conds": "ee96db89bd982e5069878cc74d054390a47a2f32a4a9abfd5ab0a05e6377afb2",
        "Pi0Network._denoise_cache": "7f84ec8dced98bb3ee458adaed707a8cacde027ac2be7d915c3f8db8acfc398e",
        "Pi0Network._prepare_attention_masks_4d": "8d58eb207c0fb5fbce45508a063fd9772c705627ffd75057d975207e067148cf",
        "Pi0Network.denoise_step": "a0d4806bf3fb441ca929cfc3d0cee214e3ba950f0f0ec6093cb62d21afb94ee2",
        "Pi0Network.embed_prefix": "d2fbe009b24b24d96d0b1c4a3b32d029f3d8371844531520dad0be00ced7e289",
        "Pi0Network.embed_suffix": "92886e92aafe10848dfa8c60ad21d78ce4565376574055b88a9e5196bc507065",
        "Pi0Network.forward": "9a31eef6cfe7b1f628d3deb325331efa63409acf9008f66f018c6ef35686270e",
        "Pi0Network.run_action_expert_forward": "61fc2d9f6ccf89bedd07bdcc6614753af8278b8bcd9426c350a3fb4d2328a1e5",
        "Pi0Network.run_language_model_prefix": "dad475470e7a57f86c84b62a830509d1458c3a5cb07e35bc4668e983f6c4facf",
        "Pi0Network.sample_noise": "06dd0807fab9e23493dd44e9b93eab515e85ba911db4efdd73dd03eb23411e8c",
        "_get_gemma_config": "24a8cd01f655eadcc84c49bbdbc9807e211040a24154cb0f864ed142b9086a27",
        "create_sinusoidal_pos_embedding": "e78f5d333728aad521fe298dbc225f6f01fc9dcdbe930e3ca4f49e7148ae3560",
        "get_safe_dtype": "971f5cfd1ee1a617e8d0652fd20cb1064c3dcdb075c9404cc619cb703bf228ac",
        "make_att_2d_masks": "be0e022d9a06fdade053153e14f1a4165cd1727e7514304bb9bdd663fde35152",
    },
}


def candidate_digest(node):
    node = copy.deepcopy(node)
    # Dedenting a method into a module only changes docstring indentation.
    for child in ast.walk(node):
        if isinstance(child, (ast.FunctionDef, ast.ClassDef)) and child.body:
            first = child.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                first.value.value = inspect.cleandoc(first.value.value)
    return ast_digest(node)


def test_frozen_reference_and_candidate_body_parity():
    from orchestrate.guard import _function_map, _reachable_local_functions, MODEL_SPECS

    tree = ast.parse(MODEL.read_text())
    functions = _function_map(tree)
    frozen = _reachable_local_functions(tree, MODEL_SPECS["enginetailor/models/pi05/model.py"])
    assert frozen == sorted(EXPECTED["frozen"])
    for name, expected in EXPECTED["frozen"].items():
        assert ast_digest(functions[name]) == expected, name

    class RestoreAmbient(ast.NodeTransformer):
        def visit_Attribute(self, node):
            if isinstance(node.value, ast.Name) and node.value.id == "_model":
                return ast.Name(id=node.attr, ctx=ast.Load())
            return self.generic_visit(node)

    candidate = _function_map(ast.parse(RUNTIME.read_text()))
    for name, expected in EXPECTED["candidate"].items():
        node = RestoreAmbient().visit(copy.deepcopy(candidate[name]))
        if name != "_candidate_attn_impl":
            # The runtime twin is the model shim plus a trailing _model kwarg.
            assert node.args.kwonlyargs and node.args.kwonlyargs[-1].arg == "_model"
            node.args.kwonlyargs = node.args.kwonlyargs[:-1]
            node.args.kw_defaults = node.args.kw_defaults[:-1]
            entry = functions["Pi0Network." + name]
            assert ast.dump(entry.args) == ast.dump(node.args)
            assert [ast.dump(d) for d in entry.decorator_list] == [
                ast.dump(d) for d in node.decorator_list
            ]
        assert candidate_digest(node) == expected, name


@pytest.fixture
def public_model(monkeypatch):
    # Execute actual compatibility methods, without importing the heavy Gemma stack.
    tree = ast.parse(MODEL.read_text())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Pi0Network"
    )
    methods = [
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name in EXPECTED["candidate"]
    ]
    stub = ast.ClassDef(
        name="Pi0Network",
        bases=[],
        keywords=[],
        body=methods,
        decorator_list=[],
        type_params=[],
    )
    module = ModuleType("enginetailor.models.pi05._layout_test")
    module.__package__ = "enginetailor.models.pi05"
    module.torch = torch
    import os

    module.os = os
    module._candidate_attn_impl = lambda: ("sdpa", "sdpa")
    module._get_gemma_config = lambda variant: NS(depth=1, num_kv_heads=1, head_dim=1)
    module._KVBuffer = lambda **kw: NS(**kw)
    module.make_att_2d_masks = lambda *args: torch.ones(1, 2, 2)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[stub], type_ignores=[])),
            str(MODEL),
            "exec",
        ),
        module.__dict__,
    )
    model = module.Pi0Network()
    model.action_expert_variant = "fake"
    model._torch_dtype = torch.float32
    model.action_horizon = 2
    model.action_dim = 1
    lm = NS(_attn_implementation="oracle-l")
    ex = NS(_attn_implementation="oracle-a")
    model.paligemma_with_expert = NS(
        paligemma=NS(language_model=NS(config=lm)), gemma_expert=NS(model=NS(config=ex))
    )
    events = []

    class Context:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            events.append(self.name + "+")

        def __exit__(self, *args):
            events.append(self.name + "-")

    def backend(name, **attrs):
        mod = ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    backend("enginetailor.backends.pi05_bf16_ops", maybe_custom_ops=lambda m: Context("custom"))
    backend("enginetailor.backends.pi05_orch_cache", orch_cache_enabled=lambda: False)
    # imports retrieve both names even on disabled paths
    sys.modules["enginetailor.backends.pi05_orch_cache"].get_orch_cache = lambda m: None
    backend(
        "enginetailor.backends.pi05_quant_l",
        quant_l_enabled=lambda: True,
        ensure_l_quant_calibrated=lambda *a: events.append("calibrate"),
        install_quant_l=lambda m: Context("quant"),
    )
    backend(
        "enginetailor.models.pi05.compile",
        compile_enabled=lambda: True,
        compile_stages=lambda: {"L", "A"},
    )

    def prefix(*args):
        assert torch.is_inference_mode_enabled()
        return torch.ones(1, 2, 1), torch.ones(1, 2), torch.ones(1, 2)

    model.embed_prefix = prefix
    model._prepare_attention_masks_4d = lambda x: x
    model.run_language_model_prefix = lambda *a: events.append("L")
    model.sample_noise = lambda *a: events.append("noise") or torch.ones(1, 2, 1)
    model._denoise_cache = lambda *a: None
    model._all_conds = lambda steps, device: torch.zeros(steps, 1)
    model.denoise_step = lambda *a: torch.full((1, 2, 1), 0.25)
    for key in (
        "ENGINETAILOR_PI05_COMPILE_STRICT",
        "ENGINETAILOR_PI05_GRAPH_STRICT",
        "ENGINETAILOR_PI05_QUANT_L_STRICT",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ENGINETAILOR_PI05_GRAPH", "1")
    return model, module, events, lm, ex


def inputs(device="cpu"):
    return ([NS(device=torch.device(device), shape=(1, 2))], [], None, None)


@pytest.mark.parametrize("stage", [None, "skip_L", "zero_out"])
def test_public_eager_negative_controls_and_rng(public_model, stage):
    model, module, events, lm, ex = public_model
    result = model.forward_candidate(*inputs(), num_flow_steps=2, break_stage=stage)
    assert torch.equal(
        result, torch.full((1, 2, 1), 0.0 if stage == "zero_out" else 0.75)
    )
    assert ("L" in events) == (stage != "skip_L")
    assert events.count("noise") == 1
    assert events[0] == "custom+" and events[-1] == "custom-"
    assert (
        lm._attn_implementation == "oracle-l" and ex._attn_implementation == "oracle-a"
    )


def test_compile_graph_eager_order_and_context_cleanup(public_model):
    model, module, events, lm, ex = public_model

    def fail(name):
        def call(*args, **kwargs):
            events.append(name)
            raise RuntimeError(name)

        return call

    model._denoise_compile_forward = fail("compile")
    model._denoise_graph_forward = fail("graph")
    result = model.forward_candidate(*inputs("cuda"), num_flow_steps=2)
    assert torch.equal(result, torch.full((1, 2, 1), 0.75))
    assert events == [
        "custom+",
        "calibrate",
        "quant+",
        "compile",
        "graph",
        "L",
        "noise",
        "quant-",
        "custom-",
    ]
    assert (
        lm._attn_implementation == "oracle-l" and ex._attn_implementation == "oracle-a"
    )


def test_strict_compile_failure_restores_contexts(public_model, monkeypatch):
    model, module, events, lm, ex = public_model
    monkeypatch.setenv("ENGINETAILOR_PI05_COMPILE_STRICT", "1")

    def fail(*args, **kwargs):
        raise RuntimeError("compile failed")

    model._denoise_compile_forward = fail
    with pytest.raises(RuntimeError, match="compile failed"):
        model.forward_candidate(*inputs("cuda"))
    assert events[-2:] == ["quant-", "custom-"]
    assert (
        lm._attn_implementation == "oracle-l" and ex._attn_implementation == "oracle-a"
    )


def test_successful_compile_precedes_graph_and_restores(public_model):
    model, module, events, lm, ex = public_model
    result = object()
    model._denoise_compile_forward = lambda *a, **k: result
    model._denoise_graph_forward = lambda *a, **k: pytest.fail("graph after compile success")
    assert model.forward_candidate(*inputs("cuda")) is result
    assert events == ["custom+", "calibrate", "quant+", "quant-", "custom-"]
    assert (
        lm._attn_implementation == "oracle-l" and ex._attn_implementation == "oracle-a"
    )


def test_supplied_noise_does_not_sample(public_model):
    model, module, events, lm, ex = public_model
    noise = torch.full((1, 2, 1), 2.0)
    result = model.forward_candidate(*inputs(), num_flow_steps=2, noise=noise)
    assert torch.equal(result, torch.full_like(noise, 1.75))
    assert torch.equal(noise, torch.full_like(noise, 2.0))
    assert "noise" not in events


def test_graph_success_after_compile_failure(public_model):
    model, module, events, lm, ex = public_model

    def fail(*args, **kwargs):
        events.append("compile")
        raise RuntimeError("unsupported")

    result = object()
    model._denoise_compile_forward = fail
    model._denoise_graph_forward = lambda *a: events.append("graph") or result
    assert model.forward_candidate(*inputs("cuda")) is result
    assert events == [
        "custom+",
        "calibrate",
        "quant+",
        "compile",
        "graph",
        "quant-",
        "custom-",
    ]
    assert (
        lm._attn_implementation == "oracle-l" and ex._attn_implementation == "oracle-a"
    )
