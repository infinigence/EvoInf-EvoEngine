"""CPU/mock contracts for the default-OFF qualified compact-L dual GeGLU."""
from __future__ import annotations

import ast
import os
from pathlib import Path
import types
import unittest
from unittest import mock

import pytest

pytest.importorskip("transformers")

import torch
import torch.nn as nn
import torch.nn.functional as F

from enginetailor.backends.pi05_bf16_ops import (
    _DownProjTriton,
    swap_l_down_proj,
)
from enginetailor.backends.pi05_l_geglu import (
    BEST_DUAL_CONFIG,
    _DualGeGLUMLP,
    install_l_geglu,
    l_dual_geglu,
    l_dual_geglu_visible,
    l_dual_geglu_visible_cuda,
    l_geglu_enabled,
    l_geglu_mode,
)


ROOT = Path(__file__).resolve().parents[1]


class _MLP(nn.Module):
    def __init__(self, hidden=8, intermediate=12):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        gate = F.linear(x, self.gate_proj.weight)
        up = F.linear(x, self.up_proj.weight)
        return self.down_proj(F.gelu(gate, approximate="tanh") * up)


def _net(num_layers=2):
    layers = [types.SimpleNamespace(mlp=_MLP()) for _ in range(num_layers)]
    return types.SimpleNamespace(
        paligemma_with_expert=types.SimpleNamespace(
            paligemma=types.SimpleNamespace(
                language_model=types.SimpleNamespace(layers=layers)
            )
        )
    )


def _layers(net):
    return net.paligemma_with_expert.paligemma.language_model.layers


class LGeGLUIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ["ENGINETAILOR_PI05_L_GEGLU"] = "off"
        os.environ["ENGINETAILOR_PI05_L_GATE_UP_PACK"] = "off"
        os.environ["ENGINETAILOR_PI05_QUANT_L"] = "off"

    def tearDown(self):
        self.env.stop()

    def test_default_off_parser_and_measured_best_config(self):
        self.assertEqual(l_geglu_mode(), "off")
        self.assertFalse(l_geglu_enabled())
        for raw in ("1", "on", "true", "yes", "dual"):
            with self.subTest(raw=raw), mock.patch.dict(
                os.environ, {"ENGINETAILOR_PI05_L_GEGLU": raw}
            ):
                self.assertEqual(l_geglu_mode(), "dual")
                self.assertTrue(l_geglu_enabled())
        for raw in ("dual_visible", "visible", "traceable"):
            with self.subTest(raw=raw), mock.patch.dict(
                os.environ, {"ENGINETAILOR_PI05_L_GEGLU": raw}
            ):
                self.assertEqual(l_geglu_mode(), "dual_visible")
                self.assertTrue(l_geglu_enabled())
        with mock.patch.dict(
            os.environ, {"ENGINETAILOR_PI05_L_GEGLU": "surprise"}
        ):
            with self.assertRaisesRegex(ValueError, "not in"):
                l_geglu_mode()
        self.assertEqual(
            (
                BEST_DUAL_CONFIG.block_m,
                BEST_DUAL_CONFIG.block_n,
                BEST_DUAL_CONFIG.block_k,
                BEST_DUAL_CONFIG.num_warps,
            ),
            (64, 128, 64, 4),
        )

    def test_custom_op_cpu_and_other_shape_fallback_is_literal_model_math(self):
        torch.manual_seed(0)
        x = torch.randn(2, 3, 8)
        gate_weight = torch.randn(12, 8)
        up_weight = torch.randn(12, 8)
        expected = F.gelu(
            F.linear(x, gate_weight), approximate="tanh"
        ) * F.linear(x, up_weight)
        actual = l_dual_geglu(x, gate_weight, up_weight)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual_visible = l_dual_geglu_visible(
            x, gate_weight, up_weight
        )
        torch.testing.assert_close(
            actual_visible, expected, rtol=0, atol=0
        )

    def test_launch_failure_is_strict_or_literal_reference_fallback(self):
        torch.manual_seed(3)
        x = torch.randn(2, 8)
        gate_weight = torch.randn(12, 8)
        up_weight = torch.randn(12, 8)
        expected = F.gelu(
            F.linear(x, gate_weight), approximate="tanh"
        ) * F.linear(x, up_weight)

        cases = (
            (
                "enginetailor.backends.pi05_l_geglu.launch_dual_geglu",
                l_dual_geglu,
            ),
            (
                "enginetailor.backends.pi05_l_geglu."
                "l_dual_geglu_visible_cuda",
                l_dual_geglu_visible,
            ),
        )
        for target, function in cases:
            with self.subTest(target=target), mock.patch(
                "enginetailor.backends.pi05_l_geglu._is_exact_cuda_contract",
                return_value=True,
            ), mock.patch.multiple(
                "enginetailor.backends.pi05_l_geglu",
                M=2,
                K=8,
                N=12,
            ), mock.patch(
                target, side_effect=RuntimeError("synthetic launch failure")
            ):
                os.environ["ENGINETAILOR_PI05_L_GEGLU_STRICT"] = "0"
                actual = function(x, gate_weight, up_weight)
                torch.testing.assert_close(
                    actual, expected, rtol=0, atol=0
                )
                os.environ["ENGINETAILOR_PI05_L_GEGLU_STRICT"] = "1"
                with self.assertRaisesRegex(
                    RuntimeError, "synthetic launch failure"
                ):
                    function(x, gate_weight, up_weight)

    def test_wrapper_shares_weights_is_stable_and_restores_original_mlp(self):
        torch.manual_seed(1)
        net = _net(num_layers=18)
        originals = [layer.mlp for layer in _layers(net)]
        state_keys = [tuple(mlp.state_dict()) for mlp in originals]
        inputs = [torch.randn(2, 3, 8) for _ in originals]
        references = [
            mlp(x) for mlp, x in zip(originals, inputs, strict=True)
        ]

        with install_l_geglu(net, mode="dual") as first:
            self.assertEqual(len(first), 18)
            for index, (layer, wrapper) in enumerate(
                zip(_layers(net), first, strict=True)
            ):
                self.assertIs(layer.mlp, wrapper)
                self.assertIsInstance(wrapper, _DualGeGLUMLP)
                self.assertEqual(
                    wrapper.gate_weight.data_ptr(),
                    originals[index].gate_proj.weight.data_ptr(),
                )
                self.assertEqual(
                    wrapper.up_weight.data_ptr(),
                    originals[index].up_proj.weight.data_ptr(),
                )
                self.assertEqual(tuple(wrapper.named_buffers()), ())
                torch.testing.assert_close(
                    wrapper(inputs[index]), references[index], rtol=0, atol=0
                )

        for index, layer in enumerate(_layers(net)):
            self.assertIs(layer.mlp, originals[index])
            self.assertEqual(tuple(layer.mlp.state_dict()), state_keys[index])

        with install_l_geglu(net, mode="dual") as second:
            self.assertEqual(
                tuple(map(id, second)), tuple(map(id, first))
            )
        with install_l_geglu(net, mode="dual_visible") as visible:
            self.assertEqual(len(visible), 18)
            self.assertTrue(
                all(wrapper.mode == "dual_visible" for wrapper in visible)
            )
            self.assertTrue(
                all(
                    id(wrapper) not in {id(item) for item in first}
                    for wrapper in visible
                )
            )

    def test_inference_mode_parameters_do_not_require_version_counter(self):
        with torch.inference_mode():
            net = _net(num_layers=2)
            originals = [layer.mlp for layer in _layers(net)]
            with install_l_geglu(net, mode="dual_visible") as pinned:
                self.assertEqual(len(pinned), 2)
                self.assertTrue(
                    all(
                        wrapper.signature[1][-1] is None
                        and wrapper.signature[2][-1] is None
                        for wrapper in pinned
                    )
                )
            self.assertEqual(
                [layer.mlp for layer in _layers(net)], originals
            )

    def test_visible_op_decomposes_inside_fullgraph_aot_compile(self):
        pytest.importorskip("triton")
        if not hasattr(torch.library, "triton_op"):
            self.skipTest("torch.library.triton_op unavailable")
        from torch._dynamo.backends.common import aot_autograd
        from torch._subclasses.fake_tensor import FakeTensorMode

        captured = []

        def fw_compiler(graph_module, _example_inputs):
            captured.append(graph_module)
            return graph_module.forward

        compiled = torch.compile(
            l_dual_geglu_visible_cuda,
            backend=aot_autograd(fw_compiler=fw_compiler),
            fullgraph=True,
            dynamic=False,
        )
        fake_mode = FakeTensorMode()
        with mock.patch(
            "torch._higher_order_ops.triton_kernel_wrap.log.warning"
        ), fake_mode:
            x = torch.empty(
                (1, 650, 2048),
                device="cuda",
                dtype=torch.bfloat16,
            )
            gate_weight = torch.empty(
                (16384, 2048),
                device="cuda",
                dtype=torch.bfloat16,
            )
            up_weight = torch.empty(
                (16384, 2048),
                device="cuda",
                dtype=torch.bfloat16,
            )
            output = compiled(x, gate_weight, up_weight)

        self.assertEqual(tuple(output.shape), (1, 650, 16384))
        self.assertEqual(len(captured), 1)
        targets = [
            str(node.target)
            for node in captured[0].graph.nodes
            if node.op == "call_function"
        ]
        self.assertTrue(
            any(
                "triton_kernel_wrapper_functional" in target
                for target in targets
            ),
            targets,
        )
        self.assertTrue(
            any("aten.empty" in target for target in targets),
            targets,
        )
        self.assertFalse(
            any("l_dual_geglu_visible_cuda" in target for target in targets),
            targets,
        )

    def test_visible_wrapper_cpu_fullgraph_uses_reference_fallback(self):
        if not hasattr(torch, "compile"):
            self.skipTest("torch.compile unavailable")
        torch.manual_seed(4)
        net = _net(num_layers=1)
        original = _layers(net)[0].mlp
        x = torch.randn(2, 3, 8)
        expected = original(x)
        captured = []

        def backend(graph_module, _example_inputs):
            captured.append(graph_module)
            return graph_module.forward

        with install_l_geglu(net, mode="dual_visible") as pinned:
            compiled = torch.compile(
                pinned[0],
                backend=backend,
                fullgraph=True,
                dynamic=False,
            )
            actual = compiled(x)
            compiled(x + 1)

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(len(captured), 1)
        targets = [
            str(node.target)
            for node in captured[0].graph.nodes
            if node.op == "call_function"
        ]
        self.assertFalse(
            any("l_dual_geglu_visible_cuda" in target for target in targets)
        )
        self.assertGreaterEqual(
            sum("linear" in target for target in targets), 3
        )
        self.assertIs(_layers(net)[0].mlp, original)

    def test_wrapper_composes_with_current_down_custom_op_and_mock_compile(self):
        if not hasattr(torch, "compile"):
            self.skipTest("torch.compile unavailable")
        torch.manual_seed(2)
        net = _net(num_layers=1)
        original = _layers(net)[0].mlp
        x = torch.randn(2, 3, 8)
        expected = original(x)
        captured = []

        def backend(graph_module, _example_inputs):
            captured.append(graph_module)
            return graph_module.forward

        with swap_l_down_proj(net):
            self.assertIsInstance(original.down_proj, _DownProjTriton)
            with install_l_geglu(net, mode="dual") as pinned:
                wrapper = pinned[0]
                self.assertIs(wrapper.down_proj, original.down_proj)
                compiled = torch.compile(
                    wrapper,
                    backend=backend,
                    fullgraph=True,
                    dynamic=False,
                )
                actual = compiled(x)
                compiled(x + 1)

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(len(captured), 1, "stable wrapper must not recompile")
        targets = [
            str(node.target)
            for node in captured[0].graph.nodes
            if node.op == "call_function"
        ]
        self.assertEqual(
            sum("omoe_pi05.l_dual_geglu" in target for target in targets),
            1,
        )
        self.assertEqual(
            sum("enginetailor_pi05.down_linear" in target for target in targets),
            1,
        )
        self.assertFalse(
            any("linear" in target and "down_linear" not in target
                for target in targets)
        )
        self.assertIs(_layers(net)[0].mlp, original)
        self.assertNotIsInstance(original.down_proj, _DownProjTriton)

    def test_dual_rejects_quant_and_packed_weight_composition(self):
        net = _net(num_layers=1)
        with mock.patch.dict(os.environ, {"ENGINETAILOR_PI05_QUANT_L": "gate,up"}):
            with self.assertRaisesRegex(RuntimeError, "QUANT_L=off"):
                with install_l_geglu(net, mode="dual"):
                    pass
        with mock.patch.dict(
            os.environ, {"ENGINETAILOR_PI05_L_GATE_UP_PACK": "gate_up"}
        ):
            with self.assertRaisesRegex(RuntimeError, "GATE_UP_PACK=off"):
                with install_l_geglu(net, mode="dual"):
                    pass

    def test_dual_forces_manual_a_even_when_down_custom_op_is_off(self):
        from enginetailor.models.pi05.compile import compile_stages

        with mock.patch.dict(
            os.environ,
            {
                "ENGINETAILOR_PI05_COMPILE_STAGES": "LA",
                "ENGINETAILOR_PI05_CUSTOM_OPS": "off",
                "ENGINETAILOR_PI05_L_GEGLU": "dual",
                "ENGINETAILOR_PI05_ATTN_A": "sdpa",
            },
        ):
            self.assertEqual(compile_stages(), {"L"})

    def test_candidate_only_context_and_compile_signature(self):
        model_source = (
            ROOT / "enginetailor" / "models" / "pi05" / "model.py"
        ).read_text()
        runtime_source = (
            ROOT / "enginetailor" / "models" / "pi05" / "runtime.py"
        ).read_text()

        def _functions(source):
            return {
                node.name: node
                for node in ast.walk(ast.parse(source))
                if isinstance(node, ast.FunctionDef)
            }

        oracle = ast.unparse(_functions(model_source)["forward"])
        runtime_functions = _functions(runtime_source)
        candidate = ast.unparse(runtime_functions["forward_candidate"])
        compile_forward = runtime_functions["_denoise_compile_forward"]
        self.assertNotIn("install_l_geglu", oracle)
        self.assertIn("install_l_geglu", candidate)
        self.assertIn("break_stage is None", candidate)
        self.assertIn("device.type == 'cuda'", candidate)
        self.assertIn("_lgeglu_cm.__exit__", candidate)

        calls = [
            node
            for node in ast.walk(compile_forward)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "compile_cache_signature"
        ]
        self.assertEqual(len(calls), 1)
        positional_names = {
            node.func.id
            for node in calls[0].args
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
        }
        self.assertIn("l_geglu_mode", positional_names)
        compile_source = (
            ROOT / "enginetailor" / "models" / "pi05" / "compile.py"
        ).read_text()
        self.assertIn("self.l_geglu_mode = l_geglu_mode()", compile_source)


if __name__ == "__main__":
    unittest.main()
