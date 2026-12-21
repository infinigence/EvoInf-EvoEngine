"""CPU/mock contracts for compact-L FlashInfer Gemma RMSNorm."""
from __future__ import annotations

import ast
import os
from pathlib import Path
import types
import unittest
from unittest import mock

import torch
import torch.nn as nn

from enginetailor.backends import pi05_l_rmsnorm as lnorm


ROOT = Path(__file__).resolve().parents[1]


class _RegularNorm(nn.Module):
    def __init__(self, hidden=8, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden))
        self.eps = eps
        self.dense = None

    def forward(self, x, cond=None):
        del cond
        return (
            lnorm._reference_gemma_rmsnorm(x, self.weight, self.eps),
            None,
        )


def _net(num_layers=18, hidden=8):
    layers = [
        types.SimpleNamespace(
            input_layernorm=_RegularNorm(hidden),
            post_attention_layernorm=_RegularNorm(hidden),
        )
        for _ in range(num_layers)
    ]
    language_model = types.SimpleNamespace(
        layers=layers,
        norm=_RegularNorm(hidden),
    )
    expert_norms = [_RegularNorm(hidden), _RegularNorm(hidden)]
    return types.SimpleNamespace(
        paligemma_with_expert=types.SimpleNamespace(
            paligemma=types.SimpleNamespace(
                language_model=language_model,
            ),
            gemma_expert=types.SimpleNamespace(
                model=types.SimpleNamespace(
                    layers=[
                        types.SimpleNamespace(
                            input_layernorm=expert_norms[0],
                            post_attention_layernorm=expert_norms[1],
                        )
                    ]
                )
            ),
        )
    ), expert_norms


def _l_norms(net):
    model = net.paligemma_with_expert.paligemma.language_model
    norms = []
    for layer in model.layers:
        norms.extend(
            (layer.input_layernorm, layer.post_attention_layernorm)
        )
    norms.append(model.norm)
    return norms


class LFlashInferRMSNormTests(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ["ENGINETAILOR_PI05_L_RMSNORM"] = "off"
        os.environ["ENGINETAILOR_PI05_L_RMSNORM_STRICT"] = "0"

    def tearDown(self):
        self.env.stop()

    def test_default_off_parser(self):
        self.assertEqual(lnorm.l_rmsnorm_mode(), "off")
        self.assertFalse(lnorm.l_rmsnorm_enabled())
        for raw in ("1", "on", "true", "yes", "flashinfer", "fi"):
            with self.subTest(raw=raw), mock.patch.dict(
                os.environ, {"ENGINETAILOR_PI05_L_RMSNORM": raw}
            ):
                self.assertEqual(lnorm.l_rmsnorm_mode(), "flashinfer")
                self.assertTrue(lnorm.l_rmsnorm_enabled())
        for raw in (
            "flashinfer_fused",
            "flashinfer_fused_attn",
            "flashinfer_fused_mlp",
            "flashinfer_fused_noclone",
            "triton_fused",
        ):
            with self.subTest(raw=raw), mock.patch.dict(
                os.environ, {"ENGINETAILOR_PI05_L_RMSNORM": raw}
            ):
                self.assertEqual(lnorm.l_rmsnorm_mode(), "off")
                self.assertFalse(lnorm.l_rmsnorm_enabled())
        with mock.patch.dict(
            os.environ, {"ENGINETAILOR_PI05_L_RMSNORM": "surprise"}
        ):
            with self.assertRaisesRegex(ValueError, "not in"):
                lnorm.l_rmsnorm_mode()

    def test_cpu_and_other_shape_fallback_is_literal_gemma_math(self):
        torch.manual_seed(0)
        x = torch.randn(2, 3, 8, dtype=torch.bfloat16)
        weight = torch.randn(8, dtype=torch.bfloat16)
        expected = lnorm._reference_gemma_rmsnorm(x, weight, 1e-6)
        actual = lnorm.l_gemma_rmsnorm_flashinfer(x, weight, 1e-6)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_launch_failure_is_strict_or_literal_reference_fallback(self):
        torch.manual_seed(1)
        x = torch.randn(2, 8, dtype=torch.bfloat16)
        weight = torch.randn(8, dtype=torch.bfloat16)
        expected = lnorm._reference_gemma_rmsnorm(x, weight, 1e-6)
        with mock.patch.object(
            lnorm, "_is_exact_cuda_contract", return_value=True
        ), mock.patch.multiple(
            lnorm, M=2, H=8
        ), mock.patch.object(
            lnorm,
            "_flashinfer_gemma_rmsnorm_out",
            side_effect=RuntimeError("synthetic norm launch failure"),
        ):
            actual = lnorm.l_gemma_rmsnorm_flashinfer(
                x, weight, 1e-6
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            os.environ["ENGINETAILOR_PI05_L_RMSNORM_STRICT"] = "1"
            with self.assertRaisesRegex(
                RuntimeError, "synthetic norm launch failure"
            ):
                lnorm.l_gemma_rmsnorm_flashinfer(x, weight, 1e-6)

        original = _RegularNorm(hidden=8)
        with mock.patch.object(
            lnorm, "_has_exact_weight_contract", return_value=True
        ):
            wrapper = lnorm._FlashInferGemmaRMSNorm(original)
        expected = original(x)[0]
        with mock.patch.object(
            lnorm, "_has_exact_input_contract", return_value=True
        ), mock.patch.multiple(
            lnorm, M=2, H=8
        ), mock.patch.object(
            lnorm,
            "_flashinfer_gemma_rmsnorm_out",
            side_effect=RuntimeError("synthetic wrapper launch failure"),
        ):
            os.environ["ENGINETAILOR_PI05_L_RMSNORM_STRICT"] = "0"
            actual, gate = wrapper(x)
            self.assertIsNone(gate)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            os.environ["ENGINETAILOR_PI05_L_RMSNORM_STRICT"] = "1"
            with self.assertRaisesRegex(
                RuntimeError, "synthetic wrapper launch failure"
            ):
                wrapper(x)

    def test_37_stable_regular_wrappers_share_weights_and_restore(self):
        torch.manual_seed(2)
        net, expert_norms = _net()
        originals = _l_norms(net)
        inputs = [torch.randn(2, 3, 8) for _ in originals]
        expected = [
            norm(x)[0] for norm, x in zip(originals, inputs, strict=True)
        ]

        with mock.patch.object(
            lnorm, "_flashinfer_available", return_value=True
        ):
            with lnorm.install_l_rmsnorm(
                net, mode="flashinfer"
            ) as first:
                self.assertEqual(len(first), 37)
                self.assertTrue(
                    all(
                        isinstance(item, lnorm._FlashInferGemmaRMSNorm)
                        for item in first
                    )
                )
                for index, (wrapper, original, x) in enumerate(
                    zip(first, originals, inputs, strict=True)
                ):
                    self.assertEqual(
                        wrapper.weight.data_ptr(),
                        original.weight.data_ptr(),
                    )
                    actual, gate = wrapper(x)
                    self.assertIsNone(gate)
                    torch.testing.assert_close(
                        actual, expected[index], rtol=0, atol=0
                    )
            self.assertEqual(_l_norms(net), originals)
            with lnorm.install_l_rmsnorm(
                net, mode="flashinfer"
            ) as second:
                self.assertEqual(
                    tuple(map(id, second)), tuple(map(id, first))
                )

        expert_model = net.paligemma_with_expert.gemma_expert.model
        self.assertIs(expert_model.layers[0].input_layernorm, expert_norms[0])
        self.assertIs(
            expert_model.layers[0].post_attention_layernorm,
            expert_norms[1],
        )

    def test_inference_mode_weights_have_stable_signature(self):
        with torch.inference_mode(), mock.patch.object(
            lnorm, "_flashinfer_available", return_value=True
        ):
            net, _ = _net(num_layers=1)
            originals = _l_norms(net)
            with lnorm.install_l_rmsnorm(
                net, mode="flashinfer"
            ) as pinned:
                self.assertEqual(len(pinned), 3)
                self.assertTrue(
                    all(wrapper.signature[-2] is None for wrapper in pinned)
                )
            self.assertEqual(_l_norms(net), originals)

    def test_adaptive_norm_and_missing_flashinfer_fail_closed(self):
        net, _ = _net(num_layers=1)
        adaptive = net.paligemma_with_expert.paligemma.language_model.norm
        adaptive.dense = nn.Linear(8, 24)
        with mock.patch.object(
            lnorm, "_flashinfer_available", return_value=True
        ):
            with self.assertRaisesRegex(ValueError, "adaptive"):
                with lnorm.install_l_rmsnorm(net, mode="flashinfer"):
                    pass
        adaptive.dense = None
        with mock.patch.object(
            lnorm, "_flashinfer_available", return_value=False
        ):
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                with lnorm.install_l_rmsnorm(net, mode="flashinfer"):
                    pass

    def test_flashinfer_out_custom_op_survives_fullgraph_aot(self):
        from torch._dynamo.backends.common import aot_autograd

        captured = []

        def fw_compiler(graph_module, _example_inputs):
            captured.append(graph_module)
            return graph_module.forward

        def fake_flashinfer(
            x, weight, eps, *, out=None, enable_pdl=None
        ):
            self.assertFalse(enable_pdl)
            out.copy_(
                lnorm._reference_gemma_rmsnorm(x, weight, eps)
            )
            return out

        def function(x, weight):
            output = torch.empty_like(x)
            lnorm._flashinfer_gemma_rmsnorm_out(
                x.reshape(2, 8),
                weight,
                output.reshape(2, 8),
                1e-6,
            )
            return output

        compiled = torch.compile(
            function,
            backend=aot_autograd(fw_compiler=fw_compiler),
            fullgraph=True,
            dynamic=False,
        )
        x = torch.randn(1, 2, 8)
        weight = torch.randn(8)
        with mock.patch.object(
            lnorm,
            "_flashinfer_gemma_rmsnorm",
            return_value=fake_flashinfer,
        ):
            actual = compiled(x, weight)
        expected = lnorm._reference_gemma_rmsnorm(
            x, weight, 1e-6
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(len(captured), 1)
        graph = str(captured[0].graph)
        self.assertIn("aten.empty_like", graph)
        self.assertIn("l_gemma_rmsnorm_flashinfer_out", graph)

    def test_candidate_only_context_compile_signature_and_restore(self):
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
        self.assertNotIn("install_l_rmsnorm", oracle)
        self.assertIn("install_l_rmsnorm", candidate)
        self.assertIn("_lrms_cm.__exit__", candidate)
        self.assertIn("break_stage is None", candidate)
        self.assertIn("device.type == 'cuda'", candidate)

        calls = [
            node
            for node in ast.walk(compile_forward)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "compile_cache_signature"
        ]
        self.assertEqual(len(calls), 1)
        signature_calls = {
            node.func.id
            for node in calls[0].args
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
        }
        self.assertIn("l_rmsnorm_mode", signature_calls)
        compile_source = (
            ROOT / "enginetailor" / "models" / "pi05" / "compile.py"
        ).read_text()
        self.assertIn(
            "self.l_rmsnorm_mode = l_rmsnorm_mode()",
            compile_source,
        )


if __name__ == "__main__":
    unittest.main()
