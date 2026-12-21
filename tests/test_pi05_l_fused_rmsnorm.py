"""CPU/mock contracts for compact-L fused residual-add -> Gemma RMSNorm."""
from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path
import types
import pytest
import unittest
from unittest import mock

import torch
from torch import nn

from enginetailor.backends import pi05_l_fused_rmsnorm as fused
from enginetailor.backends import pi05_l_triton_add_rmsnorm as triton_fused


ROOT = Path(__file__).resolve().parents[1]


class _RegularNorm(nn.Module):
    def __init__(self, hidden=8):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden))
        self.eps = 1e-6
        self.dense = None
        self.calls = 0

    def forward(self, x, cond=None):
        if cond is not None:
            raise ValueError("regular norm received conditioning")
        self.calls += 1
        return fused._reference_gemma_rmsnorm(
            x, self.weight, self.eps
        ), None


class _Attention(nn.Module):
    def __init__(self, hidden=8):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.calls = 0

    def forward(self, hidden_states, **kwargs):
        del kwargs
        self.calls += 1
        return self.proj(hidden_states), None


class _MLP(nn.Module):
    def __init__(self, hidden=8):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return self.proj(x)


class _Layer(nn.Module):
    def __init__(self, hidden=8):
        super().__init__()
        self.input_layernorm = _RegularNorm(hidden)
        self.post_attention_layernorm = _RegularNorm(hidden)
        self.self_attn = _Attention(hidden)
        self.mlp = _MLP(hidden)


class _LanguageModel(nn.Module):
    def __init__(self, hidden=8, layers=fused.LAYERS):
        super().__init__()
        self.layers = nn.ModuleList(
            [_Layer(hidden) for _ in range(layers)]
        )
        self.norm = _RegularNorm(hidden)

    @staticmethod
    def rotary_emb(x, position_ids):
        del position_ids
        return x[..., :1], x[..., :1]


class _Net(nn.Module):
    def __init__(self, language_model):
        super().__init__()
        self.paligemma_with_expert = types.SimpleNamespace(
            paligemma=types.SimpleNamespace(
                language_model=language_model
            )
        )

    def run_language_model_prefix(self, *args):
        del args
        return "original"


def _reference_prefix(language_model, prefix, mask, positions, kv=None):
    residual = prefix
    position_embeddings = language_model.rotary_emb(residual, positions)
    cache_position = torch.arange(
        residual.shape[1], device=residual.device
    )
    for layer in language_model.layers:
        normalized, gate = layer.input_layernorm(residual)
        assert gate is None
        delta, _ = layer.self_attn(
            hidden_states=normalized,
            attention_mask=mask,
            position_ids=positions,
            past_key_value=kv,
            use_cache=True,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
        )
        residual = residual + delta
        normalized, gate = layer.post_attention_layernorm(residual)
        assert gate is None
        residual = residual + layer.mlp(normalized)
    output, gate = language_model.norm(residual)
    assert gate is None
    return output


def _reset_calls(language_model):
    for layer in language_model.layers:
        layer.input_layernorm.calls = 0
        layer.post_attention_layernorm.calls = 0
        layer.self_attn.calls = 0
        layer.mlp.calls = 0
    language_model.norm.calls = 0


def _fake_native(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    updated = residual + input
    residual.copy_(updated)
    input.copy_(fused._reference_gemma_rmsnorm(
        updated, weight, eps
    ))


class LFusedRMSNormTests(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ[_env := "ENGINETAILOR_PI05_L_RMSNORM"] = "off"
        os.environ[f"{_env}_STRICT"] = "0"

    def tearDown(self):
        self.env.stop()

    def test_default_off_and_exact_mode_parser(self):
        self.assertEqual(fused.l_rmsnorm_mode(), "off")
        self.assertFalse(fused.l_rmsnorm_enabled())
        with mock.patch.dict(
            os.environ,
            {"ENGINETAILOR_PI05_L_RMSNORM": "flashinfer-fused"},
        ):
            self.assertEqual(
                fused.l_rmsnorm_mode(), "flashinfer_fused"
            )
            self.assertTrue(fused.l_rmsnorm_enabled())
        expected_seams = {
            "off": 0,
            "flashinfer_fused": 36,
            "flashinfer_fused_attn": 18,
            "flashinfer_fused_mlp": 18,
            "flashinfer_fused_noclone": 35,
            "triton_fused": 36,
        }
        for mode, seams in expected_seams.items():
            with self.subTest(mode=mode), mock.patch.dict(
                os.environ, {"ENGINETAILOR_PI05_L_RMSNORM": mode}
            ):
                self.assertEqual(fused.l_rmsnorm_mode(), mode)
                self.assertEqual(
                    fused.l_rmsnorm_fused_seams(mode), seams
                )
                self.assertEqual(
                    fused.l_rmsnorm_enabled(), mode != "off"
                )
        for invalid in ("flashinfer", "1", "plain", "surprise"):
            with self.subTest(invalid=invalid), mock.patch.dict(
                os.environ, {"ENGINETAILOR_PI05_L_RMSNORM": invalid}
            ):
                with self.assertRaisesRegex(ValueError, "not in"):
                    fused.l_rmsnorm_mode()

    def test_literal_fallback_preserves_bf16_add_boundary_and_weight_plus_one(self):
        torch.manual_seed(0)
        delta = torch.randn(2, 3, 8, dtype=torch.bfloat16)
        residual = torch.randn_like(delta)
        weight = torch.randn(8, dtype=torch.bfloat16)
        expected_residual = residual + delta
        expected_norm = fused._reference_gemma_rmsnorm(
            expected_residual, weight, 1e-6
        )
        actual_norm, actual_residual = (
            fused._reference_fused_add_rmsnorm(
                delta, residual, weight, 1e-6
            )
        )
        self.assertEqual(actual_residual.dtype, torch.bfloat16)
        torch.testing.assert_close(
            actual_residual, expected_residual, rtol=0, atol=0
        )
        torch.testing.assert_close(
            actual_norm, expected_norm, rtol=0, atol=0
        )

    def test_whole_runner_matches_layers_for_each_seam_mode(self):
        torch.manual_seed(1)
        language_model = _LanguageModel().eval()
        prefix = torch.randn(1, 3, 8)
        mask = torch.ones(1, 1, 3, 3)
        positions = torch.arange(3)[None]
        expected = _reference_prefix(
            language_model, prefix.clone(), mask, positions
        )
        cases = (
            ("flashinfer_fused", 36, 1, 0, 0),
            ("flashinfer_fused_attn", 18, 18, 0, 1),
            ("flashinfer_fused_mlp", 18, 1, 18, 0),
            ("flashinfer_fused_noclone", 35, 1, 1, 0),
            ("triton_fused", 36, 1, 0, 0),
        )
        for mode, seams, input_calls, post_calls, final_calls in cases:
            with self.subTest(mode=mode):
                _reset_calls(language_model)
                runner = fused._FusedLPrefixRunner(
                    language_model, mode=mode, native=False
                ).eval()
                with mock.patch.object(
                    fused,
                    "_reference_fused_add_rmsnorm",
                    wraps=fused._reference_fused_add_rmsnorm,
                ) as add_norm:
                    actual = runner(
                        prefix.clone(), mask, positions, None
                    )

                torch.testing.assert_close(
                    actual, expected, rtol=0, atol=0
                )
                self.assertEqual(add_norm.call_count, seams)
                self.assertEqual(runner.fused_seams, seams)
                self.assertEqual(
                    sum(
                        layer.input_layernorm.calls
                        for layer in language_model.layers
                    ),
                    input_calls,
                )
                self.assertEqual(
                    sum(
                        layer.post_attention_layernorm.calls
                        for layer in language_model.layers
                    ),
                    post_calls,
                )
                self.assertEqual(
                    language_model.norm.calls, final_calls
                )
                self.assertTrue(all(
                    layer.self_attn.calls == 1
                    and layer.mlp.calls == 1
                    for layer in language_model.layers
                ))

                fused_weights = [
                    call.args[2] for call in add_norm.call_args_list
                ]
                if mode not in (
                    "flashinfer_fused_mlp",
                    "flashinfer_fused_noclone",
                ):
                    self.assertIs(
                        fused_weights[0],
                        language_model.layers[
                            0
                        ].post_attention_layernorm.weight,
                    )
                if mode != "flashinfer_fused_attn":
                    self.assertIs(
                        fused_weights[-1],
                        language_model.norm.weight,
                    )

    def test_mutation_custom_op_updates_both_outputs(self):
        torch.manual_seed(2)
        input = torch.randn(2, 3, 8, dtype=torch.bfloat16)
        residual = torch.randn_like(input)
        weight = torch.randn(8, dtype=torch.bfloat16)
        expected_residual = residual + input
        expected_input = fused._reference_gemma_rmsnorm(
            expected_residual, weight, 1e-6
        )
        with mock.patch.object(
            fused,
            "_flashinfer_gemma_fused_add_rmsnorm",
            new=_fake_native,
        ):
            fused.l_gemma_fused_add_rmsnorm(
                input, residual, weight, 1e-6
            )
        torch.testing.assert_close(
            residual, expected_residual, rtol=0, atol=0
        )
        torch.testing.assert_close(
            input, expected_input, rtol=0, atol=0
        )

    def test_eager_launch_exception_disables_native_and_recovers(self):
        torch.manual_seed(3)
        language_model = _LanguageModel().eval()
        runner = fused._FusedLPrefixRunner(
            language_model, native=True
        ).eval()
        prefix = torch.randn(1, 3, 8)
        original_prefix = prefix.clone()
        mask = torch.ones(1, 1, 3, 3)
        positions = torch.arange(3)[None]
        expected = _reference_prefix(
            language_model, prefix.clone(), mask, positions
        )
        _reset_calls(language_model)
        with mock.patch.object(
            fused, "_runtime_contract", return_value=True
        ), mock.patch.object(
            fused,
            "l_gemma_fused_add_rmsnorm",
            side_effect=RuntimeError("mock native rejection"),
        ) as native, mock.patch("builtins.print"):
            actual = runner(prefix, mask, positions, None)
        self.assertEqual(native.call_count, 1)
        self.assertTrue(runner._native_failed)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            prefix, original_prefix, rtol=0, atol=0
        )

    def test_noclone_partial_native_failure_preserves_input_and_recovers(self):
        torch.manual_seed(31)
        language_model = _LanguageModel().eval()
        runner = fused._FusedLPrefixRunner(
            language_model,
            mode="flashinfer_fused_noclone",
            native=True,
        ).eval()
        prefix = torch.randn(1, 3, 8)
        original_prefix = prefix.clone()
        mask = torch.ones(1, 1, 3, 3)
        positions = torch.arange(3)[None]
        expected = _reference_prefix(
            language_model, prefix.clone(), mask, positions
        )

        def mutate_then_fail(input, residual, weight, eps):
            del weight, eps
            input.fill_(123)
            residual.fill_(-456)
            raise RuntimeError("mock failure after partial mutation")

        _reset_calls(language_model)
        with mock.patch.object(
            fused, "_runtime_contract", return_value=True
        ), mock.patch.object(
            fused,
            "l_gemma_fused_add_rmsnorm",
            side_effect=mutate_then_fail,
        ) as native, mock.patch("builtins.print"):
            actual = runner(prefix, mask, positions, None)
        self.assertEqual(native.call_count, 1)
        self.assertTrue(runner._native_failed)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            prefix, original_prefix, rtol=0, atol=0
        )

    def test_strict_launch_exception_raises(self):
        runner = fused._FusedLPrefixRunner(
            _LanguageModel(), native=True
        )
        norm = _RegularNorm()
        delta = torch.randn(1, 3, 8)
        residual = torch.randn_like(delta)
        with mock.patch.dict(
            os.environ, {"ENGINETAILOR_PI05_L_RMSNORM_STRICT": "1"}
        ), mock.patch.object(
            fused, "_runtime_contract", return_value=True
        ), mock.patch.object(
            fused,
            "l_gemma_fused_add_rmsnorm",
            side_effect=RuntimeError("strict rejection"),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "strict rejection"
            ):
                runner._add_then_norm(delta, residual, norm)

    def test_install_is_stable_candidate_only_and_always_restores(self):
        language_model = _LanguageModel()
        net = _Net(language_model)
        self.assertNotIn(
            "run_language_model_prefix", net.__dict__
        )
        with mock.patch.object(
            fused, "_validate_product_contract"
        ):
            with fused.install_l_fused_rmsnorm(
                net,
                prefix_len=fused.M,
                mode="flashinfer_fused",
            ) as first:
                self.assertIs(
                    net.run_language_model_prefix, first
                )
                self.assertIsInstance(
                    first, fused._FusedLPrefixRunner
                )
                self.assertEqual(
                    fused.l_rmsnorm_compile_mode(net),
                    "flashinfer_fused",
                )
            self.assertNotIn(
                "run_language_model_prefix", net.__dict__
            )
            self.assertEqual(
                fused.l_rmsnorm_compile_mode(net), "off"
            )
            self.assertEqual(
                net.run_language_model_prefix(),
                "original",
            )
            with self.assertRaisesRegex(
                RuntimeError, "body failed"
            ):
                with fused.install_l_fused_rmsnorm(
                    net,
                    prefix_len=fused.M,
                    mode="flashinfer_fused",
                ) as second:
                    self.assertIs(second, first)
                    raise RuntimeError("body failed")
            self.assertNotIn(
                "run_language_model_prefix", net.__dict__
            )
            with fused.install_l_fused_rmsnorm(
                net,
                prefix_len=fused.M,
                mode="flashinfer_fused_attn",
            ) as half:
                self.assertIsNot(half, first)
                self.assertEqual(half.fused_seams, 18)
                self.assertEqual(
                    fused.l_rmsnorm_compile_mode(net),
                    "flashinfer_fused_attn",
                )
            with fused.install_l_fused_rmsnorm(
                net,
                prefix_len=fused.M,
                mode="triton_fused",
            ) as visible:
                self.assertIsNot(visible, first)
                self.assertTrue(visible.triton_visible)
                self.assertTrue(visible.no_prefix_clone)
                self.assertEqual(visible.fused_seams, 36)
                self.assertEqual(
                    fused.l_rmsnorm_compile_mode(net),
                    "triton_fused",
                )

    def test_setup_failure_never_replaces_original_runner(self):
        net = _Net(_LanguageModel())
        with mock.patch.object(
            fused,
            "_validate_product_contract",
            side_effect=RuntimeError("API unavailable"),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "API unavailable"
            ):
                with fused.install_l_fused_rmsnorm(
                    net,
                    prefix_len=fused.M,
                    mode="flashinfer_fused",
                ):
                    pass
        self.assertNotIn(
            "run_language_model_prefix", net.__dict__
        )
        self.assertEqual(
            net.run_language_model_prefix(), "original"
        )

    def test_pinned_flashinfer_api_validation(self):
        def good(
            input,
            residual,
            weight,
            eps=1e-6,
            enable_pdl=None,
        ):
            del input, residual, weight, eps, enable_pdl

        fake = types.SimpleNamespace(
            __version__="0.6.12",
            __file__="/mock/flashinfer/__init__.py",
            norm=types.SimpleNamespace(
                gemma_fused_add_rmsnorm=good
            ),
        )
        with mock.patch.object(
            fused, "_flashinfer_module", return_value=fake
        ):
            version, signature = (
                fused.validate_flashinfer_fused_api()
            )
        self.assertEqual(version, "0.6.12")
        self.assertIn("enable_pdl", signature.parameters)
        fake.__version__ = "0.6.13"
        with mock.patch.object(
            fused, "_flashinfer_module", return_value=fake
        ):
            with self.assertRaisesRegex(
                RuntimeError, "0.6.12 required"
            ):
                fused.validate_flashinfer_fused_api()

        def missing(input, residual, weight, eps=1e-6):
            del input, residual, weight, eps

        fake.__version__ = "0.6.12"
        fake.norm.gemma_fused_add_rmsnorm = missing
        with mock.patch.object(
            fused, "_flashinfer_module", return_value=fake
        ):
            with self.assertRaisesRegex(
                RuntimeError, "enable_pdl"
            ):
                fused.validate_flashinfer_fused_api()

    def test_full_runner_survives_aot_with_selected_mutation_nodes(self):
        from torch._dynamo.backends.common import aot_autograd

        torch.manual_seed(4)
        language_model = _LanguageModel().eval()
        prefix = torch.randn(1, 3, 8)
        mask = torch.ones(1, 1, 3, 3)
        positions = torch.arange(3)[None]
        expected = _reference_prefix(
            language_model, prefix.clone(), mask, positions
        )
        for mode, seams in (
            ("flashinfer_fused", 36),
            ("flashinfer_fused_attn", 18),
            ("flashinfer_fused_mlp", 18),
            ("flashinfer_fused_noclone", 35),
        ):
            with self.subTest(mode=mode):
                torch._dynamo.reset()
                captured = []

                def fw_compiler(graph_module, _example_inputs):
                    captured.append(graph_module)
                    return graph_module.forward

                runner = fused._FusedLPrefixRunner(
                    language_model, mode=mode, native=True
                ).eval()
                _reset_calls(language_model)
                with mock.patch.object(
                    fused,
                    "_runtime_contract",
                    new=lambda *args: True,
                ), mock.patch.object(
                    fused,
                    "_flashinfer_gemma_fused_add_rmsnorm",
                    new=_fake_native,
                ), torch.no_grad():
                    compiled = torch.compile(
                        runner,
                        backend=aot_autograd(
                            fw_compiler=fw_compiler
                        ),
                        fullgraph=True,
                        dynamic=False,
                    )
                    compiled_input = prefix.clone()
                    actual = compiled(
                        compiled_input, mask, positions, None
                    )
                torch.testing.assert_close(
                    actual, expected, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    compiled_input, prefix, rtol=0, atol=0
                )
                self.assertEqual(len(captured), 1)
                graph = str(captured[0].graph)
                self.assertEqual(
                    graph.count(
                        "omoe_pi05."
                        "l_gemma_fused_add_rmsnorm.default"
                    ),
                    seams,
                )
                if mode == "flashinfer_fused_noclone":
                    self.assertNotIn("aten.clone.default", graph)
                else:
                    self.assertIn("aten.clone.default", graph)
                self.assertIn("auto_functionalized", graph)
        torch._dynamo.reset()

    def test_triton_op_decomposes_inside_fullgraph_aot_compile(self):
        pytest.importorskip("triton")
        from torch._dynamo.backends.common import aot_autograd
        from torch._subclasses.fake_tensor import FakeTensorMode

        captured = []

        def fw_compiler(graph_module, _example_inputs):
            captured.append(graph_module)
            return graph_module.forward

        compiled = torch.compile(
            triton_fused.l_add_gemma_rmsnorm_triton_cuda,
            backend=aot_autograd(fw_compiler=fw_compiler),
            fullgraph=True,
            dynamic=False,
        )
        fake_mode = FakeTensorMode()
        with mock.patch(
            "torch._higher_order_ops.triton_kernel_wrap.log.warning"
        ), fake_mode:
            delta = torch.empty(
                (1, fused.M, fused.H),
                device="cuda",
                dtype=torch.bfloat16,
            )
            residual = torch.empty_like(delta)
            weight = torch.empty(
                (fused.H,),
                device="cuda",
                dtype=torch.bfloat16,
            )
            normed, updated = compiled(delta, residual, weight)

        self.assertEqual(tuple(normed.shape), (1, fused.M, fused.H))
        self.assertEqual(tuple(updated.shape), (1, fused.M, fused.H))
        self.assertEqual(len(captured), 1)
        graph = str(captured[0].graph)
        self.assertIn("triton_kernel_wrapper_functional", graph)
        self.assertNotIn(
            "omoe_pi05.l_add_gemma_rmsnorm_triton_cuda",
            graph,
        )
        torch._dynamo.reset()

    def test_candidate_compile_and_outer_graph_signatures_carry_mode(self):
        model_source = (
            ROOT / "enginetailor" / "models" / "pi05" / "model.py"
        ).read_text()
        model_functions = {
            node.name: node
            for node in ast.walk(ast.parse(model_source))
            if isinstance(node, ast.FunctionDef)
        }
        runtime_source = (
            ROOT / "enginetailor" / "models" / "pi05" / "runtime.py"
        ).read_text()
        runtime_functions = {
            node.name: node
            for node in ast.walk(ast.parse(runtime_source))
            if isinstance(node, ast.FunctionDef)
        }
        oracle = ast.unparse(model_functions["forward"])
        candidate = ast.unparse(
            runtime_functions["forward_candidate"]
        )
        compile_forward = runtime_functions[
            "_denoise_compile_forward"
        ]
        self.assertNotIn(
            "install_l_fused_rmsnorm", oracle
        )
        self.assertIn(
            "install_l_fused_rmsnorm", candidate
        )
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
        positional_calls = {
            node.func.id
            for node in calls[0].args
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
        }
        self.assertIn(
            "l_rmsnorm_compile_mode", positional_calls
        )
        compile_source = (
            ROOT / "enginetailor" / "models" / "pi05" / "compile.py"
        ).read_text()
        self.assertIn(
            "self.l_rmsnorm_mode = l_rmsnorm_compile_mode(net)",
            compile_source,
        )
        self.assertIn(
            "self.l_rmsnorm_fused_seams = l_rmsnorm_fused_seams(",
            compile_source,
        )
        self.assertIn(
            'getattr(self, "l_rmsnorm_mode", "off")',
            compile_source,
        )
        from enginetailor.backends.pi05_sm87_autotune import compile_cache_signature
        from enginetailor.models.pi05.graph_l import Pi05CompiledLGraph

        all36_compile = compile_cache_signature(
            "flashinfer_fused", sm87_autotune="off"
        )
        noclone_compile = compile_cache_signature(
            "flashinfer_fused_noclone", sm87_autotune="off"
        )
        triton_compile = compile_cache_signature(
            "triton_fused", sm87_autotune="off"
        )
        self.assertNotEqual(all36_compile, noclone_compile)
        self.assertNotEqual(all36_compile, triton_compile)
        args = (
            torch.ones(1, 3, 8),
            torch.ones(1, 1, 3, 3),
            torch.arange(3)[None],
        )
        all36_outer = Pi05CompiledLGraph.signature_for(
            *args,
            execution_signature=(
                "fi_split_kv_l",
                "off",
                "l_rmsnorm",
                "flashinfer_fused",
            ),
        )
        noclone_outer = Pi05CompiledLGraph.signature_for(
            *args,
            execution_signature=(
                "fi_split_kv_l",
                "off",
                "l_rmsnorm",
                "flashinfer_fused_noclone",
            ),
        )
        self.assertNotEqual(all36_outer, noclone_outer)
        triton_outer = Pi05CompiledLGraph.signature_for(
            *args,
            execution_signature=(
                "fi_split_kv_l",
                "off",
                "l_rmsnorm",
                "triton_fused",
            ),
        )
        self.assertNotEqual(all36_outer, triton_outer)

    def test_static_sm87_and_composition_contract(self):
        validation = inspect.getsource(
            fused._validate_product_contract
        )
        runner = inspect.getsource(
            fused._FusedLPrefixRunner._run_once
        )
        self.assertIn("(8, 7)", validation)
        self.assertIn(
            "validate_flashinfer_fused_api()", validation
        )
        self.assertIn("validate_triton_op_registration()", validation)
        self.assertIn("layer.self_attn(", runner)
        self.assertIn("layer.mlp(normalized)", runner)
        self.assertNotIn("layer(", runner)
        self.assertEqual(
            runner.count("self._add_then_norm("), 2
        )

    def test_triton_kernel_is_registered_strict_and_offline_sm87(self):
        pytest.importorskip("triton")
        from torch._library.triton import get_triton_kernels_for_op

        triton_fused.validate_triton_op_registration()
        kernels = get_triton_kernels_for_op(
            "omoe_pi05::l_add_gemma_rmsnorm_triton_cuda"
        )
        self.assertIn(triton_fused._l_add_gemma_rmsnorm_kernel, kernels)

        kernel = inspect.getsource(
            triton_fused._l_add_gemma_rmsnorm_kernel.fn
        )
        self.assertIn(".to(tl.bfloat16)", kernel)
        self.assertIn("updated_bf16.to(tl.float32)", kernel)
        self.assertIn("tl.sum(updated * updated", kernel)
        self.assertIn("sqrt.rn.f32", kernel)
        self.assertIn("div.rn.f32", kernel)
        self.assertNotIn("tl.rsqrt", kernel)
        visible = (
            ROOT
            / "enginetailor"
            / "backends"
            / "pi05_l_triton_add_rmsnorm.py"
        ).read_text()
        self.assertIn("enable_fp_fusion=False", visible)
        self.assertIn("enable_reflect_ftz=False", visible)


if __name__ == "__main__":
    unittest.main()
