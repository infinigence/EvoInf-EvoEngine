"""CPU/mock contracts for the default-OFF Pi05 compact-L gate/up pack."""
from __future__ import annotations

import ast
import os
from pathlib import Path
import types
import unittest
from unittest import mock

import torch
import torch.nn as nn

from enginetailor.backends.pi05_l_gate_up_pack import (
    _PackedGateLeaf,
    _PackedGateUp,
    _PackedUpLeaf,
    install_l_gate_up_pack,
    l_gate_up_pack_enabled,
    l_gate_up_pack_mode,
    packed_cache_bytes,
)


ROOT = Path(__file__).resolve().parents[1]


class _MLP(nn.Module):
    def __init__(self, hidden=8, intermediate=12):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.act_fn = nn.GELU(approximate="tanh")
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(
            self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        )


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


def _relerr(reference, actual):
    reference = reference.float()
    return (
        (reference - actual.float()).abs().max()
        / reference.abs().max().clamp_min(1e-6)
    ).item()


class LPackUnitTests(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ.pop("ENGINETAILOR_PI05_L_GATE_UP_PACK", None)
        os.environ["ENGINETAILOR_PI05_QUANT_L"] = "off"

    def tearDown(self):
        self.env.stop()

    def test_env_default_off_and_parser(self):
        self.assertEqual(l_gate_up_pack_mode(), "off")
        self.assertFalse(l_gate_up_pack_enabled())
        for raw in ("1", "on", "true", "yes", "gate_up", "gate-up"):
            with self.subTest(raw=raw), mock.patch.dict(
                os.environ, {"ENGINETAILOR_PI05_L_GATE_UP_PACK": raw}
            ):
                self.assertEqual(l_gate_up_pack_mode(), "gate_up")
                self.assertTrue(l_gate_up_pack_enabled())
        with mock.patch.dict(
            os.environ, {"ENGINETAILOR_PI05_L_GATE_UP_PACK": "surprise"}
        ):
            with self.assertRaisesRegex(ValueError, "not in"):
                l_gate_up_pack_mode()

    def test_one_packed_linear_matches_two_original_linears_and_restores(self):
        torch.manual_seed(0)
        net = _net(num_layers=2)
        x = torch.randn(3, 5, 8)
        originals = [
            (layer.mlp.gate_proj, layer.mlp.up_proj) for layer in _layers(net)
        ]
        references = [layer.mlp(x) for layer in _layers(net)]
        state_keys = [
            tuple(layer.mlp.state_dict().keys()) for layer in _layers(net)
        ]

        with install_l_gate_up_pack(net, mode="gate_up") as pinned:
            self.assertEqual(len(pinned), 6)
            for layer, reference in zip(
                _layers(net), references, strict=True
            ):
                self.assertIsInstance(layer.mlp.gate_proj, _PackedGateLeaf)
                self.assertIsInstance(layer.mlp.up_proj, _PackedUpLeaf)
                self.assertLessEqual(_relerr(reference, layer.mlp(x)), 8e-3)

        for index, layer in enumerate(_layers(net)):
            self.assertIs(layer.mlp.gate_proj, originals[index][0])
            self.assertIs(layer.mlp.up_proj, originals[index][1])
            self.assertEqual(
                tuple(layer.mlp.state_dict().keys()), state_keys[index]
            )

    def test_pack_is_built_once_cached_and_counts_only_extra_copy(self):
        net = _net(num_layers=1)
        mlp = _layers(net)[0].mlp
        expected = (
            2
            * mlp.gate_proj.weight.numel()
            * mlp.gate_proj.weight.element_size()
        )
        with mock.patch(
            "enginetailor.backends.pi05_l_gate_up_pack.torch.cat",
            wraps=torch.cat,
        ) as cat:
            with install_l_gate_up_pack(net, mode="gate_up") as first:
                first_ids = tuple(id(item) for item in first)
            with install_l_gate_up_pack(net, mode="gate_up") as second:
                second_ids = tuple(id(item) for item in second)
        self.assertEqual(cat.call_count, 1)
        self.assertEqual(first_ids, second_ids)
        self.assertEqual(packed_cache_bytes(net), expected)

    def test_cache_rebuilds_after_original_weight_mutation(self):
        net = _net(num_layers=1)
        mlp = _layers(net)[0].mlp
        with install_l_gate_up_pack(net, mode="gate_up") as first:
            first_group = first[0]
        with torch.no_grad():
            mlp.gate_proj.weight.add_(1)
        with install_l_gate_up_pack(net, mode="gate_up") as second:
            second_group = second[0]
        self.assertIsNot(first_group, second_group)

    def test_out_of_order_use_fails_loudly(self):
        mlp = _MLP()
        group = _PackedGateUp(mlp.gate_proj, mlp.up_proj)
        x = torch.randn(2, 8)
        with self.assertRaisesRegex(RuntimeError, "without its matching gate"):
            group.up(x)
        group.gate(x)
        with self.assertRaisesRegex(RuntimeError, "called twice"):
            group.gate(x)

    def test_strict_bf16_pack_rejects_l_quant_composition(self):
        net = _net(num_layers=1)
        with mock.patch.dict(os.environ, {"ENGINETAILOR_PI05_QUANT_L": "gate,up"}):
            with self.assertRaisesRegex(RuntimeError, "requires.*off"):
                with install_l_gate_up_pack(net, mode="gate_up"):
                    pass

    def test_default_off_is_literal_noop(self):
        net = _net(num_layers=1)
        mlp = _layers(net)[0].mlp
        gate = mlp.gate_proj
        up = mlp.up_proj
        with install_l_gate_up_pack(net) as pinned:
            self.assertEqual(pinned, ())
            self.assertIs(mlp.gate_proj, gate)
            self.assertIs(mlp.up_proj, up)
        self.assertEqual(packed_cache_bytes(net), 0)

    def test_dynamo_fullgraph_emits_one_frontend_linear_and_reuses_graph(self):
        if not hasattr(torch, "compile"):
            self.skipTest("torch.compile unavailable")
        torch.manual_seed(1)
        net = _net(num_layers=1)
        mlp = _layers(net)[0].mlp
        x = torch.randn(2, 3, 8)
        expected = mlp(x)
        captured = []
        captured_shapes = []

        def backend(graph_module, example_inputs):
            captured.append(graph_module)
            captured_shapes.extend(
                tuple(value.shape)
                for value in example_inputs
                if isinstance(value, torch.Tensor) and value.ndim == 2
            )
            return graph_module.forward

        with install_l_gate_up_pack(net, mode="gate_up"):
            compiled = torch.compile(
                mlp, backend=backend, fullgraph=True, dynamic=False
            )
            actual = compiled(x)
            compiled(x + 1)

        self.assertLessEqual(_relerr(expected, actual), 8e-3)
        self.assertEqual(len(captured), 1, "stable wrappers must not recompile")
        linear_nodes = [
            node
            for node in captured[0].graph.nodes
            if node.op == "call_function"
            and "linear" in str(node.target).lower()
        ]
        # One packed frontend linear + the unchanged down_proj linear.
        self.assertEqual(len(linear_nodes), 2)
        self.assertIn((24, 8), captured_shapes)


class LPackIntegrationTests(unittest.TestCase):
    def test_compile_signature_contains_pack_mode(self):
        source = (
            ROOT / "enginetailor" / "models" / "pi05" / "runtime.py"
        ).read_text()
        tree = ast.parse(source)
        functions = {
            node.name: node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
        }
        function = functions["_denoise_compile_forward"]
        calls = [
            node
            for node in ast.walk(function)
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
        self.assertIn("l_gate_up_pack_mode", positional_names)

    def test_pack_is_candidate_only_and_restored_in_finally(self):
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
        candidate = ast.unparse(_functions(runtime_source)["forward_candidate"])
        self.assertNotIn("install_l_gate_up_pack", oracle)
        self.assertIn("install_l_gate_up_pack", candidate)
        self.assertIn("_lgup_cm.__exit__", candidate)


if __name__ == "__main__":
    unittest.main()
