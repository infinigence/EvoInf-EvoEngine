"""CPU/static contracts for the default-OFF Pi05 A dual-GeGLU probe."""
from __future__ import annotations

import inspect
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

from enginetailor.backends import pi05_a_megakernel_probe as probe
from enginetailor.backends.pi05_a_megakernel import (
    DEFAULT_CONFIG,
    _ADualGeGLUMLP,
    a_dual_geglu,
    a_megakernel_config,
    a_megakernel_enabled,
    a_megakernel_mode,
    a_megakernel_signature,
    install_a_megakernel,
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
            gemma_expert=types.SimpleNamespace(
                model=types.SimpleNamespace(layers=layers)
            )
        )
    )


def _layers(net):
    return net.paligemma_with_expert.gemma_expert.model.layers


class AMegakernelTests(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ["ENGINETAILOR_PI05_A_MEGAKERNEL"] = "off"
        os.environ["ENGINETAILOR_PI05_QUANT"] = "off"
        os.environ["ENGINETAILOR_PI05_A_PROJ_PACK"] = "off"

    def tearDown(self):
        self.env.stop()

    def test_exact_shape_matrix_and_quantitative_byte_ceiling(self):
        self.assertEqual(
            (probe.M, probe.K, probe.N, probe.LAYERS, probe.FLOW_STEPS),
            (50, 1024, 4096, 18, 10),
        )
        actual = {
            (
                config.block_m,
                config.block_n,
                config.block_k,
                config.num_warps,
            )
            for config in probe.A_GEGLU_CONFIGS
        }
        expected = {
            (block_m, block_n, block_k, warps)
            for block_m in (32, 64)
            for block_n in (64, 128)
            for block_k in (32, 64)
            for warps in (4, 8)
        }
        self.assertEqual(actual, expected)
        self.assertEqual(len(probe.A_GEGLU_CONFIGS), 16)
        self.assertEqual(probe.ORIGINAL_WEIGHT_BYTES_PER_LAYER, 16_777_216)
        self.assertEqual(probe.REMOVABLE_BYTES_PER_ACTION, 442_368_000)

    def test_kernel_has_two_accumulators_original_weights_and_one_store(self):
        pytest.importorskip("triton")
        source = inspect.getsource(probe._a_dual_geglu_kernel.fn)
        self.assertIn("gate_acc = tl.zeros", source)
        self.assertIn("up_acc = tl.zeros", source)
        self.assertIn("gate_acc.to(tl.bfloat16).to(tl.float32)", source)
        self.assertIn("up_acc.to(tl.bfloat16).to(tl.float32)", source)
        self.assertIn(").to(tl.bfloat16).to(tl.float32)", source)
        self.assertEqual(source.count("tl.store("), 1)
        self.assertNotIn("packed_weight", source)

    def test_default_off_mode_config_and_signature(self):
        self.assertEqual(a_megakernel_mode(), "off")
        self.assertFalse(a_megakernel_enabled())
        self.assertEqual(a_megakernel_signature(), ("off", None))
        for raw in ("1", "on", "true", "yes", "dual", "dual_geglu"):
            with self.subTest(raw=raw), mock.patch.dict(
                os.environ, {"ENGINETAILOR_PI05_A_MEGAKERNEL": raw}
            ):
                self.assertEqual(a_megakernel_mode(), "dual_geglu")
                self.assertTrue(a_megakernel_enabled())
                self.assertEqual(
                    a_megakernel_signature(),
                    ("dual_geglu", DEFAULT_CONFIG.name),
                )
        with mock.patch.dict(
            os.environ, {"ENGINETAILOR_PI05_A_MEGAKERNEL": "surprise"}
        ):
            with self.assertRaisesRegex(ValueError, "not in"):
                a_megakernel_mode()
        with mock.patch.dict(
            os.environ,
            {
                "ENGINETAILOR_PI05_A_MEGAKERNEL": "dual",
                "ENGINETAILOR_PI05_A_MEGAKERNEL_CONFIG": "bad",
            },
        ):
            with self.assertRaisesRegex(ValueError, "not in"):
                a_megakernel_config()

    def test_custom_op_cpu_fallback_is_literal_model_math(self):
        torch.manual_seed(0)
        x = torch.randn(2, 3, 8)
        gate_weight = torch.randn(12, 8)
        up_weight = torch.randn(12, 8)
        expected = F.gelu(
            F.linear(x, gate_weight), approximate="tanh"
        ) * F.linear(x, up_weight)
        actual = a_dual_geglu(x, gate_weight, up_weight)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_wrapper_reuses_weights_is_stable_and_restores(self):
        torch.manual_seed(1)
        net = _net(num_layers=18)
        originals = [layer.mlp for layer in _layers(net)]
        inputs = [torch.randn(2, 3, 8) for _ in originals]
        references = [
            mlp(x) for mlp, x in zip(originals, inputs, strict=True)
        ]

        with install_a_megakernel(net, mode="dual_geglu") as first:
            self.assertEqual(len(first), 18)
            for index, (layer, wrapper) in enumerate(
                zip(_layers(net), first, strict=True)
            ):
                self.assertIs(layer.mlp, wrapper)
                self.assertIsInstance(wrapper, _ADualGeGLUMLP)
                self.assertEqual(
                    wrapper.gate_weight.data_ptr(),
                    originals[index].gate_proj.weight.data_ptr(),
                )
                self.assertEqual(
                    wrapper.up_weight.data_ptr(),
                    originals[index].up_proj.weight.data_ptr(),
                )
                self.assertIs(wrapper.down_proj, originals[index].down_proj)
                self.assertEqual(tuple(wrapper.named_buffers()), ())
                torch.testing.assert_close(
                    wrapper(inputs[index]), references[index], rtol=0, atol=0
                )

        for index, layer in enumerate(_layers(net)):
            self.assertIs(layer.mlp, originals[index])

        with install_a_megakernel(net, mode="dual_geglu") as second:
            self.assertEqual(tuple(map(id, second)), tuple(map(id, first)))

    def test_inference_mode_weights_are_accepted(self):
        with torch.inference_mode():
            net = _net(num_layers=1)
            original = _layers(net)[0].mlp
            x = torch.randn(2, 3, 8)
            expected = original(x)
            with install_a_megakernel(
                net, mode="dual_geglu"
            ) as wrappers:
                actual = wrappers[0](x)
            self.assertIs(_layers(net)[0].mlp, original)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_rejects_quant_and_projection_pack_composition(self):
        net = _net(num_layers=1)
        with mock.patch.dict(os.environ, {"ENGINETAILOR_PI05_QUANT": "int8"}):
            with self.assertRaisesRegex(RuntimeError, "QUANT=off"):
                with install_a_megakernel(net, mode="dual_geglu"):
                    pass
        with mock.patch.dict(
            os.environ, {"ENGINETAILOR_PI05_A_PROJ_PACK": "gate_up"}
        ):
            with self.assertRaisesRegex(RuntimeError, "A_PROJ_PACK=off"):
                with install_a_megakernel(net, mode="dual_geglu"):
                    pass

    def test_mode_forces_manual_a_and_graph_cache_keys_config(self):
        from enginetailor.models.pi05.compile import compile_stages

        with mock.patch.dict(
            os.environ,
            {
                "ENGINETAILOR_PI05_COMPILE_STAGES": "LA",
                "ENGINETAILOR_PI05_CUSTOM_OPS": "off",
                "ENGINETAILOR_PI05_L_GEGLU": "off",
                "ENGINETAILOR_PI05_A_MEGAKERNEL": "dual",
                "ENGINETAILOR_PI05_ATTN_A": "sdpa",
            },
        ):
            self.assertEqual(compile_stages(), {"L"})

        graph_source = (
            ROOT / "enginetailor" / "models" / "pi05" / "graph.py"
        ).read_text()
        runtime_source = (
            ROOT / "enginetailor" / "models" / "pi05" / "runtime.py"
        ).read_text()
        self.assertIn("install_a_megakernel", graph_source)
        self.assertIn("a_megakernel_signature", graph_source)
        self.assertIn("a_megakernel_signature", runtime_source)
        self.assertGreaterEqual(runtime_source.count("a_megakernel_signature()"), 2)


if __name__ == "__main__":
    unittest.main()
