"""CPU/static contracts for the standalone compact-L GeGLU chain probe."""
from __future__ import annotations

import inspect
from pathlib import Path
import pytest
import unittest

import torch
import torch.nn.functional as F

from enginetailor.backends import pi05_l_geglu_probe as probe


ROOT = Path(__file__).resolve().parents[1]


class LGeGLUProbeTests(unittest.TestCase):
    def test_exact_shape_and_bounded_tile_cross_product(self):
        self.assertEqual((probe.M, probe.K, probe.N), (650, 2048, 16384))
        actual = {
            (
                config.block_m,
                config.block_n,
                config.block_k,
                config.num_warps,
            )
            for config in probe.DUAL_GEGLU_CONFIGS
        }
        expected = {
            (block_m, block_n, block_k, warps)
            for block_m in (32, 64)
            for block_n in (64, 128)
            for block_k in (32, 64)
            for warps in (4, 8)
        }
        self.assertEqual(actual, expected)
        self.assertEqual(len(probe.DUAL_GEGLU_CONFIGS), 16)

    def test_second_wave_is_bounded_and_keeps_product_best_unchanged(self):
        self.assertEqual(len(probe.SECOND_WAVE_CONFIGS), 12)
        self.assertEqual(
            len(probe.ALL_DUAL_GEGLU_CONFIGS), 28
        )
        self.assertTrue(
            all(config not in probe.DUAL_GEGLU_CONFIGS
                for config in probe.SECOND_WAVE_CONFIGS)
        )

    def test_kernel_has_two_fp32_accumulators_bf16_boundaries_one_store(self):
        pytest.importorskip("triton")
        source = inspect.getsource(probe._dual_geglu_kernel.fn)
        self.assertIn("gate_acc = tl.zeros", source)
        self.assertIn("up_acc = tl.zeros", source)
        self.assertGreaterEqual(source.count("dtype=tl.float32"), 2)
        self.assertIn("gate_acc.to(tl.bfloat16).to(tl.float32)", source)
        self.assertIn("up_acc.to(tl.bfloat16).to(tl.float32)", source)
        self.assertEqual(source.count("tl.store("), 1)
        self.assertIn("_tanh(inner)", source)

    def test_explicit_tanh_gelu_matches_real_activation_class(self):
        torch.manual_seed(0)
        gate = torch.randn(64, dtype=torch.bfloat16)
        gate_f = gate.float()
        explicit = (
            0.5
            * gate_f
            * (
                1.0
                + torch.tanh(
                    0.7978845608028654
                    * (gate_f + 0.044715 * gate_f * gate_f * gate_f)
                )
            )
        ).to(torch.bfloat16)
        actual = F.gelu(gate, approximate="tanh")
        torch.testing.assert_close(actual, explicit, rtol=8e-3, atol=8e-3)
        config_source = (
            ROOT / "enginetailor" / "models" / "pi05" / "gemma.py"
        ).read_text()
        self.assertIn('hidden_activation = "gelu_pytorch_tanh"', config_source)

    def test_probe_module_is_not_wired_into_product(self):
        for relative in (
            "enginetailor/models/pi05/runtime.py",
            "enginetailor/models/pi05/compile.py",
        ):
            with self.subTest(relative=relative):
                self.assertNotIn(
                    "pi05_l_geglu_probe", (ROOT / relative).read_text()
                )


if __name__ == "__main__":
    unittest.main()
