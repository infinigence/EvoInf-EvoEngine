"""CPU/mock/static contracts for default-OFF Pi05 A seam fusion.

No test in this file queries or launches CUDA.  The exact Triton
specializations are covered by a driver-free sm_87 compile harness that
is not part of this repository.
"""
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

from enginetailor.backends import pi05_a_seam_fusion as seam
from enginetailor.backends.pi05_adarms_table import install_modulation_tables


ROOT = Path(__file__).resolve().parents[1]


class _Dense(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.width = width

    def forward(self, cond):
        return torch.cat((cond, 2 * cond, -3 * cond), dim=-1)


class _AdaptiveNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.eps = 1e-6
        self.dense = _Dense(width)

    def forward(self, x, cond=None):
        if cond is None:
            return x, None
        modulation = self.dense(cond)
        if x.dim() == 3:
            modulation = modulation.unsqueeze(1)
        width = x.shape[-1]
        scale, shift, gate = modulation.split(width, dim=-1)
        value = x.float()
        variance = torch.mean(value * value, dim=-1, keepdim=True)
        normed = value * torch.rsqrt(variance + self.eps)
        normed = normed * (1.0 + scale.float()) + shift.float()
        return normed.to(x.dtype), gate.to(x.dtype)


def _net(num_layers=2, width=8):
    layers = [
        types.SimpleNamespace(
            input_layernorm=_AdaptiveNorm(width),
            post_attention_layernorm=_AdaptiveNorm(width),
        )
        for _ in range(num_layers)
    ]
    model = types.SimpleNamespace(
        layers=layers,
        norm=_AdaptiveNorm(width),
    )
    return types.SimpleNamespace(
        paligemma_with_expert=types.SimpleNamespace(
            gemma_expert=types.SimpleNamespace(model=model),
        ),
    )


def _sites(net):
    model = net.paligemma_with_expert.gemma_expert.model
    result = []
    for layer in model.layers:
        result.extend((layer.input_layernorm, layer.post_attention_layernorm))
    result.append(model.norm)
    return result


def _strict_fma(x, y, gate):
    if x is None and y is None:
        return None
    if x is None or y is None:
        return x if x is not None else y
    if gate is None:
        return x + y
    return (x.float() + y.float() * gate.float()).to(x.dtype)


def _table_norm(x, table, step_idx, eps):
    step = min(max(int(step_idx.item()), 0), table.shape[0] - 1)
    width = x.shape[-1]
    row = table[step : step + 1]
    if x.dim() == 3:
        row = row.unsqueeze(1)
    scale, shift, gate = row.split(width, dim=-1)
    value = x.float()
    variance = torch.mean(value * value, dim=-1, keepdim=True)
    output = value * torch.rsqrt(variance + eps)
    output = output * (1.0 + scale.float()) + shift.float()
    return output.to(x.dtype), gate.to(x.dtype)


class ASeamFusionTests(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ["ENGINETAILOR_PI05_A_SEAM_FUSION"] = "off"
        os.environ["ENGINETAILOR_PI05_ADARMS_TABLE"] = "1"
        os.environ["ENGINETAILOR_PI05_QUANT"] = "off"
        os.environ["ENGINETAILOR_PI05_FUSED_A"] = "1"
        os.environ["ENGINETAILOR_PI05_FUSED_A2"] = "1"
        os.environ["ENGINETAILOR_PI05_CUSTOM_OPS"] = "off"
        os.environ["ENGINETAILOR_PI05_L_GEGLU"] = "off"
        os.environ["ENGINETAILOR_PI05_A_MEGAKERNEL"] = "off"
        os.environ["ENGINETAILOR_PI05_ATTN_A"] = "sdpa"

    def tearDown(self):
        self.env.stop()

    def test_default_off_parser_signature_and_launch_ceiling(self):
        self.assertEqual(seam.a_seam_fusion_mode(), "off")
        self.assertFalse(seam.a_seam_fusion_enabled())
        self.assertEqual(seam.a_seam_fusion_signature(), ("off", None))
        for raw in (
            "1",
            "on",
            "true",
            "yes",
            "resid_adarms",
            "resid-adarms",
            "strict_bf16",
        ):
            with self.subTest(raw=raw), mock.patch.dict(
                os.environ,
                {"ENGINETAILOR_PI05_A_SEAM_FUSION": raw},
            ):
                self.assertEqual(
                    seam.a_seam_fusion_mode(),
                    "resid_adarms",
                )
                self.assertTrue(seam.a_seam_fusion_enabled())
                self.assertEqual(
                    seam.a_seam_fusion_signature(),
                    ("resid_adarms", "v1"),
                )
        with mock.patch.dict(
            os.environ,
            {"ENGINETAILOR_PI05_A_SEAM_FUSION": "surprise"},
        ):
            with self.assertRaisesRegex(ValueError, "not in"):
                seam.a_seam_fusion_mode()

        self.assertEqual(seam.RESIDUAL_NORM_SITES, 36)
        self.assertEqual(seam.TABLE_ONLY_SITES, 1)
        self.assertEqual(seam.BASELINE_LAUNCHES_PER_ACTION, 1_100)
        self.assertEqual(seam.FUSED_LAUNCHES_PER_ACTION, 370)
        self.assertEqual(seam.REMOVED_LAUNCHES_PER_ACTION, 730)

    def test_cpu_strict_reference_has_explicit_bf16_residual_boundary(self):
        torch.manual_seed(7)
        x = torch.randn(1, 5, 8, dtype=torch.bfloat16)
        y = torch.randn_like(x)
        residual_gate = torch.randn(1, 1, 8, dtype=torch.bfloat16)
        table = torch.randn(10, 24, dtype=torch.bfloat16)
        step_idx = torch.tensor([4], dtype=torch.long)

        result = seam.residual_adarms_from_table(
            x,
            y,
            residual_gate,
            table,
            step_idx,
            1e-6,
        )
        self.assertIsNotNone(result)
        residual, normed, next_gate = result
        expected_residual = _strict_fma(x, y, residual_gate)
        expected_normed, expected_gate = _table_norm(
            expected_residual,
            table,
            step_idx,
            1e-6,
        )
        self.assertTrue(torch.equal(residual, expected_residual))
        self.assertTrue(torch.equal(normed, expected_normed))
        self.assertTrue(torch.equal(next_gate, expected_gate))

        # Removing the BF16 seam before RMS must not accidentally be equivalent.
        unrounded = x.float() + y.float() * residual_gate.float()
        scale, shift, _ = table[4:5].unsqueeze(1).split(8, dim=-1)
        variance = torch.mean(unrounded * unrounded, dim=-1, keepdim=True)
        no_landing = unrounded * torch.rsqrt(variance + 1e-6)
        no_landing = (
            no_landing * (1.0 + scale.float()) + shift.float()
        ).to(torch.bfloat16)
        self.assertFalse(torch.equal(normed, no_landing))

    def test_cross_layer_carrier_matches_materialized_sequence_and_restores(self):
        from transformers.models.gemma import modeling_gemma

        torch.manual_seed(11)
        width = 8
        net = _net(num_layers=2, width=width)
        originals = _sites(net)
        step_idx = torch.tensor([3], dtype=torch.long)
        tables = [
            torch.randn(10, 3 * width, dtype=torch.bfloat16)
            for _ in originals
        ]
        built = [
            (norm, norm.dense, table)
            for norm, table in zip(originals, tables, strict=True)
        ]
        hidden0 = torch.randn(1, 5, width, dtype=torch.bfloat16)
        attn_deltas = [
            torch.randn_like(hidden0)
            for _ in net.paligemma_with_expert.gemma_expert.model.layers
        ]
        mlp_deltas = [torch.randn_like(hidden0) for _ in attn_deltas]
        cond = torch.randn(1, width, dtype=torch.bfloat16)

        # Independent materialized reference with each site's own table.
        hidden = hidden0
        table_index = 0
        for attn_delta, mlp_delta in zip(
            attn_deltas,
            mlp_deltas,
            strict=True,
        ):
            _, gate = _table_norm(
                hidden,
                tables[table_index],
                step_idx,
                1e-6,
            )
            table_index += 1
            hidden = _strict_fma(hidden, attn_delta, gate)
            _, gate = _table_norm(
                hidden,
                tables[table_index],
                step_idx,
                1e-6,
            )
            table_index += 1
            hidden = _strict_fma(hidden, mlp_delta, gate)
        expected, _ = _table_norm(
            hidden,
            tables[table_index],
            step_idx,
            1e-6,
        )

        keepalive = []
        with mock.patch.object(
            modeling_gemma,
            "_gated_residual",
            _strict_fma,
            create=True,
        ):
            saved = modeling_gemma._gated_residual
            with install_modulation_tables(built, step_idx):
                with seam.install_a_seam_fusion(
                    net,
                    mode="resid_adarms",
                    keepalive=keepalive,
                ) as wrappers:
                    self.assertEqual(len(wrappers), 5)
                    self.assertEqual(len(keepalive), 5)
                    self.assertIsNot(
                        modeling_gemma._gated_residual,
                        saved,
                    )
                    hidden = hidden0
                    for layer, attn_delta, mlp_delta in zip(
                        net.paligemma_with_expert.gemma_expert.model.layers,
                        attn_deltas,
                        mlp_deltas,
                        strict=True,
                    ):
                        residual = hidden
                        _, gate = layer.input_layernorm(hidden, cond)
                        hidden = modeling_gemma._gated_residual(
                            residual,
                            attn_delta,
                            gate,
                        )
                        residual = hidden
                        _, gate = layer.post_attention_layernorm(hidden, cond)
                        self.assertIsInstance(residual, seam._ResidualSeam)
                        self.assertIsNotNone(residual._materialized)
                        hidden = modeling_gemma._gated_residual(
                            residual,
                            mlp_delta,
                            gate,
                        )
                    self.assertIsInstance(hidden, seam._ResidualSeam)
                    actual, _ = (
                        net.paligemma_with_expert.gemma_expert.model.norm(
                            hidden,
                            cond,
                        )
                    )
                    self.assertIsNotNone(hidden._materialized)
                    self.assertTrue(torch.equal(actual, expected))

                self.assertIs(modeling_gemma._gated_residual, saved)
                self.assertEqual(_sites(net), originals)
            for norm, (_, original_dense, _) in zip(
                originals,
                built,
                strict=True,
            ):
                self.assertIs(norm.dense, original_dense)

    def test_preconditions_and_exception_restore_fail_closed(self):
        from transformers.models.gemma import modeling_gemma

        net = _net(num_layers=1)
        originals = _sites(net)
        with mock.patch.object(
            modeling_gemma,
            "_gated_residual",
            _strict_fma,
            create=True,
        ):
            saved = modeling_gemma._gated_residual
            with self.assertRaisesRegex(
                RuntimeError,
                "inside install_modulation_tables",
            ):
                with seam.install_a_seam_fusion(
                    net,
                    mode="resid_adarms",
                ):
                    pass
            self.assertIs(modeling_gemma._gated_residual, saved)
            self.assertEqual(_sites(net), originals)

            step_idx = torch.zeros(1, dtype=torch.long)
            built = [
                (
                    norm,
                    norm.dense,
                    torch.randn(10, 24, dtype=torch.bfloat16),
                )
                for norm in originals
            ]
            with install_modulation_tables(built, step_idx):
                with mock.patch.dict(
                    os.environ,
                    {"ENGINETAILOR_PI05_FUSED_A": "rope"},
                ):
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "requires ENGINETAILOR_PI05_FUSED_A to include norm",
                    ):
                        with seam.install_a_seam_fusion(
                            net,
                            mode="resid_adarms",
                        ):
                            pass
                with mock.patch.dict(
                    os.environ,
                    {"ENGINETAILOR_PI05_FUSED_A2": "kvcat"},
                ):
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "requires ENGINETAILOR_PI05_FUSED_A2 to include resid",
                    ):
                        with seam.install_a_seam_fusion(
                            net,
                            mode="resid_adarms",
                        ):
                            pass
                with mock.patch.dict(
                    os.environ,
                    {"ENGINETAILOR_PI05_QUANT": "int8"},
                ):
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "requires ENGINETAILOR_PI05_QUANT=off",
                    ):
                        with seam.install_a_seam_fusion(
                            net,
                            mode="resid_adarms",
                        ):
                            pass
                with self.assertRaisesRegex(
                    RuntimeError,
                    "synthetic capture failure",
                ):
                    with seam.install_a_seam_fusion(
                        net,
                        mode="resid_adarms",
                    ):
                        raise RuntimeError("synthetic capture failure")
                self.assertIs(modeling_gemma._gated_residual, saved)
                self.assertEqual(_sites(net), originals)

    def test_kernel_static_contract_manual_graph_and_cache_signatures(self):
        table_kernel = getattr(
            seam._adarms_table_direct_kernel,
            "fn",
            seam._adarms_table_direct_kernel,
        )
        seam_kernel = getattr(
            seam._residual_adarms_table_kernel,
            "fn",
            seam._residual_adarms_table_kernel,
        )
        table_source = inspect.getsource(table_kernel)
        seam_source = inspect.getsource(seam_kernel)
        self.assertIn("step_idx_ptr", table_source)
        self.assertIn("step * stn", table_source)
        self.assertIn("residual_fp32 = x + y * residual_gate", seam_source)
        self.assertIn(
            "residual_bf16 = residual_fp32.to(tl.bfloat16)",
            seam_source,
        )
        self.assertIn("landed = residual_bf16.to(tl.float32)", seam_source)
        self.assertIn("step * stn", seam_source)
        self.assertEqual(seam_source.count("tl.store("), 3)

        graph_source = (
            ROOT / "enginetailor" / "models" / "pi05" / "graph.py"
        ).read_text()
        runtime_source = (
            ROOT / "enginetailor" / "models" / "pi05" / "runtime.py"
        ).read_text()
        compile_source = (
            ROOT / "enginetailor" / "models" / "pi05" / "compile.py"
        ).read_text()
        self.assertIn("install_a_seam_fusion", graph_source)
        self.assertIn("a_seam_fusion_signature", graph_source)
        self.assertIn("a_seam_fusion_signature", runtime_source)
        self.assertGreaterEqual(
            runtime_source.count("a_seam_fusion_signature()"),
            2,
        )
        self.assertIn("a_seam_fusion_enabled", compile_source)

    def test_enabled_mode_forces_manual_a_and_joins_compile_signature(self):
        from enginetailor.models.pi05.compile import compile_stages

        with mock.patch.dict(
            os.environ,
            {
                "ENGINETAILOR_PI05_COMPILE_STAGES": "LA",
                "ENGINETAILOR_PI05_A_SEAM_FUSION": "resid_adarms",
            },
        ):
            self.assertEqual(compile_stages(), {"L"})


if __name__ == "__main__":
    unittest.main()
