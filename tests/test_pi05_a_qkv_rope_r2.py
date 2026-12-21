"""CPU/static contracts for the Pi05 A QKV+RoPE R2 probes."""
from __future__ import annotations

import inspect
import os
import types
import unittest
from unittest import mock

import pytest

pytest.importorskip("transformers")

import torch
import torch.nn as nn

from enginetailor.backends import pi05_a_qkv_rope_r2 as qkv


def _layer():
    return types.SimpleNamespace(
        self_attn=types.SimpleNamespace(
            q_proj=nn.Linear(qkv.INPUT_WIDTH, qkv.Q_WIDTH, bias=False),
            k_proj=nn.Linear(qkv.INPUT_WIDTH, qkv.K_WIDTH, bias=False),
            v_proj=nn.Linear(qkv.INPUT_WIDTH, qkv.V_WIDTH, bias=False),
        )
    )


class Pi05AQKVRopeR2Tests(unittest.TestCase):
    def test_fixed_contract_and_variants(self):
        self.assertEqual(
            (
                qkv.M,
                qkv.INPUT_WIDTH,
                qkv.Q_WIDTH,
                qkv.K_WIDTH,
                qkv.V_WIDTH,
                qkv.PACKED_WIDTH,
                qkv.LAYERS,
                qkv.FLOW_STEPS,
            ),
            (50, 1024, 2048, 256, 256, 2560, 18, 10),
        )
        self.assertEqual(
            set(qkv.VARIANTS),
            {"incumbent", "packed_separate_rope", "packed_fused_nhd"},
        )
        for variant in qkv.VARIANTS.values():
            self.assertIn("VERDICT:", inspect.getdoc(variant))

    def test_pack_keeps_originals_and_is_nonpersistent(self):
        layer = _layer()
        modules = (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
        )
        for module in modules:
            module.to(torch.bfloat16)
        pointers = tuple(module.weight.data_ptr() for module in modules)
        pack = qkv.FrozenQKVPack(*modules)
        expected = torch.cat([module.weight for module in modules], dim=0)
        self.assertTrue(torch.equal(pack.packed_weight, expected))
        self.assertEqual(
            tuple(module.weight.data_ptr() for module in modules), pointers
        )
        self.assertEqual(tuple(pack.state_dict()), ())
        self.assertEqual(pack.extra_bytes, 2560 * 1024 * 2)

    def test_pack_cpu_projection_has_exact_shape(self):
        layer = _layer()
        modules = (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
        )
        for module in modules:
            module.to(torch.bfloat16)
        pack = qkv.FrozenQKVPack(*modules)
        x = torch.randn(
            1, qkv.M, qkv.INPUT_WIDTH, dtype=torch.bfloat16
        )
        output = pack.project(x)
        self.assertEqual(tuple(output.shape), (1, 50, 2560))
        self.assertEqual(output.dtype, torch.bfloat16)

    def test_postprocess_source_preserves_bf16_product_seams(self):
        if not qkv._HAVE_TRITON:
            self.skipTest("Triton unavailable")
        source = inspect.getsource(qkv._qkv_rope_nhd_kernel.fn)
        self.assertGreaterEqual(source.count(".to(tl.bfloat16)"), 4)
        self.assertIn("p_lo_c", source)
        self.assertIn("p_hi_s", source)
        self.assertIn("is_v", source)
        self.assertEqual(source.count("tl.store("), 6)

    def test_layout_report_accepts_nhd_backing(self):
        q_nhd = torch.empty(1, 50, 8, 256)
        k_nhd = torch.empty(1, 50, 1, 256)
        v_nhd = torch.empty(1, 50, 1, 256)
        report = qkv.layout_report(
            (
                q_nhd.transpose(1, 2),
                k_nhd.transpose(1, 2),
                v_nhd.transpose(1, 2),
            )
        )
        self.assertTrue(report.q_nhd_contiguous)
        self.assertTrue(report.k_nhd_contiguous)
        self.assertTrue(report.v_nhd_contiguous)

    def test_mode_is_default_off_and_one_selects_the_product_path(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ENGINETAILOR_PI05_A_QKV_ROPE_R2", None)
            self.assertEqual(qkv.a_qkv_rope_r2_mode(), "off")
            self.assertFalse(qkv.a_qkv_rope_r2_enabled())
            os.environ["ENGINETAILOR_PI05_A_QKV_ROPE_R2"] = "1"
            self.assertEqual(qkv.a_qkv_rope_r2_mode(), "packed_fused_nhd")
            self.assertEqual(
                qkv.a_qkv_rope_r2_signature(), ("packed_fused_nhd",)
            )
            os.environ["ENGINETAILOR_PI05_A_QKV_ROPE_R2"] = "0"
            self.assertEqual(qkv.a_qkv_rope_r2_mode(), "off")
            os.environ["ENGINETAILOR_PI05_A_QKV_ROPE_R2"] = "bogus"
            with self.assertRaises(ValueError):
                qkv.a_qkv_rope_r2_mode()

    def test_capture_install_runs_one_pack_and_restores_originals(self):
        from transformers.models.gemma import modeling_gemma

        layer = _layer()
        for module in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
        ):
            module.to(torch.bfloat16)
        net = types.SimpleNamespace(
            paligemma_with_expert=types.SimpleNamespace(
                gemma_expert=types.SimpleNamespace(
                    model=types.SimpleNamespace(layers=[layer])
                )
            )
        )
        originals = (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
        )
        saved_rope = modeling_gemma.apply_rotary_pos_emb
        x = torch.randn(1, qkv.M, qkv.INPUT_WIDTH, dtype=torch.bfloat16)
        cos = torch.randn(1, qkv.M, qkv.HEAD_DIM, dtype=torch.bfloat16)
        sin = torch.randn_like(cos)
        keepalive = []

        def fake_postprocess(projected, _cos, _sin, *, v_nhd_out=None):
            q_out = projected[..., :qkv.Q_WIDTH].contiguous().view(
                1, qkv.M, qkv.Q_HEADS, qkv.HEAD_DIM
            )
            k_out = projected[
                ..., qkv.Q_WIDTH : qkv.Q_WIDTH + qkv.K_WIDTH
            ].contiguous().view(1, qkv.M, qkv.KV_HEADS, qkv.HEAD_DIM)
            v_src = projected[..., qkv.Q_WIDTH + qkv.K_WIDTH :].view(
                1, qkv.M, qkv.KV_HEADS, qkv.HEAD_DIM
            )
            v_nhd_out.copy_(v_src)
            return (
                q_out.transpose(1, 2),
                k_out.transpose(1, 2),
                v_nhd_out.transpose(1, 2),
            )

        with (
            mock.patch.object(qkv, "LAYERS", 1),
            mock.patch.object(
                qkv, "qkv_rope_nhd_postprocess", side_effect=fake_postprocess
            ) as postprocess,
        ):
            groups = qkv.build_product_qkv_groups(net)
            pointers = tuple(module.weight.data_ptr() for module in originals)
            with qkv.install_product_qkv_rope(
                net, groups, keepalive=keepalive
            ):
                self.assertNotEqual(layer.self_attn.q_proj, originals[0])
                q = layer.self_attn.q_proj(x).view(
                    1, qkv.M, qkv.Q_HEADS, qkv.HEAD_DIM
                ).transpose(1, 2)
                k = layer.self_attn.k_proj(x).view(
                    1, qkv.M, qkv.KV_HEADS, qkv.HEAD_DIM
                ).transpose(1, 2)
                v = layer.self_attn.v_proj(x).view(
                    1, qkv.M, qkv.KV_HEADS, qkv.HEAD_DIM
                ).transpose(1, 2)
                q_out, k_out = modeling_gemma.apply_rotary_pos_emb(
                    q, k, cos, sin
                )
                self.assertEqual(tuple(q_out.shape), tuple(q.shape))
                self.assertEqual(tuple(k_out.shape), tuple(k.shape))
                self.assertTrue(v[0].transpose(0, 1).is_contiguous())
                self.assertTrue(torch.isfinite(v).all())
                postprocess.assert_called_once()
            self.assertIs(modeling_gemma.apply_rotary_pos_emb, saved_rope)
            self.assertEqual(
                (
                    layer.self_attn.q_proj,
                    layer.self_attn.k_proj,
                    layer.self_attn.v_proj,
                ),
                originals,
            )
            self.assertEqual(
                tuple(module.weight.data_ptr() for module in originals), pointers
            )

    def test_graph_and_compile_cache_own_product_signature(self):
        import enginetailor.models.pi05.compile as compile_pi05
        import enginetailor.models.pi05.graph as graph_pi05
        import enginetailor.models.pi05.runtime as runtime_pi05

        graph_source = inspect.getsource(graph_pi05.Pi05DenoiseGraph)
        runtime_source = inspect.getsource(runtime_pi05)
        compile_source = inspect.getsource(compile_pi05.Pi05Compiled)
        self.assertIn("a_qkv_rope_r2_signature", graph_source)
        self.assertGreaterEqual(runtime_source.count("a_qkv_rope_r2_signature()"), 2)
        self.assertIn("a_qkv_rope_r2_signature", compile_source)


if __name__ == "__main__":
    unittest.main()
