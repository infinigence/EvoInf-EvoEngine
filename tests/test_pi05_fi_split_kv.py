"""CPU/mock contracts for Pi05 FlashInfer ragged split-KV planning."""

from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path
import types
import unittest
from unittest import mock

import torch

from enginetailor.backends import pi05_flashinfer_attn as fi_attn


ROOT = Path(__file__).resolve().parents[1]
ENV = "ENGINETAILOR_PI05_FI_SPLIT_KV"
L_ENV = f"{ENV}_L"
A_ENV = f"{ENV}_A"


class _FakeRaggedWrapper:
    instances = []

    def __init__(self, workspace, **kwargs):
        self.workspace = workspace
        self.init_kwargs = kwargs
        self.plan_calls = []
        self.run_calls = []
        self._backend = "fa2"
        type(self).instances.append(self)

    def plan(self, *args, **kwargs):
        self.plan_calls.append((args, kwargs))
        self._plan_info = ("planned", kwargs.copy())

    def run(self, q, k, v, *, out=None, **kwargs):
        self.run_calls.append((q, k, v, out, kwargs))
        if out is None:
            out = torch.empty_like(q)
        out.copy_(q)
        return out


def _mask(q_len=3, kv_len=3):
    return torch.zeros(1, 1, q_len, kv_len, dtype=torch.bfloat16)


class FlashInferSplitKVTests(unittest.TestCase):
    def setUp(self):
        _FakeRaggedWrapper.instances.clear()
        self.fake_fi = types.SimpleNamespace(
            __version__="0.6.12",
            __file__="/mock/flashinfer/__init__.py",
            BatchPrefillWithRaggedKVCacheWrapper=_FakeRaggedWrapper,
        )
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        for name in (ENV, L_ENV, A_ENV):
            os.environ.pop(name, None)
        self.patches = [
            mock.patch.object(fi_attn, "_flashinfer", return_value=self.fake_fi),
            mock.patch.object(fi_attn, "_WORKSPACE_BYTES", 64),
        ]
        for patcher in self.patches:
            patcher.start()

    def tearDown(self):
        for patcher in reversed(self.patches):
            patcher.stop()
        self.env.stop()

    def _a_session(self, *, plan_mode=None):
        return fi_attn.prepare_a_graph_prefill(
            _mask(3, 5),
            q_len=3,
            kv_len=5,
            num_qo_heads=2,
            num_kv_heads=1,
            head_dim=4,
            scaling=0.5,
            dtype=torch.bfloat16,
            device="cpu",
            plan_mode=plan_mode,
        )

    def test_env_default_global_and_independent_stage_overrides(self):
        self.assertEqual(fi_attn.fi_split_kv_modes(), ("off", "off"))
        for alias in ("", "0", "off", "default", "false", "no"):
            with self.subTest(alias=alias), mock.patch.dict(
                os.environ, {ENV: alias}
            ):
                self.assertEqual(fi_attn.fi_split_kv_modes(), ("off", "off"))

        os.environ[ENV] = "nosplit"
        self.assertEqual(fi_attn.fi_split_kv_modes(), ("nosplit", "nosplit"))
        os.environ[L_ENV] = "fixed:128"
        os.environ[A_ENV] = "default"
        self.assertEqual(fi_attn.fi_split_kv_modes(), ("fixed:128", "off"))
        self.assertEqual(fi_attn.fi_split_kv_mode("l"), "fixed:128")
        self.assertEqual(fi_attn.fi_split_kv_mode("A"), "off")

    def test_invalid_modes_fail_closed(self):
        for raw in ("split", "fixed:", "fixed:0", "fixed:-1", "fixed:1.5"):
            with self.subTest(raw=raw), mock.patch.dict(os.environ, {ENV: raw}):
                with self.assertRaisesRegex(ValueError, ENV):
                    fi_attn.fi_split_kv_modes()
        with self.assertRaisesRegex(ValueError, "stage must be L or A"):
            fi_attn.fi_split_kv_mode("V")

    def test_plan_kwarg_mapping_preserves_off_call(self):
        self.assertEqual(fi_attn.fi_split_kv_plan_kwargs("off"), {})
        self.assertEqual(fi_attn.fi_split_kv_plan_kwargs("default"), {})
        self.assertEqual(
            fi_attn.fi_split_kv_plan_kwargs("nosplit"),
            {"disable_split_kv": True},
        )
        self.assertEqual(
            fi_attn.fi_split_kv_plan_kwargs("fixed:256"),
            {"fixed_split_size": 256},
        )

        session = self._a_session()
        _, kwargs = session._wrapper.plan_calls[0]
        self.assertEqual(session.plan_mode, "off")
        self.assertEqual(session.plan_options, {})
        self.assertNotIn("fixed_split_size", kwargs)
        self.assertNotIn("disable_split_kv", kwargs)

    def test_a_nosplit_and_fixed_modes_reach_exact_plan_kwargs(self):
        nosplit = self._a_session(plan_mode="nosplit")
        _, nosplit_kwargs = nosplit._wrapper.plan_calls[0]
        self.assertTrue(nosplit_kwargs["disable_split_kv"])
        self.assertNotIn("fixed_split_size", nosplit_kwargs)
        self.assertEqual(nosplit.plan_signature, ("fi_split_kv", "nosplit"))
        self.assertEqual(nosplit.backend, "fa2")

        fixed = self._a_session(plan_mode="fixed:192")
        _, fixed_kwargs = fixed._wrapper.plan_calls[0]
        self.assertEqual(fixed_kwargs["fixed_split_size"], 192)
        self.assertNotIn("disable_split_kv", fixed_kwargs)
        self.assertEqual(fixed.plan_signature, ("fi_split_kv", "fixed:192"))

    def test_compiled_l_uses_l_override(self):
        with mock.patch.multiple(
            fi_attn,
            _COMPILED_L_LEN=4,
            _COMPILED_L_LAYERS=2,
            _COMPILED_L_Q_HEADS=2,
            _COMPILED_L_KV_HEADS=1,
            _COMPILED_L_HEAD_DIM=3,
        ), mock.patch.dict(os.environ, {L_ENV: "fixed:4"}):
            session = fi_attn.prepare_l_compiled_prefill(
                _mask(4, 4),
                num_layers=2,
                q_len=4,
                kv_len=4,
                num_qo_heads=2,
                num_kv_heads=1,
                head_dim=3,
                scaling=3**-0.5,
                dtype=torch.bfloat16,
                device="cpu",
            )
        _, kwargs = session._wrapper.plan_calls[0]
        self.assertEqual(session.plan_mode, "fixed:4")
        self.assertEqual(session.plan_options, {"fixed_split_size": 4})
        self.assertEqual(kwargs["fixed_split_size"], 4)

    def test_eager_wrapper_cache_key_includes_plan_mode(self):
        adapter = fi_attn._RaggedPrefill()
        query = torch.randn(1, 2, 3, 4, dtype=torch.bfloat16)
        key = torch.randn(1, 1, 3, 4, dtype=torch.bfloat16)
        value = torch.randn_like(key)
        mask = _mask()

        adapter.run(query, key, value, mask, 0.5, stage="L")
        first = _FakeRaggedWrapper.instances[-1]
        os.environ[L_ENV] = "nosplit"
        adapter.run(query, key, value, mask, 0.5, stage="L")
        second = _FakeRaggedWrapper.instances[-1]

        self.assertIsNot(first, second)
        self.assertEqual(len(_FakeRaggedWrapper.instances), 2)
        self.assertNotIn("disable_split_kv", first.plan_calls[0][1])
        self.assertTrue(second.plan_calls[0][1]["disable_split_kv"])
        self.assertEqual(adapter._key[-1], "nosplit")

    def test_pinned_api_static_validator_checks_version_and_parameters(self):
        version, signature = fi_attn.validate_flashinfer_split_kv_api(
            require_version="0.6.12"
        )
        self.assertEqual(version, "0.6.12")
        self.assertIsInstance(signature, inspect.Signature)
        with self.assertRaisesRegex(RuntimeError, "0.6.11 required"):
            fi_attn.validate_flashinfer_split_kv_api(
                require_version="0.6.11"
            )

    def test_compile_manual_graph_and_outer_signatures_carry_modes(self):
        runtime_source = (
            ROOT / "enginetailor" / "models" / "pi05" / "runtime.py"
        ).read_text()
        runtime_tree = ast.parse(runtime_source)
        functions = {
            node.name: node
            for node in ast.walk(runtime_tree)
            if isinstance(node, ast.FunctionDef)
        }
        compile_forward = ast.unparse(functions["_denoise_compile_forward"])
        manual_graph_forward = ast.unparse(functions["_denoise_graph_forward"])
        self.assertIn("fi_split_kv_modes()", compile_forward)
        self.assertIn("fi_plan_modes", compile_forward)
        self.assertIn("fi_split_kv_modes=fi_plan_modes", compile_forward)
        self.assertIn("fi_split_kv_mode('A')", manual_graph_forward)
        self.assertIn("fi_split_kv_plan_mode", manual_graph_forward)

        compile_source = (
            ROOT / "enginetailor" / "models" / "pi05" / "compile.py"
        ).read_text()
        self.assertIn("self.fi_split_kv_modes = tuple", compile_source)
        self.assertIn('"fi_split_kv_l"', compile_source)
        outer_source = (
            ROOT / "enginetailor" / "models" / "pi05" / "graph_l.py"
        ).read_text()
        self.assertIn('("execution", execution_signature)', outer_source)


if __name__ == "__main__":
    unittest.main()
