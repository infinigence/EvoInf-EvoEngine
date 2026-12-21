"""CPU-only contract tests for the Pi05 FlashInfer A-stage graph adapter."""

from __future__ import annotations

import inspect
import os
import types
import unittest
from unittest import mock

import pytest

pytest.importorskip("transformers")

import torch

from enginetailor.backends import pi05_flashinfer_attn as fi_attn


Q_LEN = 50
KV_LEN = 1018
COMPACT_PREFIX_LEN = 650
HQ = 8
HKV = 1
HEAD_DIM = 256
SCALE = HEAD_DIM**-0.5


class _FakeRaggedWrapper:
    instances = []

    def __init__(self, workspace, **kwargs):
        self.workspace = workspace
        self.init_kwargs = kwargs
        self.plan_calls = []
        self.run_calls = []
        type(self).instances.append(self)

    def plan(self, *args, **kwargs):
        self.plan_calls.append((args, kwargs))

    def run(self, q, k, v, *, out=None, **kwargs):
        self.run_calls.append((q, k, v, out, kwargs))
        if out is None:
            out = torch.empty_like(q)
        out.copy_(q)
        return out


def _additive_mask():
    # All suffix keys are visible to every query. Keep two explicit prefix
    # padding holes to prove the exact custom mask, rather than causal=True, is
    # sent to FlashInfer.
    allowed = torch.ones((Q_LEN, KV_LEN), dtype=torch.bool)
    allowed[:, 11] = False
    allowed[:, 967] = False
    zeros = torch.zeros((), dtype=torch.bfloat16)
    masked = torch.full((), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16)
    return torch.where(allowed, zeros, masked).view(1, 1, Q_LEN, KV_LEN), allowed


def _compact_l_mask():
    # A nontrivial fixed mask proves planning consumes the exact compact-L mask
    # once; the custom op itself never receives or repacks it.
    allowed = torch.ones(
        (COMPACT_PREFIX_LEN, COMPACT_PREFIX_LEN), dtype=torch.bool
    )
    allowed[:, 17] = False
    allowed[:325, 411:] = False
    zeros = torch.zeros((), dtype=torch.bfloat16)
    masked = torch.full(
        (), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16
    )
    return torch.where(allowed, zeros, masked).view(
        1, 1, COMPACT_PREFIX_LEN, COMPACT_PREFIX_LEN
    ), allowed


class FlashInferAGraphAdapterTest(unittest.TestCase):
    def setUp(self):
        _FakeRaggedWrapper.instances.clear()
        self.fake_fi = types.SimpleNamespace(
            BatchPrefillWithRaggedKVCacheWrapper=_FakeRaggedWrapper
        )
        self.patches = [
            mock.patch.object(fi_attn, "_flashinfer", return_value=self.fake_fi),
            mock.patch.object(fi_attn, "_WORKSPACE_BYTES", 64),
        ]
        for patcher in self.patches:
            patcher.start()

    def tearDown(self):
        for patcher in reversed(self.patches):
            patcher.stop()

    def _session(self):
        mask, allowed = _additive_mask()
        session = fi_attn.prepare_a_graph_prefill(
            mask,
            q_len=Q_LEN,
            kv_len=KV_LEN,
            num_qo_heads=HQ,
            num_kv_heads=HKV,
            head_dim=HEAD_DIM,
            scaling=SCALE,
            dtype=torch.bfloat16,
            device="cpu",
        )
        return session, allowed

    def test_fixed_cuda_graph_buffers_and_single_plan(self):
        session, allowed = self._session()
        wrapper = _FakeRaggedWrapper.instances[-1]

        self.assertTrue(wrapper.init_kwargs["use_cuda_graph"])
        self.assertEqual(wrapper.init_kwargs["kv_layout"], "NHD")
        self.assertEqual(tuple(wrapper.init_kwargs["qo_indptr_buf"].shape), (2,))
        self.assertEqual(tuple(wrapper.init_kwargs["kv_indptr_buf"].shape), (2,))
        # ceil(50 * 1018 / 8) = 6363 bytes.
        self.assertEqual(tuple(wrapper.init_kwargs["custom_mask_buf"].shape), (6363,))
        # FlashInfer 0.6.12 implementation copies batch+1 entries despite its
        # constructor docstring saying batch entries.
        self.assertEqual(tuple(wrapper.init_kwargs["mask_indptr_buf"].shape), (2,))
        for name in ("qo_indptr_buf", "kv_indptr_buf", "mask_indptr_buf"):
            self.assertEqual(wrapper.init_kwargs[name].dtype, torch.int32)
        self.assertEqual(wrapper.init_kwargs["custom_mask_buf"].dtype, torch.uint8)

        self.assertEqual(len(wrapper.plan_calls), 1)
        args, kwargs = wrapper.plan_calls[0]
        self.assertEqual(args[0].tolist(), [0, Q_LEN])
        self.assertEqual(args[1].tolist(), [0, KV_LEN])
        self.assertEqual(args[2:6], (HQ, HKV, HEAD_DIM, HEAD_DIM))
        self.assertEqual(kwargs["q_data_type"], torch.bfloat16)
        self.assertEqual(kwargs["kv_data_type"], torch.bfloat16)
        self.assertEqual(kwargs["o_data_type"], torch.bfloat16)
        self.assertEqual(kwargs["sm_scale"], SCALE)
        self.assertFalse(kwargs["non_blocking"])
        self.assertTrue(torch.equal(kwargs["custom_mask"], allowed.reshape(-1)))
        self.assertEqual(session._out.shape, (Q_LEN, HQ, HEAD_DIM))

    def test_all_true_compact_mask_selects_non_custom_graph_wrapper(self):
        compact_kv_len = COMPACT_PREFIX_LEN + Q_LEN
        mask = torch.zeros(
            1, 1, Q_LEN, compact_kv_len, dtype=torch.bfloat16
        )
        session = fi_attn.prepare_a_graph_prefill(
            mask,
            q_len=Q_LEN,
            kv_len=compact_kv_len,
            num_qo_heads=HQ,
            num_kv_heads=HKV,
            head_dim=HEAD_DIM,
            scaling=SCALE,
            dtype=torch.bfloat16,
            device="cpu",
        )
        wrapper = _FakeRaggedWrapper.instances[-1]

        self.assertFalse(session.uses_custom_mask)
        self.assertIsNone(session._custom_mask_buf)
        self.assertIsNone(session._mask_indptr_buf)
        self.assertNotIn("custom_mask_buf", wrapper.init_kwargs)
        self.assertNotIn("mask_indptr_buf", wrapper.init_kwargs)
        _, plan_kwargs = wrapper.plan_calls[0]
        self.assertNotIn("custom_mask", plan_kwargs)
        self.assertFalse(plan_kwargs["causal"])

    def test_run_reuses_plan_and_only_borrows_contiguous_nhd_views(self):
        session, _ = self._session()
        wrapper = _FakeRaggedWrapper.instances[-1]
        q_nhd = torch.randn(1, Q_LEN, HQ, HEAD_DIM, dtype=torch.bfloat16)
        query = q_nhd.transpose(1, 2)
        key = torch.randn(1, HKV, KV_LEN, HEAD_DIM, dtype=torch.bfloat16)
        value = torch.randn_like(key)

        for _ in range(18):
            output, weights = session.run(query, key, value)
            self.assertEqual(output.shape, (1, Q_LEN, HQ, HEAD_DIM))
            self.assertIsNone(weights)

        self.assertEqual(len(wrapper.plan_calls), 1)
        self.assertEqual(len(wrapper.run_calls), 18)
        qf, kf, vf, out, _ = wrapper.run_calls[0]
        self.assertTrue(qf.is_contiguous())
        self.assertTrue(kf.is_contiguous())
        self.assertTrue(vf.is_contiguous())
        self.assertEqual(tuple(qf.shape), (Q_LEN, HQ, HEAD_DIM))
        self.assertEqual(tuple(kf.shape), (KV_LEN, HKV, HEAD_DIM))
        self.assertIs(out, session._out)

    def test_capture_run_source_has_no_plan_item_or_contiguous_copy(self):
        source = inspect.getsource(fi_attn._CUDAGraphRaggedPrefill.run)
        self.assertNotIn(".plan(", source)
        self.assertNotIn(".item(", source)
        self.assertNotIn(".contiguous(", source)

    def test_registered_callback_routes_active_a_session(self):
        session, _ = self._session()
        q_nhd = torch.randn(1, Q_LEN, HQ, HEAD_DIM, dtype=torch.bfloat16)
        query = q_nhd.transpose(1, 2)
        key = torch.randn(1, HKV, KV_LEN, HEAD_DIM, dtype=torch.bfloat16)
        value = torch.randn_like(key)
        mask, _ = _additive_mask()
        module = types.SimpleNamespace(head_dim=HEAD_DIM)

        with mock.patch.object(
            fi_attn._PREFILL, "run", side_effect=AssertionError("eager adapter used")
        ):
            with fi_attn.activate_a_graph_prefill(session):
                output, _ = fi_attn.flashinfer_attention_forward(
                    module, query, key, value, mask, scaling=SCALE
                )
        self.assertEqual(output.shape, (1, Q_LEN, HQ, HEAD_DIM))

    def test_eager_adapter_uses_distinct_q_and_kv_indptr(self):
        mask, _ = _additive_mask()
        q_nhd = torch.randn(1, Q_LEN, HQ, HEAD_DIM, dtype=torch.bfloat16)
        query = q_nhd.transpose(1, 2)
        key = torch.randn(1, HKV, KV_LEN, HEAD_DIM, dtype=torch.bfloat16)
        value = torch.randn_like(key)
        adapter = fi_attn._RaggedPrefill()

        output, _ = adapter.run(query, key, value, mask, SCALE)
        wrapper = _FakeRaggedWrapper.instances[-1]
        args, _ = wrapper.plan_calls[0]
        self.assertEqual(args[0].tolist(), [0, Q_LEN])
        self.assertEqual(args[1].tolist(), [0, KV_LEN])
        self.assertEqual(output.shape, (1, Q_LEN, HQ, HEAD_DIM))

    def test_eager_l_adapter_keeps_equal_q_and_kv_indptr(self):
        length = 7
        mask = torch.zeros(1, 1, length, length, dtype=torch.bfloat16)
        q_nhd = torch.randn(1, length, HQ, HEAD_DIM, dtype=torch.bfloat16)
        query = q_nhd.transpose(1, 2)
        key = torch.randn(1, HKV, length, HEAD_DIM, dtype=torch.bfloat16)
        adapter = fi_attn._RaggedPrefill()

        adapter.run(query, key, torch.randn_like(key), mask, SCALE)
        args, _ = _FakeRaggedWrapper.instances[-1].plan_calls[0]
        self.assertEqual(args[0].tolist(), [0, length])
        self.assertEqual(args[1].tolist(), [0, length])


class FlashInferCompiledLAdapterTest(unittest.TestCase):
    def setUp(self):
        _FakeRaggedWrapper.instances.clear()
        self.fake_fi = types.SimpleNamespace(
            BatchPrefillWithRaggedKVCacheWrapper=_FakeRaggedWrapper
        )
        self.patches = [
            mock.patch.object(fi_attn, "_flashinfer", return_value=self.fake_fi),
            mock.patch.object(fi_attn, "_WORKSPACE_BYTES", 64),
        ]
        for patcher in self.patches:
            patcher.start()

    def tearDown(self):
        for patcher in reversed(self.patches):
            patcher.stop()

    def _session(self, mask=None):
        if mask is None:
            mask, _ = _compact_l_mask()
        return fi_attn.prepare_l_compiled_prefill(
            mask,
            num_layers=18,
            q_len=COMPACT_PREFIX_LEN,
            kv_len=COMPACT_PREFIX_LEN,
            num_qo_heads=HQ,
            num_kv_heads=HKV,
            head_dim=HEAD_DIM,
            scaling=SCALE,
            dtype=torch.bfloat16,
            device="cpu",
        )

    def _qkv(self):
        q_nhd = torch.randn(
            1,
            COMPACT_PREFIX_LEN,
            HQ,
            HEAD_DIM,
            dtype=torch.bfloat16,
        )
        query = q_nhd.transpose(1, 2)
        key = torch.randn(
            1,
            HKV,
            COMPACT_PREFIX_LEN,
            HEAD_DIM,
            dtype=torch.bfloat16,
        )
        return query, key, torch.randn_like(key)

    def test_fixed_plan_once_and_distinct_per_layer_outputs(self):
        mask, allowed = _compact_l_mask()
        session = self._session(mask)
        wrapper = _FakeRaggedWrapper.instances[-1]

        self.assertEqual(len(wrapper.plan_calls), 1)
        args, kwargs = wrapper.plan_calls[0]
        self.assertEqual(args[0].tolist(), [0, COMPACT_PREFIX_LEN])
        self.assertEqual(args[1].tolist(), [0, COMPACT_PREFIX_LEN])
        self.assertEqual(args[2:6], (HQ, HKV, HEAD_DIM, HEAD_DIM))
        self.assertTrue(torch.equal(kwargs["custom_mask"], allowed.reshape(-1)))
        self.assertEqual(
            len(wrapper.run_calls), 1, "prepare must warm lazy run-time state"
        )
        self.assertEqual(len(session._outputs), 18)
        self.assertEqual(
            len({output.data_ptr() for output in session._outputs}), 18
        )
        self.assertEqual(
            tuple(session._outputs[0].shape),
            (COMPACT_PREFIX_LEN, HQ, HEAD_DIM),
        )

    def test_custom_op_compiles_fullgraph_and_preserves_native_gqa_shape(self):
        session = self._session()
        query, key, value = self._qkv()
        mask, _ = _compact_l_mask()
        module = types.SimpleNamespace(head_dim=HEAD_DIM, layer_idx=3)

        def invoke(q, k, v, attention_mask):
            return fi_attn.flashinfer_compiled_attention_forward(
                module,
                q,
                k,
                v,
                attention_mask,
                scaling=SCALE,
            )[0]

        captured_graphs = []

        def capture_backend(graph_module, example_inputs):
            del example_inputs
            captured_graphs.append(graph_module)
            return graph_module.forward

        compiled = torch.compile(
            invoke, backend=capture_backend, fullgraph=True
        )
        with fi_attn.activate_l_compiled_prefill(session):
            output = compiled(query, key, value, mask)

        self.assertEqual(len(captured_graphs), 1)
        targets = [
            str(node.target)
            for node in captured_graphs[0].graph.nodes
            if node.op == "call_function"
        ]
        self.assertTrue(
            any(
                "enginetailor_pi05.flashinfer_l_prefill" in target
                for target in targets
            ),
            targets,
        )
        self.assertEqual(
            tuple(output.shape),
            (1, COMPACT_PREFIX_LEN, HQ, HEAD_DIM),
        )
        self.assertEqual(output.data_ptr(), session._outputs[3].data_ptr())
        qf, kf, vf, out, _ = _FakeRaggedWrapper.instances[-1].run_calls[-1]
        self.assertEqual(tuple(qf.shape), (COMPACT_PREFIX_LEN, HQ, HEAD_DIM))
        self.assertEqual(tuple(kf.shape), (COMPACT_PREFIX_LEN, HKV, HEAD_DIM))
        self.assertEqual(tuple(vf.shape), (COMPACT_PREFIX_LEN, HKV, HEAD_DIM))
        self.assertIs(out, session._outputs[3])

    def test_registered_callback_routes_layer_to_distinct_output(self):
        session = self._session()
        query, key, value = self._qkv()
        mask, _ = _compact_l_mask()
        module = types.SimpleNamespace(
            head_dim=HEAD_DIM,
            layer_idx=7,
        )

        with fi_attn.activate_l_compiled_prefill(session):
            output, weights = fi_attn.flashinfer_compiled_attention_forward(
                module, query, key, value, mask, scaling=SCALE
            )
        self.assertIsNone(weights)
        self.assertEqual(output.data_ptr(), session._outputs[7].data_ptr())

    def test_custom_op_run_has_no_plan_sync_allocation_or_gqa_repeat(self):
        source = inspect.getsource(fi_attn._CompiledLFixedPlan.run)
        self.assertNotIn(".plan(", source)
        self.assertNotIn(".item(", source)
        self.assertNotIn("torch.empty", source)
        self.assertNotIn(".contiguous(", source)
        self.assertNotIn("repeat", source)

    def test_fixed_contract_and_changed_mask_are_guarded_before_compile(self):
        mask, _ = _compact_l_mask()
        session = self._session(mask)
        session.validate_mask(mask.clone())
        changed = mask
        changed[0, 0, 0, 0] = torch.finfo(torch.bfloat16).min
        with self.assertRaisesRegex(RuntimeError, "changed fixed prefix mask"):
            session.validate_mask(changed)

        bad = torch.zeros(
            1,
            1,
            COMPACT_PREFIX_LEN - 1,
            COMPACT_PREFIX_LEN - 1,
            dtype=torch.bfloat16,
        )
        with self.assertRaisesRegex(ValueError, "fixed compact contract"):
            fi_attn.prepare_l_compiled_prefill(
                bad,
                num_layers=18,
                q_len=COMPACT_PREFIX_LEN - 1,
                kv_len=COMPACT_PREFIX_LEN - 1,
                num_qo_heads=HQ,
                num_kv_heads=HKV,
                head_dim=HEAD_DIM,
                scaling=SCALE,
                dtype=torch.bfloat16,
                device="cpu",
            )

    def test_same_normal_mask_source_skips_repeat_compare(self):
        mask, _ = _compact_l_mask()
        session = self._session(mask)
        with mock.patch.object(
            torch,
            "equal",
            side_effect=AssertionError("same-source validation must be elided"),
        ):
            session.validate_mask(mask)

        # Mutating that same tensor advances its version and must restore the
        # exact content guard instead of trusting object identity.
        mask[0, 0, 0, 0] = torch.finfo(torch.bfloat16).min
        with self.assertRaisesRegex(RuntimeError, "changed fixed prefix mask"):
            session.validate_mask(mask)

    def test_no_active_compiled_session_falls_back_to_legacy_adapter(self):
        query, key, value = self._qkv()
        mask, _ = _compact_l_mask()
        module = types.SimpleNamespace(head_dim=HEAD_DIM, layer_idx=0)
        sentinel = (torch.empty(1), None)
        with mock.patch.object(
            fi_attn._PREFILL, "run", return_value=sentinel
        ) as eager:
            got = fi_attn.flashinfer_compiled_attention_forward(
                module, query, key, value, mask, scaling=SCALE
            )
        self.assertIs(got, sentinel)
        eager.assert_called_once_with(query, key, value, mask, SCALE)


class FlashInferADispatchTest(unittest.TestCase):
    def test_candidate_dispatch_accepts_flashinfer_a_and_registers(self):
        from enginetailor.models.pi05 import model as model_pi05

        env = {
            "ENGINETAILOR_PI05_ATTN": "sdpa",
            "ENGINETAILOR_PI05_ATTN_L": "eager",
            "ENGINETAILOR_PI05_ATTN_A": "flashinfer",
        }
        with mock.patch.dict(os.environ, env), mock.patch.object(
            fi_attn, "register_flashinfer_attention", return_value=True
        ) as register:
            self.assertEqual(model_pi05._candidate_attn_impl(), ("eager", "flashinfer"))
        register.assert_called_once_with()

    def test_flashinfer_a_forces_manual_graph_even_without_custom_ops(self):
        from enginetailor.models.pi05 import compile as compile_pi05

        env = {
            "ENGINETAILOR_PI05_COMPILE_STAGES": "LA",
            "ENGINETAILOR_PI05_CUSTOM_OPS": "off",
            "ENGINETAILOR_PI05_ATTN_L": "eager",
            "ENGINETAILOR_PI05_ATTN_A": "flashinfer",
        }
        with mock.patch.dict(os.environ, env), mock.patch.object(
            fi_attn, "register_flashinfer_attention", return_value=True
        ):
            self.assertEqual(compile_pi05.compile_attn(), ("eager", "flashinfer"))
            self.assertEqual(compile_pi05.compile_stages(), {"L"})

    def test_compiled_flashinfer_l_registers_and_keeps_l_compile_stage(self):
        from enginetailor.models.pi05 import compile as compile_pi05
        from enginetailor.models.pi05 import model as model_pi05

        env = {
            "ENGINETAILOR_PI05_ATTN": "sdpa",
            "ENGINETAILOR_PI05_ATTN_L": "flashinfer_compiled",
            "ENGINETAILOR_PI05_ATTN_A": "sdpa",
            "ENGINETAILOR_PI05_COMPILE_STAGES": "LA",
            "ENGINETAILOR_PI05_CUSTOM_OPS": "off",
        }
        with mock.patch.dict(os.environ, env), mock.patch.object(
            fi_attn, "register_flashinfer_attention", return_value=True
        ) as register:
            self.assertEqual(
                compile_pi05.compile_attn(), ("flashinfer_compiled", "sdpa")
            )
            declared = compile_pi05.compile_stages()
            self.assertEqual(declared, {"L", "A"})
            self.assertEqual(
                compile_pi05.attention_compile_stages(
                    declared, "flashinfer_compiled"
                ),
                {"L", "A"},
            )
            self.assertEqual(
                compile_pi05.attention_compile_stages(
                    declared, "flashinfer"
                ),
                {"A"},
            )
            self.assertEqual(
                model_pi05._candidate_attn_impl(),
                ("flashinfer_compiled", "sdpa"),
            )
        self.assertEqual(register.call_count, 3)

    def test_registration_installs_eager_and_compiled_names(self):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        fi_attn.register_flashinfer_attention.cache_clear()
        try:
            with mock.patch.object(
                fi_attn, "flashinfer_available", return_value=True
            ), mock.patch.object(ALL_ATTENTION_FUNCTIONS, "register") as register:
                self.assertTrue(fi_attn.register_flashinfer_attention())
            self.assertEqual(
                [call.args[0] for call in register.call_args_list],
                ["flashinfer", "flashinfer_compiled"],
            )
        finally:
            fi_attn.register_flashinfer_attention.cache_clear()

    def test_default_sdpa_a_keeps_declared_compile_stages(self):
        from enginetailor.models.pi05 import compile as compile_pi05

        env = {
            "ENGINETAILOR_PI05_COMPILE_STAGES": "LA",
            "ENGINETAILOR_PI05_CUSTOM_OPS": "off",
            "ENGINETAILOR_PI05_ATTN_L": "eager",
            "ENGINETAILOR_PI05_ATTN_A": "sdpa",
        }
        with mock.patch.dict(os.environ, env):
            self.assertEqual(compile_pi05.compile_attn(), ("eager", "sdpa"))
            self.assertEqual(compile_pi05.compile_stages(), {"L", "A"})

    def test_captured_flashinfer_graph_rejects_changed_fixed_mask(self):
        from enginetailor.models.pi05.graph import Pi05DenoiseGraph

        graph = object.__new__(Pi05DenoiseGraph)
        graph.graph = object()  # marks capture complete; no CUDA object required
        graph.attention_backend = "flashinfer"
        old_mask = torch.zeros(1, 1, 2, 3, dtype=torch.bfloat16)
        graph.denoise_cache = (
            old_mask.clone(),
            torch.zeros(1, 2, dtype=torch.long),
            (
                torch.zeros(1, 2, 4, dtype=torch.bfloat16),
                torch.zeros(1, 2, 4, dtype=torch.bfloat16),
            ),
        )
        same = (
            old_mask.clone(),
            graph.denoise_cache[1].clone(),
            (
                graph.denoise_cache[2][0].clone(),
                graph.denoise_cache[2][1].clone(),
            ),
        )
        graph.refresh_denoise_cache(same)

        changed = list(same)
        changed[0] = old_mask.clone()
        changed[0][0, 0, 0, 0] = torch.finfo(torch.bfloat16).min
        with self.assertRaisesRegex(RuntimeError, "changed prefix-padding mask"):
            graph.refresh_denoise_cache(tuple(changed))


if __name__ == "__main__":
    unittest.main()
