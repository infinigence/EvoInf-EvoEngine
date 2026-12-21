from __future__ import annotations

import inspect
import os
import types
import unittest
from unittest import mock

import pytest

pytest.importorskip("transformers")

import torch

from enginetailor.backends.pi05_prefix_compact import maybe_compact_prefix
from enginetailor.backends.pi05_prepared_boundary import (
    Pi05PreparedBoundary,
    maybe_begin_prepared_boundary,
)
from enginetailor.models.pi05 import runtime as candidate_runtime
from enginetailor.models.pi05.compile import Pi05Compiled
from enginetailor.models.pi05.model import Pi0Network


_ENV = {
    "ENGINETAILOR_PI05_PREPARED_BOUNDARY": "1",
    "ENGINETAILOR_PI05_SKIP_MASKED_VIEWS": "1",
    "ENGINETAILOR_PI05_COMPACT_PREFIX": "1",
    "ENGINETAILOR_PI05_ORCH_CACHE": "1",
    "ENGINETAILOR_PI05_FULL_OUTER_GRAPH": "0",
}


class TestPi05PreparedBoundary(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, _ENV)
        self.env.start()
        self.addCleanup(self.env.stop)

    @staticmethod
    def _inputs():
        return types.SimpleNamespace(
            images=[
                torch.arange(4, dtype=torch.float32).reshape(1, 4) + index
                for index in range(3)
            ],
            img_masks=[
                torch.tensor([True]),
                torch.tensor([True]),
                torch.tensor([False]),
            ],
            lang_tokens=torch.tensor([[3, 4]], dtype=torch.int64),
            lang_masks=torch.tensor([[True, True]]),
        )

    @staticmethod
    def _dense_prefix(offset=0):
        embs = (
            torch.arange(24, dtype=torch.float32).reshape(1, 6, 4) + offset
        )
        pad = torch.tensor([[True, True, True, True, False, False]])
        att = torch.zeros_like(pad)
        return embs, pad, att

    @staticmethod
    def _denoise_inputs():
        kv = types.SimpleNamespace(_max_seq_len=4)
        ref = torch.zeros(1, 50, 32)
        cache = (
            torch.zeros(1, 1, 50, 54),
            torch.arange(50).reshape(1, 50),
            (torch.ones(1, 50, 2), torch.zeros(1, 50, 2)),
        )
        conds = torch.arange(20, dtype=torch.float32).reshape(10, 2)
        return kv, ref, cache, conds

    def _boundary(self):
        return Pi05PreparedBoundary(
            require_cuda=False,
            expected_keep_views=(0, 1),
            expected_compact_len=4,
        )

    def _admit(self, boundary, inputs):
        call = boundary.begin(
            inputs.images,
            inputs.img_masks,
            inputs.lang_tokens,
            inputs.lang_masks,
            10,
        )
        self.assertIsNotNone(call)
        self.assertFalse(call.hot)
        selected_images, selected_masks = call.select_views(
            inputs.images,
            inputs.img_masks,
            view_has_attention_markers=(False, False, False),
            allow_skip=True,
            v_compile_active=True,
            v_compile_shape_safe=True,
        )
        self.assertEqual(selected_images, inputs.images[:2])
        self.assertEqual(selected_masks, inputs.img_masks[:2])

        compact = call.compact_prefix(
            *self._dense_prefix(),
            allow_compaction=True,
        )
        self.assertEqual(tuple(compact[0].shape), (1, 4, 4))
        prefix_mask = torch.zeros(1, 1, 4, 4)
        prefix_positions = torch.arange(4).reshape(1, 4)
        call.record_prefix(prefix_mask, prefix_positions)
        kv, ref, cache, conds = self._denoise_inputs()
        call.record_denoise(
            cache,
            conds,
            kv_buffer=kv,
            ref_tensor=ref,
            num_flow_steps=10,
        )
        self.assertTrue(boundary.snapshot()["certified"])
        return compact, (prefix_mask, prefix_positions), (kv, ref, cache, conds)

    def test_cold_admission_then_hot_path_uses_no_scalar_or_equal_ops(self):
        boundary = self._boundary()
        inputs = self._inputs()
        cold_compact, prefix, denoise = self._admit(boundary, inputs)

        fresh_images = [image.clone() + 100 for image in inputs.images]
        fresh_tokens = inputs.lang_tokens.clone() + 7
        call = boundary.begin(
            fresh_images,
            inputs.img_masks,
            fresh_tokens,
            inputs.lang_masks,
            10,
        )
        self.assertTrue(call.hot)
        fresh_dense = self._dense_prefix(offset=1000)
        kv, ref, cache, conds = denoise

        with mock.patch.object(
            torch.Tensor,
            "item",
            side_effect=AssertionError("hot .item"),
        ), mock.patch(
            "torch.any", side_effect=AssertionError("hot torch.any")
        ), mock.patch(
            "torch.nonzero", side_effect=AssertionError("hot torch.nonzero")
        ), mock.patch(
            "torch.equal", side_effect=AssertionError("hot torch.equal")
        ):
            selected_images, selected_masks = call.select_views(
                fresh_images,
                inputs.img_masks,
                view_has_attention_markers=(False, False, False),
                allow_skip=True,
                v_compile_active=True,
                v_compile_shape_safe=True,
            )
            compact = call.compact_prefix(
                *fresh_dense,
                allow_compaction=True,
            )
            prepared_prefix = call.prefix_metadata()
            prepared_denoise = call.denoise_metadata(
                compact[1], kv, ref.clone(), 10
            )

        self.assertEqual(selected_images, fresh_images[:2])
        self.assertEqual(selected_masks, inputs.img_masks[:2])
        self.assertTrue(
            torch.equal(
                compact[0],
                fresh_dense[0].index_select(
                    1, torch.tensor([0, 1, 2, 3])
                ),
            )
        )
        self.assertTrue(torch.equal(compact[1], cold_compact[1]))
        self.assertTrue(torch.equal(compact[2], cold_compact[2]))
        self.assertIs(prepared_prefix[0], prefix[0])
        self.assertIs(prepared_prefix[1], prefix[1])
        self.assertIs(prepared_denoise[0], cache)
        self.assertIs(prepared_denoise[1], conds)
        self.assertEqual(boundary.snapshot()["completed_hot_calls"], 1)

    def test_camera_mask_mutation_forces_exact_dynamic_fallback(self):
        boundary = self._boundary()
        inputs = self._inputs()
        self._admit(boundary, inputs)
        inputs.img_masks[2].fill_(True)

        call = boundary.begin(
            inputs.images,
            inputs.img_masks,
            inputs.lang_tokens,
            inputs.lang_masks,
            10,
        )
        self.assertFalse(call.hot)
        selected = call.select_views(
            inputs.images,
            inputs.img_masks,
            view_has_attention_markers=(False, False, False),
            allow_skip=True,
            v_compile_active=True,
            v_compile_shape_safe=True,
        )
        self.assertIs(selected[0], inputs.images)
        self.assertIs(selected[1], inputs.img_masks)

    def test_prefix_validity_mutation_forces_dynamic_compaction(self):
        boundary = self._boundary()
        inputs = self._inputs()
        self._admit(boundary, inputs)
        inputs.lang_masks[0, 1] = False

        call = boundary.begin(
            inputs.images,
            inputs.img_masks,
            inputs.lang_tokens,
            inputs.lang_masks,
            10,
        )
        self.assertFalse(call.hot)
        dense = self._dense_prefix()
        changed_pad = dense[1].clone()
        changed_pad[0, 3] = False
        got = call.compact_prefix(
            dense[0], changed_pad, dense[2], allow_compaction=True
        )
        expected = maybe_compact_prefix(
            dense[0], changed_pad, dense[2], allow_compaction=True
        )
        for actual, reference in zip(got, expected, strict=True):
            self.assertTrue(torch.equal(actual, reference))
        self.assertEqual(tuple(got[0].shape), (1, 3, 4))

    def test_invalid_attention_layout_falls_back_to_dense(self):
        boundary = self._boundary()
        inputs = self._inputs()
        self._admit(boundary, inputs)
        replacement = inputs.lang_masks.clone()
        call = boundary.begin(
            inputs.images,
            inputs.img_masks,
            inputs.lang_tokens,
            replacement,
            10,
        )
        self.assertFalse(call.hot)
        embs, pad, att = self._dense_prefix()
        att[0, -1] = True
        got = call.compact_prefix(embs, pad, att, allow_compaction=True)
        self.assertIs(got[0], embs)
        self.assertIs(got[1], pad)
        self.assertIs(got[2], att)

    def test_layout_tensor_replacement_forces_cold_path(self):
        boundary = self._boundary()
        inputs = self._inputs()
        self._admit(boundary, inputs)
        replacement = inputs.lang_masks.clone()
        call = boundary.begin(
            inputs.images,
            inputs.img_masks,
            inputs.lang_tokens,
            replacement,
            10,
        )
        self.assertFalse(call.hot)
        self.assertEqual(
            boundary.snapshot()["last_fallback_reason"],
            "layout identity/version miss",
        )

    def test_shape_change_is_not_a_hot_hit(self):
        boundary = self._boundary()
        inputs = self._inputs()
        self._admit(boundary, inputs)
        short_tokens = inputs.lang_tokens[:, :1].clone()
        short_masks = inputs.lang_masks[:, :1].clone()
        call = boundary.begin(
            inputs.images,
            inputs.img_masks,
            short_tokens,
            short_masks,
            10,
        )
        self.assertFalse(call.hot)

    def test_cached_artifact_mutation_forces_late_dynamic_fallback(self):
        boundary = self._boundary()
        inputs = self._inputs()
        self._admit(boundary, inputs)
        boundary.certificate.prefix_position_ids.add_(1)
        call = boundary.begin(
            inputs.images,
            inputs.img_masks,
            inputs.lang_tokens.clone(),
            inputs.lang_masks,
            10,
        )
        self.assertTrue(call.hot)
        self.assertIsNone(call.prefix_metadata())
        self.assertFalse(call.hot)
        self.assertEqual(boundary.snapshot()["late_fallbacks"], 1)

    def test_literal_rollback_returns_no_prepared_call(self):
        net = types.SimpleNamespace()
        inputs = self._inputs()
        with mock.patch.dict(
            os.environ, {"ENGINETAILOR_PI05_PREPARED_BOUNDARY": "0"}
        ):
            call = maybe_begin_prepared_boundary(
                net,
                inputs.images,
                inputs.img_masks,
                inputs.lang_tokens,
                inputs.lang_masks,
                10,
            )
        self.assertIsNone(call)
        self.assertFalse(hasattr(net, "_pi05_prepared_boundary"))

    def test_candidate_dispatch_threads_certificate_but_oracle_does_not(self):
        candidate_source = inspect.getsource(candidate_runtime.forward_candidate)
        oracle_source = inspect.getsource(Pi0Network.forward)
        compiled_source = inspect.getsource(Pi05Compiled.run)
        self.assertIn("maybe_begin_prepared_boundary", candidate_source)
        self.assertIn("prepared_call.denoise_metadata", compiled_source)
        self.assertNotIn("prepared", oracle_source)


if __name__ == "__main__":
    unittest.main()
