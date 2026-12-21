"""CPU tests for the default-OFF Pi05 whole-masked-view candidate."""

from __future__ import annotations

import inspect
import os
import unittest
from unittest import mock

import pytest

pytest.importorskip("transformers")

import torch

from enginetailor.backends.pi05_prefix_compact import maybe_compact_prefix
from enginetailor.backends.pi05_skip_masked_views import (
    maybe_skip_masked_views,
    skip_masked_views_enabled,
)
from enginetailor.models.pi05 import runtime as candidate_runtime
from enginetailor.models.pi05.model import Pi0Network


def _views(batch: int = 1):
    images = [
        torch.full((batch, 1), 10.0),
        torch.full((batch, 1), 20.0),
        torch.full((batch, 1), 30.0),
    ]
    masks = [
        torch.ones(batch, dtype=torch.bool),
        torch.ones(batch, dtype=torch.bool),
        torch.zeros(batch, dtype=torch.bool),
    ]
    return images, masks


class _FakeCandidate:
    """Weight-free embed_prefix double that emits 256 tokens per image view."""

    def __init__(self):
        self.seen_images = None
        self.seen_masks = None
        self.compiled_called = False
        self.paligemma_with_expert = self

    def embed_image(self, stacked):
        return stacked[:, None, :].expand(-1, 256, -1)

    def embed_language_tokens(self, lang_tokens):
        return lang_tokens.to(torch.float32).unsqueeze(-1)

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks):
        self.seen_images = images
        self.seen_masks = img_masks
        return Pi0Network.embed_prefix(
            self, images, img_masks, lang_tokens, lang_masks
        )

    def _embed_prefix_compiled(self, images, img_masks, lang_tokens, lang_masks):
        self.compiled_called = True
        return self.embed_prefix(images, img_masks, lang_tokens, lang_masks)


class TestPi05SkipMaskedViews(unittest.TestCase):
    def test_default_off_is_identity_fallback(self):
        dense = _views()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ENGINETAILOR_PI05_SKIP_MASKED_VIEWS", None)
            self.assertFalse(skip_masked_views_enabled())
            got = maybe_skip_masked_views(
                *dense, view_has_attention_markers=(False, False, False)
            )
        self.assertIs(got[0], dense[0])
        self.assertIs(got[1], dense[1])

    def test_filters_only_false_views_and_preserves_original_order(self):
        images, masks = _views()
        # Put the masked view in the middle so preservation is observable.
        masks = [masks[0], masks[2], masks[1]]
        with mock.patch.dict(
            os.environ,
            {
                "ENGINETAILOR_PI05_SKIP_MASKED_VIEWS": "yes",
                "ENGINETAILOR_PI05_COMPACT_PREFIX": "on",
            },
        ):
            got_images, got_masks = maybe_skip_masked_views(
                images,
                masks,
                view_has_attention_markers=(False, False, False),
            )
        self.assertEqual([float(image.item()) for image in got_images], [10.0, 30.0])
        self.assertIs(got_images[0], images[0])
        self.assertIs(got_images[1], images[2])
        self.assertIs(got_masks[0], masks[0])
        self.assertIs(got_masks[1], masks[2])

    def test_every_unsafe_or_disabled_condition_falls_back_dense(self):
        images, masks = _views()
        batched = _views(batch=2)
        non_bool_masks = [mask.to(torch.int64) for mask in masks]
        all_masked = [torch.zeros_like(mask) for mask in masks]
        cases = (
            ("compact-off", images, masks, (False, False, False), True, False, "0"),
            ("negative-control", images, masks, (False, False, False), False, False, "1"),
            ("v-compile", images, masks, (False, False, False), True, True, "1"),
            ("unsafe-marker", images, masks, (False, False, True), True, False, "1"),
            ("batch-two", batched[0], batched[1], (False, False, False), True, False, "1"),
            ("non-bool-mask", images, non_bool_masks, (False, False, False), True, False, "1"),
            ("all-masked", images, all_masked, (False, False, False), True, False, "1"),
        )
        for name, ims, imms, markers, allow, v_active, compact in cases:
            with self.subTest(name=name), mock.patch.dict(
                os.environ,
                {
                    "ENGINETAILOR_PI05_SKIP_MASKED_VIEWS": "1",
                    "ENGINETAILOR_PI05_COMPACT_PREFIX": compact,
                },
            ):
                got = maybe_skip_masked_views(
                    ims,
                    imms,
                    view_has_attention_markers=markers,
                    allow_skip=allow,
                    v_compile_active=v_active,
                )
            self.assertIs(got[0], ims)
            self.assertIs(got[1], imms)

    def test_siglip_input_drops_to_two_views_then_phase1_stays_650(self):
        images, masks = _views()
        lang_tokens = torch.arange(200).reshape(1, 200)
        lang_masks = torch.zeros(1, 200, dtype=torch.bool)
        lang_masks[:, :138] = True

        dense_fake = _FakeCandidate()
        with mock.patch.dict(
            os.environ,
            {
                "ENGINETAILOR_PI05_SKIP_MASKED_VIEWS": "0",
                "ENGINETAILOR_PI05_COMPACT_PREFIX": "1",
                "ENGINETAILOR_PI05_COMPILE": "0",
            },
        ):
            dense_prefix = Pi0Network._embed_prefix_candidate(
                dense_fake,
                images,
                masks,
                lang_tokens,
                lang_masks,
                torch.device("cpu"),
                None,
            )
            dense_compact = maybe_compact_prefix(*dense_prefix)

        fake = _FakeCandidate()
        with mock.patch.dict(
            os.environ,
            {
                "ENGINETAILOR_PI05_SKIP_MASKED_VIEWS": "1",
                "ENGINETAILOR_PI05_COMPACT_PREFIX": "1",
                "ENGINETAILOR_PI05_COMPILE": "0",
            },
        ):
            prefix = Pi0Network._embed_prefix_candidate(
                fake,
                images,
                masks,
                lang_tokens,
                lang_masks,
                torch.device("cpu"),
                None,
            )
            compact = maybe_compact_prefix(*prefix)

        self.assertEqual([float(image.item()) for image in fake.seen_images], [10.0, 20.0])
        self.assertEqual(len(dense_fake.seen_images), 3)
        self.assertEqual(prefix[0].shape[1], 2 * 256 + 200)
        self.assertEqual(int(prefix[1].sum().item()), 2 * 256 + 138)
        self.assertFalse(bool(torch.any(prefix[2])))
        self.assertEqual(compact[0].shape[1], 650)
        self.assertTrue(bool(torch.all(compact[1])))
        for dense_tensor, skipped_tensor in zip(
            dense_compact, compact, strict=True
        ):
            self.assertTrue(torch.equal(dense_tensor, skipped_tensor))

    def test_v_compile_requires_shape_safe_proof(self):
        images, masks = _views()
        with mock.patch.dict(
            os.environ,
            {
                "ENGINETAILOR_PI05_SKIP_MASKED_VIEWS": "1",
                "ENGINETAILOR_PI05_COMPACT_PREFIX": "1",
            },
        ):
            dense = maybe_skip_masked_views(
                images,
                masks,
                view_has_attention_markers=(False, False, False),
                v_compile_active=True,
            )
            compact = maybe_skip_masked_views(
                images,
                masks,
                view_has_attention_markers=(False, False, False),
                v_compile_active=True,
                v_compile_shape_safe=True,
            )
        self.assertIs(dense[0], images)
        self.assertEqual(len(compact[0]), 2)

    def test_negative_control_dense_but_shape_safe_v_compile_skips(self):
        images, masks = _views()
        lang_tokens = torch.arange(200).reshape(1, 200)
        lang_masks = torch.ones(1, 200, dtype=torch.bool)
        env = {
            "ENGINETAILOR_PI05_SKIP_MASKED_VIEWS": "1",
            "ENGINETAILOR_PI05_COMPACT_PREFIX": "1",
            "ENGINETAILOR_PI05_COMPILE": "1",
            "ENGINETAILOR_PI05_COMPILE_STAGES": "V",
            "ENGINETAILOR_PI05_CUSTOM_OPS": "off",
        }

        negative = _FakeCandidate()
        with mock.patch.dict(os.environ, env):
            Pi0Network._embed_prefix_candidate(
                negative,
                images,
                masks,
                lang_tokens,
                lang_masks,
                torch.device("cpu"),
                "skip_L",
            )
        self.assertEqual(len(negative.seen_images), 3)

        v_compile = _FakeCandidate()
        with mock.patch.dict(os.environ, env):
            Pi0Network._embed_prefix_candidate(
                v_compile,
                images,
                masks,
                lang_tokens,
                lang_masks,
                torch.device("cuda"),
                None,
            )
        self.assertTrue(v_compile.compiled_called)
        self.assertEqual(len(v_compile.seen_images), 2)

    def test_skip_is_candidate_only_not_oracle_forward(self):
        oracle_source = inspect.getsource(Pi0Network.forward)
        candidate_source = inspect.getsource(candidate_runtime._embed_prefix_candidate)
        self.assertNotIn("maybe_skip_masked_views", oracle_source)
        self.assertIn("maybe_skip_masked_views", candidate_source)


if __name__ == "__main__":
    unittest.main()
