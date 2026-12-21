"""CPU tests for the default-OFF Pi05 strict-BF16 prefix-compaction candidate."""

from __future__ import annotations

import inspect
import os
import unittest
from unittest import mock

import pytest

pytest.importorskip("transformers")

import torch

from enginetailor.backends.pi05_prefix_compact import (
    compact_prefix_enabled,
    maybe_compact_prefix,
)
from enginetailor.models.pi05 import runtime as candidate_runtime
from enginetailor.models.pi05.model import Pi0Network, make_att_2d_masks


SEEDED_LANGUAGE_VALID = 138


def _seeded_shape_tensors(width: int = 3):
    """Mirror enginetailor's seeded 3-camera + 200-language validity layout."""

    prefix_len = 3 * 256 + 200
    embs = torch.arange(prefix_len * width, dtype=torch.float32).reshape(
        1, prefix_len, width
    )
    pad = torch.zeros(1, prefix_len, dtype=torch.bool)
    pad[:, : 2 * 256] = True
    # make_seeded_inputs(seed=0) consumes RNG for img0 and img1 BEFORE drawing
    # the discretized state. With the released tokenizer that exact ordering
    # yields 138 valid language tokens. Deriving state from a freshly seeded
    # generator (and skipping the two image draws) incorrectly gives 135.
    pad[:, 3 * 256 : 3 * 256 + SEEDED_LANGUAGE_VALID] = True
    att = torch.zeros_like(pad)
    return embs, pad, att


class TestPi05PrefixCompact(unittest.TestCase):
    def test_seeded_layout_compacts_968_to_650(self):
        embs, pad, att = _seeded_shape_tensors()
        with mock.patch.dict(os.environ, {"ENGINETAILOR_PI05_COMPACT_PREFIX": "1"}):
            got_embs, got_pad, got_att = maybe_compact_prefix(embs, pad, att)

        self.assertEqual(embs.shape[1], 968)
        self.assertEqual(got_embs.shape[1], 650)
        self.assertEqual(tuple(got_pad.shape), (1, 650))
        self.assertTrue(bool(torch.all(got_pad)))
        self.assertEqual(tuple(got_att.shape), (1, 650))

    @unittest.skipUnless(
        os.environ.get("ENGINETAILOR_PI05_TEST_MODEL_DIR"),
        "set ENGINETAILOR_PI05_TEST_MODEL_DIR for the released-tokenizer contract check",
    )
    def test_real_tokenizer_seeded_loader_contract_is_650(self):
        """Pin the exact loader RNG order + released tokenizer, without weights."""

        from enginetailor.models.pi05.loader import (
            PaligemmaTokenizer,
            _find_tokenizer,
            load_config,
            make_seeded_inputs,
        )

        model_dir = os.environ["ENGINETAILOR_PI05_TEST_MODEL_DIR"]
        cfg = load_config(model_dir)
        tokenizer = PaligemmaTokenizer(
            cfg.get("tokenizer_max_length", 200), _find_tokenizer(model_dir)
        )
        inp = make_seeded_inputs(
            cfg, tokenizer, device="cpu", dtype=torch.float32, seed=0
        )
        camera_valid = [bool(mask.item()) for mask in inp["img_masks"]]
        language_valid = int(inp["lang_masks"].sum().item())
        self.assertEqual(camera_valid, [True, True, False])
        self.assertEqual(language_valid, SEEDED_LANGUAGE_VALID)

        image_pad = [
            mask[:, None].expand(1, 256) for mask in inp["img_masks"]
        ]
        pad = torch.cat([*image_pad, inp["lang_masks"]], dim=1)
        embs = torch.arange(pad.shape[1], dtype=torch.float32).reshape(1, -1, 1)
        att = torch.zeros_like(pad)
        with mock.patch.dict(os.environ, {"ENGINETAILOR_PI05_COMPACT_PREFIX": "1"}):
            compact = maybe_compact_prefix(embs, pad, att)
        self.assertEqual(tuple(pad.shape), (1, 968))
        self.assertEqual(tuple(compact[1].shape), (1, 650))

    def test_order_positions_and_attention_metadata_are_preserved(self):
        embs, pad, att = _seeded_shape_tensors(width=1)
        # Exercise nontrivial block markers while keeping every marker on a
        # valid row, which is the condition under which compaction is faithful.
        att[:, 0] = True
        att[:, 300] = True
        att[:, 800] = True

        valid = pad[0]
        dense_position_ids = torch.cumsum(pad, dim=1) - 1
        dense_att_2d = make_att_2d_masks(pad, att)[0]
        with mock.patch.dict(os.environ, {"ENGINETAILOR_PI05_COMPACT_PREFIX": "yes"}):
            got_embs, got_pad, got_att = maybe_compact_prefix(embs, pad, att)

        compact_position_ids = torch.cumsum(got_pad, dim=1) - 1
        compact_att_2d = make_att_2d_masks(got_pad, got_att)[0]
        self.assertTrue(torch.equal(got_embs, embs[:, valid]))
        self.assertTrue(
            torch.equal(compact_position_ids, dense_position_ids[:, valid])
        )
        self.assertTrue(
            torch.equal(compact_att_2d, dense_att_2d[valid][:, valid])
        )

    def test_default_off_and_explicit_off_are_identity_fallbacks(self):
        dense = _seeded_shape_tensors()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ENGINETAILOR_PI05_COMPACT_PREFIX", None)
            self.assertFalse(compact_prefix_enabled())
            got = maybe_compact_prefix(*dense)
        self.assertTrue(all(a is b for a, b in zip(got, dense)))

        for value in ("0", "off", "false", "no", ""):
            with self.subTest(value=value), mock.patch.dict(
                os.environ, {"ENGINETAILOR_PI05_COMPACT_PREFIX": value}
            ):
                got = maybe_compact_prefix(*dense)
                self.assertTrue(all(a is b for a, b in zip(got, dense)))

    def test_batched_and_unsafe_boundary_patterns_fall_back_dense(self):
        embs, pad, att = _seeded_shape_tensors()
        batched = (
            embs.expand(2, -1, -1).clone(),
            pad.expand(2, -1).clone(),
            att.expand(2, -1).clone(),
        )
        unsafe = (embs, pad, att.clone())
        unsafe[2][:, 600] = True  # marker sits on masked camera-3 row

        with mock.patch.dict(os.environ, {"ENGINETAILOR_PI05_COMPACT_PREFIX": "on"}):
            got_batched = maybe_compact_prefix(*batched)
            got_unsafe = maybe_compact_prefix(*unsafe)
        self.assertTrue(all(a is b for a, b in zip(got_batched, batched)))
        self.assertTrue(all(a is b for a, b in zip(got_unsafe, unsafe)))

    def test_negative_control_override_stays_dense(self):
        dense = _seeded_shape_tensors()
        with mock.patch.dict(os.environ, {"ENGINETAILOR_PI05_COMPACT_PREFIX": "1"}):
            got = maybe_compact_prefix(*dense, allow_compaction=False)
        self.assertTrue(all(a is b for a, b in zip(got, dense)))

    def test_compaction_is_candidate_only_not_oracle_forward(self):
        """The frozen oracle does not reach the candidate helper."""

        oracle_source = inspect.getsource(Pi0Network.forward)
        candidate_source = inspect.getsource(candidate_runtime.forward_candidate)
        self.assertNotIn("maybe_compact_prefix", oracle_source)
        self.assertIn("maybe_compact_prefix", candidate_source)


if __name__ == "__main__":
    unittest.main()
