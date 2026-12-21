"""Candidate-only Pi05 prefix compaction for the strict-BF16 deployment path.

VERDICT: KEPT (default OFF; GPU gate/e2e result pending the shared-device
lease).  ``ENGINETAILOR_PI05_COMPACT_PREFIX=1`` removes only prefix rows whose frozen
``embed_prefix`` padding mask is false.  The dense V-stage has already run when
this helper is called, so Phase 1 changes only the L/A sequence length.  Set the
knob to ``0``/off (the default) for the canonical dense-M=968 path.

For B=1, deleting invalid rows preserves the order of every valid row.  It also
preserves valid-token position IDs because the model defines them as the
cumulative sum of the validity mask.  Attention block markers on invalid rows
would make deletion ambiguous, so that unsupported pattern falls back to the
dense tensors unchanged.  B>1 likewise stays dense rather than padding
different compact lengths back to a common shape.
"""

from __future__ import annotations

import os

import torch


_ON = frozenset(("1", "on", "true", "yes"))


def compact_prefix_enabled() -> bool:
    """Return whether the default-OFF deployment candidate is requested."""

    return os.environ.get("ENGINETAILOR_PI05_COMPACT_PREFIX", "0").strip().lower() in _ON


def maybe_compact_prefix(
    prefix_embs,
    prefix_pad_masks,
    prefix_att_masks,
    *,
    allow_compaction: bool = True,
):
    """Select valid B=1 prefix rows after the dense V-stage.

    Returns ``(embeddings, pad_masks, attention_markers)``.  The OFF path and
    every unsupported layout return the original tensor objects, making the
    kill switch a literal dense fallback.  A supported compact result has an
    all-true padding mask and retains the original attention markers at the
    selected positions.

    ``allow_compaction`` lets the candidate's negative-control path keep its
    pre-existing dense/reference glue even when the environment knob is on.
    """

    dense = (prefix_embs, prefix_pad_masks, prefix_att_masks)
    if not allow_compaction or not compact_prefix_enabled():
        return dense

    if (
        prefix_embs.ndim != 3
        or prefix_pad_masks.ndim != 2
        or prefix_att_masks.ndim != 2
        or prefix_embs.shape[:2] != prefix_pad_masks.shape
        or prefix_att_masks.shape != prefix_pad_masks.shape
        or prefix_embs.shape[0] != 1
        or prefix_pad_masks.dtype != torch.bool
        or prefix_att_masks.dtype != torch.bool
    ):
        return dense

    valid = prefix_pad_masks[0]

    # An attention-block boundary carried by an invalid row would still affect
    # later valid rows in make_att_2d_masks' cumsum.  Keep that uncommon layout
    # dense rather than silently changing its block semantics.
    if bool(torch.any(prefix_att_masks[0] & ~valid)):
        return dense

    valid_indices = torch.nonzero(valid, as_tuple=False).flatten()
    if valid_indices.numel() == 0 or valid_indices.numel() == prefix_embs.shape[1]:
        return dense

    compact_embs = prefix_embs.index_select(1, valid_indices).contiguous()
    compact_pad_masks = prefix_pad_masks.index_select(1, valid_indices).contiguous()
    compact_att_masks = prefix_att_masks.index_select(1, valid_indices).contiguous()
    return compact_embs, compact_pad_masks, compact_att_masks
