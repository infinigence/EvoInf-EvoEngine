"""Candidate-only Pi05 whole-camera pruning before the SigLIP V-stage.

VERDICT: KEPT (default OFF; GPU gate/e2e result pending).  With both
``ENGINETAILOR_PI05_SKIP_MASKED_VIEWS=1`` and ``ENGINETAILOR_PI05_COMPACT_PREFIX=1``, the B=1
candidate may omit an entire camera whose scalar image mask is false before
SigLIP.  Surviving views keep their original order.  Phase-1 prefix compaction
then removes the remaining invalid language rows, so the seeded deployment
layout still reaches the same 650-token L/A prefix.

The helper is deliberately fail-closed.  Negative controls, batched/invalid
layouts, a skipped view carrying an attention marker, and an all-masked camera
set all return the original dense objects.  V compile is accepted only when the
caller explicitly proves that its persistent signature includes the image-list
length and tensor metadata.
"""

from __future__ import annotations

import os

import torch

from .pi05_prefix_compact import compact_prefix_enabled


_ON = frozenset(("1", "on", "true", "yes"))


def skip_masked_views_enabled() -> bool:
    """Return whether the default-OFF whole-view candidate is requested."""

    return os.environ.get("ENGINETAILOR_PI05_SKIP_MASKED_VIEWS", "0").strip().lower() in _ON


def maybe_skip_masked_views(
    images,
    img_masks,
    *,
    view_has_attention_markers,
    allow_skip: bool = True,
    v_compile_active: bool = False,
    v_compile_shape_safe: bool = False,
):
    """Filter whole masked B=1 views while preserving view order.

    ``view_has_attention_markers[i]`` is an explicit proof supplied by the
    embedding layout for view ``i``.  A false-masked view may be removed only
    when it carries no attention boundary marker.  The current frozen
    ``embed_prefix`` layout supplies ``False`` for every image view.

    The OFF path and every unsupported condition return the original
    ``(images, img_masks)`` objects, making every guard a literal dense
    fallback.  A successful path returns two new lists containing the original
    tensor objects in their original relative order.
    """

    dense = (images, img_masks)
    if (
        not allow_skip
        or (v_compile_active and not v_compile_shape_safe)
        or not skip_masked_views_enabled()
        or not compact_prefix_enabled()
    ):
        return dense

    try:
        num_views = len(images)
        markers = tuple(view_has_attention_markers)
    except (TypeError, ValueError):
        return dense
    if num_views == 0 or len(img_masks) != num_views or len(markers) != num_views:
        return dense
    if any(type(marker) is not bool for marker in markers):
        return dense

    valid_views = []
    for image, mask, has_marker in zip(images, img_masks, markers, strict=True):
        if (
            not isinstance(image, torch.Tensor)
            or image.ndim < 1
            or image.shape[0] != 1
            or not isinstance(mask, torch.Tensor)
            or mask.dtype != torch.bool
            or mask.ndim != 1
            or tuple(mask.shape) != (1,)
        ):
            return dense
        is_valid = bool(mask.item())
        if not is_valid and has_marker:
            return dense
        valid_views.append(is_valid)

    # Nothing to save, or no image remains for embed_prefix's images[0] contract.
    if all(valid_views) or not any(valid_views):
        return dense

    keep = [i for i, is_valid in enumerate(valid_views) if is_valid]
    return [images[i] for i in keep], [img_masks[i] for i in keep]
