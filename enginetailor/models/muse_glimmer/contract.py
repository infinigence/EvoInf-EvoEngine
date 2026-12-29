"""Shared checkpoint layout for the Muse Glimmer text checks. No MLX import."""

from __future__ import annotations

import os
from pathlib import Path

MODEL_DIR_NAME = "Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit"
DRAFT_DIR_NAME = "Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit"
PRECISION = "mlx_affine_q4_g64"


def model_root() -> Path:
    """Parent of the named target and draft. A pinned target folder also works."""
    root = Path(os.environ.get("ENGINETAILOR_MODEL_DIR") or "~/ApxInf-Model").expanduser()
    return root.parent if root.name == MODEL_DIR_NAME else root
