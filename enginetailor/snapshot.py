"""Backend-neutral checkpoint snapshot manifest and safetensors header utilities.

Pure standard library: safe to import from launch adapters, semantic comparison,
target verification, and model families without importing ``torch`` or ``mlx``.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Sequence

SNAPSHOT_MANIFEST_ALGORITHM = "sha256-v1"

SNAPSHOT_FILE_PATTERNS: tuple[str, ...] = (
    "*.json",
    "*.safetensors",
    "*.txt",
    "*.jinja",
)


def snapshot_files(path: Path) -> tuple[Path, ...]:
    """Return the sorted top-level files a runtime snapshot may consume."""
    files = {
        item
        for pattern in SNAPSHOT_FILE_PATTERNS
        for item in path.glob(pattern)
        if item.is_file()
    }
    return tuple(sorted(files, key=lambda item: item.name))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_manifest(path: Path) -> tuple[str, tuple[tuple[str, int, str], ...]]:
    """Hash top-level snapshot file names, sizes, and contents deterministically."""
    root = path.resolve()
    rows = tuple(
        (item.name, item.stat().st_size, file_sha256(item))
        for item in snapshot_files(root)
    )
    digest = hashlib.sha256()
    digest.update(f"enginetailor-model-manifest:{SNAPSHOT_MANIFEST_ALGORITHM}\n".encode())
    for name, size, content_hash in rows:
        digest.update(
            json.dumps(
                [name, size, content_hash],
                ensure_ascii=True,
                separators=(",", ":"),
            ).encode()
        )
        digest.update(b"\n")
    return digest.hexdigest(), rows


def safetensor_dtype_summary(
    paths: Sequence[Path],
) -> tuple[tuple[str, int, int], ...]:
    """Read safetensors headers without importing any tensor framework."""
    counts: Counter[str] = Counter()
    elements: Counter[str] = Counter()
    for path in paths:
        with path.open("rb") as stream:
            raw_length = stream.read(8)
            if len(raw_length) != 8:
                raise ValueError(f"invalid safetensors header in {path}")
            header_length = struct.unpack("<Q", raw_length)[0]
            if header_length > path.stat().st_size - 8:
                raise ValueError(f"invalid safetensors header length in {path}")
            try:
                header = json.loads(stream.read(header_length))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid safetensors JSON header in {path}") from exc
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            dtype = str(tensor.get("dtype", "UNKNOWN"))
            shape = tensor.get("shape")
            if not isinstance(shape, list) or not all(
                isinstance(dimension, int) and dimension >= 0
                for dimension in shape
            ):
                raise ValueError(f"invalid tensor shape for {name!r} in {path}")
            counts[dtype] += 1
            elements[dtype] += math.prod(shape) if shape else 1
    return tuple(
        (dtype, counts[dtype], elements[dtype])
        for dtype in sorted(counts)
    )
