from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path

from .contracts import DEFAULT_MODEL, Snapshot

SNAPSHOT_MANIFEST_ALGORITHM = "sha256-v1"

_SNAPSHOT_PATTERNS = ("*.json", "*.safetensors", "*.txt", "*.jinja")


def _snapshot_files(path: Path) -> tuple[Path, ...]:
    files = {
        item
        for pattern in _SNAPSHOT_PATTERNS
        for item in path.glob(pattern)
        if item.is_file()
    }
    return tuple(sorted(files, key=lambda item: item.name))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_manifest(path: Path) -> tuple[str, tuple[tuple[str, int, str], ...]]:
    root = path.resolve()
    entries = tuple(
        (item.name, item.stat().st_size, _file_sha256(item))
        for item in _snapshot_files(root)
    )
    digest = hashlib.sha256()
    digest.update(f"enginetailor-model-manifest:{SNAPSHOT_MANIFEST_ALGORITHM}\n".encode())
    for name, size, content_hash in entries:
        digest.update(
            json.dumps(
                [name, size, content_hash],
                ensure_ascii=True,
                separators=(",", ":"),
            ).encode()
        )
        digest.update(b"\n")
    return digest.hexdigest(), entries


def _read_weight_dtypes(path: Path) -> tuple[tuple[str, int, int], ...]:
    dtypes: dict[str, tuple[str, int, int]] = {}
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"invalid safetensors header length in {path}")
        header_len = struct.unpack("<Q", prefix)[0]
        raw = stream.read(header_len)
    if len(raw) != header_len:
        raise ValueError(f"truncated safetensors header in {path}")
    header = json.loads(raw.decode("utf-8"))
    for name, meta in header.items():
        if name == "__metadata__" or not isinstance(meta, dict):
            continue
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        if not isinstance(dtype, str) or not isinstance(shape, list):
            continue
        dtypes[dtype] = (dtype, len(shape), 0)
    return tuple(sorted(dtypes.values()))


def resolve_snapshot(model_dir: str | None = None) -> Snapshot:
    env = os.environ.get("ENGINETAILOR_MODEL_DIR", "").strip()
    raw = model_dir or env
    if not raw:
        raise ValueError("model directory is required: pass --model-dir or set ENGINETAILOR_MODEL_DIR")
    path = Path(os.path.expanduser(raw)).resolve()
    if not path.is_dir() or not (path / "config.json").is_file():
        raise FileNotFoundError(f"model directory with config.json not found: {path}")
    manifest_sha, entries = snapshot_manifest(path)
    dtypes: set[tuple[str, int, int]] = set()
    for item in _snapshot_files(path):
        if item.suffix == ".safetensors":
            dtypes.update(_read_weight_dtypes(item))
    size_bytes = sum(size for _, size, _ in entries)
    revision = f"sha256:{manifest_sha}"
    return Snapshot(
        repo=DEFAULT_MODEL,
        path=path,
        revision=revision,
        size_bytes=size_bytes,
        manifest_sha256=manifest_sha,
        manifest_file_count=len(entries),
        identity_policy=SNAPSHOT_MANIFEST_ALGORITHM,
        weight_dtypes=tuple(sorted(dtypes)),
    )


def load_tokenizer(path: Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path / "tokenizer.json"))


def require_bf16(snapshot: Snapshot) -> None:
    bad = [dtype for dtype, _, _ in snapshot.weight_dtypes if dtype != "BF16"]
    if bad:
        raise ValueError(f"non-BF16 weights in snapshot: {sorted(set(bad))}")
