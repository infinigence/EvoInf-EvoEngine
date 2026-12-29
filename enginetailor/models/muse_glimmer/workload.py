"""Frozen op workload for Muse Glimmer 1.5 30B (MLX affine Q4, group_size 64).

Every constant here is read out of the released checkpoint and pinned, so a
candidate kernel knows exactly what it must reproduce. No candidate code is
imported from this module.

Layout, verified against the checkpoint's safetensors headers and against
``mx.dequantize`` (see ``tests/test_muse_glimmer_gate.py``):

    <proj>.weight  uint32 [N, K/8]   eight 4-bit codes per word, low nibble first
    <proj>.scales  bfloat16 [N, K/64]
    <proj>.biases  bfloat16 [N, K/64]
    value[n, g*64 + i] = code * scales[n, g] + biases[n, g]   (mode=affine)

Layer 0 MLP, the decode-critical dense projection set:

    gate_proj, up_proj:  N=19968  K=6656   (weight [19968, 832], scales [19968, 104])
    down_proj:           N=6656   K=19968  (weight [6656, 2496], scales [6656, 312])
"""

from __future__ import annotations

import json
import os
import pathlib

import mlx.core as mx

from .contract import MODEL_DIR_NAME, PRECISION, model_root

LAYER = 0
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
BITS = 4
GROUP_SIZE = 64

# Frozen shapes, asserted against the loaded tensors so a wrong checkpoint or a
# wrong tensor name fails loudly instead of measuring something else.
EXPECTED = {
    "gate_proj": {"N": 19968, "K": 6656},
    "up_proj": {"N": 19968, "K": 6656},
    "down_proj": {"N": 6656, "K": 19968},
}

# Measured calibration taken on the target against the fp32 oracle
# (32 BF16 rows):
#   stock mx.quantized_matmul      1.66e-3 rel_l2
#   faithful manual unpack         1.44e-3 rel_l2  (bf16 vs fp32 dequant round trip)
#   nearest deliberate error       0.276  rel_l2   (group index off by one)
# The bar sits 6x above the faithful band and 27x below the nearest negative, so
# a candidate that agrees with the runtime's own bf16 arithmetic passes and every
# deliberate unpack error is convicted.
FAITHFUL_REL_L2 = 1.66e-3
NEGATIVE_REL_L2 = 0.276
GATE_REL_L2_MAX = 1.0e-2
GATE_REL_MAX_MAX = 2.0e-2
CONTROL_REL_L2_MIN = 5.0e-2

DECODE_ROWS = 1
PREFILL_ROWS = 256

# Measurement protocol. Short memory-only anchors read low after a host sync on
# M5 Ultra (GPU clock droop); a keep-warm matmul precedes every timed round and
# the two arms are interleaved, per recipes/memory-only-bandwidth-anchor-reads-low-after-pstate-droop.md.
KEEP_WARM_DIM = 4096
TIMING_ROUNDS = 12
WARMUP_ROUNDS = 3


def checkpoint_dir() -> pathlib.Path:
    """Resolve the released checkpoint, or raise rather than measure nothing."""
    directory = model_root() / MODEL_DIR_NAME
    # The two in-process MLX gates also accept a direct snapshot path.
    if raw := os.environ.get("ENGINETAILOR_MODEL_DIR"):
        direct = pathlib.Path(raw).expanduser()
        if (direct / "config.json").is_file():
            directory = direct
    if (directory / "config.json").is_file() and (directory / "model.safetensors.index.json").is_file():
        return directory
    raise RuntimeError(
        f"Missing {MODEL_DIR_NAME} config or index in {directory}. "
        "Set ENGINETAILOR_MODEL_DIR to the checkpoint directory or its parent."
    )


def checkpoint_pin(directory: pathlib.Path) -> dict:
    """Identity of the weights the gate measured against."""
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    pin = {"dir": str(directory), "shards": sorted(set(index["weight_map"].values()))}
    sums = directory / "SHA256SUMS"
    if sums.is_file():
        import hashlib
        pin["sha256sums_sha256"] = hashlib.sha256(sums.read_bytes()).hexdigest()
    return pin


def load_projection(directory: pathlib.Path, proj: str) -> tuple[mx.array, mx.array, mx.array]:
    """Return (weight, scales, biases) for one layer-0 MLP projection."""
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    base = f"language_model.model.layers.{LAYER}.mlp.{proj}"
    tensors = mx.load(str(directory / index["weight_map"][base + ".weight"]))
    weight, scales, biases = tensors[base + ".weight"], tensors[base + ".scales"], tensors[base + ".biases"]
    mx.eval(weight, scales, biases)
    expected = EXPECTED[proj]
    if (weight.shape != (expected["N"], expected["K"] // 8)
            or scales.shape != (expected["N"], expected["K"] // GROUP_SIZE)
            or biases.shape != scales.shape):
        raise RuntimeError(f"{base}: unexpected packed layout {weight.shape}/{scales.shape}/{biases.shape}")
    if weight.dtype != mx.uint32 or scales.dtype != mx.bfloat16 or biases.dtype != mx.bfloat16:
        raise RuntimeError(f"{base}: unexpected dtypes {weight.dtype}/{scales.dtype}/{biases.dtype}")
    del tensors
    return weight, scales, biases


def oracle(weight: mx.array, scales: mx.array, biases: mx.array, x: mx.array) -> mx.array:
    """The faithful reference: exact fp32 dequantise of the stored bytes, then an
    fp32 matmul. Independent of every candidate path."""
    decoded = mx.dequantize(weight, scales, biases, group_size=GROUP_SIZE, bits=BITS, dtype=mx.float32)
    return mx.matmul(x.astype(mx.float32), decoded.T)


def rel_l2(actual: mx.array, reference: mx.array) -> float:
    diff = actual.astype(mx.float32) - reference.astype(mx.float32)
    return float(mx.sqrt(mx.sum(diff * diff)) / mx.sqrt(mx.sum(reference.astype(mx.float32) ** 2)))


def rel_max(actual: mx.array, reference: mx.array) -> float:
    scale = float(mx.max(mx.abs(reference.astype(mx.float32))))
    return float(mx.max(mx.abs(actual.astype(mx.float32) - reference.astype(mx.float32)))) / (scale or 1.0)


def poisoned(scales: mx.array, biases: mx.array) -> tuple[mx.array, mx.array]:
    """Input poisoning for the negative control: shift the group association by
    one. The candidate runs its own code path unchanged."""
    return mx.roll(scales, 1, axis=1), mx.roll(biases, 1, axis=1)


def workload_tokens(projections: tuple[str, ...] = PROJECTIONS) -> int:
    """One 'token' in the metric is one decode-shape pass through every frozen projection."""
    return len(projections)
