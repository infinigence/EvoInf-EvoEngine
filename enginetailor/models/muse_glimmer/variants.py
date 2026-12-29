"""Candidate seam for the Muse Glimmer dense affine-Q4 gs64 projection.

This is the only file a candidate task is expected to change. Every entry point
takes the same arguments and returns a bfloat16 activation of shape [M, N]:

    dense_projection(x, weight, scales, biases) -> mx.array

``x`` is bfloat16 [M, K]; ``weight`` uint32 [N, K/8]; ``scales``/``biases``
bfloat16 [N, K/64]; K is 6656 for gate/up and 19968 for down (workload.py).

Two names are registered and both stay stable: ``stock`` is the runtime's own
path and is the baseline, ``candidate`` is the seam under optimization. A task
that adds a new implementation points ``candidate`` at it and keeps ``stock``
untouched, so the gate can always measure both from one tree.

"""

from __future__ import annotations

import mlx.core as mx

from .workload import BITS, GROUP_SIZE


def stock(x: mx.array, weight: mx.array, scales: mx.array, biases: mx.array) -> mx.array:
    """The runtime's own quantised projection: the baseline every candidate beats."""
    return mx.quantized_matmul(
        x, weight, scales, biases, transpose=True, group_size=GROUP_SIZE, bits=BITS
    )


def candidate(x: mx.array, weight: mx.array, scales: mx.array, biases: mx.array) -> mx.array:
    """Dense affine-Q4 gs64 projection under optimization. Starts at the baseline
    so the dispatch base measures an honest A/A and every later gain is attributable."""
    return stock(x, weight, scales, biases)


VARIANTS = {"stock": stock, "candidate": candidate}
