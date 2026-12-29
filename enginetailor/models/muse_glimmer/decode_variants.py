"""A/B entry points for the B=1 greedy decode check.

Each arm consumes a fresh cache from the gate. The stock arm uses the
upstream loop. The candidate initially leaves the loaded model unchanged.
"""

from __future__ import annotations

import importlib


def _upstream():
    """``mlx_lm.generate`` as a module.

    The package re-exports a *function* named ``generate``, so
    ``import mlx_lm.generate as m`` binds the function, not the module.
    """
    return importlib.import_module("mlx_lm.generate")


def stock(ctx):
    """The reference arm: upstream mlx-lm drives the loop, unmodified."""
    return _upstream().generate_step(
        ctx.prompt,
        ctx.model,
        sampler=ctx.sampler,
        max_tokens=ctx.decode_tokens,
        prompt_cache=ctx.new_cache(),
    )


def prepare(model):
    """Identity for the A/A calibration, called once per traversal."""
    return model


def candidate(ctx):
    """The entry point under optimization: the upstream loop over ``prepare``'s model."""
    return _upstream().generate_step(
        ctx.prompt,
        prepare(ctx.model),
        sampler=ctx.sampler,
        max_tokens=ctx.decode_tokens,
        prompt_cache=ctx.new_cache(),
    )


VARIANTS = {"stock": stock, "candidate": candidate}
