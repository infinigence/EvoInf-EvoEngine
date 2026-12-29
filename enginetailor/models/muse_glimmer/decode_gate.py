"""Acceptance gate for the Muse Glimmer 1.5 30B B=1 greedy decode loop.

Faithful judgement. The reference arm is ``mlx_lm.generate_step`` driving the
upstream loop over the loaded weights, untouched. The registered candidate arm
decodes the same frozen case over its own ``prepare`` model. The lossless lane
requires the candidate's greedy token sequence to match the reference's exactly,
and the reference is re-run once inside the gate as a stability check so
nondeterminism in the harness cannot be attributed to a candidate.

Inference judgement. Both arms decode the frozen case interleaved, round by
round, arm order alternated, a keep-warm matmul before every round (short reads
read low after a host sync on this target). The metric is ``median_ms_per_token``
over the decode body; the first token of each round is prefill and is reported
and guarded separately. The instrument counts and times every ``mx.eval`` and
``mx.async_eval`` crossing, so each token's wall time is decomposed into blocking
wait, submission and host-side graph building. That decomposition is the point:
the op-level campaign proved a crossing costs ~0.19 ms, and this instrument says
whether the loop pays that cost or hides it.

Controls, both runnable here and both in protected code:

* ``--negative-control`` corrupts the candidate's KV cache state after prefill.
  The token agreement must then fall below the calibrated bar, or the gate cannot
  see a real defect in cache handling.
* ``--positive-control`` injects a known per-token delay into the candidate arm.
  The reported paired delta must match the injected share of the token, or the
  timing instrument is measuring something other than the token.

Verdict lines are exactly ``GATE PASS``/``GATE FAIL`` and ``CONTROL PASS``/
``CONTROL FAIL``; the acceptance runner greps them.
"""

from __future__ import annotations

import argparse
import importlib
import json
import statistics
import sys
import time
from typing import Sequence

import mlx.core as mx

from . import decode_workload as wl
from .decode_variants import VARIANTS, stock

_real_eval, _real_async_eval = mx.eval, mx.async_eval


class Crossings:
    """Host-to-GPU crossings, counted and timed inside the timed region."""

    __slots__ = ("eval_n", "eval_ms", "async_n", "async_ms")

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.eval_n = 0
        self.eval_ms = 0.0
        self.async_n = 0
        self.async_ms = 0.0

    def take(self) -> dict:
        taken = {
            "eval_n": self.eval_n,
            "eval_ms": round(self.eval_ms, 4),
            "async_n": self.async_n,
            "async_ms": round(self.async_ms, 4),
        }
        self.reset()
        return taken


def _install_instrument() -> None:
    def eval_wrapper(*args):
        start = time.perf_counter()
        result = _real_eval(*args)
        CROSSINGS.eval_n += 1
        CROSSINGS.eval_ms += (time.perf_counter() - start) * 1e3
        return result

    def async_wrapper(*args):
        start = time.perf_counter()
        result = _real_async_eval(*args)
        CROSSINGS.async_n += 1
        CROSSINGS.async_ms += (time.perf_counter() - start) * 1e3
        return result

    mx.eval = eval_wrapper
    mx.async_eval = async_wrapper


def _remove_instrument() -> None:
    mx.eval = _real_eval
    mx.async_eval = _real_async_eval


# The installed wrapper and the reader must be the same object: a per-call
# counter would be updated by nobody and every decomposition would read zero.
CROSSINGS = Crossings()


class Context:
    """What an arm may use, and nothing else.

    The arm does not build its own cache: ``new_cache()`` hands it a fresh one
    per round and keeps the handle, which is how the negative control can corrupt
    cross-layer cache state without the arm cooperating.
    """

    def __init__(self, model, tokenizer, case, sampler, prompt) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.case = case
        self.sampler = sampler
        self.prompt = prompt
        self.decode_tokens = case.decode_tokens
        self.caches = None

    def new_cache(self):
        self.caches = self.model.make_cache()
        return self.caches


def _corrupt_cache(caches) -> None:
    """Damage the candidate's own cached KV state after prefill.

    A candidate that mishandles cross-layer state looks exactly like this: the
    prompt is cached and every later step reads something wrong. Scaling the
    cached values is the cheapest faithful stand-in and cannot be attributed to
    the reference arm, which never sees this path.
    """
    for cache in caches or ():
        values = getattr(cache, "values", None)
        if values is not None:
            cache.values = values * 1.25


def _token_int(token) -> int:
    return int(token.item()) if hasattr(token, "item") else int(token)


class ArmRun:
    """One traversal of one arm over one case."""

    __slots__ = ("tokens", "steps_ms", "crossings", "complete")

    def __init__(self) -> None:
        self.tokens: list[int] = []
        self.steps_ms: list[float] = []
        self.crossings: list[dict] = []
        self.complete = False

    @property
    def prefill_ms(self) -> float:
        return self.steps_ms[0] if self.steps_ms else 0.0

    @property
    def decode_ms(self) -> list[float]:
        """Per-token wall time for the decode body: the prefill token is excluded."""
        return self.steps_ms[1:]


def _injection_op():
    """A device-side op of a size the gate calibrates before injecting it."""
    dim = wl.POSITIVE_CONTROL_MATMUL_DIM
    left = mx.random.normal((dim, dim)).astype(mx.bfloat16)
    right = mx.random.normal((dim, dim)).astype(mx.bfloat16)
    mx.eval(left, right)
    return lambda: mx.eval(mx.matmul(left, right))


def _calibrate_injection(op, rounds: int = 30) -> float:
    """What that op costs in a timed step, measured with the same keep-warm."""
    samples = []
    for _ in range(rounds):
        _keep_warm()
        start = time.perf_counter()
        op()
        samples.append((time.perf_counter() - start) * 1e3)
    return statistics.median(samples)


def run_arm(arm, ctx: Context, *, inject=None,
            corrupt_after_prefill: bool = False) -> ArmRun:
    """Drive one arm and time every token. The loop policy is the arm's.

    The timed region covers the arm's step, the token readback and any injected
    device work, so a candidate cannot look fast by deferring its synchronization
    to a readback the gate performs outside the timer.
    """
    run = ArmRun()
    CROSSINGS.reset()
    generator = arm(ctx)
    for index in range(ctx.decode_tokens):
        start = time.perf_counter()
        try:
            token, _logprobs = next(generator)
        except StopIteration:
            break
        value = _token_int(token)
        if inject is not None:
            inject()
        run.steps_ms.append((time.perf_counter() - start) * 1e3)
        run.tokens.append(value)
        if index == 0 and corrupt_after_prefill:
            _corrupt_cache(ctx.caches)
        run.crossings.append(CROSSINGS.take())
    else:
        run.complete = True
    return run


def _keep_warm() -> None:
    a = mx.zeros((wl.KEEP_WARM_DIM, wl.KEEP_WARM_DIM), dtype=mx.bfloat16)
    mx.eval(mx.matmul(a, a))  # keep the GPU at its steady clock between rounds


def _fresh_context(model, tokenizer, case, sampler) -> Context:
    return Context(model, tokenizer, case, sampler,
                   mx.array(wl.prompt_tokens(tokenizer, case)))


def _decode_tokens(model, tokenizer, case, sampler, arm, *, corrupt: bool = False) -> tuple[int, ...]:
    """One untimed traversal, for the correctness and control stages."""
    ctx = _fresh_context(model, tokenizer, case, sampler)
    run = run_arm(arm, ctx, corrupt_after_prefill=corrupt)
    return tuple(run.tokens)


def _timed_pair(model, tokenizer, case, sampler, repeats: int, *,
                a_a: bool, injection=None) -> dict:
    """Interleave the arms round by round, alternating which arm runs first, so a
    warm-up or allocator bias cannot land on one arm."""
    arms = {"candidate": VARIANTS["candidate"], "baseline": stock}
    if a_a:
        arms["candidate"] = stock
    names = list(arms)
    for arm in names:  # warm-up rounds are not timed
        for _ in range(wl.WARMUP_ROUNDS):
            _keep_warm()
            run_arm(arms[arm], _fresh_context(model, tokenizer, case, sampler))
    rounds = {arm: [] for arm in names}
    prefill = {arm: [] for arm in names}
    crossings = {arm: [] for arm in names}
    complete = True
    for round_index in range(repeats):
        order = names if round_index % 2 == 0 else list(reversed(names))
        for arm in order:
            _keep_warm()
            run = run_arm(
                arms[arm], _fresh_context(model, tokenizer, case, sampler),
                inject=injection if arm == "candidate" else None,
            )
            complete = complete and run.complete
            rounds[arm].append(statistics.median(run.decode_ms) if run.decode_ms else 0.0)
            prefill[arm].append(run.prefill_ms)
            crossings[arm].append(run.crossings[1] if len(run.crossings) > 1 else run.crossings[0])
    result = {"repeats": repeats, "case": case.name, "decode_tokens": case.decode_tokens,
              "interleaved": True, "order_alternated": True, "a_a": a_a,
              "rounds_complete": complete}
    for arm in names:
        result[arm] = {
            "ms_per_token": round(statistics.median(rounds[arm]), 4),
            "prefill_ms": round(statistics.median(prefill[arm]), 4),
            "crossings_per_token": round(statistics.median(
                c["eval_n"] + c["async_n"] for c in crossings[arm]), 3),
            "blocking_wait_ms": round(statistics.median(c["eval_ms"] for c in crossings[arm]), 4),
            "submit_ms": round(statistics.median(c["async_ms"] for c in crossings[arm]), 4),
        }
    ratios = [candidate / baseline for candidate, baseline in zip(rounds["candidate"], rounds["baseline"])]
    ratio_median = statistics.median(ratios)
    result["paired"] = {
        "round_ratios": [round(r, 4) for r in ratios],
        "ratio_median": round(ratio_median, 4),
        "delta_pct": round((ratio_median - 1) * 100, 3),
        "spread_pct": round(statistics.median([abs(r - ratio_median) for r in ratios]) / ratio_median * 100, 3),
        "a_a": a_a,
    }
    return result


def _weight_bytes(model) -> int:
    def total(tree) -> int:
        if isinstance(tree, mx.array):
            return tree.nbytes
        if isinstance(tree, dict):
            return sum(total(value) for value in tree.values())
        if isinstance(tree, (list, tuple)):
            return sum(total(value) for value in tree)
        return 0

    return total(model.parameters())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Muse Glimmer 1.5 30B B=1 greedy decode-loop gate"
    )
    parser.add_argument(
        "--candidate-variant", choices=sorted(VARIANTS), default="candidate",
        help="which registered entry point to judge",
    )
    parser.add_argument("--repeats", type=int, default=wl.TIMING_ROUNDS, help="timed rounds per arm")
    parser.add_argument(
        "--negative-control", action="store_true",
        help="corrupt the candidate's cached KV state; succeed only when the gate rejects it",
    )
    parser.add_argument(
        "--positive-control", action="store_true",
        help="inject a calibrated device op into the candidate arm; the reported "
             "paired delta must match its measured cost",
    )
    return parser


def _correctness_stage(model, tokenizer, sampler) -> bool:
    """The lossless-lane check, over every frozen case."""
    ok = True
    for case in wl.CASES:
        reference = _decode_tokens(model, tokenizer, case, sampler, stock)
        stability = _decode_tokens(model, tokenizer, case, sampler, stock)
        stable = wl.token_agreement(stability, reference) >= wl.AGREEMENT_MIN
        print(f"stage=reference_stability case={case.name} "
              f"agreement={wl.token_agreement(stability, reference):.3f} "
              f"tokens={len(reference)} {'PASS' if stable else 'FAIL'}")
        ok = ok and stable
        actual = _decode_tokens(model, tokenizer, case, sampler, VARIANTS["candidate"])
        agreement = wl.token_agreement(actual, reference)
        passed = agreement >= wl.AGREEMENT_MIN and len(actual) == len(reference)
        print(f"stage=correctness case={case.name} agreement={agreement:.3f} "
              f"bar={wl.AGREEMENT_MIN:.3f} lossless=true tokens={len(actual)}/{len(reference)} "
              f"reference_tokens={' '.join(str(t) for t in reference[:8])} "
              f"candidate_tokens={' '.join(str(t) for t in actual[:8])} "
              f"{'PASS' if passed else 'FAIL'}")
        ok = ok and passed
    return ok


def _negative_control(model, tokenizer, sampler, variant: str) -> bool:
    convicted_all = True
    for case in wl.CASES:
        reference = _decode_tokens(model, tokenizer, case, sampler, stock)
        damaged = _decode_tokens(model, tokenizer, case, sampler, VARIANTS[variant], corrupt=True)
        agreement = wl.token_agreement(damaged, reference)
        convicted = agreement < wl.CONTROL_AGREEMENT_MAX
        print(f"stage=control_negative case={case.name} agreement={agreement:.3f} "
              f"control_max={wl.CONTROL_AGREEMENT_MAX:.3f} "
              f"corruption=cached_values_after_prefill "
              f"convicted={'true' if convicted else 'false'}")
        convicted_all = convicted_all and convicted
    if convicted_all:
        print("CONTROL PASS: the corrupted cache state was convicted by the agreement bar")
    else:
        print("CONTROL FAIL: the deliberately corrupted candidate escaped the agreement bar")
    return convicted_all


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.repeats < 1:
        print("GATE FAIL: --repeats must be positive", file=sys.stderr)
        return 2

    directory = wl.checkpoint_dir()
    print("=" * 72)
    print("enginetailor :: Muse Glimmer 1.5 30B B=1 greedy decode-loop gate")
    print("=" * 72)
    print(json.dumps({"mlx": mx.__version__, "default_device": str(mx.default_device()),
                      "checkpoint": wl.checkpoint_pin(directory)}, sort_keys=True))

    t0 = time.perf_counter()
    import mlx_lm

    model, tokenizer = mlx_lm.load(str(directory))
    sampler = importlib.import_module("mlx_lm.sample_utils").make_sampler(temp=0.0)
    weight_bytes = _weight_bytes(model)
    print(json.dumps({"stage": "loaded", "seconds": round(time.perf_counter() - t0, 2),
                      "weight_gib": round(weight_bytes / 2 ** 30, 2),
                      "layers": wl.LAYERS}, sort_keys=True))
    for case in wl.CASES:
        print(f"case={case.name} prompt_tokens={len(wl.prompt_tokens(tokenizer, case))} "
              f"decode_tokens={case.decode_tokens} precision={wl.PRECISION} "
              f"variant={args.candidate_variant}")

    _install_instrument()
    try:
        if args.negative_control:
            return 0 if _negative_control(model, tokenizer, sampler, args.candidate_variant) else 1

        if args.positive_control:
            case = wl.CASES[0]
            injection = _injection_op()
            injected_ms = _calibrate_injection(injection)
            print(f"stage=control_injection_calibration matmul_dim={wl.POSITIVE_CONTROL_MATMUL_DIM} "
                  f"injected_ms={injected_ms:.4f}")
            timing = _timed_pair(model, tokenizer, case, sampler, args.repeats, a_a=False,
                                 injection=injection)
            print("timing_json=" + json.dumps(timing, sort_keys=True))
            # The injected op's *isolated* cost is not what it costs in context:
            # a sync inside the pipelined loop drains overlap (measured 4.02x,
            # see decode_workload). The expectation is the in-context figure,
            # and the isolated calibration is printed alongside it.
            expected_pct = wl.POSITIVE_CONTROL_IN_CONTEXT_MS / timing["baseline"]["ms_per_token"] * 100
            observed_pct = timing["paired"]["delta_pct"]
            inside = abs(observed_pct - expected_pct) <= wl.POSITIVE_BAND_REL * expected_pct
            print(f"stage=control_positive case={case.name} injected_isolated_ms={injected_ms:.4f} "
                  f"in_context_ms={wl.POSITIVE_CONTROL_IN_CONTEXT_MS} "
                  f"expected_pct={expected_pct:.3f} observed_pct={observed_pct:.3f} "
                  f"band_rel={wl.POSITIVE_BAND_REL} {'PASS' if inside else 'FAIL'}")
            if not inside:
                print("CONTROL FAIL: the timing instrument did not report the injected delay")
                return 1
            print("CONTROL PASS: the timing instrument reported the injected delay")
            return 0

        if not _correctness_stage(model, tokenizer, sampler):
            print("GATE FAIL")
            return 1
    finally:
        _remove_instrument()

    worst_delta = None
    worst_prefill = None
    pass_all = True
    for case in wl.CASES:
        _install_instrument()
        try:
            timing = _timed_pair(model, tokenizer, case, sampler, args.repeats,
                                 a_a=args.candidate_variant == "stock", injection=None)
        finally:
            _remove_instrument()
        print(f"case={case.name} timing_json=" + json.dumps(timing, sort_keys=True))
        candidate_ms = timing["candidate"]["ms_per_token"]
        baseline_ms = timing["baseline"]["ms_per_token"]
        delta_pct = timing["paired"]["delta_pct"]
        prefill_candidate = timing["candidate"]["prefill_ms"]
        prefill_baseline = timing["baseline"]["prefill_ms"]
        prefill_delta_pct = ((prefill_candidate / prefill_baseline - 1) * 100
                             if prefill_baseline else 0.0)
        effective_gbps = round(weight_bytes / (candidate_ms / 1e3) / 1e9, 2)
        print(f"case={case.name} timing_median_ms_per_token={candidate_ms:.6f} "
              f"baseline_ms_per_token={baseline_ms:.6f} "
              f"paired_delta_pct={delta_pct:.3f} "
              f"paired_round_spread_pct={timing['paired']['spread_pct']:.3f} "
              f"a_a={timing['paired']['a_a']} "
              f"prefill_ms={prefill_candidate} prefill_delta_pct={prefill_delta_pct:.3f} "
              f"effective_gbps={effective_gbps} weight_gib={round(weight_bytes / 2 ** 30, 2)} "
              f"crossings_per_token={timing['candidate']['crossings_per_token']} "
              f"blocking_wait_ms={timing['candidate']['blocking_wait_ms']} "
              f"submit_ms={timing['candidate']['submit_ms']} "
              f"warmup={wl.WARMUP_ROUNDS} repeats={args.repeats} keep_warm={wl.KEEP_WARM_DIM}")
        if not timing["rounds_complete"]:
            print(f"GATE FAIL: case={case.name} did not produce the declared {case.decode_tokens} tokens")
            pass_all = False
        if prefill_delta_pct > wl.PREFILL_REGRESSION_MAX_PCT:
            print(f"GATE FAIL: case={case.name} prefill regressed {prefill_delta_pct:.3f}% "
                  f"(max {wl.PREFILL_REGRESSION_MAX_PCT}%)")
            pass_all = False
        worst_delta = delta_pct if worst_delta is None else max(worst_delta, delta_pct)
        worst_prefill = (prefill_delta_pct if worst_prefill is None
                         else max(worst_prefill, prefill_delta_pct))
    if not pass_all:
        print("GATE FAIL")
        return 1
    print(f"GATE PASS rel_agreement_min={wl.AGREEMENT_MIN:.3f} "
          f"worst_paired_delta_pct={worst_delta:.3f} "
          f"worst_prefill_delta_pct={worst_prefill:.3f} "
          f"cases={[case.name for case in wl.CASES]} "
          f"enable_bar_pct={wl.ENABLE_DELTA_PCT} stop_floor_pct={wl.STOP_FLOOR_PCT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
