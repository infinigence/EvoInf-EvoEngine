"""Acceptance gate for the Muse Glimmer dense affine-Q4 group-64 projection.

Faithful judgement: the registered candidate variant is compared against an fp32
oracle built from the same stored bytes (``dequantize`` at fp32, then an fp32
matmul), on the frozen layer-0 MLP shapes at decode and prefill row counts. The
oracle never imports candidate code, and the candidate never supplies a
threshold.

Inference judgement: the candidate and the baseline are timed interleaved with a
keep-warm matmul before every round, because short memory-only anchors read low
after a host sync on this target. The reported metric is
``median_ms_per_token`` = the median of one decode-shape pass through every frozen
projection.

Control: ``--negative-control`` reruns the candidate on poisoned inputs (the
group association shifted by one, a deliberate unpack error) and succeeds only
when the candidate is convicted by the same bar. The corruption lives here, in
protected code, not in the editable seam.

Verdict lines are exactly ``GATE PASS``/``GATE FAIL`` and ``CONTROL PASS``/
``CONTROL FAIL``; the acceptance runner greps them.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Sequence

import mlx.core as mx

from . import workload
from .variants import VARIANTS, stock


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Muse Glimmer 1.5 dense affine-Q4 gs64 projection gate"
    )
    parser.add_argument(
        "--candidate-variant", choices=sorted(VARIANTS), default="candidate",
        help="which registered entry point to judge",
    )
    parser.add_argument("--rows", type=int, default=32, help="rows for the correctness check")
    parser.add_argument("--repeats", type=int, default=workload.TIMING_ROUNDS, help="timed rounds per arm")
    parser.add_argument(
        "--negative-control", action="store_true",
        help="poison the unpacked group association; succeed only when the gate rejects it",
    )
    return parser


def _inputs(k: int, rows: int, seed: int) -> mx.array:
    mx.random.seed(seed)
    x = mx.random.normal((rows, k)).astype(mx.bfloat16)
    mx.eval(x)
    return x


def _keep_warm() -> None:
    a = mx.zeros((workload.KEEP_WARM_DIM, workload.KEEP_WARM_DIM), dtype=mx.bfloat16)
    mx.eval(mx.matmul(a, a))  # keep the GPU at its steady clock between timed rounds


def _correctness(fn, tensors: dict, rows: int, *, poison: bool) -> bool:
    stage_ok = True
    for position, proj in enumerate(workload.PROJECTIONS):
        weight, scales, biases = tensors[proj]
        candidate_scales, candidate_biases = workload.poisoned(scales, biases) if poison else (scales, biases)
        x = _inputs(weight.shape[1] * 8, rows, seed=7 + position)
        # The reference is always built from the clean bytes: corruption lands on
        # the candidate's inputs only, or the gate would judge the corruption
        # against itself and agree with it.
        reference = workload.oracle(weight, scales, biases, x)
        actual = fn(x, weight, candidate_scales, candidate_biases)
        mx.eval(reference, actual)
        l2 = workload.rel_l2(actual, reference)
        lmax = workload.rel_max(actual, reference)
        if poison:
            convicted = l2 >= workload.CONTROL_REL_L2_MIN
            print(
                f"stage=control_negative proj={proj} rows={rows} "
                f"rel_l2={l2:.4g} control_min={workload.CONTROL_REL_L2_MIN:.4g} "
                f"reference=clean_bytes candidate=poisoned_groups "
                f"convicted={'true' if convicted else 'false'}"
            )
            stage_ok = stage_ok and convicted
            continue
        dtype_ok = actual.dtype == mx.bfloat16
        passed = l2 <= workload.GATE_REL_L2_MAX and lmax <= workload.GATE_REL_MAX_MAX and dtype_ok
        print(
            f"stage=correctness proj={proj} N={weight.shape[0]} K={weight.shape[1] * 8} rows={rows} "
            f"rel_l2={l2:.4g} rel_max={lmax:.4g} "
            f"bar_rel_l2={workload.GATE_REL_L2_MAX:.4g} bar_rel_max={workload.GATE_REL_MAX_MAX:.4g} "
            f"candidate_dtype={actual.dtype} {'PASS' if passed else 'FAIL'}"
        )
        stage_ok = stage_ok and passed
    return stage_ok


def _timed_pair(arms: dict, x, weight, scales, biases, repeats: int) -> dict:
    """Interleave the arms round by round, alternating which arm runs first so a
    warm-up or allocator bias cannot land on one arm. Every round is preceded by
    the keep-warm matmul."""
    for arm in arms:
        for _ in range(workload.WARMUP_ROUNDS):
            mx.eval(arms[arm](x, weight, scales, biases))
    names = list(arms)
    samples = {arm: [] for arm in names}
    for round_index in range(repeats):
        order = names if round_index % 2 == 0 else list(reversed(names))
        for arm in order:
            fn = arms[arm]
            _keep_warm()
            start = time.perf_counter()
            mx.eval(fn(x, weight, scales, biases))
            samples[arm].append(time.perf_counter() - start)
    return samples


def _stored_bytes(tensors: dict) -> int:
    """Bytes of weight+scales+biases read for one decode-shape pass."""
    total = 0
    for proj in workload.PROJECTIONS:
        weight, scales, biases = tensors[proj]
        total += (weight.shape[0] * weight.shape[1] * 4
                  + scales.shape[0] * scales.shape[1] * 2 * 2)
    return total


def _measure(variant: str, tensors: dict, repeats: int) -> dict:
    import statistics

    arms = {"candidate": VARIANTS[variant], "baseline": stock}
    if variant == "stock":  # an A/A twin: the noise floor of this measurement protocol
        arms["candidate"] = stock
    per_arm = {arm: [] for arm in arms}
    for proj in workload.PROJECTIONS:
        weight, scales, biases = tensors[proj]
        x = _inputs(weight.shape[1] * 8, workload.DECODE_ROWS, seed=11)
        samples = _timed_pair(arms, x, weight, scales, biases, repeats)
        for arm, values in samples.items():
            per_arm[arm].append(values)
    stored = _stored_bytes(tensors)
    # One 'token' is one pass through every frozen projection. Rounds are aligned
    # across arms, so the per-round token ratio is the drift-free estimator: it
    # compares two arms measured within the same round instead of two medians
    # measured across a run whose absolute level moves under thermal drift.
    token_ms = {
        arm: [sum(rounds[position][index] for position in range(len(workload.PROJECTIONS))) * 1e3
              for index in range(repeats)]
        for arm, rounds in per_arm.items()
    }
    result = {"repeats": repeats, "decode_rows": workload.DECODE_ROWS,
              "interleaved": True, "order_alternated": True}
    for arm in arms:
        projections = {
            proj: round(statistics.median(per_arm[arm][position]) * 1e3, 4)
            for position, proj in enumerate(workload.PROJECTIONS)
        }
        ms_per_token = statistics.median(token_ms[arm])
        result[arm] = {
            "projections": projections,
            "ms_per_token": round(ms_per_token, 4),
            "effective_gbps": round(stored / (ms_per_token / 1e3) / 1e9, 2),
        }
    ratios = [candidate / baseline for candidate, baseline in
              zip(token_ms["candidate"], token_ms["baseline"])]
    ratio_median = statistics.median(ratios)
    result["paired"] = {
        "round_ratios": [round(r, 4) for r in ratios],
        "ratio_median": round(ratio_median, 4),
        "delta_pct": round((ratio_median - 1) * 100, 3),
        "spread_pct": round((statistics.median([abs(r - ratio_median) for r in ratios]) / ratio_median) * 100, 3),
        "a_a": variant == "stock",
    }
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.rows < 1 or args.repeats < 1:
        print("GATE FAIL: --rows and --repeats must be positive", file=sys.stderr)
        return 2
    directory = workload.checkpoint_dir()
    print("=" * 72)
    print("enginetailor :: Muse Glimmer 1.5 dense affine-Q4 gs64 projection gate")
    print("=" * 72)
    print(json.dumps(
        {"mlx": mx.__version__, "default_device": str(mx.default_device()), "checkpoint": workload.checkpoint_pin(directory)},
        sort_keys=True,
    ))
    tensors = {proj: workload.load_projection(directory, proj) for proj in workload.PROJECTIONS}
    print(
        f"workload layer={workload.LAYER} projections={list(workload.PROJECTIONS)} "
        f"bits={workload.BITS} group_size={workload.GROUP_SIZE} "
        f"decode_rows={workload.DECODE_ROWS} correctness_rows={args.rows} "
        f"variant={args.candidate_variant}"
    )

    if args.negative_control:
        convicted = _correctness(VARIANTS[args.candidate_variant], tensors, args.rows, poison=True)
        if convicted:
            print("CONTROL PASS: the poisoned group association was convicted by every projection")
        else:
            print("CONTROL FAIL: the deliberately corrupted candidate escaped the bar")
        return 0 if convicted else 1

    correct = _correctness(VARIANTS[args.candidate_variant], tensors, args.rows, poison=False)
    if not correct:
        print("GATE FAIL")
        return 1
    correct_prefill = _correctness(VARIANTS[args.candidate_variant], tensors, workload.PREFILL_ROWS, poison=False)
    timing = _measure(args.candidate_variant, tensors, args.repeats)
    print("timing_json=" + json.dumps(timing, sort_keys=True))
    candidate_ms = timing["candidate"]["ms_per_token"]
    baseline_ms = timing["baseline"]["ms_per_token"]
    # The absolute level on this target drifts by more than 1.5x between runs
    # (measured 0.82 -> 0.90 -> 1.44 ms/token across sessions), so the headline
    # number is the paired per-round token ratio inside this single run.
    delta_pct = timing["paired"]["delta_pct"]
    print(
        f"timing_median_ms_per_token={candidate_ms:.6f} "
        f"baseline_ms_per_token={baseline_ms:.6f} "
        f"paired_delta_pct={delta_pct:.3f} "
        f"paired_round_spread_pct={timing['paired']['spread_pct']:.3f} "
        f"a_a={timing['paired']['a_a']} "
        f"effective_gbps={timing['candidate']['effective_gbps']} "
        f"warmup={workload.WARMUP_ROUNDS} repeats={args.repeats} "
        f"keep_warm={workload.KEEP_WARM_DIM}"
    )
    if correct_prefill:
        print(
            f"GATE PASS rel_l2_max={workload.GATE_REL_L2_MAX:.4g} "
            f"paired_delta_pct={delta_pct:.3f} "
            f"median_ms_per_token={candidate_ms:.6f}"
        )
        return 0
    print("GATE FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
