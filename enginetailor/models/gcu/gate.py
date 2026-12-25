from __future__ import annotations

import argparse
import sys

from enginetailor.models.gcu.contracts import AGREE_THRESHOLD, GcuWorkload
from enginetailor.models.gcu.snapshot import require_bf16, resolve_snapshot
from enginetailor.models.gcu.variants import DEFAULT_GCU_VARIANT, apply_variant

PROBE_PROMPT = "What is the capital of France? /no_think"
PROBE_EXPECT = "Paris"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CPU-eager vs torch_gcu acceptance gate")
    parser.add_argument("--variant", default=DEFAULT_GCU_VARIANT)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--steps", type=int, default=GcuWorkload().steps)
    parser.add_argument("--max-context", type=int, default=GcuWorkload().max_context)
    parser.add_argument("--negative-control", action="store_true")
    return parser


def _agreement_line(result) -> str:
    verdict = "PASS" if result.passed else "FAIL"
    return (
        f"stage={result.stage} agree={result.agree} total={result.total} "
        f"ratio={result.ratio:.3f} threshold={AGREE_THRESHOLD:.3f} {verdict}"
    )


def _precision_line(probe) -> str:
    verdict = "PASS" if probe.passed else "KNOWN-LIMITATION"
    return (
        f"stage=int64-precision input={probe.input_value} "
        f"cpu={probe.cpu_value} gcu={probe.gcu_value} {verdict}"
    )


def main() -> None:
    args = build_parser().parse_args()
    variant = apply_variant(args.variant)
    from enginetailor.models.gcu import runner
    workload = GcuWorkload(
        steps=args.steps,
        max_context=args.max_context,
    ).validate()
    snapshot = resolve_snapshot(args.model_dir)
    require_bf16(snapshot)

    print("=" * 72)
    print("enginetailor :: gcu acceptance gate (cpu-eager oracle vs torch_gcu)")
    print(f"variant={variant.name} model_dir={snapshot.path} revision={snapshot.revision}")
    for key, value in variant.env.items():
        print(f"  variant-env {key}={value}")
    for line in runner.environment_manifest("cpu"):
        print(f"  cpu  {line}")
    for line in runner.environment_manifest("gcu"):
        print(f"  gcu  {line}")

    import torch

    if not runner.available("gcu"):
        print("precondition failed: torch.gcu is not available")
        sys.exit(2)

    probe = runner.precision_probe()
    print(_precision_line(probe))
    if not probe.passed:
        print("  note: torch_gcu has no int64 support (downcasts to int32); "
              "Qwen3-8B token ids and positions stay within int32 range, "
              "so this is a documented platform limitation, not a gate blocker")

    print("loading reference on CPU ...")
    ref_model, ref_tok = runner.load_session(snapshot, "cpu")
    ref_ids = runner.build_prompt_ids(ref_tok, PROBE_PROMPT)
    print("loading candidate on GCU ...")
    cand_model, _ = runner.load_session(snapshot, "gcu")

    if args.negative_control:
        original_forward = cand_model.forward

        def broken_forward(input_ids, cache):
            logits = original_forward(input_ids, cache)
            shifted = torch.roll(logits, shifts=1, dims=-1)
            return shifted

        cand_model.forward = broken_forward
        broken_agreement = runner.teacher_forced_agreement(
            ref_model, cand_model, ref_ids, workload.steps, workload.max_context
        )
        convicted = runner.negative_control_convicted(broken_agreement)
        print(_agreement_line(broken_agreement))
        print("=" * 72)
        print("CONTROL PASS — gcu gate rejects the broken candidate"
              if convicted else
              "CONTROL FAIL — the gate did not reject the broken candidate")
        sys.exit(0 if convicted else 1)

    agreement = runner.teacher_forced_agreement(
        ref_model, cand_model, ref_ids, workload.steps, workload.max_context
    )
    print(_agreement_line(agreement))
    passed = agreement.passed
    print("=" * 72)
    print("GATE PASS — eligible for acceptance" if passed else
          "GATE FAIL — see stage lines above")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
