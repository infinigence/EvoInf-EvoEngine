from __future__ import annotations

import argparse
import json
import sys

from enginetailor.models.gcu.contracts import GcuWorkload
from enginetailor.models.gcu.snapshot import resolve_snapshot
from enginetailor.models.gcu.variants import DEFAULT_GCU_VARIANT, apply_variant


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="torch_gcu decode benchmark")
    parser.add_argument("--variant", default=DEFAULT_GCU_VARIANT)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--steps", type=int, default=GcuWorkload().steps)
    parser.add_argument("--max-context", type=int, default=GcuWorkload().max_context)
    parser.add_argument("--warmup", type=int, default=GcuWorkload().warmup)
    parser.add_argument("--repeats", type=int, default=GcuWorkload().repeats)
    parser.add_argument("--out", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    variant = apply_variant(args.variant)
    from enginetailor.models.gcu import runner
    workload = GcuWorkload(
        steps=args.steps,
        max_context=args.max_context,
        warmup=args.warmup,
        repeats=args.repeats,
    ).validate()
    snapshot = resolve_snapshot(args.model_dir)

    print(f"variant={variant.name} model_dir={snapshot.path}")
    for key, value in variant.env.items():
        print(f"  variant-env {key}={value}")
    for line in runner.environment_manifest("gcu"):
        print(f"  {line}")

    if not runner.available("gcu"):
        print("precondition failed: torch.gcu is not available")
        sys.exit(2)

    model, tok = runner.load_session(snapshot, "gcu")
    prompt_ids = list(tok.encode("Explain how a KV cache speeds up LLM decoding.").ids)
    result = runner.benchmark_decode(
        model,
        prompt_ids,
        workload.steps,
        workload.warmup,
        workload.repeats,
        workload.max_context,
    )
    payload = {
        "variant": variant.name,
        "model_dir": str(snapshot.path),
        "revision": snapshot.revision,
        "steps": workload.steps,
        "median_ms_per_token": result.median_ms_per_token,
        "samples_ms_per_token": list(result.samples_ms_per_token),
        "warmup": result.warmup,
        "tokens_per_second": 1000.0 / result.median_ms_per_token,
    }
    text = "BENCHMARK_JSON " + json.dumps(payload, sort_keys=True)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
