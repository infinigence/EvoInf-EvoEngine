from __future__ import annotations

import argparse
import json
from pathlib import Path

from enginetailor.models.gcu.contracts import DEFAULT_MODEL
from enginetailor.models.gcu.snapshot import require_bf16, resolve_snapshot
from enginetailor.models.gcu.variants import DEFAULT_GCU_VARIANT, apply_variant

FAMILY_DIR = Path(__file__).resolve().parent
REQUIRED_FILES = ("family.py", "contracts.py", "snapshot.py", "runtime.py",
                  "runner.py", "variants.py", "gate.py", "bench.py")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GCU delivery check")
    parser.add_argument("--variant", default=DEFAULT_GCU_VARIANT)
    parser.add_argument("--model-dir", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    variant = apply_variant(args.variant)
    snapshot = resolve_snapshot(args.model_dir)
    require_bf16(snapshot)
    missing = [name for name in REQUIRED_FILES if not (FAMILY_DIR / name).is_file()]
    report = {
        "family": "gcu",
        "model": DEFAULT_MODEL,
        "model_dir": str(snapshot.path),
        "revision": snapshot.revision,
        "variant": variant.name,
        "missing_files": missing,
    }
    print("CHECK_JSON " + json.dumps(report, sort_keys=True))
    if missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
