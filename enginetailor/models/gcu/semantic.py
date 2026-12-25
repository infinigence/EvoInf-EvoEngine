"""Semantic comparison runtime plugin for the Enflame GCU family.

Pure standard library at import time; heavy torch / torch_gcu imports stay
inside the isolated worker invocation so discovery and CPU smoke tests pass
without vendor SDKs installed.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unicodedata


def semantic_runtime(sc):
    """Build the GCU ``SemanticRuntimeSpec`` bound to the caller's semantic_compare module."""

    def _gcu_worker(args, source: Path) -> None:
        from enginetailor.models.gcu import runner as gcu_runner
        from enginetailor.models.gcu.snapshot import require_bf16, resolve_snapshot
        from enginetailor.models.gcu.variants import apply_variant

        if not Path(gcu_runner.__file__).resolve().is_relative_to(source):
            raise ValueError("GCU semantic worker import escaped the selected source checkout")
        apply_variant(args.variant)
        if not gcu_runner.available("gcu"):
            raise ValueError("GCU semantic collection requires torch.gcu to be available")

        expected = json.loads((args.output / "request.json").read_text())
        inputs = json.loads((args.output / "inputs.json").read_text())
        if sc.clean_commit(source) != expected[args.worker + "_commit"]:
            raise ValueError("worker source commit moved")

        root = Path(expected["snapshot"]["path"])
        snap_info = sc.snapshot_identity(root)
        if snap_info != expected["snapshot"]:
            raise ValueError("worker checkpoint contents differ from pinned request")

        snapshot = resolve_snapshot(str(root))
        require_bf16(snapshot)
        model, _ = gcu_runner.load_session(snapshot, "gcu")
        tokenizer = sc.evidence_tokenizer(root)
        generation = inputs.get("generation", sc.GENERATION)
        max_new_tokens = int(generation.get("max_new_tokens", 160))
        max_context = int(generation.get("max_context", 2048))
        eos_ids = set(inputs["eos_token_ids"])

        result = {
            "schema": sc.SCHEMA,
            "role": args.worker,
            "source_commit": sc.clean_commit(source),
            "variant": args.variant,
            "snapshot_sha256": snap_info["manifest_sha256"],
            "inputs_sha256": sc.sha256(args.output / "inputs.json"),
            "answers": [],
        }
        for case in inputs["cases"]:
            cache = gcu_runner.new_cache(model, max_context, "gcu")
            logits = gcu_runner._prefill(model, cache, case["prompt_token_ids"], "gcu")
            token = gcu_runner.greedy_step(logits)
            tokens = [token]
            for _ in range(max_new_tokens - 1):
                if token in eos_ids:
                    break
                logits = gcu_runner._step(model, cache, token, "gcu")
                token = gcu_runner.greedy_step(logits)
                tokens.append(token)
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            row = {
                **case,
                "text": text,
                "raw_text": tokenizer.decode(tokens, skip_special_tokens=False),
                "token_ids": tokens,
                "generated_tokens": len(tokens),
                "finish_reason": "eos" if tokens[-1] in eos_ids else "length",
                "replacement_characters": text.count("\ufffd"),
                "unexpected_controls": sum(
                    unicodedata.category(c) == "Cc" and c not in "\n\r\t" for c in text
                ),
            }
            result["answers"].append(row)
            sc.save_json(args.output / f"{args.worker}.json", result)
            print(f"{args.worker}/{case['id']}: {row['finish_reason']} {text}", flush=True)
        if sc.clean_commit(source) != result["source_commit"]:
            raise ValueError("worker source changed during generation")

    return sc.SemanticRuntimeSpec(
        name="gcu",
        requires_suite=True,
        require_admitted_env=lambda: {"runtime": "gcu", "python": sys.version.split()[0]},
        run_worker=_gcu_worker,
    )
