"""Offline real-question inspection for the fixed Qwen3/M4 target.

Semantic review is explicit and separate from the immutable numerical gate.
Each backend runs in a bounded process; no runtime source or oracle is changed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unicodedata

from enginetailor.models.qwen3.reference_generation import reference_answer
from orchestrate.local_experiment import (
    ROOT, DEFAULT_CONFIG, load_config, metal_lock, preflight, resolve_model, run_command,
)

SUITE = ROOT / "targets/qwen3-06b-m4-bf16/harry-potter-qa.json"
BACKENDS = ("reference-mps", "public-baseline", "public", "cached-norm-rope-gate-up-compiled")


def output_record(tokenizer, tokens, eos_ids):
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    return {"text": text, "raw_text": tokenizer.decode(tokens, skip_special_tokens=False),
            "token_ids": tokens, "generated_tokens": len(tokens),
            "finish_reason": "eos" if tokens and tokens[-1] in eos_ids else "length",
            "replacement_characters": text.count("\ufffd"),
            "unexpected_controls": sum(unicodedata.category(c) == "Cc" and c not in "\n\r\t" for c in text),
            "semantic_review": "pending"}


def worker(backend: str, output: Path):
    from enginetailor.models.mlx.runner import (
        MlxRunner, build_no_think_chat_ids, greedy_tokens, load_tokenizer,
        resolve_snapshot, teacher_forced_predictions,
    )
    config = load_config(DEFAULT_CONFIG)
    suite = json.loads((output / "suite.json").read_text())
    snapshot = resolve_snapshot(config["model"], config["revision"])
    tokenizer = load_tokenizer(snapshot)
    eos = json.loads((snapshot.path / "generation_config.json").read_text())["eos_token_id"]
    eos = set(eos if isinstance(eos, list) else [eos])
    runner = None
    if backend == "reference-mps":
        import torch
        from enginetailor.models.qwen3.loader import load_qwen3
        from enginetailor.models.qwen3.model import Qwen3
        cfg, weights = load_qwen3(str(snapshot.path), device="mps", dtype=torch.bfloat16)
        model = Qwen3(cfg, weights, "mps")
    else:
        refs = {r["id"]: r for r in map(json.loads, (output / "reference-mps.jsonl").read_text().splitlines())}
        runner = MlxRunner(snapshot, variant=backend)
    try:
        with (output / f"{backend}.jsonl").open("x") as stream:
            for case in suite["cases"]:
                prompt = build_no_think_chat_ids(tokenizer, case["question"])
                if len(prompt) + suite["max_new_tokens"] > suite["max_context"]:
                    raise ValueError("question exceeds fixed context budget")
                if runner is None:
                    tokens = reference_answer(model, prompt, suite["max_new_tokens"], suite["max_context"], eos)
                    comparison = None
                else:
                    tokens = greedy_tokens(runner.new_session, prompt, suite["max_new_tokens"], eos)
                    reference = refs[case["id"]]
                    if prompt != reference["prompt_token_ids"]:
                        raise ValueError("reference/candidate prompt mismatch")
                    teacher = teacher_forced_predictions(runner.new_session, prompt, reference["token_ids"])
                    comparison = {"agree": sum(a == b for a, b in zip(teacher, reference["token_ids"])),
                                  "total": len(teacher), "prediction_token_ids": teacher}
                row = {"id": case["id"], "backend": backend, "prompt_token_ids": prompt,
                       "teacher_forced": comparison, **output_record(tokenizer, tokens, eos)}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                print(f"{backend}/{case['id']}: {row['finish_reason']} {row['text']}", flush=True)
    finally:
        if runner is not None:
            runner.close()


def write_report(output, report):
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    lines = ["# Harry Potter real-question inspection", "", f"Execution: {report['status']}", "",
             "Semantic review: pending. Successful execution and character checks do not establish factual correctness.",
             "Greedy non-thinking generation; stop at checkpoint EOS or 160 new tokens. No output padding.",
             "Teacher-forced counts are diagnostics on these short answers, not the acceptance gate.", ""]
    for case in report["suite"]["cases"]:
        lines += [f"## {case['id']}", "", case["question"], "", "Rubric: " + case["rubric"], ""]
        for row in report.get("answers", []):
            if row["id"] == case["id"]:
                lines += [f"### {row['backend']}", "", row["text"], "",
                          f"Stop: {row['finish_reason']}; tokens: {row['generated_tokens']}; replacement characters: {row['replacement_characters']}; unexpected controls: {row['unexpected_controls']}.", ""]
                if row["teacher_forced"]:
                    c = row["teacher_forced"]
                    lines += [f"Teacher-forced agreement: {c['agree']}/{c['total']}.", ""]
    if report.get("error"):
        lines += ["Error: " + report["error"]]
    (output / "ANSWERS.md").write_text("\n".join(lines) + "\n")


def run(output: Path, snapshot: Path | None = None) -> int:
    output.mkdir(parents=True, exist_ok=False)
    suite_bytes = SUITE.read_bytes()
    (output / "suite.json").write_bytes(suite_bytes)
    report = {"schema": "enginetailor.local_qa.v1", "status": "running",
              "created_at": datetime.now(timezone.utc).isoformat(), "suite": json.loads(suite_bytes),
              "suite_sha256": hashlib.sha256(suite_bytes).hexdigest(), "answers": [],
              "generation": {"sampling": "greedy", "thinking": False, "stop": "checkpoint EOS or token budget"},
              "backends": BACKENDS, "semantic_review": "pending"}
    write_report(output, report)
    try:
        with metal_lock():
            config = load_config(DEFAULT_CONFIG)
            report["environment"] = preflight(config)
            report["source_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=normal"], cwd=ROOT, text=True).strip():
                raise ValueError("commit source and question rubric before collecting answers")
            snapshot = resolve_model(config, snapshot)
            from enginetailor.snapshot import snapshot_manifest
            digest, rows = snapshot_manifest(snapshot)
            report["snapshot"] = {"path": str(snapshot), "model": config["model"], "revision": config["revision"],
                                  "manifest_sha256": digest, "files": rows}
            env = {k: v for k, v in os.environ.items() if not k.startswith(("ENGINETAILOR_", "PYTHONPATH", "PYTORCH_", "MLX_"))}
            env.update(ENGINETAILOR_MODEL_DIR=str(snapshot), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
            for backend in BACKENDS:
                code, _ = run_command([sys.executable, "-m", "orchestrate.local_qa", "--worker", backend,
                                       "--output", str(output)], output / f"{backend}.log", env, 600)
                raw = output / f"{backend}.jsonl"
                answers = [json.loads(x) for x in raw.read_text().splitlines()] if raw.exists() else []
                report["answers"].extend(answers)
                write_report(output, report)
                if code or [r["id"] for r in answers] != [c["id"] for c in report["suite"]["cases"]]:
                    raise ValueError(f"{backend} failed or incomplete; see log and partial answers")
            report["status"] = "completed"
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="failed", error=str(exc) or "interrupted")
    finally:
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_report(output, report)
    print(f"QA {report['status']}; semantic review pending: {output / 'ANSWERS.md'}")
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=BACKENDS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    worker(args.worker, args.output)
