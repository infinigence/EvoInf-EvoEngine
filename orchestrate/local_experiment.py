"""Bounded Mac measurements using existing trusted gates, without source search.

This command never promotes source or labels a variant a WIN. A source-changing
optimization must still enter through the governed campaign lifecycle.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "targets/qwen3-06b-m4-bf16/experiment.json"
# An explicit BF16 ablation ladder, never the implicit quantized runtime default.
VARIANTS = ("public", "cached-norm-rope", "cached-norm-rope-gate-up", "cached-norm-rope-gate-up-compiled")
MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def load_config(path: Path) -> dict:
    data = json.loads(path.read_text())
    if set(data) != {"schema_version", "model", "revision", "hardware", "workloads",
                     "variants", "timeout_seconds"} or data["schema_version"] != 1:
        raise ValueError("invalid experiment schema")
    if (data["model"], data["revision"]) != (MODEL, REVISION):
        raise ValueError("this experiment supports only the pinned Qwen3-0.6B revision")
    hardware = data["hardware"]
    if set(hardware) != {"device_name", "memory_bytes"} or not isinstance(hardware["device_name"], str):
        raise ValueError("hardware must pin device_name and memory_bytes")
    if type(hardware["memory_bytes"]) is not int or hardware["memory_bytes"] <= 0:
        raise ValueError("memory_bytes must be positive")
    if not data["variants"] or data["variants"][0] != "public" or any(v not in VARIANTS for v in data["variants"]):
        raise ValueError("variants must start with public and use the BF16 ablations")
    if len(set(data["variants"])) != len(data["variants"]):
        raise ValueError("duplicate variants")
    if type(data["timeout_seconds"]) is not int or not 1 <= data["timeout_seconds"] <= 3600:
        raise ValueError("timeout_seconds must be in [1, 3600]")
    names = set()
    if not isinstance(data["workloads"], list) or not data["workloads"]:
        raise ValueError("at least one workload is required")
    for w in data["workloads"]:
        if set(w) != {"name", "prompt_tokens", "steps", "max_context"}:
            raise ValueError("invalid workload fields")
        if not isinstance(w["name"], str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", w["name"]) or w["name"] in names:
            raise ValueError("workload names must be unique safe slugs")
        names.add(w["name"])
        if any(type(w[k]) is not int for k in ("prompt_tokens", "steps", "max_context")):
            raise ValueError("workload sizes must be integers")
        if w["steps"] < 128 or w["prompt_tokens"] < 64:
            raise ValueError("use at least 128 teacher-forced steps and 64 prompt tokens")
        if w["max_context"] < w["prompt_tokens"] + w["steps"] or w["max_context"] > 2048:
            raise ValueError("context must cover input + output and stay within 2048 for this first target")
    return data


def inventory() -> list[dict]:
    caches = {Path.home() / "Downloads/huggingface/hub",
              Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"))}
    found = []
    for path in sorted({p.resolve() for cache in caches for p in cache.glob("models--*/snapshots/*")}):
        weights = sorted(p for p in path.glob("*.safetensors") if p.is_file())
        found.append({"repository": path.parent.parent.name[8:].replace("--", "/"),
                      "revision": path.name, "path": str(path),
                      "weight_bytes": sum(p.stat().st_size for p in weights),
                      "has_weight_files": bool(weights),
                      "has_tokenizer_json": (path / "tokenizer.json").is_file()})
    return found


def preflight(config: dict) -> dict:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("this target requires an Apple Silicon Mac")
    import torch
    import mlx.core as mx
    if not torch.backends.mps.is_available() or not mx.metal.is_available():
        raise ValueError("PyTorch MPS and MLX Metal are required")
    observed = {"device_name": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))}
    if any(observed[k] != v
           for k, v in config["hardware"].items()):
        raise ValueError(f"hardware mismatch: expected {config['hardware']}, observed {observed}")
    pins = ROOT / "environments/requirements-mac.lock"
    for line in pins.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, expected = line.split("==")
        if metadata.version(name) != expected:
            raise ValueError(f"dependency mismatch: {name} requires {expected}")
    return {"hardware": observed, "python": sys.version, "platform": platform.platform(),
            "mlx_device": mx.device_info(),
            "packages": dict(sorted((d.metadata["Name"], d.version) for d in metadata.distributions())),
            "sdkroot": os.environ.get("SDKROOT"),
            "requirements_sha256": hashlib.sha256(pins.read_bytes()).hexdigest()}


def resolve_model(config: dict, snapshot: Path | None = None):
    from enginetailor.models.mlx.snapshot import resolve_snapshot
    suffix = Path("models--" + config["model"].replace("/", "--")) / "snapshots" / config["revision"]
    roots = [Path.home() / "Downloads/huggingface/hub", Path.home() / ".cache/huggingface/hub"]
    if os.environ.get("HF_HUB_CACHE"):
        roots.insert(0, Path(os.environ["HF_HUB_CACHE"]))
    if snapshot is None and os.environ.get("ENGINETAILOR_MODEL_DIR"):
        snapshot = Path(os.environ["ENGINETAILOR_MODEL_DIR"])
    candidates = [snapshot.expanduser()] if snapshot else [root / suffix for root in roots]
    complete = [p.resolve() for p in candidates if (p / "tokenizer.json").is_file() and any(p.glob("model*.safetensors"))]
    if not complete:
        raise ValueError("no complete local Qwen3 snapshot; pass --snapshot (this command never downloads weights)")
    previous = os.environ.get("ENGINETAILOR_MODEL_DIR")
    try:
        os.environ["ENGINETAILOR_MODEL_DIR"] = str(complete[0])
        return resolve_snapshot(config["model"], config["revision"]).path
    finally:
        if previous is None:
            os.environ.pop("ENGINETAILOR_MODEL_DIR", None)
        else:
            os.environ["ENGINETAILOR_MODEL_DIR"] = previous


@contextmanager
def metal_lock():
    # A single per-user lock across checkouts. flock(2) is built into macOS;
    # no dependency on the Linux flock executable for bounded measurements.
    import fcntl
    path = Path.home() / ".cache/enginetailor/metal-measure.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another EngineTailor local experiment holds the Metal lock") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def gate_command(config: dict, workload: dict, variant: str, *, negative=False) -> list[str]:
    argv = [sys.executable, "-m", "enginetailor.models.mlx.gate", "--model", config["model"],
            "--revision", config["revision"], "--candidate-variant", variant]
    for key in ("prompt_tokens", "steps", "max_context"):
        argv += ["--" + key.replace("_", "-"), str(workload[key])]
    return argv + (["--negative-control"] if negative else [])


def run_command(argv: list[str], log: Path, env: dict, timeout: int) -> tuple[int, str]:
    print(f"Running {log.stem}; log: {log}", flush=True)
    with log.open("w") as stream:
        stream.write(json.dumps({"command": argv}) + "\n")
        stream.flush()
        try:
            process = subprocess.run(argv, cwd=ROOT, env=env, stdout=stream,
                                     stderr=subprocess.STDOUT, timeout=timeout)
            code = process.returncode
        except subprocess.TimeoutExpired:
            stream.write("\nEXPERIMENT TIMEOUT\n")
            code = 124
    return code, log.read_text()


def parse_gate(text: str, returncode: int) -> dict:
    terminal = re.findall(r"^GATE (PASS[^\n]*|FAIL[^\n]*)$", text, re.M)
    samples_line = re.findall(r"^timing_samples_ms_per_token=(\[.*\])$", text, re.M)
    result = {"status": "failed", "returncode": returncode,
              "stages": re.findall(r"^stage=.*$", text, re.M)}
    observed = re.search(r"^stage=teacher_forced agree=(\d+) total=(\d+)\b", text, re.M)
    if observed:
        result["top1"] = f"{observed[1]}/{observed[2]}"
    if returncode or len(terminal) != 1 or not terminal[0].startswith("PASS") or len(samples_line) != 1:
        return result
    samples = json.loads(samples_line[0])
    if len(samples) != 5 or any(not isinstance(x, (float, int)) or not math.isfinite(x) or x <= 0 for x in samples):
        return result
    top1 = re.search(r"top1=(\d+)/(\d+)", terminal[0])
    if not top1 or int(top1[2]) < 128 or int(top1[1]) / int(top1[2]) < .98:
        return result
    return {**result, "status": "passed", "top1": top1[0][5:], "samples_ms_per_token": samples,
            "median_ms_per_token": statistics.median(samples),
            "measurements": [json.loads(x) for x in re.findall(r"^MEASUREMENT_JSON (.*)$", text, re.M)]}


def write_report(output: Path, report: dict) -> None:
    temporary = output / "summary.tmp"
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(output / "summary.json")
    lines = ["# EngineTailor local experiment", "", f"Status: {report['status']}", "",
             "B=1, BF16, deterministic /no_think prompts, fixed 128+ output tokens.",
             "Metric: synchronized decode ms/token; prefill excluded, 2 warmups, median of 5.",
             "These are sequential measurements, not a paired speedup or campaign promotion.", "",
             "| Workload | Variant | Gate | Top-1 | Median ms/token |",
             "|---|---|---|---|---|"]
    for row in report.get("results", []):
        lines.append(f"| {row['workload']} | {row['variant']} | {row['status']} | {row.get('top1', '—')} | {row.get('median_ms_per_token', '—')} |")
    if report.get("error"):
        lines += ["", "Failure: " + report["error"]]
    (output / "RESULT.md").write_text("\n".join(lines) + "\n")


def run(config: dict, output: Path, *, ablations: bool, snapshot: Path | None = None) -> int:
    # Exclusive directory creation prevents accidental mixing/overwriting runs.
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema": "enginetailor.local_experiment.v1", "status": "running",
              "created_at": datetime.now(timezone.utc).isoformat(), "config": config,
              "ablations": ablations, "results": []}
    write_report(output, report)
    try:
        with metal_lock():
            report["environment"] = preflight(config)
            report["source_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=normal"], cwd=ROOT, text=True).strip():
                raise ValueError("commit source/config changes before a reproducible measurement")
            snapshot = str(resolve_model(config, snapshot))
            env = {k: v for k, v in os.environ.items() if not k.startswith(("ENGINETAILOR_", "PYTHONPATH", "PYTORCH_", "MLX_"))}
            env.update(ENGINETAILOR_MODEL_DIR=snapshot, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
            # Validate the same snapshot contract consumed by every child gate.
            from enginetailor.snapshot import snapshot_manifest
            digest, rows = snapshot_manifest(Path(snapshot))
            files = {name: content_hash for name, _size, content_hash in rows}
            manifest = output / "snapshot-sha256.json"
            manifest.write_text(json.dumps(files, indent=2) + "\n")
            report["snapshot"] = {"path": snapshot, "manifest_sha256": digest, "files": files}
            write_report(output, report)
            code, text = run_command([sys.executable, "-m", "enginetailor.smoke"], output / "smoke.log", env, config["timeout_seconds"])
            if code or "SMOKE PASS" not in text:
                raise ValueError("CPU smoke failed; see smoke.log")
            # Each gate loads oracle and candidate sequentially to bound memory.
            for workload in config["workloads"]:
                log = output / f"{workload['name']}-negative.log"
                code, text = run_command(gate_command(config, workload, "public", negative=True), log, env, config["timeout_seconds"])
                if code or not re.search(r"^CONTROL PASS:", text, re.M):
                    raise ValueError(f"negative control failed: {log.name}")
                for variant in config["variants"] if ablations else ["public"]:
                    log = output / f"{workload['name']}-{variant}.log"
                    code, text = run_command(gate_command(config, workload, variant), log, env, config["timeout_seconds"])
                    row = {"workload": workload["name"], "variant": variant,
                           "log": log.name, **parse_gate(text, code)}
                    report["results"].append(row)
                    write_report(output, report)
                    print(f"{workload['name']}/{variant}: {row['status']}", flush=True)
                    if variant == "public" and row["status"] != "passed":
                        if ablations:
                            report["results"].extend({"workload": workload["name"], "variant": v,
                                "status": "skipped", "reason": "baseline gate failed"} for v in config["variants"][1:])
                        # Other workload contracts remain independently testable.
                        write_report(output, report)
                        break
            report["status"] = "passed" if all(r["status"] == "passed" for r in report["results"]) else "failed"
    except (Exception, KeyboardInterrupt) as exc:
        report["status"] = "failed"
        report["error"] = str(exc) or "interrupted"
    finally:
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_report(output, report)
    print(f"Experiment {report['status']}: {output / 'RESULT.md'}")
    return 0 if report["status"] == "passed" else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inventory", "check", "run", "qa"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ablations", action="store_true")
    parser.add_argument("--snapshot", type=Path, help="existing pinned HF snapshot directory; strictly offline")
    args = parser.parse_args(argv)
    if args.action == "qa":
        if args.ablations or args.config != DEFAULT_CONFIG:
            parser.error("qa uses its fixed question suite and explicit comparison backends")
        from orchestrate.local_qa import run as run_qa
        output = args.output or ROOT / "tmp/qa" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        return run_qa(output.resolve(), args.snapshot)
    if args.action == "inventory":
        print(json.dumps(inventory(), indent=2))
        return 0
    config = load_config(args.config)
    if args.action == "check":
        print(json.dumps(preflight(config), indent=2))
        print(json.dumps(inventory(), indent=2))
        verified = resolve_model(config, args.snapshot)
        print(f"PREFLIGHT PASS snapshot={verified}")
        return 0
    output = args.output or ROOT / "tmp/experiments" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    return run(config, output.resolve(), ablations=args.ablations, snapshot=args.snapshot)


if __name__ == "__main__":
    raise SystemExit(main())
