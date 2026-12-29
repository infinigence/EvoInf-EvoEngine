"""Collect and validate reviewed before/after answers for the fixed Mac target.

The numeric target gate remains the acceptance authority. This extra receipt
records whether an agent found a semantic regression relative to frozen source;
it never grades the original model's factual accuracy as an optimization error.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Callable
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
SUITE = ROOT / "targets/qwen3-06b-m4-bf16/optimization-qa.json"
MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
SCHEMA = "enginetailor.semantic_compare.v1"
POLICY = (
    "Compare each complete original answer with its candidate answer. Accept "
    "equivalent wording and translation. An existing factual error in the "
    "original is not an optimization regression. Reject a newly introduced "
    "wrong claim, contradiction, lost required answer, unreadability, or "
    "truncation that damages an answer. Keyword overlap is not semantic review. "
    "Use uncertain when the change cannot be judged. The numerical gate is "
    "separate and remains mandatory."
)
GENERATION = {"sampling": "greedy", "thinking": False, "max_new_tokens": 160,
              "max_context": 2048, "stop": "checkpoint EOS or token budget"}
RUNTIME = "mlx"


@dataclass(frozen=True)
class SemanticRuntimeSpec:
    """Declarative runtime adapter for ``orchestrate/semantic_compare.py``."""

    name: str
    model: str = ""
    revision: str = ""
    requires_suite: bool = True
    require_admitted_env: Callable[[], dict] | None = None
    resolve_snapshot_path: Callable[[Path | None], Path] | None = None
    inspect_snapshot: Callable[[Path], dict] | None = None
    run_worker: Callable[[argparse.Namespace, Path], None] | None = None


_REGISTERED_RUNTIMES: dict[str, SemanticRuntimeSpec] = {
    "mlx": SemanticRuntimeSpec(
        name="mlx",
        model="Qwen/Qwen3-0.6B",
        revision="c1899de289a04d12100db370d81485cdf75e47ca",
        requires_suite=False,
    ),
    "mlx-m4": SemanticRuntimeSpec(
        name="mlx-m4",
        model="Qwen/Qwen3-0.6B",
        revision=REVISION,
        requires_suite=False,
    ),
    "qwen3-cuda": SemanticRuntimeSpec(
        name="qwen3-cuda",
        model="Qwen/Qwen3-4B",
        revision="1cfa9a7208912126459214e8b04321603b3df60c",
        requires_suite=True,
    ),
}
_RUNTIME_NAME_RE = re.compile(r"[a-z][a-z0-9_-]*")


def register_semantic_runtime(spec: SemanticRuntimeSpec) -> None:
    """Register a semantic comparison runtime adapter."""
    if not isinstance(spec, SemanticRuntimeSpec) or not _RUNTIME_NAME_RE.fullmatch(spec.name):
        raise ValueError("invalid semantic runtime spec")
    _REGISTERED_RUNTIMES[spec.name] = spec


def resolve_semantic_runtime(runtime: str) -> SemanticRuntimeSpec:
    """Resolve a built-in, registered, or family-provided semantic runtime."""
    if runtime in _REGISTERED_RUNTIMES:
        return _REGISTERED_RUNTIMES[runtime]
    if re.fullmatch(r"[a-z][a-z0-9_]*", runtime):
        plugin_path = ROOT / "enginetailor" / "models" / runtime / "semantic.py"
        if plugin_path.is_file():
            trusted_imports()
            module = importlib.import_module(f"enginetailor.models.{runtime}.semantic")
            factory = getattr(module, "semantic_runtime", None)
            if callable(factory):
                caller = sys.modules.get(__name__) or SimpleNamespace(**globals())
                spec = factory(caller)
            else:
                spec = getattr(module, "SEMANTIC_RUNTIME", None)
            if isinstance(spec, SemanticRuntimeSpec) and spec.name == runtime:
                _REGISTERED_RUNTIMES[runtime] = spec
                return spec
            raise ValueError(
                f"enginetailor.models.{runtime}.semantic must export "
                f"semantic_runtime(sc) or SEMANTIC_RUNTIME named {runtime!r}"
            )
    raise ValueError("unsupported semantic runtime")


def configure_target(runtime: str, suite: Path | None):
    """Select one supported execution adapter and an experiment-owned corpus."""
    global RUNTIME, SUITE, MODEL, REVISION, GENERATION
    spec = resolve_semantic_runtime(runtime)
    if spec.requires_suite and suite is None:
        raise ValueError("semantic review requires an experiment-specific suite")
    RUNTIME = runtime
    if suite is not None:
        SUITE = suite.expanduser().resolve(strict=True)
    GENERATION = {"sampling": "greedy", "thinking": False, "max_new_tokens": 160,
                  "max_context": 2048, "stop": "checkpoint EOS or token budget"}
    if spec.model and spec.revision:
        MODEL = spec.model
        REVISION = spec.revision
    elif suite is not None:
        suite_data = json.loads(SUITE.read_text())
        MODEL = str(suite_data.get("model") or spec.model)
        REVISION = str(suite_data.get("revision") or spec.revision)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()


def save_json(path: Path, value):
    path.write_bytes(json_bytes(value))


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def commit_pin(repo: Path, value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("baseline must be one exact full lowercase commit SHA")
    if git(repo, "rev-parse", value + "^{commit}") != value:
        raise ValueError("baseline is not the pinned commit")
    return value


def baseline_pin(candidate: Path, requested: str | None) -> str:
    value = requested or os.environ.get("ENGINETAILOR_SEMANTIC_BASELINE")
    if not value:
        value = (candidate / ".task-base").read_text().strip()
    return commit_pin(candidate, value)


def clean_commit(repo: Path) -> str:
    if git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("candidate must have clean committed tracked files")
    # TASK/RESULT and untracked runs are normal worker artifacts. An untracked
    # importable runtime file cannot be bound to the recorded source commit.
    unknown = git(repo, "ls-files", "--others", "--", "enginetailor")
    if any(Path(name).suffix in {".py", ".so", ".dylib"} for name in unknown.splitlines()):
        raise ValueError("commit untracked runtime source before collecting evidence")
    return git(repo, "rev-parse", "HEAD")


@contextmanager
def baseline_worktree(repo: Path, commit: str):
    """Only remove the detached checkout created by this invocation."""
    tmp = Path(tempfile.mkdtemp(prefix="enginetailor-semantic-"))
    path = tmp / "original"
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "--detach", str(path), commit],
                   check=True, stdout=subprocess.DEVNULL)
    try:
        yield path
    finally:
        # No force and no auto-deleting temporary-directory context: unexpected
        # worker changes must survive a failed safe cleanup for inspection.
        subprocess.run(["git", "-C", str(repo), "worktree", "remove", str(path)], check=True)
        tmp.rmdir()


def read_suite(path: Path | None = None):
    data = json.loads((path or SUITE).read_bytes())
    cases = data.get("cases")
    if (data.get("schema_version") != 1 or data.get("max_new_tokens") != 160
            or data.get("max_context") != 2048 or not isinstance(cases, list) or not cases):
        raise ValueError("suite must retain the fixed 160-token/2048-context workload")
    ids = [case["id"] for case in cases]
    if len(set(ids)) != len(ids) or any(not c.get("question") or not c.get("rubric") for c in cases):
        raise ValueError("suite requires unique ids, complete questions, and rubrics")
    return data


def trusted_imports():
    # Absolute script execution is used by verify.sh, so the repo root is not
    # otherwise on sys.path. Workers deliberately import the source in cwd.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


def snapshot_identity(path: Path):
    trusted_imports()
    from enginetailor.snapshot import snapshot_manifest
    if not path.expanduser().is_dir():
        raise ValueError("snapshot must already exist locally; downloads are forbidden")
    spec = resolve_semantic_runtime(RUNTIME)
    if spec.inspect_snapshot is not None:
        return spec.inspect_snapshot(path)
    if RUNTIME == "qwen3-cuda":
        root = path.expanduser().resolve()
        config = json.loads((root / "config.json").read_text())
        if (config.get("model_type"), config.get("hidden_size"), config.get("num_hidden_layers")) != ("qwen3", 2560, 36):
            raise ValueError("CUDA semantic target requires the pinned Qwen3-4B geometry")
        digest, rows = snapshot_manifest(root)
        return {"path": str(root), "model": MODEL, "revision": REVISION,
                "manifest_sha256": digest, "files": [list(row) for row in rows]}
    if RUNTIME not in {"mlx", "mlx-m4"}:
        root = path.expanduser().resolve()
        digest, rows = snapshot_manifest(root)
        return {"path": str(root), "model": MODEL, "revision": REVISION,
                "manifest_sha256": digest, "files": [list(row) for row in rows]}
    from enginetailor.models.mlx.snapshot import resolve_snapshot
    previous = os.environ.get("ENGINETAILOR_MODEL_DIR")
    try:
        os.environ["ENGINETAILOR_MODEL_DIR"] = str(path.expanduser().resolve())
        snap = resolve_snapshot(MODEL, REVISION)
    finally:
        if previous is None:
            os.environ.pop("ENGINETAILOR_MODEL_DIR", None)
        else:
            os.environ["ENGINETAILOR_MODEL_DIR"] = previous
    digest, rows = snapshot_manifest(snap.path)
    return {"path": str(snap.path), "model": MODEL, "revision": REVISION,
            "manifest_sha256": digest, "files": [list(row) for row in rows]}


def local_snapshot(requested: Path | None) -> Path:
    spec = resolve_semantic_runtime(RUNTIME)
    if spec.resolve_snapshot_path is not None:
        return spec.resolve_snapshot_path(requested)
    if RUNTIME not in {"mlx", "mlx-m4"}:
        raw = requested or os.environ.get("ENGINETAILOR_MODEL_DIR")
        if not raw or not Path(raw).is_dir():
            raise ValueError("semantic collection requires an existing local checkpoint")
        return Path(raw).resolve()
    trusted_imports()
    from orchestrate.local_experiment import DEFAULT_CONFIG, load_config, resolve_model
    return resolve_model(load_config(DEFAULT_CONFIG), requested)


def evidence_tokenizer(snapshot: Path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(snapshot / "tokenizer.json"))


def fixed_inputs(suite, snapshot: Path):
    # Tokenize once with the trusted, explicit Qwen no-think envelope. Every
    # source checkout receives this identical integer list rather than making
    # its own prompt using candidate-controlled code.
    tokenizer = evidence_tokenizer(snapshot)
    config = json.loads((snapshot / "generation_config.json").read_text())
    eos = config["eos_token_id"]
    eos = eos if isinstance(eos, list) else [eos]
    if not eos or any(type(token) is not int or token < 0 for token in eos):
        raise ValueError("checkpoint must declare valid EOS token ids")
    rows = []
    for case in suite["cases"]:
        envelope = ("<|im_start|>user\n" + case["question"] + " /no_think"
                    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        tokens = tokenizer.encode(envelope).ids
        if not tokens or len(tokens) + 160 > 2048:
            raise ValueError("question exceeds fixed context budget")
        rows.append({"id": case["id"], "prompt_token_ids": tokens})
    return {"generation": GENERATION, "eos_token_ids": sorted(set(eos)), "cases": rows}


def greedy_answer(session, prompt, eos):
    token = int(session.prefill_top1(prompt))
    out = [token]
    for _ in range(GENERATION["max_new_tokens"] - 1):
        if token in eos:
            break
        token = int(session.decode_top1(token))
        out.append(token)
    return out


def validate_variant(runtime, variant):
    if variant not in runtime.MLX_VARIANTS:
        raise ValueError(f"variant {variant!r} is not registered in the selected source")
    spec = runtime.MLX_VARIANTS[variant]()
    # External W8 entries declare a neutral BF16 installation base, so their
    # base spec alone does not describe the precision of their installed path.
    if (variant in {"w8-transformer", "w8-scoped", "w8-lmhead"}
            or any(getattr(spec, key, False) for key in
                   ("scoped_w8_projections", "w8_lmhead_table", "metal_qk_norm_rope"))):
        raise ValueError("semantic comparison requires an explicit BF16 variant")


def worker(args):
    source = Path.cwd().resolve()
    # The trusted script is outside the detached checkout. Explicitly select
    # its cwd as the only repository import root before loading runtime code.
    sys.path.insert(0, str(source))
    spec = resolve_semantic_runtime(RUNTIME)
    if spec.run_worker is not None:
        return spec.run_worker(args, source)
    if RUNTIME == "qwen3-cuda":
        return cuda_worker(args, source)
    if RUNTIME == "mlx-m4":
        from enginetailor.models.mlx.m4 import engine as runtime
        from enginetailor.models.mlx.snapshot import resolve_snapshot, load_tokenizer
        if args.variant not in {"public", "fusion"}:
            raise ValueError("standalone M4 semantic review requires public or fusion")
    else:
        from enginetailor.models.mlx import runner as runtime
        resolve_snapshot, load_tokenizer = runtime.resolve_snapshot, runtime.load_tokenizer
        validate_variant(runtime, args.variant)
    if not Path(runtime.__file__).resolve().is_relative_to(source):
        raise ValueError("runtime import escaped the selected source checkout")
    expected = json.loads((args.output / "request.json").read_text())
    inputs = json.loads((args.output / "inputs.json").read_text())
    if clean_commit(source) != expected[args.worker + "_commit"]:
        raise ValueError("worker source commit moved")
    snap = resolve_snapshot(MODEL, REVISION)
    if snap.manifest_sha256 != expected["snapshot"]["manifest_sha256"]:
        raise ValueError("worker checkpoint contents differ from pinned request")
    tokenizer = load_tokenizer(snap)
    result = {"schema": SCHEMA, "role": args.worker, "source_commit": clean_commit(source),
              "variant": args.variant, "snapshot_sha256": snap.manifest_sha256,
              "inputs_sha256": sha256(args.output / "inputs.json"), "answers": []}
    runner = runtime.MlxRunner(snap, variant=args.variant)
    try:
        if (set(runner.weight_dtypes) != {"bfloat16"}
                or set(runtime.mlx_parameter_dtype_summary(runner.model)) != {"bfloat16"}):
            raise ValueError("selected runtime must load BF16 weights")
        for case in inputs["cases"]:
            tokens = greedy_answer(runner.new_session(), case["prompt_token_ids"], inputs["eos_token_ids"])
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            row = {**case, "text": text, "raw_text": tokenizer.decode(tokens, skip_special_tokens=False),
                   "token_ids": tokens, "generated_tokens": len(tokens),
                   "finish_reason": "eos" if tokens[-1] in inputs["eos_token_ids"] else "length",
                   "replacement_characters": text.count("\ufffd"),
                   "unexpected_controls": sum(unicodedata.category(c) == "Cc" and c not in "\n\r\t" for c in text)}
            result["answers"].append(row)
            save_json(args.output / f"{args.worker}.json", result)
            print(f"{args.worker}/{case['id']}: {row['finish_reason']} {text}", flush=True)
    finally:
        runner.close()
    if clean_commit(source) != result["source_commit"]:
        raise ValueError("worker source changed during generation")


def cuda_worker(args, source):
    import torch
    from enginetailor.models.qwen3 import model as runtime
    from enginetailor.models.qwen3.loader import load_qwen3
    from enginetailor.models.qwen3.graph_decode import GraphDecoder
    if args.variant != "public" or not Path(runtime.__file__).resolve().is_relative_to(source):
        raise ValueError("CUDA review requires the selected checkout's public BF16 path")
    if os.environ.get("CUDA_VISIBLE_DEVICES") in {None, "", "-1"} or not torch.cuda.is_available():
        raise ValueError("CUDA collection must run inside an admitted broker job")
    expected = json.loads((args.output / "request.json").read_text())
    inputs = json.loads((args.output / "inputs.json").read_text())
    if clean_commit(source) != expected[args.worker + "_commit"]:
        raise ValueError("worker source commit moved")
    root = Path(expected["snapshot"]["path"])
    snap = snapshot_identity(root)
    if snap != expected["snapshot"]:
        raise ValueError("worker checkpoint contents differ from pinned request")
    cfg, weights = load_qwen3(str(root), device="cuda", dtype=torch.bfloat16)
    model = runtime.Qwen3(cfg, weights, "cuda")
    tokenizer = evidence_tokenizer(root)
    result = {"schema": SCHEMA, "role": args.worker, "source_commit": clean_commit(source),
              "variant": args.variant, "snapshot_sha256": snap["manifest_sha256"],
              "inputs_sha256": sha256(args.output / "inputs.json"), "answers": []}
    with torch.inference_mode():
        for case in inputs["cases"]:
            decoder = GraphDecoder(model, GENERATION["max_context"])
            token = decoder.prefill(torch.tensor(case["prompt_token_ids"], device="cuda"))
            tokens = [int(token)]
            if token not in inputs["eos_token_ids"]:
                decoder.capture(token)
                for _ in range(159):
                    token = int(decoder.step(token))
                    tokens.append(token)
                    if token in inputs["eos_token_ids"]:
                        break
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            result["answers"].append({**case, "text": text,
                "raw_text": tokenizer.decode(tokens, skip_special_tokens=False),
                "token_ids": tokens, "generated_tokens": len(tokens),
                "finish_reason": "eos" if tokens[-1] in inputs["eos_token_ids"] else "length",
                "replacement_characters": text.count("\ufffd"),
                "unexpected_controls": sum(unicodedata.category(c) == "Cc" and c not in "\n\r\t" for c in text)})
            save_json(args.output / f"{args.worker}.json", result)
            print(f"{args.worker}/{case['id']}: {text}", flush=True)
            torch.cuda.synchronize()
            del decoder
    if clean_commit(source) != result["source_commit"]:
        raise ValueError("worker source changed during generation")


def answer_identity(row):
    return {key: row[key] for key in ("text", "raw_text", "token_ids", "finish_reason")}


def paired_answers(suite, original, candidate):
    ids = [case["id"] for case in suite["cases"]]
    if ([row["id"] for row in original["answers"]] != ids
            or [row["id"] for row in candidate["answers"]] != ids):
        raise ValueError("both output collections must cover every question exactly once in order")
    pairs = []
    for case, before, after in zip(suite["cases"], original["answers"], candidate["answers"]):
        if before["prompt_token_ids"] != after["prompt_token_ids"]:
            raise ValueError("original/candidate input mismatch")
        pairs.append({**case, "original": before, "candidate": after,
                      "identical": answer_identity(before) == answer_identity(after)})
    return pairs


def new_review(pairs, digest):
    return {"schema": SCHEMA, "pairs_sha256": digest, "policy": POLICY,
            "reviewer": {"name": "", "kind": "agent", "method": "read complete paired answers"},
            "cases": [{"id": pair["id"], "status": "identical" if pair["identical"] else "pending",
                       "reason": "Exact original output preserved; any original factual errors are unchanged."
                       if pair["identical"] else "",
                       "original_excerpt": "", "candidate_excerpt": "",
                       "baseline_assessment": "", "candidate_assessment": "",
                       "introduced_change": ""} for pair in pairs]}


def write_pairs_markdown(output: Path, pairs, request):
    generation_description = (f"Greedy no-think generation, checkpoint EOS or {GENERATION['max_new_tokens']} "
                              "new tokens; review every complete answer.")
    lines = ["# Original and optimized answers", "", POLICY, "",
             f"Original source: `{request['original_commit']}` ({request['baseline_variant']}).",
             f"Candidate source: `{request['candidate_commit']}` ({request['candidate_variant']}).", "",
             generation_description, "",
             "Edit review.json to record changed-answer judgments. Receipt validation checks evidence and review coverage; it does not independently prove semantics.", ""]
    for pair in pairs:
        lines += [f"## {pair['id']}", "", case_description(pair), "", "Rubric context: " + pair["rubric"], ""]
        for role in ("original", "candidate"):
            row = pair[role]
            display = row["text"]
            lines += ["### " + role.capitalize(), "", display, "",
                      f"Finish: {row['finish_reason']}; tokens: {row['generated_tokens']}; replacement characters: {row['replacement_characters']}; controls: {row['unexpected_controls']}.", ""]
        lines += [f"Exact output identical: {pair['identical']}", ""]
    (output / "pairs.md").write_text("\n".join(lines) + "\n")


def run_worker(source: Path, role: str, variant: str, output: Path, snapshot: Path, timeout: int):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("ENGINETAILOR_", "PYTHONPATH", "PYTORCH_", "MLX_"))}
    env.update(ENGINETAILOR_MODEL_DIR=str(snapshot), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
    argv = [sys.executable, str(SCRIPT), "--worker", role, "--variant", variant, "--output", str(output)]
    argv += ["--runtime", RUNTIME, "--suite", str(SUITE)]
    with (output / f"{role}.log").open("x") as stream:
        subprocess.run(argv, cwd=source, env=env, stdout=stream, stderr=subprocess.STDOUT,
                       timeout=timeout, check=True)


def reference_directory(requested: Path | None) -> Path | None:
    value = requested or os.environ.get("ENGINETAILOR_SEMANTIC_REFERENCE")
    return Path(value).expanduser().resolve() if value else None


def frozen_reference(path: Path, expected):
    """Validate saved original outputs before copying or accepting reuse."""
    receipt = json.loads((path / "receipt.json").read_text())
    if receipt.get("schema") != SCHEMA or receipt.get("status") != "completed":
        raise ValueError("frozen original collection is incomplete")
    core = {"suite.json", "inputs.json", "request.json", "original.json"}
    comparison = core | {"candidate.json", "pairs.json", "pairs.md"}
    original_only = core | {"standard-answers.md"}
    names = set(receipt.get("artifacts", {}))
    if names not in (comparison, original_only):
        raise ValueError("frozen original receipt has incomplete evidence hashes")
    for name, digest in receipt["artifacts"].items():
        if sha256(path / name) != digest:
            raise ValueError(f"frozen original artifact changed: {name}")
    recorded = json.loads((path / "request.json").read_text())
    keys = ("schema", "original_commit", "baseline_variant", "snapshot", "suite_sha256",
            "inputs_sha256", "worker_sha256", "generation")
    if any(recorded.get(key) != expected.get(key) for key in keys):
        raise ValueError("frozen original source, variant, suite, model, inputs, or trusted worker mismatch")
    result = json.loads((path / "original.json").read_text())
    if (result.get("schema") != SCHEMA or result.get("role") != "original"
            or result.get("source_commit") != expected["original_commit"]
            or result.get("variant") != expected["baseline_variant"]
            or result.get("snapshot_sha256") != expected["snapshot"]["manifest_sha256"]
            or result.get("inputs_sha256") != expected["inputs_sha256"]):
        raise ValueError("frozen original output provenance mismatch")
    descriptor = {"path": str(path), "original_sha256": sha256(path / "original.json"),
                  "request_sha256": sha256(path / "request.json"), "receipt_sha256": sha256(path / "receipt.json")}
    return (path / "original.json").read_bytes(), descriptor


def case_description(case):
    if "question" in case:
        return case["question"]
    return "```json\n" + json.dumps({key: case[key] for key in ("messages", "tools") if key in case}, ensure_ascii=False, indent=2) + "\n```"


def collect(args) -> int:
    trusted_imports()
    candidate = args.candidate_worktree.resolve()
    baseline = baseline_pin(candidate, args.baseline)
    prepare = getattr(args, "prepare_reference", False)
    reference = reference_directory(getattr(args, "reference", None))
    if prepare and reference:
        raise ValueError("preparing a reference cannot reuse another reference")
    head = baseline if prepare else clean_commit(candidate)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    receipt = {"schema": SCHEMA, "kind": "reference" if prepare else "comparison",
               "status": "failed", "created_at": datetime.now(timezone.utc).isoformat()}
    try:
        spec = resolve_semantic_runtime(RUNTIME)
        if spec.require_admitted_env is not None:
            environment = spec.require_admitted_env()
            lease = nullcontext()
        elif RUNTIME == "qwen3-cuda":
            if os.environ.get("CUDA_VISIBLE_DEVICES") in {None, "", "-1"}:
                raise ValueError("CUDA collection must run inside an admitted broker job")
            environment = {"runtime": RUNTIME, "python": sys.version.split()[0]}
            lease = nullcontext()
        elif RUNTIME not in {"mlx", "mlx-m4"}:
            environment = {"runtime": RUNTIME, "python": sys.version.split()[0]}
            lease = nullcontext()
        else:
            from orchestrate.local_experiment import DEFAULT_CONFIG, load_config, metal_lock, preflight
            environment = None
            lease = metal_lock()
        with lease:
            if environment is None:
                environment = preflight(load_config(DEFAULT_CONFIG))
            suite = read_suite()
            (output / "suite.json").write_bytes(SUITE.read_bytes())
            snapshot = snapshot_identity(local_snapshot(args.snapshot))
            inputs = fixed_inputs(suite, Path(snapshot["path"]))
            save_json(output / "inputs.json", inputs)
            request = {"schema": SCHEMA, "original_commit": baseline, "candidate_commit": head,
                       "baseline_variant": args.baseline_variant, "candidate_variant": args.candidate_variant,
                       "snapshot": snapshot, "suite_sha256": sha256(output / "suite.json"),
                       "inputs_sha256": sha256(output / "inputs.json"), "worker_sha256": sha256(SCRIPT),
                       "generation": GENERATION, "environment": environment}
            save_json(output / "request.json", request)
            if reference:
                raw, descriptor = frozen_reference(reference, request)
                (output / "original.json").write_bytes(raw)
                request["reference"] = descriptor
                save_json(output / "request.json", request)
            else:
                with baseline_worktree(candidate, baseline) as original:
                    run_worker(original, "original", args.baseline_variant, output, Path(snapshot["path"]), args.timeout)
            if not prepare:
                run_worker(candidate, "candidate", args.candidate_variant, output, Path(snapshot["path"]), args.timeout)
            if ((not prepare and clean_commit(candidate) != head)
                    or snapshot_identity(Path(snapshot["path"])) != snapshot):
                raise ValueError("source or checkpoint changed during collection")
            if prepare:
                original_result = json.loads((output / "original.json").read_text())
                paired_answers(suite, original_result, original_result)
                lines = ["# Frozen original answers", "", f"Source: `{baseline}`; variant: {args.baseline_variant}.", "",
                         "These are the original model's saved outputs, including any existing factual errors.", ""]
                for case, row in zip(suite["cases"], original_result["answers"]):
                    display = row["text"]
                    lines += [f"## {case['id']}", "", case_description(case), "", display, ""]
                (output / "standard-answers.md").write_text("\n".join(lines) + "\n")
                names = ("suite.json", "inputs.json", "request.json", "original.json", "standard-answers.md")
            else:
                pairs = paired_answers(suite, json.loads((output / "original.json").read_text()),
                                       json.loads((output / "candidate.json").read_text()))
                save_json(output / "pairs.json", {"schema": SCHEMA, "policy": POLICY, "cases": pairs})
                save_json(output / "review.json", new_review(pairs, sha256(output / "pairs.json")))
                write_pairs_markdown(output, pairs, request)
                names = ("suite.json", "inputs.json", "request.json", "original.json", "candidate.json", "pairs.json", "pairs.md")
            receipt.update(status="completed", artifacts={name: sha256(output / name) for name in names})
            for name in names:
                (output / name).chmod(0o444)
    except (Exception, KeyboardInterrupt) as exc:
        receipt["error"] = str(exc) or "interrupted"
    finally:
        receipt["finished_at"] = datetime.now(timezone.utc).isoformat()
        save_json(output / "receipt.json", receipt)
        (output / "receipt.json").chmod(0o444)
    print(f"SEMANTIC COLLECTION {receipt['status'].upper()}: {output}")
    if receipt.get("error"):
        print(receipt["error"], file=sys.stderr)
    return 0 if receipt["status"] == "completed" else 1


def validate_answer(row, case, eos):
    tokens = row.get("token_ids")
    if (row.get("id") != case["id"] or row.get("prompt_token_ids") != case["prompt_token_ids"]
            or not isinstance(tokens, list) or not 1 <= len(tokens) <= GENERATION["max_new_tokens"]
            or any(type(token) is not int or token < 0 for token in tokens)
            or row.get("generated_tokens") != len(tokens)):
        raise ValueError("invalid output ids, input ids, or generation length")
    if any(token in eos for token in tokens[:-1]):
        raise ValueError("generation continued after EOS")
    finish = "eos" if tokens[-1] in eos else "length"
    if row.get("finish_reason") != finish or (finish == "length" and len(tokens) != GENERATION["max_new_tokens"]):
        raise ValueError("invalid EOS/length stop record")
    if not isinstance(row.get("text"), str) or not isinstance(row.get("raw_text"), str):
        raise ValueError("answers require complete readable and raw text")


def validate_decoded_answer(row, tokenizer):
    text = tokenizer.decode(row["token_ids"], skip_special_tokens=True)
    raw = tokenizer.decode(row["token_ids"], skip_special_tokens=False)
    if row["text"] != text or row["raw_text"] != raw:
        raise ValueError("recorded answer text does not decode from the recorded token ids")
    controls = sum(unicodedata.category(c) == "Cc" and c not in "\n\r\t" for c in text)
    if row.get("replacement_characters") != text.count("\ufffd") or row.get("unexpected_controls") != controls:
        raise ValueError("recorded character diagnostics do not match the complete answer")


def validate_review(review, pairs, digest):
    if review.get("schema") != SCHEMA or review.get("pairs_sha256") != digest or review.get("policy") != POLICY:
        raise ValueError("review is not bound to this exact paired output and review policy")
    rows = review.get("cases")
    if not isinstance(rows, list) or [r.get("id") for r in rows] != [p["id"] for p in pairs]:
        raise ValueError("review must cover every case exactly once in order")
    changed = False
    for row, pair in zip(rows, pairs):
        status = row.get("status")
        if status not in {"identical", "equivalent", "regression", "uncertain", "pending"}:
            raise ValueError("unknown semantic review status")
        if status in {"regression", "uncertain", "pending"}:
            raise ValueError(f"{pair['id']}: unresolved or regressed semantic review ({status})")
        if not isinstance(row.get("reason"), str) or len(row["reason"].strip()) < 24:
            raise ValueError("review needs a substantive reason, not an automatic keyword verdict")
        if pair["identical"]:
            if status != "identical":
                raise ValueError("identical output must be recorded as identical")
            continue
        changed = True
        if status != "equivalent":
            raise ValueError("changed output cannot be marked identical")
        for role in ("original", "candidate"):
            excerpt = row.get(role + "_excerpt")
            text = pair[role]["text"]
            if (not isinstance(excerpt, str) or excerpt not in text
                    or (bool(text.strip()) and (not excerpt.strip()
                        or len(excerpt.strip()) < min(16, len(text.strip()))))):
                raise ValueError("changed-answer review must quote substantive excerpts from both full answers")
        for field in ("baseline_assessment", "candidate_assessment", "introduced_change"):
            if not isinstance(row.get(field), str) or len(row[field].strip()) < 16:
                raise ValueError("changed-answer review needs baseline/candidate assessments and a change explanation")
    if changed:
        reviewer = review.get("reviewer", {})
        if (not reviewer.get("name", "").strip() or reviewer.get("kind") not in {"agent", "human"}
                or len(reviewer.get("method", "").strip()) < 16):
            raise ValueError("semantic answers require an identified agent or human reviewer")


def check_review(args) -> int:
    candidate = args.candidate_worktree.resolve()
    baseline = baseline_pin(candidate, args.baseline)
    head = clean_commit(candidate)
    output = args.output.resolve()
    receipt = json.loads((output / "receipt.json").read_text())
    if receipt.get("schema") != SCHEMA or receipt.get("status") != "completed":
        raise ValueError("collection must have a completed receipt")
    expected_names = {"suite.json", "inputs.json", "request.json", "original.json", "candidate.json", "pairs.json", "pairs.md"}
    if set(receipt.get("artifacts", {})) != expected_names:
        raise ValueError("collection receipt has incomplete artifact hashes")
    for name, digest in receipt["artifacts"].items():
        if sha256(output / name) != digest:
            raise ValueError(f"immutable collection artifact changed: {name}")
    request = json.loads((output / "request.json").read_text())
    if (request.get("schema") != SCHEMA or request.get("original_commit") != baseline
            or request.get("candidate_commit") != head or request.get("worker_sha256") != sha256(SCRIPT)
            or request.get("generation") != GENERATION):
        raise ValueError("source baseline/candidate commit, trusted worker, or generation policy mismatch")
    if (request.get("baseline_variant") != args.baseline_variant
            or request.get("candidate_variant") != args.candidate_variant):
        raise ValueError("recorded variants differ from explicitly requested variants")
    reference = reference_directory(getattr(args, "reference", None))
    if reference or request.get("reference"):
        reference = reference or Path(request["reference"]["path"])
        raw, descriptor = frozen_reference(reference, request)
        if request.get("reference") != descriptor or (output / "original.json").read_bytes() != raw:
            raise ValueError("comparison original output differs from the frozen campaign corpus")
    if sha256(SUITE) != request["suite_sha256"] or sha256(output / "suite.json") != request["suite_sha256"]:
        raise ValueError("suite changed from the trusted fixed suite")
    snap_path = args.snapshot or Path(os.environ.get("ENGINETAILOR_MODEL_DIR") or request["snapshot"]["path"])
    snap = snapshot_identity(snap_path)
    if snap != request["snapshot"]:
        raise ValueError("checkpoint path, revision, or content hashes changed")
    suite = read_suite(output / "suite.json")
    inputs = json.loads((output / "inputs.json").read_text())
    if sha256(output / "inputs.json") != request["inputs_sha256"] or inputs != fixed_inputs(suite, Path(snap["path"])):
        raise ValueError("input token ids differ from the trusted fixed questions/no-think template")
    tokenizer = evidence_tokenizer(Path(snap["path"]))
    answers = []
    for role, commit, variant in (("original", baseline, args.baseline_variant), ("candidate", head, args.candidate_variant)):
        result = json.loads((output / f"{role}.json").read_text())
        if (result.get("schema") != SCHEMA or result.get("role") != role or result.get("source_commit") != commit
                or result.get("variant") != variant or result.get("snapshot_sha256") != snap["manifest_sha256"]
                or result.get("inputs_sha256") != request["inputs_sha256"]):
            raise ValueError("worker output provenance mismatch")
        if not isinstance(result.get("answers"), list) or len(result["answers"]) != len(inputs["cases"]):
            raise ValueError("worker output coverage mismatch")
        for row, case in zip(result["answers"], inputs["cases"]):
            validate_answer(row, case, set(inputs["eos_token_ids"]))
            validate_decoded_answer(row, tokenizer)
        answers.append(result)
    pairs = paired_answers(suite, *answers)
    recorded_pairs = json.loads((output / "pairs.json").read_text())
    if recorded_pairs != {"schema": SCHEMA, "policy": POLICY, "cases": pairs}:
        raise ValueError("paired answers differ from original/candidate evidence")
    review = json.loads((output / "review.json").read_text())
    validate_review(review, pairs, sha256(output / "pairs.json"))
    print("SEMANTIC REVIEW ACCEPTED: structured review and pinned evidence validated; semantic judgments remain the reviewer's responsibility.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime",
                        default=os.environ.get("ENGINETAILOR_SEMANTIC_RUNTIME", "mlx"))
    parser.add_argument("--suite", type=Path,
                        default=os.environ.get("ENGINETAILOR_SEMANTIC_SUITE"))
    parser.add_argument("--candidate-worktree", type=Path, default=Path.cwd())
    parser.add_argument("--baseline", help="exact original source SHA; defaults to semantic env pin, then .task-base")
    parser.add_argument("--snapshot", type=Path, help="existing pinned local checkpoint; never downloaded")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-variant", default=os.environ.get("ENGINETAILOR_SEMANTIC_BASELINE_VARIANT", "public"))
    parser.add_argument("--candidate-variant", default=os.environ.get("ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT", "public"))
    parser.add_argument("--timeout", type=int, default=600, help="bounded seconds per isolated source worker")
    parser.add_argument("--check-review", action="store_true", help="CPU-only provenance and review-coverage validation")
    parser.add_argument("--reference", type=Path, help="reuse original outputs from this completed frozen evidence directory")
    parser.add_argument("--prepare-reference", action="store_true", help="save original-only corpus from the exact baseline before optimizing")
    parser.add_argument("--worker", choices=("original", "candidate"), help=argparse.SUPPRESS)
    parser.add_argument("--variant", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    configure_target(args.runtime, args.suite)
    if not 1 <= args.timeout <= 3600:
        parser.error("timeout must be in [1, 3600]")
    if args.prepare_reference and args.check_review:
        parser.error("prepare-reference and check-review are different actions")
    try:
        if args.worker:
            worker(args)
            return 0
        return check_review(args) if args.check_review else collect(args)
    except (Exception, KeyboardInterrupt) as exc:
        print(f"SEMANTIC EVIDENCE REJECTED: {str(exc) or 'interrupted'}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
