"""Evidence binding and semantic-review coverage, without loading a model."""
from argparse import Namespace
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys

import pytest

from orchestrate import semantic_compare as sc


@pytest.fixture(autouse=True)
def isolated_reference_environment(monkeypatch):
    # CPU fixtures own their original-output corpus, even in a live manager.
    monkeypatch.delenv("ENGINETAILOR_SEMANTIC_REFERENCE", raising=False)


def test_cuda_adapter_requires_experiment_owned_suite(tmp_path, monkeypatch):
    for key in ("RUNTIME", "SUITE", "MODEL", "REVISION"):
        monkeypatch.setattr(sc, key, getattr(sc, key))
    with pytest.raises(ValueError, match="experiment-specific suite"):
        sc.configure_target("qwen3-cuda", None)
    suite = tmp_path / "questions.json"
    suite.write_text("{}")
    sc.configure_target("qwen3-cuda", suite)
    assert sc.MODEL == "Qwen/Qwen3-4B"
    assert sc.SUITE == suite
    with pytest.raises(ValueError, match="unsupported"):
        sc.configure_target("invented", suite)


def test_plugin_semantic_runtime_resolves_gcu_and_custom_registration(tmp_path, monkeypatch):
    for key in ("RUNTIME", "SUITE", "MODEL", "REVISION"):
        monkeypatch.setattr(sc, key, getattr(sc, key))
    monkeypatch.setattr(sc, "_REGISTERED_RUNTIMES", dict(sc._REGISTERED_RUNTIMES))

    gcu_suite = Path(__file__).resolve().parents[1] / "targets/qwen3-4b-gcu-s60-bf16-b1-greedy/semantic-suite.json"
    sc.configure_target("gcu", gcu_suite)
    assert sc.RUNTIME == "gcu"
    assert sc.MODEL == "Qwen/Qwen3-8B"
    assert len(sc.read_suite()["cases"]) == 5

    # Verify standalone __main__ script execution resolves the GCU plugin cleanly
    # (same invocation pattern used by run_worker).
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, pathlib; "
            "ns = runpy.run_path('orchestrate/semantic_compare.py'); "
            f"ns['configure_target']('gcu', pathlib.Path({str(gcu_suite)!r})); "
            "assert ns['resolve_semantic_runtime']('gcu').name == 'gcu'",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    custom_suite = tmp_path / "custom-suite.json"
    custom_suite.write_text(json.dumps({
        "schema_version": 1,
        "model": "Org/Custom-Model",
        "revision": "a" * 40,
        "max_new_tokens": 160,
        "max_context": 2048,
        "cases": [{"id": "q1", "question": "Hello?", "rubric": "Check meaning."}],
    }))
    sc.register_semantic_runtime(sc.SemanticRuntimeSpec(name="ascend-custom", requires_suite=True))
    sc.configure_target("ascend-custom", custom_suite)
    assert sc.RUNTIME == "ascend-custom"
    assert sc.MODEL == "Org/Custom-Model"
    assert sc.REVISION == "a" * 40


def test_cuda_collection_refuses_cpu_shield_before_model_load(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "RUNTIME", "qwen3-cuda")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.delenv("ENGINETAILOR_SEMANTIC_REFERENCE", raising=False)
    repo, baseline = repo_fixture(tmp_path)
    output = tmp_path / "outputs"
    args = Namespace(candidate_worktree=repo, baseline=baseline,
                     prepare_reference=True, reference=None, output=output)
    assert sc.collect(args) == 1
    receipt = json.loads((output / "receipt.json").read_text())
    assert "admitted broker job" in receipt["error"]
    assert not (output / "original.json").exists()


def command(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def repo_fixture(tmp_path):
    repo = tmp_path / "candidate"
    repo.mkdir()
    command(repo, "init", "-q")
    command(repo, "config", "user.email", "semantic-tests@example.invalid")
    command(repo, "config", "user.name", "Semantic evidence tests")
    (repo / "README").write_text("original\n")
    command(repo, "add", "README")
    command(repo, "commit", "-qm", "original")
    baseline = command(repo, "rev-parse", "HEAD")
    (repo / "README").write_text("candidate\n")
    command(repo, "commit", "-qam", "candidate")
    (repo / ".task-base").write_text(baseline + "\n")
    return repo, baseline


def answers(text="An incorrect original claim is preserved exactly.", tokens=None):
    tokens = tokens or [10, 99]
    return {"id": "one", "prompt_token_ids": [1, 2], "text": text,
            "raw_text": text + "<eos>", "token_ids": tokens,
            "generated_tokens": len(tokens), "finish_reason": "eos",
            "replacement_characters": 0, "unexpected_controls": 0}


def pair(before=None, after=None):
    before = before or answers()
    after = after or answers()
    return {"id": "one", "original": before, "candidate": after,
            "identical": sc.answer_identity(before) == sc.answer_identity(after)}


def changed_review(pairs):
    review = sc.new_review(pairs, "digest")
    review["reviewer"] = {"name": "Review agent", "kind": "agent",
                          "method": "Read both complete answers and compared every factual claim."}
    row = review["cases"][0]
    row.update(status="equivalent", reason="Both complete answers retain the same claim and introduce no new factual assertion.",
               original_excerpt=pairs[0]["original"]["text"], candidate_excerpt=pairs[0]["candidate"]["text"],
               baseline_assessment="The original already contains an incorrect factual claim.",
               candidate_assessment="The candidate repeats the same incorrect factual claim in different words.",
               introduced_change="Only phrasing changed; the factual issue already existed in the original.")
    return review


def test_identical_original_factual_error_is_not_a_regression():
    pairs = [pair()]
    review = sc.new_review(pairs, "digest")
    assert review["cases"][0]["status"] == "identical"
    sc.validate_review(review, pairs, "digest")


def test_changed_original_factual_error_can_be_reviewed_without_penalty():
    pairs = [pair(after=answers("The same incorrect claim expressed in different words.", [11, 99]))]
    review = changed_review(pairs)
    sc.validate_review(review, pairs, "digest")


def test_empty_original_answer_can_improve_with_a_substantive_review():
    pairs = [pair(before=answers("", [99]), after=answers("A complete new answer where the original supplied no answer.", [11, 99]))]
    review = changed_review(pairs)
    sc.validate_review(review, pairs, "digest")


def test_only_registered_bf16_variants_are_admitted():
    from enginetailor.models.mlx import runner
    for variant in ("public", "public-baseline", "fusion", "cached-norm-rope-gate-up-compiled"):
        sc.validate_variant(runner, variant)
    for variant in ("w8-transformer", "w8-scoped", "w8-lmhead", "metal-qk-norm-rope", "unregistered"):
        with pytest.raises(ValueError):
            sc.validate_variant(runner, variant)


def test_recorded_text_is_decoded_from_tokens_instead_of_trusting_keywords():
    class Tokenizer:
        def decode(self, tokens, *, skip_special_tokens):
            assert tokens == [10, 99]
            return answers()["text"] if skip_special_tokens else answers()["raw_text"]

    sc.validate_decoded_answer(answers(), Tokenizer())
    row = answers("An invented reported answer with matching keywords.")
    with pytest.raises(ValueError, match="decode"):
        sc.validate_decoded_answer(row, Tokenizer())


@pytest.mark.parametrize("status", ["pending", "identical", "PASS"])
def test_changed_output_requires_an_equivalent_complete_review(status):
    pairs = [pair(after=answers("Candidate introduces a changed answer that needs review.", [11, 99]))]
    review = changed_review(pairs)
    review["cases"][0]["status"] = status
    with pytest.raises(ValueError):
        sc.validate_review(review, pairs, "digest")


@pytest.mark.parametrize("field,value", [
    ("reason", "keywords match"), ("original_excerpt", "incorrect"),
    ("candidate_excerpt", "not in answer"), ("baseline_assessment", ""),
    ("candidate_assessment", "same"), ("introduced_change", "pass"),
])
def test_keyword_only_or_missing_analysis_is_not_accepted(field, value):
    pairs = [pair(after=answers("The same incorrect claim expressed in different words.", [11, 99]))]
    review = changed_review(pairs)
    review["cases"][0][field] = value
    with pytest.raises(ValueError):
        sc.validate_review(review, pairs, "digest")


def test_review_coverage_and_pair_hash_are_exact():
    pairs = [pair()]
    review = sc.new_review(pairs, "digest")
    with pytest.raises(ValueError, match="bound"):
        sc.validate_review(review, pairs, "other")
    review["cases"].append(dict(review["cases"][0]))
    with pytest.raises(ValueError, match="cover"):
        sc.validate_review(review, pairs, "digest")


def test_greedy_stops_at_eos_and_fixed_160_limit():
    class Session:
        def __init__(self, first):
            self.first, self.calls = first, []

        def prefill_top1(self, prompt):
            assert prompt == [1, 2]
            return self.first

        def decode_top1(self, token):
            self.calls.append(token)
            return 99

    immediate = Session(99)
    assert sc.greedy_answer(immediate, [1, 2], {99}) == [99]
    assert immediate.calls == []
    following = Session(10)
    assert sc.greedy_answer(following, [1, 2], {99}) == [10, 99]
    assert following.calls == [10]
    no_eos = Session(10)
    assert len(sc.greedy_answer(no_eos, [1, 2], {100})) == 160
    assert len(no_eos.calls) == 159


def test_source_pin_allows_untracked_evidence_but_rejects_dirty_source(tmp_path):
    repo, baseline = repo_fixture(tmp_path)
    (repo / "runs").mkdir()
    (repo / "runs" / "report.json").write_text("{}")
    assert sc.clean_commit(repo) == command(repo, "rev-parse", "HEAD")
    assert sc.baseline_pin(repo, baseline) == baseline
    with pytest.raises(ValueError, match="exact"):
        sc.baseline_pin(repo, "HEAD~1")
    (repo / "README").write_text("dirty\n")
    with pytest.raises(ValueError, match="clean"):
        sc.clean_commit(repo)


def test_untracked_runtime_cannot_hide_behind_a_committed_head(tmp_path):
    repo, _ = repo_fixture(tmp_path)
    (repo / "enginetailor").mkdir()
    (repo / "enginetailor" / "candidate.py").write_text("candidate = True\n")
    with pytest.raises(ValueError, match="untracked runtime"):
        sc.clean_commit(repo)


def test_temporary_baseline_checkout_removed_even_when_worker_fails(tmp_path):
    repo, baseline = repo_fixture(tmp_path)
    before = command(repo, "worktree", "list", "--porcelain")
    with pytest.raises(RuntimeError):
        with sc.baseline_worktree(repo, baseline) as original:
            assert command(original, "rev-parse", "HEAD") == baseline
            assert (original / "README").read_text() == "original\n"
            raise RuntimeError("worker failed")
    assert not original.exists()
    assert command(repo, "worktree", "list", "--porcelain") == before


@pytest.mark.parametrize("mutation", ["eos", "length", "prompt", "coverage"])
def test_generation_evidence_rejects_mismatched_inputs_and_stopping(mutation):
    row = answers()
    if mutation == "eos":
        row.update(token_ids=[99, 10, 99], generated_tokens=3)
    elif mutation == "length":
        row.update(token_ids=[10], generated_tokens=1, finish_reason="length")
    elif mutation == "prompt":
        row["prompt_token_ids"] = [3, 4]
    else:
        row["id"] = "different"
    with pytest.raises(ValueError):
        sc.validate_answer(row, {"id": "one", "prompt_token_ids": [1, 2]}, {99})


@pytest.fixture
def completed_collection(tmp_path, monkeypatch):
    repo, baseline = repo_fixture(tmp_path)
    snapshot = tmp_path / "checkpoint"
    snapshot.mkdir()
    suite = tmp_path / "suite-source.json"
    sc.save_json(suite, {"schema_version": 1, "max_new_tokens": 160, "max_context": 2048,
                         "cases": [{"id": "one", "question": "Fixed original question?", "rubric": "Context for review."}]})
    monkeypatch.setattr(sc, "SUITE", suite)
    identity = {"path": str(snapshot), "model": sc.MODEL, "revision": sc.REVISION,
                "manifest_sha256": "model-hash", "files": []}
    monkeypatch.setattr(sc, "snapshot_identity", lambda path: identity if path == snapshot else {})
    monkeypatch.setattr(sc, "local_snapshot", lambda requested: snapshot)
    inputs = {"generation": sc.GENERATION, "eos_token_ids": [99], "cases": [{"id": "one", "prompt_token_ids": [1, 2]}]}
    monkeypatch.setattr(sc, "fixed_inputs", lambda suite, snapshot: inputs)

    class Tokenizer:
        def decode(self, tokens, *, skip_special_tokens):
            return answers()["text"] if skip_special_tokens else answers()["raw_text"]

    monkeypatch.setattr(sc, "evidence_tokenizer", lambda path: Tokenizer())
    from orchestrate import local_experiment
    monkeypatch.setattr(local_experiment, "preflight", lambda config: {"hardware": "test"})
    monkeypatch.setattr(local_experiment, "metal_lock", nullcontext)

    def fake_worker(source, role, variant, output, snapshot, timeout):
        request = json.loads((output / "request.json").read_text())
        assert command(source, "rev-parse", "HEAD") == request[role + "_commit"]
        sc.save_json(output / f"{role}.json", {"schema": sc.SCHEMA, "role": role,
                     "source_commit": request[role + "_commit"], "variant": variant,
                     "snapshot_sha256": "model-hash", "inputs_sha256": sc.sha256(output / "inputs.json"),
                     "answers": [answers()]})

    monkeypatch.setattr(sc, "run_worker", fake_worker)
    args = Namespace(candidate_worktree=repo, baseline=baseline, snapshot=snapshot,
                     output=repo / "runs" / "task" / "semantic", baseline_variant="public",
                     candidate_variant="fusion", timeout=60)
    assert sc.collect(args) == 0
    return args, suite


def test_completed_collection_cpu_review_accepts_exact_pinned_evidence(completed_collection):
    args, _ = completed_collection
    assert sc.check_review(args) == 0
    assert not (args.output / "pairs.json").stat().st_mode & 0o222
    with pytest.raises(FileExistsError):
        sc.collect(args)


def test_frozen_reference_reused_without_running_original(completed_collection, monkeypatch):
    args, _ = completed_collection
    reference = args.output
    args.output = reference.parent / "reused"
    args.reference = reference
    roles = []
    run_worker = sc.run_worker

    def candidate_only(source, role, *worker_args):
        roles.append(role)
        return run_worker(source, role, *worker_args)

    def cannot_create_baseline(*args):
        raise AssertionError("a frozen corpus must avoid original regeneration")

    monkeypatch.setattr(sc, "run_worker", candidate_only)
    monkeypatch.setattr(sc, "baseline_worktree", cannot_create_baseline)
    assert sc.collect(args) == 0
    assert roles == ["candidate"]
    assert (args.output / "original.json").read_bytes() == (reference / "original.json").read_bytes()
    assert sc.check_review(args) == 0


def test_original_only_preparation_and_reuse(completed_collection, monkeypatch):
    args, _ = completed_collection
    args.output = args.output.parent / "frozen-original"
    args.prepare_reference = True
    roles = []
    run_worker = sc.run_worker

    def record_worker(source, role, *worker_args):
        roles.append(role)
        return run_worker(source, role, *worker_args)

    monkeypatch.setattr(sc, "run_worker", record_worker)
    assert sc.collect(args) == 0
    assert roles == ["original"]
    assert (args.output / "standard-answers.md").is_file()
    assert not (args.output / "candidate.json").exists()
    request = json.loads((args.output / "request.json").read_text())
    raw, descriptor = sc.frozen_reference(args.output, request)
    assert raw == (args.output / "original.json").read_bytes()
    assert descriptor["path"] == str(args.output)


def test_tampered_saved_original_blocks_later_collection(completed_collection):
    args, _ = completed_collection
    args.reference = args.output
    path = args.reference / "original.json"
    path.chmod(0o644)
    path.write_text(path.read_text() + "\n")
    args.output = args.output.parent / "reuse-tampered"
    assert sc.collect(args) == 1
    receipt = json.loads((args.output / "receipt.json").read_text())
    assert "frozen original artifact changed" in receipt["error"]


def test_bilingual_real_suite_preserves_original_chinese_questions():
    data = sc.read_suite()
    assert len(data["cases"]) == 16
    assert [case["language"] for case in data["cases"]].count("zh") == 8
    assert [case["language"] for case in data["cases"]].count("en") == 8
    old = json.loads((sc.ROOT / "targets/qwen3-06b-m4-bf16/harry-potter-qa.json").read_text())
    assert [{key: value for key, value in case.items() if key != "language"}
            for case in data["cases"][:8]] == old["cases"]


@pytest.mark.parametrize("mutation", ["baseline", "head", "suite", "artifact", "snapshot", "variant"])
def test_receipt_rejects_stale_or_replaced_provenance(completed_collection, mutation):
    args, suite = completed_collection
    if mutation == "baseline":
        args.baseline = command(args.candidate_worktree, "rev-parse", "HEAD")
    elif mutation == "head":
        command(args.candidate_worktree, "commit", "--allow-empty", "-qm", "moved")
    elif mutation == "suite":
        suite.write_text(suite.read_text() + "\n")
    elif mutation == "artifact":
        path = args.output / "original.json"
        path.chmod(0o644)
        path.write_text(path.read_text() + "\n")
    elif mutation == "snapshot":
        args.snapshot = Path("different-model-path")
    else:
        args.candidate_variant = "public"
    with pytest.raises(ValueError):
        sc.check_review(args)


def test_collection_failure_cannot_be_validated(tmp_path, monkeypatch):
    repo, baseline = repo_fixture(tmp_path)
    from orchestrate import local_experiment
    monkeypatch.setattr(local_experiment, "metal_lock", nullcontext)

    def fail(config):
        raise ValueError("hardware mismatch")

    monkeypatch.setattr(local_experiment, "preflight", fail)
    args = Namespace(candidate_worktree=repo, baseline=baseline, snapshot=None,
                     output=repo / "runs" / "failed", baseline_variant="public",
                     candidate_variant="public", timeout=60)
    assert sc.collect(args) == 1
    assert json.loads((args.output / "receipt.json").read_text())["status"] == "failed"
    with pytest.raises(ValueError, match="completed"):
        sc.check_review(args)


@pytest.mark.parametrize("environment_variant,explicit_variant,expected", [
    (None, None, "public"), ("candidate", None, "candidate"),
    ("candidate", "public", "public"),
])
def test_baseline_selection_is_explicit_without_changing_legacy_default(
        tmp_path, monkeypatch, environment_variant, explicit_variant, expected):
    if environment_variant is None:
        monkeypatch.delenv("ENGINETAILOR_SEMANTIC_BASELINE_VARIANT", raising=False)
    else:
        monkeypatch.setenv("ENGINETAILOR_SEMANTIC_BASELINE_VARIANT", environment_variant)
    captured = []
    monkeypatch.setattr(sc, "configure_target", lambda *args: None)
    monkeypatch.setattr(sc, "collect", lambda args: captured.append(args.baseline_variant) or 0)
    argv = ["--output", str(tmp_path / "outputs")]
    if explicit_variant is not None:
        argv += ["--baseline-variant", explicit_variant]
    assert sc.main(argv) == 0
    assert captured == [expected]


@pytest.mark.parametrize("variant", [None, "candidate"])
def test_verifier_passes_dispatch_baseline_selection_to_review(tmp_path, variant):
    import os
    import shutil
    import subprocess
    import sys
    repo = tmp_path / "repo"
    (repo / "orchestrate").mkdir(parents=True)
    shutil.copy(Path(__file__).resolve().parents[1] / "orchestrate/verify.sh",
                repo / "orchestrate/verify.sh")
    (tmp_path / "enginetailor-fixture").mkdir()
    calls = tmp_path / "calls.jsonl"
    executable = tmp_path / "fake-python"
    executable.write_text("#!" + sys.executable + "\n" +
        "import json, os, sys\n" +
        "with open(os.environ['BASELINE_TEST_CALLS'], 'a') as stream: stream.write(json.dumps({'argv':sys.argv[1:], 'safe_path':os.environ.get('PYTHONSAFEPATH')}) + '\\n')\n" +
        "if '-c' in sys.argv: print(os.path.join(sys.argv[-1], 'orchestrate', 'semantic_compare.py') if 'semantic_module' in sys.argv[2] else 'enginetailor.smoke')\n")
    executable.chmod(0o755)
    env = {k:v for k,v in os.environ.items() if not k.startswith("ENGINETAILOR_")}
    env.update(ENGINETAILOR_PYTHON=str(executable), ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED="1",
               ENGINETAILOR_SEMANTIC_BASELINE="a" * 40, BASELINE_TEST_CALLS=str(calls))
    if variant is not None:
        env['ENGINETAILOR_SEMANTIC_BASELINE_VARIANT'] = variant
    subprocess.run(["bash", str(repo / "orchestrate/verify.sh"), "fixture"],
                   env=env, check=True, capture_output=True, text=True)
    recorded = [json.loads(line) for line in calls.read_text().splitlines()]
    review_call = next(row for row in recorded if '--check-review' in row['argv'])
    assert review_call['safe_path'] == '1'
    review = review_call['argv']
    assert review[review.index('--baseline-variant') + 1] == (variant or 'public')
