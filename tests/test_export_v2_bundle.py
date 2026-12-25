from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from enginetailor.artifacts import CompilerSpecializationManifest
from enginetailor.engine_plan import (
    CapabilitySnapshot,
    ExecutionPlan,
    RuntimeOptions,
    TargetSpec,
    compile_execution_plan,
)
from enginetailor.runtime.abi import CURRENT_RUNTIME_ABI
from orchestrate.exporter.builder import (
    _LAUNCHER,
    _launcher_v1_legacy_variant,
    _launcher_v2,
    _launcher_v3,
    build,
)
from orchestrate.exporter.capsule import resolve_capsule, seal_bundle, verify_capsule
from orchestrate.exporter.cli import main
from orchestrate.exporter.common import (
    bundle_identity,
    canonical_json_bytes,
    file_record,
    sha256_file,
)
from orchestrate.exporter.contract import ExportError, load_spec
from orchestrate.exporter.profiles import profile
from orchestrate.exporter.qualification import (
    _api_smoke_script,
    _copy_compiler_specializations,
)
from orchestrate.exporter.supply_chain import (
    build_push_and_sign_capsule_release,
    materialize_capsule_wheelhouse,
    publish_signed_supply_chain,
    read_signed_supply_chain,
    resolve_signed_capsule,
    sign_capsule_supply_chain,
    verify_capsule_supply_chain,
)
from orchestrate.exporter.verifier import _verify_python_closure
from orchestrate.task_contract import compile_task_contract
from tests import test_export_engine as export_fixture
from tests.test_compiler_specialization import _manifest as _compiler_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]
QWEN_TASK = export_fixture.TASK.replace(
    "gate_module: enginetailor.models.llama.gate",
    "gate_module: enginetailor.models.qwen3.gate",
).replace(
    'gate_command: "python -m enginetailor.models.llama.gate 128"',
    'gate_command: "python -m enginetailor.models.qwen3.gate 128"',
)


def _helper() -> export_fixture.ExportEngineTests:
    return export_fixture.ExportEngineTests(methodName="runTest")


def _write_json(path: Path, value: object) -> None:
    path.write_bytes(canonical_json_bytes(value))


def _refresh_manifest_file(
    bundle: Path,
    manifest: dict[str, object],
    relative: str,
) -> None:
    records = manifest["files"]
    assert isinstance(records, list)
    replacement = file_record(
        bundle / relative,
        relative_to=bundle,
        role=(
            "verification"
            if relative.startswith("verification/")
            else (
                "runtime-source"
                if relative.startswith("runtime/")
                else "bundle-infrastructure"
            )
        ),
    )
    for index, record in enumerate(records):
        assert isinstance(record, dict)
        if record["path"] == relative:
            records[index] = replacement
            return
    records.append(replacement)
    records.sort(key=lambda item: item["path"])


def _refresh_bundle_identity(
    bundle: Path,
    manifest: dict[str, object],
) -> None:
    source = manifest["source"]
    assert isinstance(source, dict)
    records = manifest["files"]
    assert isinstance(records, list)
    manifest["bundle_id"] = bundle_identity(
        source_tree=source["tree"],
        export_contract_sha256=source["export_contract_sha256"],
        qualification_receipt_sha256=source["qualification_receipt_sha256"],
        files=records,
    )
    manifest_path = bundle / "manifest.json"
    _write_json(manifest_path, manifest)
    (bundle / "MANIFEST.sha256").write_text(
        f"{sha256_file(manifest_path)}  manifest.json\n"
    )


def _make_v1_bundle(root: Path) -> Path:
    helper = _helper()
    _repo, _run, spec_path = helper._spec(root)
    helper._receipt(spec_path)
    return build(
        load_spec(spec_path, require_receipt=True),
        root / "bundle-v1",
        validate_control=False,
        import_check=False,
    )


def _make_v2_bundle(
    root: Path,
    *,
    compiler_manifest: Path | None = None,
    compiler_artifact_root: Path | None = None,
) -> tuple[Path, ExecutionPlan]:
    helper = _helper()
    repo, run = helper._repo(root, profile_name="qwen3")

    # The fixture repository must exercise the real plan parser used by an
    # exported runtime. Other profile files can remain inert source fixtures.
    for relative in (
        "enginetailor/accelerator.py",
        "enginetailor/engine_plan.py",
        "enginetailor/models/qwen3/plan.py",
        "enginetailor/plugin_sdk.py",
        "enginetailor/runtime/__init__.py",
        "enginetailor/runtime/abi.py",
        "enginetailor/runtime/contracts.py",
        "enginetailor/runtime/flashinfer_paged.py",
        "enginetailor/runtime/generation.py",
        "enginetailor/runtime/host.py",
        "enginetailor/runtime/model_registry.py",
        "enginetailor/runtime/observability.py",
        "enginetailor/runtime/paged_attention.py",
        "enginetailor/runtime/paged_kv.py",
        "enginetailor/runtime/paged_scheduler.py",
        "enginetailor/runtime/providers.py",
        "enginetailor/runtime/requests.py",
        "enginetailor/runtime/scheduler.py",
        "enginetailor/runtime/admission.py",
        "enginetailor/runtime/service_control.py",
        "enginetailor/runtime/structured_output.py",
        "enginetailor/runtime/torch_paged_kv.py",
        "enginetailor/artifacts/__init__.py",
        "enginetailor/artifacts/capsule.py",
        "enginetailor/artifacts/catalog.py",
        "enginetailor/artifacts/catalog_http.py",
        "enginetailor/versioned_snapshot_http.py",
        "enginetailor/artifacts/compiler_specialization.py",
        "enginetailor/artifacts/plugin_package.py",
        "enginetailor/artifacts/plan_envelope.py",
        "enginetailor/artifacts/supply_chain.py",
    ):
        (repo / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / relative, repo / relative)
    (repo / "enginetailor" / "models" / "qwen3" / "gate.py").write_text("print('GATE PASS — fixture')\n")
    helper._git(repo, "add", "enginetailor")
    helper._git(repo, "commit", "-m", "real execution plan parser")

    task = run / "TASK.md"
    task.write_text(QWEN_TASK)
    compiled = compile_task_contract(task, strict=True, repo_root=repo)
    (run / ".task-contract.json").write_bytes(canonical_json_bytes(compiled))

    options = RuntimeOptions.from_dict({"ENGINETAILOR_BP_SRC_SWIGLU": "0"})
    target = TargetSpec(
        model="Fixture-1B",
        hardware="Fixture GPU sm_100",
        workload="service concurrency=4 max_len=256",
        arch="qwen3",
        precision="bf16",
        device_kind="cuda",
        capacity=4,
        max_len=256,
        served_model_name="fixture",
    )
    capabilities = CapabilitySnapshot(
        device_kind="cuda",
        attributes=(
            ("compute_capability", "10.0"),
            ("cuda_runtime", "13.0"),
            ("device_name", "Fixture GPU"),
        ),
    )
    plan = compile_execution_plan(target, capabilities, options=options)
    plan_path = run / "execution-plan.json"
    plan_path.write_bytes(plan.to_json_bytes())

    spec_path = repo / "deploy" / "fixture-v2.toml"
    init_argv = [
            "init",
            "--name",
            "fixture",
            "--from-run",
            str(run),
            "--repo-root",
            str(repo),
            "--profile",
            "qwen3",
            "--served-model-name",
            "fixture",
            "--gpu-name",
            "Fixture GPU",
            "--compute-capability",
            "10.0",
            "--cuda-version",
            "13.0",
            "--capacity",
            "4",
            "--max-len",
            "256",
            "--execution-plan",
            str(plan_path),
            "--output",
            str(spec_path),
        ]
    if compiler_manifest is not None:
        assert compiler_artifact_root is not None
        init_argv.extend(
            [
                "--compiler-specializations",
                str(compiler_manifest),
                "--compiler-artifact-root",
                str(compiler_artifact_root),
            ]
        )
    rc = main(init_argv)
    assert rc == 0

    receipt_path = helper._receipt(spec_path)
    receipt = json.loads(receipt_path.read_text())
    spec = load_spec(spec_path)
    receipt["schema_version"] = 3
    receipt["runtime_abi"] = spec.data["runtime_abi"]
    receipt["runtime"] = {
        "profile": "qwen3",
        "arch": "qwen3",
        "environment": plan.model.options.to_dict(),
        "jit_policy": "runtime",
    }
    receipt["checks"]["api_smoke"]["argv"] = [
        "python",
        "-I",
        "-c",
        _api_smoke_script(
            repo / "fixture-worktree",
            arch="qwen3",
            model_dir=Path("/models/model"),
            capacity=4,
            max_len=256,
            served_model_name="fixture",
            execution_plan=receipt_path.parent / "execution-plan.json",
            execution_plan_hash=plan.plan_hash,
        ),
    ]
    receipt["execution_plan"] = {
        "plan_hash": plan.plan_hash,
        "sha256": sha256_file(plan_path),
    }
    if compiler_manifest is not None:
        compiler_assets, compiler_binding = _copy_compiler_specializations(
            spec,
            receipt_path.parent,
        )
        receipt["assets"].extend(compiler_assets)
        receipt["compiler_specializations"] = compiler_binding
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    (receipt_path.parent / "execution-plan.json").write_bytes(plan.to_json_bytes())
    _write_json(receipt_path, receipt)

    bundle = build(
        load_spec(spec_path, require_receipt=True),
        root / "bundle-v2",
        validate_control=False,
        import_check=False,
    )
    return bundle, plan


def _make_v3_llama_bundle(root: Path) -> tuple[Path, ExecutionPlan]:
    helper = _helper()
    repo, run = helper._repo(root, profile_name="llama")
    for relative in (
        "enginetailor/accelerator.py",
        "enginetailor/engine_plan.py",
        "enginetailor/models/llama/plan.py",
        "enginetailor/plugin_sdk.py",
        "enginetailor/runtime/__init__.py",
        "enginetailor/runtime/abi.py",
        "enginetailor/runtime/contracts.py",
        "enginetailor/runtime/flashinfer_paged.py",
        "enginetailor/runtime/generation.py",
        "enginetailor/runtime/host.py",
        "enginetailor/runtime/model_registry.py",
        "enginetailor/runtime/observability.py",
        "enginetailor/runtime/paged_attention.py",
        "enginetailor/runtime/paged_kv.py",
        "enginetailor/runtime/paged_scheduler.py",
        "enginetailor/runtime/providers.py",
        "enginetailor/runtime/requests.py",
        "enginetailor/runtime/scheduler.py",
        "enginetailor/runtime/admission.py",
        "enginetailor/runtime/service_control.py",
        "enginetailor/runtime/structured_output.py",
        "enginetailor/runtime/torch_paged_kv.py",
        "enginetailor/artifacts/__init__.py",
        "enginetailor/artifacts/capsule.py",
        "enginetailor/artifacts/catalog.py",
        "enginetailor/artifacts/catalog_http.py",
        "enginetailor/versioned_snapshot_http.py",
        "enginetailor/artifacts/compiler_specialization.py",
        "enginetailor/artifacts/plugin_package.py",
        "enginetailor/artifacts/plan_envelope.py",
        "enginetailor/artifacts/supply_chain.py",
    ):
        (repo / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / relative, repo / relative)
    helper._git(repo, "add", "enginetailor")
    helper._git(repo, "commit", "-m", "plan-aware Llama runtime")

    target = TargetSpec(
        model="Fixture-1B",
        hardware="Fixture GPU sm_100",
        workload="service concurrency=4 max_len=256",
        arch="llama",
        precision="bf16",
        device_kind="cuda",
        capacity=4,
        max_len=256,
        served_model_name="fixture",
    )
    capabilities = CapabilitySnapshot(
        device_kind="cuda",
        attributes=(
            ("compute_capability", "10.0"),
            ("cuda_runtime", "13.0"),
            ("device_name", "Fixture GPU"),
        ),
    )
    plan = compile_execution_plan(
        target,
        capabilities,
        options=RuntimeOptions.from_dict(
            {
                "ENGINETAILOR_BP_SRC_SWIGLU": "0",
                "ENGINETAILOR_LLAMA_DECODE_GEMM_FP8": "0",
            }
        ),
    )
    plan_path = run / "execution-plan.json"
    plan_path.write_bytes(plan.to_json_bytes())

    spec_path = repo / "deploy" / "fixture-llama-v3.toml"
    assert (
        main(
            [
                "init",
                "--name",
                "fixture-llama",
                "--from-run",
                str(run),
                "--repo-root",
                str(repo),
                "--profile",
                "llama",
                "--served-model-name",
                "fixture",
                "--gpu-name",
                "Fixture GPU",
                "--compute-capability",
                "10.0",
                "--cuda-version",
                "13.0",
                "--capacity",
                "4",
                "--max-len",
                "256",
                "--execution-plan",
                str(plan_path),
                "--output",
                str(spec_path),
            ]
        )
        == 0
    )

    spec = load_spec(spec_path)
    receipt_path = helper._receipt(spec_path)
    receipt = json.loads(receipt_path.read_text())
    receipt["schema_version"] = 3
    receipt["runtime"] = {
        "profile": "llama",
        "arch": "llama",
        "environment": plan.model.options.to_dict(),
        "jit_policy": "runtime",
    }
    receipt["runtime_abi"] = spec.data["runtime_abi"]
    receipt["checks"]["api_smoke"]["argv"] = [
        "python",
        "-I",
        "-c",
        _api_smoke_script(
            repo / "fixture-worktree",
            arch="llama",
            model_dir=Path("/models/model"),
            capacity=4,
            max_len=256,
            served_model_name="fixture",
            execution_plan=receipt_path.parent / "execution-plan.json",
            execution_plan_hash=plan.plan_hash,
        ),
    ]
    receipt["execution_plan"] = {
        "plan_hash": plan.plan_hash,
        "sha256": sha256_file(plan_path),
    }
    (receipt_path.parent / "execution-plan.json").write_bytes(plan.to_json_bytes())
    _write_json(receipt_path, receipt)
    bundle = build(
        load_spec(spec_path, require_receipt=True),
        root / "bundle-llama-v3",
        validate_control=False,
        import_check=False,
    )
    return bundle, plan


def test_v1_build_remains_plan_free_and_verifiable(tmp_path: Path) -> None:
    bundle = _make_v1_bundle(tmp_path)
    from orchestrate.exporter.verifier import verify_bundle

    manifest = verify_bundle(bundle)
    assert manifest["schema_version"] == 1
    assert "execution_plan" not in manifest
    assert not (bundle / "config" / "execution-plan.json").exists()
    assert "Engine.from_plan" not in (bundle / "engine.py").read_text()
    launcher = (bundle / "engine.py").read_text()
    assert launcher.count("_legacy_engine(") == 3


def test_historical_v1_launcher_remains_verifiable(tmp_path: Path) -> None:
    bundle = _make_v1_bundle(tmp_path)
    from orchestrate.exporter.verifier import verify_bundle

    (bundle / "engine.py").write_text(_launcher_v1_legacy_variant("Engine"))
    manifest = json.loads((bundle / "manifest.json").read_text())
    _refresh_manifest_file(bundle, manifest, "engine.py")
    _refresh_bundle_identity(bundle, manifest)

    assert verify_bundle(bundle)["schema_version"] == 1


def test_v3_llama_bundle_uses_plan_and_runtime_abi(tmp_path: Path) -> None:
    bundle, plan = _make_v3_llama_bundle(tmp_path)
    from orchestrate.exporter.verifier import verify_bundle

    manifest = verify_bundle(bundle)
    assert manifest["schema_version"] == 3
    assert manifest["runtime"]["arch"] == "llama"
    assert manifest["runtime_abi"] == CURRENT_RUNTIME_ABI.to_dict()
    assert manifest["execution_plan"]["plan_hash"] == plan.plan_hash
    launcher = (bundle / "engine.py").read_text()
    assert "Engine.from_plan" in launcher
    assert "CURRENT_RUNTIME_ABI.require_supports" in launcher


def test_v2_bundle_binds_one_canonical_plan_everywhere(
    tmp_path: Path,
) -> None:
    bundle, plan = _make_v2_bundle(tmp_path)
    from orchestrate.exporter.verifier import verify_bundle

    manifest = verify_bundle(bundle)
    plan_path = bundle / "config" / "execution-plan.json"
    raw = plan_path.read_bytes()
    assert raw == plan.to_json_bytes()
    assert ExecutionPlan.from_json_bytes(raw) == plan

    digest = sha256_file(plan_path)
    expected_manifest_binding = {
        "path": "config/execution-plan.json",
        "plan_hash": plan.plan_hash,
        "sha256": digest,
    }
    expected_portable_binding = {
        "plan_hash": plan.plan_hash,
        "sha256": digest,
    }
    contract = json.loads((bundle / "export-contract.json").read_text())
    receipt = json.loads((bundle / "verification" / "receipt.json").read_text())
    engine_config = json.loads((bundle / "config" / "engine.json").read_text())
    file_record_by_path = {item["path"]: item for item in manifest["files"]}

    assert manifest["schema_version"] == 3
    assert manifest["runtime_abi"] == CURRENT_RUNTIME_ABI.to_dict()
    assert engine_config["runtime_abi"] == CURRENT_RUNTIME_ABI.to_dict()
    assert contract["runtime_abi"] == CURRENT_RUNTIME_ABI.to_dict()
    assert receipt["runtime_abi"] == CURRENT_RUNTIME_ABI.to_dict()
    assert manifest["execution_plan"] == expected_manifest_binding
    assert engine_config["execution_plan"] == expected_manifest_binding
    assert contract["execution_plan"] == expected_portable_binding
    assert receipt["execution_plan"] == expected_portable_binding
    assert file_record_by_path["config/execution-plan.json"]["sha256"] == digest
    launcher = (bundle / "engine.py").read_text()
    assert "ExecutionPlan.from_json_bytes" in launcher
    assert "Engine.from_plan" in launcher


def test_v3_bundle_materializes_and_verifies_compiler_specializations(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "target-compiler-assets"
    specialization_manifest = _compiler_manifest(artifact_root)
    manifest_path = tmp_path / "compiler-specializations.json"
    manifest_path.write_bytes(specialization_manifest.to_json_bytes())

    bundle, _plan = _make_v2_bundle(
        tmp_path,
        compiler_manifest=manifest_path,
        compiler_artifact_root=artifact_root,
    )
    from orchestrate.exporter.verifier import verify_bundle

    manifest = verify_bundle(bundle)
    binding = {
        "path": "config/compiler-specializations.json",
        "sha256": specialization_manifest.manifest_sha256,
    }
    assert manifest["compiler_specializations"] == binding
    assert json.loads((bundle / "config/engine.json").read_text())[
        "compiler_specializations"
    ] == binding
    assert json.loads((bundle / "export-contract.json").read_text())[
        "compiler_specializations"
    ] == {"sha256": specialization_manifest.manifest_sha256}
    embedded = CompilerSpecializationManifest.from_json_bytes(
        (bundle / binding["path"]).read_bytes()
    )
    embedded.verify_artifacts(bundle)

    cubin = bundle / "runtime/compiler-specializations/attention/attention.cubin"
    cubin.write_bytes(b"tampered\n")
    with pytest.raises(ExportError, match="size differs|hash differs"):
        verify_bundle(bundle)


def test_rehashed_v2_launcher_bypass_is_rejected(tmp_path: Path) -> None:
    bundle, _plan = _make_v2_bundle(tmp_path)
    from orchestrate.exporter.verifier import verify_bundle

    (bundle / "engine.py").write_text("print('PLAN BYPASS')\n")
    manifest = json.loads((bundle / "manifest.json").read_text())
    _refresh_manifest_file(bundle, manifest, "engine.py")
    _refresh_bundle_identity(bundle, manifest)

    with pytest.raises(ExportError, match="canonical schema-V3 runtime"):
        verify_bundle(bundle)


def test_rehashed_v2_dead_code_plan_smoke_is_rejected(tmp_path: Path) -> None:
    bundle, _plan = _make_v2_bundle(tmp_path)
    from orchestrate.exporter.verifier import verify_bundle

    receipt_path = bundle / "verification" / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["checks"]["api_smoke"]["argv"][3] = (
        "from enginetailor.serve_openai import Engine\n"
        "engine=Engine.from_runtime_environment("
        "'qwen3','/models/model',256,4)\n"
        "if False:\n"
        " from enginetailor.engine_plan import ExecutionPlan\n"
        " ExecutionPlan.from_json_bytes(open('execution-plan.json','rb').read())\n"
        " Engine.from_plan(None,model_dir='/models/model')\n"
    )
    _write_json(receipt_path, receipt)
    manifest = json.loads((bundle / "manifest.json").read_text())
    source = manifest["source"]
    assert isinstance(source, dict)
    source["qualification_receipt_sha256"] = sha256_file(receipt_path)
    _refresh_manifest_file(bundle, manifest, "verification/receipt.json")
    _refresh_bundle_identity(bundle, manifest)

    with pytest.raises(ExportError, match="qualification API smoke"):
        verify_bundle(bundle)


def test_rehashed_v2_unplanned_source_selector_is_rejected(
    tmp_path: Path,
) -> None:
    bundle, _plan = _make_v2_bundle(tmp_path)
    from orchestrate.exporter.verifier import verify_bundle

    model = bundle / "runtime" / "enginetailor" / "models" / "qwen3" / "model.py"
    model.write_text(
        model.read_text()
        + "\nimport os\nUNPLANNED = os.environ.get('ENGINETAILOR_NEW_UNPLANNED')\n"
    )
    manifest = json.loads((bundle / "manifest.json").read_text())
    _refresh_manifest_file(bundle, manifest, "runtime/enginetailor/models/qwen3/model.py")
    _refresh_bundle_identity(bundle, manifest)

    with pytest.raises(ExportError, match="outside the execution-plan allowlist"):
        verify_bundle(bundle)


def test_v3_runtime_abi_is_bound_everywhere_and_fails_closed(
    tmp_path: Path,
) -> None:
    bundle, _plan = _make_v2_bundle(tmp_path)
    from orchestrate.exporter.verifier import verify_bundle

    incompatible = {"name": "enginetailor.runtime", "major": 2, "minor": 0}

    contract_path = bundle / "export-contract.json"
    contract = json.loads(contract_path.read_text())
    contract["runtime_abi"] = incompatible
    _write_json(contract_path, contract)
    contract_digest = sha256_file(contract_path)

    config_path = bundle / "config" / "engine.json"
    config = json.loads(config_path.read_text())
    config["runtime_abi"] = incompatible
    _write_json(config_path, config)

    receipt_path = bundle / "verification" / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["runtime_abi"] = incompatible
    receipt["export_contract_sha256"] = contract_digest
    _write_json(receipt_path, receipt)

    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["runtime_abi"] = incompatible
    manifest["source"]["export_contract_sha256"] = contract_digest
    manifest["source"]["qualification_receipt_sha256"] = sha256_file(receipt_path)
    for relative in (
        "config/engine.json",
        "export-contract.json",
        "verification/receipt.json",
    ):
        _refresh_manifest_file(bundle, manifest, relative)
    _refresh_bundle_identity(bundle, manifest)

    with pytest.raises(ExportError, match="Runtime ABI is incompatible"):
        verify_bundle(bundle)


def test_v3_bundle_seals_as_a_self_verifying_engine_capsule(
    tmp_path: Path,
) -> None:
    bundle, plan = _make_v2_bundle(tmp_path)
    capsule = seal_bundle(bundle, tmp_path / "capsule")

    descriptor = verify_capsule(capsule)
    assert (
        descriptor.bundle_id
        == json.loads((bundle / "manifest.json").read_text())["bundle_id"]
    )
    assert descriptor.plan_hash == plan.plan_hash
    assert descriptor.runtime_abi == CURRENT_RUNTIME_ABI
    assert descriptor.revision.startswith("weights-sha256:")
    assert (capsule / "payload" / "manifest.json").is_file()

    load_spec = resolve_capsule(capsule, model_dir=tmp_path / "weights")
    assert load_spec.descriptor == descriptor
    assert load_spec.execution_plan == plan
    assert load_spec.model_dir == str((tmp_path / "weights").resolve())

    wheelhouse = (tmp_path / "wheelhouse").resolve()
    wheelhouse.mkdir()
    (wheelhouse / "fixture-1.0-py3-none-any.whl").write_bytes(b"wheel")
    private_key = Ed25519PrivateKey.generate()
    signed = sign_capsule_supply_chain(
        capsule,
        wheelhouse=wheelhouse,
        oci_digest="sha256:" + "e" * 64,
        key_id="release-2026",
        private_key=private_key,
    )
    statement_path = publish_signed_supply_chain(
        signed, tmp_path / "fixture.supply-chain.json"
    )
    decoded = read_signed_supply_chain(statement_path)
    trust_store = {"release-2026": private_key.public_key()}
    assert (
        verify_capsule_supply_chain(
            capsule,
            signed=decoded,
            wheelhouse=wheelhouse,
            trust_store=trust_store,
        ).descriptor
        == descriptor
    )
    signed_load_spec = resolve_signed_capsule(
        capsule,
        model_dir=tmp_path / "weights",
        signed=decoded,
        wheelhouse=wheelhouse,
        trust_store=trust_store,
    )
    assert signed_load_spec.supply_chain == decoded
    assert signed_load_spec.wheelhouse_dir == str(wheelhouse)

    capsule_link = tmp_path / "capsule-link"
    capsule_link.symlink_to(capsule.name, target_is_directory=True)
    with pytest.raises(ExportError, match="unsafe"):
        verify_capsule(capsule_link)

    wheelhouse_link = tmp_path / "wheelhouse-link"
    wheelhouse_link.symlink_to(wheelhouse.name, target_is_directory=True)
    with pytest.raises(ExportError, match="must not be a symlink"):
        verify_capsule_supply_chain(
            capsule,
            signed=decoded,
            wheelhouse=wheelhouse_link,
            trust_store=trust_store,
        )

    (wheelhouse / "fixture-1.0-py3-none-any.whl").write_bytes(b"tampered")
    with pytest.raises(ExportError, match="wheelhouse differs"):
        verify_capsule_supply_chain(
            capsule,
            signed=decoded,
            wheelhouse=wheelhouse,
            trust_store=trust_store,
        )

    descriptor_path = capsule / "capsule.json"
    value = json.loads(descriptor_path.read_text())
    value["target"]["workload"] = "forged workload"
    _write_json(descriptor_path, value)
    with pytest.raises(ExportError, match="differs from its verified payload"):
        verify_capsule(capsule)


def test_capsule_wheelhouse_materialization_is_isolated_atomic_and_strict(
    tmp_path: Path,
    monkeypatch,
) -> None:
    bundle, _plan = _make_v2_bundle(tmp_path)
    capsule = seal_bundle(bundle, tmp_path / "capsule")
    commands: list[list[str]] = []

    class Completed:
        returncode = 0
        stdout = "downloaded"

    def fake_run(command, **kwargs):
        commands.append(command)
        assert kwargs == {
            "check": False,
            "stdout": __import__("subprocess").PIPE,
            "stderr": __import__("subprocess").STDOUT,
            "text": True,
        }
        destination = Path(command[command.index("--dest") + 1])
        (destination / "fixture-1.0-py3-none-any.whl").write_bytes(b"wheel")
        return Completed()

    real_subprocess = __import__("subprocess")

    class FakeSubprocess:
        PIPE = real_subprocess.PIPE
        STDOUT = real_subprocess.STDOUT
        run = staticmethod(fake_run)

    monkeypatch.setattr(
        "orchestrate.exporter.supply_chain.subprocess",
        FakeSubprocess,
    )
    output, lock = materialize_capsule_wheelhouse(
        capsule,
        tmp_path / "wheelhouse",
        index_url="https://packages.example/simple",
    )
    assert output == (tmp_path / "wheelhouse").resolve()
    assert [record.filename for record in lock.records] == [
        "fixture-1.0-py3-none-any.whl"
    ]
    assert commands[0][1:5] == ["-m", "pip", "download", "--isolated"]
    assert "--no-deps" in commands[0]
    assert "--only-binary=:all:" in commands[0]
    assert (output / lock.records[0].filename).is_file()

    with pytest.raises(FileExistsError):
        materialize_capsule_wheelhouse(
            capsule,
            output,
            index_url="https://packages.example/simple",
        )
    with pytest.raises(ExportError, match="credential-free HTTPS"):
        materialize_capsule_wheelhouse(
            capsule,
            tmp_path / "unsafe",
            index_url="https://user:secret@packages.example/simple",
        )
    with pytest.raises(ExportError, match="credential-free HTTPS"):
        materialize_capsule_wheelhouse(
            capsule,
            tmp_path / "unsafe-query",
            index_url="https://packages.example/simple?token=secret",
        )
    assert not (tmp_path / "unsafe").exists()
    with pytest.raises(ExportError, match="must not mutate"):
        materialize_capsule_wheelhouse(
            capsule,
            capsule / "wheelhouse",
            index_url="https://packages.example/simple",
        )
    assert not (tmp_path / "unsafe-query").exists()


def test_concrete_oci_publish_binds_builder_digest_and_provenance(
    tmp_path: Path,
    monkeypatch,
) -> None:
    bundle, _plan = _make_v2_bundle(tmp_path)
    capsule = seal_bundle(bundle, tmp_path / "capsule")
    wheelhouse = (tmp_path / "wheelhouse").resolve()
    wheelhouse.mkdir()
    (wheelhouse / "fixture.whl").write_bytes(b"wheel")
    builder = tmp_path / "docker"
    builder.write_text("#!/bin/sh\nexit 1\n")
    builder.chmod(0o755)
    commands = []
    inspections = []
    real_run = __import__("subprocess").run
    expected_digest = "sha256:" + "f" * 64

    class Completed:
        def __init__(self, returncode=0, stdout="published", stderr=b""):
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr

    def fake_run(command, **kwargs):
        if "imagetools" in command:
            inspections.append(command)
            return Completed(stdout=json.dumps(expected_digest))
        if "--push" not in command:
            return real_run(command, **kwargs)
        commands.append(command)
        assert "--provenance=mode=max" in command
        assert "--sbom=true" in command
        context = Path(command[-1])
        dockerfile = Path(command[command.index("--file") + 1]).read_text()
        assert "@sha256:" in dockerfile
        assert "--no-index --no-deps" in dockerfile
        assert "requirements-runtime.txt" in dockerfile
        assert (context / "capsule" / "payload" / "manifest.json").is_file()
        assert (context / "capsule" / "capsule.json").is_file()
        assert (context / "wheelhouse" / "fixture.whl").is_file()
        if len(commands) == 1:
            return Completed(returncode=1, stdout="temporary registry failure")
        metadata = Path(command[command.index("--metadata-file") + 1])
        metadata.write_text(json.dumps({"containerimage.digest": expected_digest}))
        return Completed()

    monkeypatch.setattr("orchestrate.exporter.supply_chain.subprocess.run", fake_run)
    private_key = Ed25519PrivateKey.generate()
    output, signed = build_push_and_sign_capsule_release(
        capsule,
        wheelhouse=wheelhouse,
        package_index_url="https://packages.example/simple",
        base_image="registry.example/cuda@sha256:" + "a" * 64,
        image_reference="registry.example/enginetailor/fixture:release",
        platform="linux/amd64",
        builder_executable=builder,
        key_id="release",
        private_key=private_key,
        output=tmp_path / "release-v2.supply-chain.json",
        max_push_attempts=2,
    )
    assert len(commands) == 2
    assert len(inspections) == 1
    inspected_reference = inspections[0][inspections[0].index("inspect") + 1]
    assert inspected_reference.endswith("@" + expected_digest)
    assert inspections[0][-2:] == ["--format", "{{json .Manifest.Digest}}"]
    assert signed.statement.oci_digest == expected_digest
    assert signed.statement.provenance is not None
    assert signed.statement.provenance.package_index_url == (
        "https://packages.example/simple"
    )
    assert read_signed_supply_chain(output) == signed
    with pytest.raises(FileExistsError):
        build_push_and_sign_capsule_release(
            capsule,
            wheelhouse=wheelhouse,
            package_index_url="https://packages.example/simple",
            base_image="registry.example/cuda@sha256:" + "a" * 64,
            image_reference="registry.example/enginetailor/fixture:release",
            platform="linux/amd64",
            builder_executable=builder,
            key_id="release",
            private_key=private_key,
            output=output,
        )
    assert len(commands) == 2


def test_oci_publish_faults_never_emit_a_signed_statement(
    tmp_path: Path,
    monkeypatch,
) -> None:
    bundle, _plan = _make_v2_bundle(tmp_path)
    capsule = seal_bundle(bundle, tmp_path / "capsule")
    wheelhouse = (tmp_path / "wheelhouse").resolve()
    wheelhouse.mkdir()
    (wheelhouse / "fixture.whl").write_bytes(b"wheel")
    builder = tmp_path / "docker"
    builder.write_text("#!/bin/sh\nexit 1\n")
    builder.chmod(0o755)
    private_key = Ed25519PrivateKey.generate()
    real_run = __import__("subprocess").run
    mode = {"value": "unauthorized"}

    class Completed:
        def __init__(self, returncode=0, stdout="", stderr=b""):
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr

    def fake_run(command, **kwargs):
        if "imagetools" in command:
            if mode["value"] == "inspect-failure":
                return Completed(returncode=1, stdout="registry unavailable")
            if mode["value"] == "inspect-malformed":
                return Completed(stdout="not-json")
            return Completed(stdout=json.dumps("sha256:" + "d" * 64))
        if "--push" not in command:
            return real_run(command, **kwargs)
        if mode["value"] == "unauthorized":
            return Completed(returncode=1, stdout="unauthorized")
        metadata = Path(command[command.index("--metadata-file") + 1])
        if mode["value"] == "malformed":
            metadata.write_text("{}")
        else:
            metadata.write_text(
                json.dumps({"containerimage.digest": "sha256:" + "e" * 64})
            )
        return Completed(stdout="published")

    monkeypatch.setattr("orchestrate.exporter.supply_chain.subprocess.run", fake_run)

    def publish(name: str, *, attempts: int = 1):
        return build_push_and_sign_capsule_release(
            capsule,
            wheelhouse=wheelhouse,
            package_index_url="https://packages.example/simple",
            base_image="registry.example/cuda@sha256:" + "a" * 64,
            image_reference="registry.example/enginetailor/fixture:release",
            platform="linux/amd64",
            builder_executable=builder,
            key_id="release",
            private_key=private_key,
            output=tmp_path / f"{name}.supply-chain.json",
            max_push_attempts=attempts,
        )

    with pytest.raises(ExportError, match="after 2 attempt"):
        publish("unauthorized", attempts=2)
    assert not (tmp_path / "unauthorized.supply-chain.json").exists()

    mode["value"] = "malformed"
    with pytest.raises(ExportError, match="valid image digest"):
        publish("malformed")
    assert not (tmp_path / "malformed.supply-chain.json").exists()

    mode["value"] = "mismatch"
    with pytest.raises(ExportError, match="differs from builder metadata"):
        publish("mismatch")
    assert not (tmp_path / "mismatch.supply-chain.json").exists()

    mode["value"] = "inspect-failure"
    with pytest.raises(ExportError, match="manifest verification failed"):
        publish("inspect-failure")
    assert not (tmp_path / "inspect-failure.supply-chain.json").exists()

    mode["value"] = "inspect-malformed"
    with pytest.raises(ExportError, match="invalid manifest digest"):
        publish("inspect-malformed")
    assert not (tmp_path / "inspect-malformed.supply-chain.json").exists()

    with pytest.raises(ExportError, match=r"integer in \[1, 5\]"):
        publish("invalid-attempts", attempts=0)
    assert not (tmp_path / "invalid-attempts.supply-chain.json").exists()


def test_legacy_bundle_cannot_be_relabelled_as_a_capsule(tmp_path: Path) -> None:
    bundle = _make_v1_bundle(tmp_path)
    with pytest.raises(ExportError, match="Export-V3"):
        seal_bundle(bundle, tmp_path / "legacy-capsule")


def test_capsule_supply_chain_cli_uses_explicit_pem_trust_and_fails_closed(
    tmp_path: Path,
    capsys,
) -> None:
    bundle, _plan = _make_v2_bundle(tmp_path)
    capsule = seal_bundle(bundle, tmp_path / "capsule")
    wheelhouse = (tmp_path / "wheelhouse").resolve()
    wheelhouse.mkdir()
    (wheelhouse / "fixture.whl").write_bytes(b"wheel")
    private = Ed25519PrivateKey.generate()
    private_path = tmp_path / "release-private.pem"
    public_path = tmp_path / "release-public.pem"
    private_path.write_bytes(
        private.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    public_path.write_bytes(
        private.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    statement = tmp_path / "release.supply-chain.json"
    assert main(
        [
            "sign-capsule",
            str(capsule),
            "--wheelhouse",
            str(wheelhouse),
            "--oci-digest",
            "sha256:" + "e" * 64,
            "--key-id",
            "release",
            "--private-key",
            str(private_path),
            "--output",
            str(statement),
        ]
    ) == 0
    assert main(
        [
            "verify-capsule-supply-chain",
            str(capsule),
            "--statement",
            str(statement),
            "--wheelhouse",
            str(wheelhouse),
            "--trusted-key",
            f"release={public_path}",
        ]
    ) == 0

    wrong_public = tmp_path / "wrong-public.pem"
    wrong_public.write_bytes(
        Ed25519PrivateKey.generate().public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    assert main(
        [
            "verify-capsule-supply-chain",
            str(capsule),
            "--statement",
            str(statement),
            "--wheelhouse",
            str(wheelhouse),
            "--trusted-key",
            f"release={wrong_public}",
        ]
    ) == 1
    assert "signature is invalid" in capsys.readouterr().err


def test_rebound_plan_with_recomputed_outer_hashes_fails_semantic_binding(
    tmp_path: Path,
) -> None:
    bundle, _plan = _make_v2_bundle(tmp_path)
    from orchestrate.exporter.verifier import verify_bundle

    plan_path = bundle / "config" / "execution-plan.json"
    value = json.loads(plan_path.read_text())
    value["target_spec"]["served_model_name"] = "forged-model"
    value.pop("plan_hash")
    forged = ExecutionPlan.from_dict(value)
    plan_path.write_bytes(forged.to_json_bytes())
    digest = sha256_file(plan_path)
    manifest_binding = {
        "path": "config/execution-plan.json",
        "plan_hash": forged.plan_hash,
        "sha256": digest,
    }
    portable_binding = {
        "plan_hash": forged.plan_hash,
        "sha256": digest,
    }

    contract_path = bundle / "export-contract.json"
    contract = json.loads(contract_path.read_text())
    contract["execution_plan"] = portable_binding
    _write_json(contract_path, contract)
    contract_digest = sha256_file(contract_path)

    config_path = bundle / "config" / "engine.json"
    config = json.loads(config_path.read_text())
    config["execution_plan"] = manifest_binding
    _write_json(config_path, config)

    receipt_path = bundle / "verification" / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["execution_plan"] = portable_binding
    receipt["export_contract_sha256"] = contract_digest
    _write_json(receipt_path, receipt)

    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["execution_plan"] = manifest_binding
    manifest["source"]["export_contract_sha256"] = contract_digest
    manifest["source"]["qualification_receipt_sha256"] = sha256_file(receipt_path)
    for relative in (
        "config/execution-plan.json",
        "config/engine.json",
        "export-contract.json",
        "verification/receipt.json",
    ):
        _refresh_manifest_file(bundle, manifest, relative)
    _refresh_bundle_identity(bundle, manifest)

    with pytest.raises(
        ExportError,
        match=(
            "plan-aware qualification API smoke is not the canonical plan lane|"
            "execution-plan target differs from export target: served_model_name"
        ),
    ):
        verify_bundle(bundle)


def test_v1_rejects_an_extra_execution_plan_even_after_rehash(
    tmp_path: Path,
) -> None:
    bundle = _make_v1_bundle(tmp_path)
    from orchestrate.exporter.verifier import verify_bundle

    extra = bundle / "config" / "execution-plan.json"
    extra.write_bytes(canonical_json_bytes({"not": "a v1 file"}))
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    _refresh_manifest_file(bundle, manifest, "config/execution-plan.json")
    _refresh_bundle_identity(bundle, manifest)

    with pytest.raises(ExportError, match="bundle file closure differs"):
        verify_bundle(bundle)


def test_v2_launcher_template_is_generated_without_mutating_v1() -> None:
    launcher = _launcher_v2()
    compile(launcher, "generated-v2-engine.py", "exec")
    assert launcher == _launcher_v2()
    assert "ExecutionPlan.from_json_bytes" in launcher
    assert "config/execution-plan.json" in launcher
    assert launcher.count("Engine.from_plan") == 2
    assert "Engine.from_plan" not in _LAUNCHER
    assert _LAUNCHER.count("_legacy_engine(") == 3

    launcher_v3 = _launcher_v3()
    compile(launcher_v3, "generated-v3-engine.py", "exec")
    assert "CURRENT_RUNTIME_ABI.require_supports" in launcher_v3
    assert "bundle manifest schema 3" in launcher_v3


def test_static_closure_rejects_missing_selected_model(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    serve = bundle / "runtime" / "enginetailor" / "serve_openai.py"
    serve.parent.mkdir(parents=True)
    serve.write_text(
        "def load_model():\n"
        "    from .models.qwen3.model import Qwen3\n"
        "    return Qwen3\n"
    )
    records = [{"path": "runtime/enginetailor/serve_openai.py"}]

    with pytest.raises(
        ExportError,
        match=r"enginetailor\.serve_openai -> enginetailor\.models\.qwen3\.model",
    ):
        _verify_python_closure(bundle, records, profile("qwen3"))

    # The same lazy import is intentionally unreachable in a Llama-only
    # closure, so omitting the unselected family remains valid.
    _verify_python_closure(bundle, records, profile("llama"))
