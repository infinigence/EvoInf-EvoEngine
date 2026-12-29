"""Reviewed experiment configuration and resource admission, independent of runtime."""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(data, *, root, target_type, error):
    required = {"schema_version", "name", "target_id", "objective", "environment_lock",
                "model", "hardware", "workload", "accelerator", "budget", "experiment"}
    if set(data) != required:
        raise error("schema_version=2 requires exactly: " + ", ".join(sorted(required)))

    def fields(value, keys, label):
        if not isinstance(value, dict) or set(value) != set(keys.split()):
            raise error(f"{label} requires exactly: {keys}")

    def file(raw):
        if not isinstance(raw, str):
            raise error("file paths must be strings")
        path = (root / raw).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise error(f"file must exist inside repository: {raw}")
        return path

    for key in ("name", "target_id"):
        if not isinstance(data[key], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", data[key]) or ".." in data[key]:
            raise error(f"invalid {key}")
    model, hw, acc, budget, exp = (data[k] for k in ("model", "hardware", "accelerator", "budget", "experiment"))
    if not isinstance(model, dict) or set(model) not in ({"repo_id", "revision"}, {"repo_id", "revision", "manifest_sha256"}):
        raise error("model requires repo_id/revision and may pin manifest_sha256")
    manifest = model.get("manifest_sha256", "")
    if "manifest_sha256" in model and (not isinstance(manifest, str) or not re.fullmatch(r"[0-9a-f]{64}", manifest)):
        raise error("checkpoint manifest must be a full lowercase SHA256")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", str(model["repo_id"])) or not re.fullmatch(r"[0-9a-f]{40}", str(model["revision"])):
        raise error("model requires repository identity and exact 40-hex revision")
    fields(hw, "device_name memory_bytes", "hardware")
    fields(acc, "kind index lock", "accelerator")
    # CUDA targets declare their board class here ("sm100", "sm103"), the token
    # enginetailor/capability.py derives from compute capability. The vendor's
    # reported product name is machine-local and never pinned in this public tree.
    if not isinstance(hw["device_name"], str) or not hw["device_name"] or type(hw["memory_bytes"]) is not int or hw["memory_bytes"] < 1:
        raise error("hardware must pin a device class and positive memory_bytes")
    if not isinstance(acc["kind"], str) or not acc["kind"] or type(acc["index"]) is not int or acc["index"] < 0:
        raise error("accelerator requires a kind and nonnegative logical index")
    if not isinstance(acc["lock"], str) or (acc["lock"] and not Path(acc["lock"]).expanduser().is_absolute()):
        raise error("accelerator.lock must be an absolute path or empty for broker admission")
    if not isinstance(data["workload"], dict) or not data["workload"]:
        raise error("workload must be a nonempty adapter-specific object")
    if not isinstance(budget, dict) or set(budget) not in ({"max_tasks", "max_wall_hours", "max_parallel_workers"},
                          {"max_tasks", "max_wall_hours", "max_parallel_workers", "worker_timeout_hours"}):
        raise error("invalid budget fields")
    if "worker_timeout_hours" in budget:
        timeout = budget["worker_timeout_hours"]
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise error("worker_timeout_hours must be finite and positive")
    if any(type(budget[k]) is not int or budget[k] < 1 for k in ("max_tasks", "max_parallel_workers")) or budget["max_parallel_workers"] > budget["max_tasks"]:
        raise error("invalid task/worker budget")
    hours = budget["max_wall_hours"]
    if type(hours) not in (int, float) or not math.isfinite(hours) or hours <= 0:
        raise error("max_wall_hours must be finite and positive")
    fields(exp, "adapter python source resources semantic intake require_vendor_closure", "experiment")
    if not isinstance(exp["adapter"], str) or not re.fullmatch(r"[a-z][a-z0-9_]*", exp["adapter"]):
        raise error("adapter must name a reviewed orchestrate.experiment_adapters module")
    if not isinstance(exp["python"], str) or not re.fullmatch(r"3\.\d+(?:\.\d+)?", exp["python"]):
        raise error("experiment.python must pin a Python version")
    if type(exp["require_vendor_closure"]) is not bool:
        raise error("require_vendor_closure must be boolean")
    fields(exp["source"], "kind ref", "source")
    if exp["source"]["kind"] not in {"base", "existing"} or not isinstance(exp["source"]["ref"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9/._-]*", exp["source"]["ref"]):
        raise error("source requires kind base/existing and a Git ref")
    res = exp["resources"]
    if (not isinstance(res, dict) or set(res) not in ({"mode", "queue_timeout", "run_timeout"},
            {"mode", "queue_timeout", "run_timeout", "device_access"})):
        raise error("resources requires mode/timeouts and optional device_access")
    queued = "device_access" in res
    if queued and (res["device_access"] != "queue" or res["mode"] != "lock"):
        raise error("queue-mediated device access requires explicit lock mode")
    if res["mode"] not in {"lock", "broker"} or any(type(res[k]) is not int or res[k] < 1 for k in ("queue_timeout", "run_timeout")):
        raise error("resources requires lock/broker mode and positive timeouts")
    if res["mode"] == "lock" and (not acc["lock"] or not queued and budget["max_parallel_workers"] != 1):
        raise error("lock admission requires an explicit lock and one worker")
    if res["mode"] == "broker" and (acc["lock"] or acc["index"] != 0):
        raise error("broker owns physical devices: use logical index 0 and an empty lock")
    fields(exp["semantic"], "suite baseline_variant candidate_variant", "semantic")
    for key in ("baseline_variant", "candidate_variant"):
        if not isinstance(exp["semantic"][key], str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", exp["semantic"][key]):
            raise error(f"invalid semantic {key}")
    file(exp["semantic"]["suite"])
    file(exp["intake"])
    target = target_type(data["name"], data["target_id"], file(data["objective"]), file(data["environment_lock"]),
                         model["repo_id"], model["revision"], hw["device_name"], hw["memory_bytes"],
                         data["workload"], acc["kind"], acc["index"], str(Path(acc["lock"]).expanduser()) if acc["lock"] else "",
                         budget, hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest(), exp,
                         checkpoint_manifest=manifest)
    adapter(target).validate(target)
    return target


def adapter(target):
    """Resolve the reviewed launch adapter for a target.

    A target that ships ``targets/<target_id>/adapter.py`` owns its own adapter;
    otherwise the named reviewed module in ``orchestrate.experiment_adapters`` is
    used. Both expose validate, preflight, resolve_model and semantic_runtime.
    """
    local = ROOT / "targets" / target.target_id / "adapter.py"
    if local.is_file():
        return _load_target_adapter(target.target_id, local)
    return importlib.import_module("orchestrate.experiment_adapters." + target.experiment["adapter"])


def _load_target_adapter(target_id, path):
    name = "enginetailor_target_adapter_" + re.sub(r"\W", "_", target_id)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def environment(target):
    from enginetailor.accelerator import visible_devices_env
    from orchestrate import reproduce_campaign as repro
    exp = target.experiment
    result = {"ENGINETAILOR_GPU_ALLOCATOR": "broker" if exp["resources"]["mode"] == "broker" else "local",
              "ENGINETAILOR_DEVICE_ACCESS": exp["resources"].get("device_access", "direct"),
              "ENGINETAILOR_ACCELERATOR_KIND": target.accelerator,
              "ENGINETAILOR_ACCELERATOR_LOCK": target.lock,
              "ENGINETAILOR_REQUIRE_VENDOR_CLOSURE": "1" if exp["require_vendor_closure"] else "0",
              "ENGINETAILOR_SEMANTIC_RUNTIME": adapter(target).semantic_runtime(target),
              "ENGINETAILOR_SEMANTIC_SUITE": str((repro.REPO / exp["semantic"]["suite"]).resolve()),
              "ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT": exp["semantic"]["candidate_variant"]}
    vis_env = visible_devices_env(target.accelerator) if target.accelerator else None
    if vis_env:
        result["ENGINETAILOR_VISIBLE_DEVICES_ENV"] = vis_env
    if result["ENGINETAILOR_GPU_ALLOCATOR"] == "broker":
        from orchestrate.campaign.broker import configuration
        configuration(os.environ)  # Fail before initialization when host admission is missing.
    if result["ENGINETAILOR_DEVICE_ACCESS"] == "queue":
        if target.config_path is None:
            raise repro.ReproductionError("queue target requires its reviewed config path")
        result.update(ENGINETAILOR_MEASUREMENT_CONFIG=str(target.config_path),
                      ENGINETAILOR_MEASUREMENT_CONFIG_SHA256=target.config_sha256)
    return result


def device_run(target, argv, *, run, env=None, capture=False, locks_internally=False):
    """One resource boundary for device probes and frozen original generation."""
    from orchestrate import reproduce_campaign as repro
    env = dict(os.environ if env is None else env)
    env.update(environment(target))
    resources = target.experiment["resources"]
    if resources.get("device_access") == "queue":
        from orchestrate.campaign.state import TERMINAL_STATES
        state_path = repro._state_path(target)
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if any(task.get("status") not in TERMINAL_STATES for task in state.get("tasks", {}).values()):
                raise repro.ReproductionError("initial preparation cannot run beside queue authors; resume the existing campaign loop")
    if resources["mode"] == "broker":
        from enginetailor.accelerator import device_visibility_exports
        from orchestrate.campaign.broker import command, receipt
        argv = command(env, label=f"{target.name}-prepare", mode="exclusive",
                       queue_timeout=resources["queue_timeout"], run_timeout=resources["run_timeout"],
                       cwd=repro.REPO, argv=argv)
        # CPU shield only; physical placement is exclusively owned by the broker.
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        if target.accelerator:
            env.update(device_visibility_exports(target.accelerator, "", shield=True))
        completed = run(argv, env=env, capture=True)
        proof = receipt((completed.stdout or "") + (completed.stderr or ""))
        if proof is None or proof[2:] != ("completed", 0):
            raise repro.ReproductionError("broker did not return a completed lease receipt")
        print(f"broker evidence: job={proof[0]} devices={proof[1]} state={proof[2]}")
        if not capture:
            print(completed.stdout)
        return completed
    if not locks_internally:
        Path(target.lock).parent.mkdir(parents=True, exist_ok=True)
        argv = [env.get("ENGINETAILOR_PYTHON", sys.executable),
                "-m", "orchestrate.lock_run", "--lock", target.lock, "--", *argv]
    return run(argv, env=env, capture=capture)


def check_packages(target, python, run):
    run([str(python), "-c", "import importlib.metadata as m,pathlib,sys; "
         "pins=[s.strip().split('==',1) for s in pathlib.Path(sys.argv[1]).read_text().splitlines() if s.strip() and not s.lstrip().startswith('#')]; "
         "assert all(len(p)==2 for p in pins), 'lock must contain exact name==version pins'; "
         "bad=[f'{n}: expected {v}, found {m.version(n)}' for n,v in pins if m.version(n)!=v]; "
         "assert not bad, '; '.join(bad)", str(target.environment_lock)], capture=True)


def resolve_hf(target, python, offline, run):
    """Standard HF cache or explicit snapshot, with no host-specific search path."""
    from orchestrate import reproduce_campaign as repro
    raw = os.environ.get("ENGINETAILOR_MODEL_DIR")
    if raw:
        path = Path(raw).expanduser().resolve()
    else:
        out = run([str(python), "-c", "from huggingface_hub import snapshot_download; "
                   f"print(snapshot_download(repo_id={target.repo_id!r}, revision={target.revision!r}, local_files_only={offline!r}))"], capture=True)
        path = Path(out.stdout.strip().splitlines()[-1]).resolve()
    if not (path / "config.json").is_file():
        raise repro.ReproductionError("snapshot lacks config.json")
    if target.checkpoint_manifest:
        from enginetailor.snapshot import snapshot_manifest
        if snapshot_manifest(path)[0] != target.checkpoint_manifest:
            raise repro.ReproductionError("checkpoint content differs from the reviewed manifest")
    elif path.name != target.revision:
        raise repro.ReproductionError("use the pinned HF snapshots/<revision> directory with config.json")
    if not any(path.glob("*.safetensors")):
        raise repro.ReproductionError("snapshot has no safetensors weights")
    return path


def queued_target(st, *, repository: Path):
    """Only an explicit reviewed target declaration enables author admission."""
    if os.environ.get("ENGINETAILOR_DEVICE_ACCESS", "direct") != "queue":
        return None
    from orchestrate import reproduce_campaign as repro
    path = Path(os.environ.get("ENGINETAILOR_MEASUREMENT_CONFIG", ""))
    if not path.is_absolute() or not path.resolve().is_relative_to(repository.resolve()):
        raise ValueError("queue admission requires a reviewed repository target config")
    target = repro.load_target(path)
    if (not target.experiment or target.config_sha256 != os.environ.get("ENGINETAILOR_MEASUREMENT_CONFIG_SHA256")
            or target.target_id != st.target_identity.get("id")
            or target.experiment["resources"].get("device_access") != "queue"
            or target.experiment["resources"]["mode"] != "lock"
            or target.budget["max_parallel_workers"] < int(st.budget.get("max_parallel_workers", 1))):
        raise ValueError("queue admission differs from the reviewed target configuration")
    return target
