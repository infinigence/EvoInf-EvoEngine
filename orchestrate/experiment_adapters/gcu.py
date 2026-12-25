"""Enflame GCU launch wiring; hardware qualification remains a campaign gate."""
import json
import os

from orchestrate.experiment_target import device_run, resolve_hf


def validate(target):
    from orchestrate.reproduce_campaign import ReproductionError
    if (target.accelerator != "gcu" or target.experiment["resources"]["mode"] != "lock"
            or target.repo_id != "Qwen/Qwen3-8B"
            or target.revision != "b968826d9c46dd6066d109eabc6255188de91218"
            or target.experiment["semantic"]["baseline_variant"] != "public"
            or target.experiment["semantic"]["candidate_variant"] != "public"):
        raise ReproductionError("gcu requires the pinned Qwen3-8B BF16 public path and lock resource mode")
    w = target.workload
    if (set(w) != {"batch", "prompt_tokens", "steps", "max_context"}
            or any(type(x) is not int or x < 1 for x in w.values())
            or w["batch"] != 1 or w["max_context"] < w["prompt_tokens"] + w["steps"]):
        raise ReproductionError("gcu requires positive b1 generation dimensions and sufficient context")


def semantic_runtime(target):
    return "gcu"


def resolve_model(target, python, offline, run):
    return resolve_hf(target, python, offline, run)


def preflight(target, python, run):
    from orchestrate.reproduce_campaign import ReproductionError
    probe_env = None
    if target.experiment["resources"]["mode"] == "lock" and "ENFLAME_VISIBLE_DEVICES" not in os.environ:
        probe_env = {**os.environ, "ENFLAME_VISIBLE_DEVICES": str(target.gpu_index)}
    output = device_run(target, [str(python), "-c", (
        "import json, torch, torch_gcu; "
        "assert torch.gcu.is_available(), 'GCU unavailable'; "
        "count = torch.gcu.device_count(); "
        "assert count == 1, 'one admitted GCU required'; "
        "print('ENGINETAILOR_DEVICE=' + json.dumps({'count': count}))"
    )], run=run, env=probe_env, capture=True).stdout
    rows = [line.removeprefix("ENGINETAILOR_DEVICE=") for line in output.splitlines()
            if line.startswith("ENGINETAILOR_DEVICE=")]
    if len(rows) != 1:
        raise ReproductionError("GCU probe did not return exactly one device identity")
    observed = json.loads(rows[0])
    if observed.get("count") != 1:
        raise ReproductionError("GCU probe device count mismatch")
