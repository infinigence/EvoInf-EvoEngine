---
task_contract_version: 2
worker_executor: hiker
change_class: protected_infrastructure
integration_policy: owner_review
source_change_paths: "enginetailor/models/{{FAM}}/__init__.py, enginetailor/models/{{FAM}}/model.py, enginetailor/models/{{FAM}}/loader.py, enginetailor/models/{{FAM}}/gate.py, enginetailor/models/{{FAM}}/bench.py, orchestrate/guard.py, orchestrate/gate_registry.py"
model: "{{MODEL}}"                     # repo id + exact revision/commit
hardware: "{{HARDWARE}}"               # e.g. 1x NVIDIA SM100 sm_100
workload: "{{WORKLOAD}}"
primary_metric: "{{PRIMARY}}"
metric_direction: "{{DIRECTION}}"      # lower | higher
benchmark_command: "python -m enginetailor.models.{{FAM}}.bench"
benchmark_repeats: 5
noise_budget: "{{NOISE}}"
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: "{{BACKLOG_ID}}"
backlog_status: ELIGIBLE
floor_item: "0.2"
recipe_ids: "{{RECIPE_IDS}}"           # existing recipes/INDEX.md ids, or none
# 0, not 1: Stage-1 runs outside a campaign, so no `cli set-direction` can
# register a direction_id. With 1 and no id, direction_outcome.py:46-56 requires
# RESULT direction_id to be both non-empty and equal to the TASK's empty value,
# which no value satisfies and which blocks worker_handoff at the very end.
direction_policy_version: 0
win_bar: "ENABLE = pinned-env closure green + exact checkpoint load + HF cross-check reported + family gate PASS + median5 baseline + stage profile; stretch WIN = correctness-gated >=5% {{PRIMARY}} over the frozen eager anchor"
headroom_citation: "new family bring-up: no EngineTailor tip exists; {{ARCH_FACTS}} — the profile must separate launch, GEMM, and HBM headroom before any optimization claim"
budget_limit: "one worker, <={{HOURS}}h wall, <=3 optimization candidates; finish ENABLE before any stretch optimization"
gate_module: "enginetailor.models.{{FAM}}.gate"
gate_command: "python -m enginetailor.models.{{FAM}}.gate"
precision: bf16
fp8_baseline_attr: ""
---

# TASK: Bring up {{MODEL}} inside EngineTailor on {{HARDWARE}}

**Slug:** `{{SLUG}}`
**Role:** new model family substrate + correctness oracle + baseline/profile
**Weights:** `$ENGINETAILOR_MODEL_DIR`, revision `{{REVISION}}`
**Pinned environment:** `{{ENV_PATH}}`
**Reference family to copy from:** `enginetailor/models/llama/model.py`, `enginetailor/models/llama/gate.py`, `enginetailor/models/llama/gate_hf.py`, `enginetailor/models/llama/bench.py`

## 0. How this task is run — read first

This is **Stage 1**, and it is a bootstrap exception to the v2 dispatcher.
`enginetailor.models.{{FAM}}.gate` cannot already be registered before the family exists, so
`orchestrate/campaign/dispatch.py` will refuse this task by construction
(`change_class: protected_infrastructure`). The owner runs it, or closely
supervises one agent running it, on a feature branch of `main`:

```bash
git switch -c bringup/{{SLUG}} main
```

Do not send an unregistered judge through the ordinary optimization
dispatcher. Record the exact bring-up source, the independent reference
cross-check and the reviewed gate registration before any campaign starts.

Copy the Llama family (`enginetailor/models/llama/`), the smallest complete
family. The other families on `main` show device-specific variants; read them
only for the parts your target shares.

The declared change class and exact `source_change_paths` are **binding**.
The branch is `owner_review` only; do not claim automatic integration.

## 1. Step 0 — environment closure, before anything else

Run this first and stop if it fails. On a CUDA host:

```bash
python scripts/probe_vendor_env.py --require --out vendor-env.md
```

The probe covers the shared CUDA stack (Torch, FlashInfer, DeepGEMM and
friends), so on other platforms `--require` fails by design. There, and for
every family-specific package on any platform, import each dependency
explicitly and record the versions:

```bash
python -c "import importlib.metadata as m; [print(p, m.version(p)) for p in ('torch', 'safetensors', 'tokenizers')]" > vendor-env.md
```

Every recorded Phase-0 failure on a new target in this repo was a vendor
closure failure, not a modelling failure — `flash_attn`, `qwen_vl_utils`,
`torchdiffeq`, `flashinfer`, and a `PYTHONPATH` that omitted the repo root, six
STOP/FAIL runs across Thor and Orin. Import every dependency the gate and the
bench will touch, in the pinned environment, and record the result **before**
loading weights. A missing import discovered after an hour of work is the
default outcome here, not an edge case.

## 2. Deliverables

Copy the Llama family's shape; do not invent a new one.

| File | Contract |
|---|---|
| `enginetailor/models/{{FAM}}/loader.py` | optional: resolve + load the pinned revision. Llama loads through `enginetailor/checkpoint.py` from its gate and bench instead. **No eager heavy imports**: import Torch and model libraries inside functions so `enginetailor.smoke` stays CPU-only |
| `enginetailor/models/{{FAM}}/model.py` | the frozen eager reference `forward` (the oracle) + a separate candidate dispatch seam |
| `enginetailor/models/{{FAM}}/gate.py` | acceptance gate. Must print **exactly one** line matching `^(GATE\|CONTROL) (PASS\|FAIL)` (`_VERDICT_RE` in `orchestrate/acceptance_runner.py`) |
| `enginetailor/models/{{FAM}}/bench.py` | `{{PRIMARY}}`, median of 5, with per-repeat samples retained |
| `orchestrate/gate_registry.py` | one `GATES` entry: exact `precisions` + `allowed_flags` your gate CLI accepts |
| `orchestrate/guard.py` | one `MODEL_SPECS` entry naming the frozen oracle symbols |

Both registry edits must be **additive** — do not modify an existing family's
entry. The two diffs together should be under ~15 lines; the owner reads them.

If a family-specific env var is needed at verify time, say so explicitly in
RESULT.md: `_prepare_dispatch_plan` in `orchestrate/campaign/dispatch.py` must pass it through, or
the gate silently verifies the wrong variant.

## 3. The oracle must not validate itself

**Report the agreement of your new oracle against the HF reference
implementation, as a number, in RESULT.md.**

This is the one non-negotiable artifact of this task. In the Llama-3.1-8B
bring-up (run record not distributed), the worker reported 127/128 agreement — but
that compared the candidate against *its own* newly written oracle. Measured
against HF, the oracle itself was 125/128 = **97.7%**, below the 98% bar. The
result was overturned in review and needed a second recovery run.

Use **`enginetailor/hf_crosscheck.py`**. It is family-agnostic and already implements
both comparison classes and the report format:

```python
from enginetailor.hf_crosscheck import compare_tokens, compare_tensors, report

# discrete families (token top-1, bar 0.98)
checks = [compare_tokens(enginetailor_tokens, hf_tokens, label="enginetailor oracle vs HF")]
# continuous families — actions, latents, frames (rel-L2 8e-3 + cosine 0.999)
checks = compare_tensors(enginetailor_out, hf_out, label="enginetailor oracle vs reference")

raise SystemExit(report(checks, title="{{FAM}} bootstrap",
                        reference="<what you loaded independently>"))
```

Pick the comparator that matches your output type. A world/video/VLA model is
continuous, so top-1 does not apply (the Pi0.5 and Wall-OSS gates in the full
repository use the tensor comparator). `enginetailor/models/llama/gate_hf.py` is the worked example of the
surrounding flow: load the reference, record its trajectory, free it, then build
the enginetailor path.

Report the number whatever it is. A low number is a finding, not a failure.

## 4. Acceptance

ENABLE requires all of:

1. `vendor-env.md` green, produced before weight load
2. exact checkpoint load at the pinned revision
3. HF cross-check agreement reported with the comparison method stated
4. `python -m enginetailor.models.{{FAM}}.gate` prints `GATE PASS`
5. median-of-5 baseline for `{{PRIMARY}}` with per-repeat samples
6. a stage/kernel profile separating launch, GEMM, and HBM cost

Do **not** start optimization candidates before all six land. If you have
budget left afterwards, at most 3 candidates, each independently gated.

## 5. Architecture facts to verify, not assume

{{ARCH_FACTS}}

Read the actual config and source before relying on any of the above. State in
RESULT.md which facts you confirmed and which you found wrong.

## 6. Finish

Write `RESULT.md` (hypothesis, commands, numbers, verdict, what was falsified),
then print exactly:

```
TASK-DONE {{SLUG}}
```

The owner reviews the result, then merges the branch into `main`:

```bash
git switch main && git merge --no-ff bringup/{{SLUG}}
```

To launch an optimization campaign on the new family, also add its launch
configuration, objective, question suite, ecosystem intake, environment lock,
launch adapter and semantic runtime. `README.md` section 3 lists each item and
where it goes. `scripts/make_base.sh` does not carry the new family into
`base`; families other than Llama stay on `main`.
