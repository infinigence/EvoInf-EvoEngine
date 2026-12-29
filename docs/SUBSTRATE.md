# EvoEngine starting workspaces

`base` is the minimal Llama example. The [Metal profile](https://github.com/infinigence/EvoInf-EvoEngine/blob/main/docs/TARGET-LIFECYCLE.md#metal)
adds MLX, Clef, Inkling-2, MiniMax-H3, Muse Glimmer verification tools, target inputs and profiling tools. See `docs/METAL-HISTORY.md` in the Metal checkout for dependency pins.
Both profiles run the same CPU check. For offline reading, open
`docs/TARGET-LIFECYCLE.md`, `docs/NAMING.md` and `docs/ARCHIVE.md` from the checkout root.

The Python namespace and source directory are `enginetailor`. Configuration
uses `ENGINETAILOR_*`. See [canonical naming](https://github.com/infinigence/EvoInf-EvoEngine/blob/main/docs/NAMING.md).

`base` is the generated starting workspace: one complete Llama example,
protected verification, bounded experiments, and reusable experience. The
multi-model implementation repository remains on `main`. Previous research
records are preserved separately under the [archive policy](https://github.com/infinigence/EvoInf-EvoEngine/blob/main/docs/ARCHIVE.md).

The shared `scripts/optimize.sh --config <experiment.json>` entry and launch
contracts are included in `base`. Concrete model/hardware launch adapters,
target presets and original-answer corpora stay on `main`. A new target first
needs its runnable original and trusted judges through the bring-up lifecycle;
the portable launcher does not make unsupported hardware work by changing a
configuration label. See `docs/reproduction/PORTABLE-EXPERIMENTS.md` on `main`
for configuration and NVIDIA broker setup.

## Run on a Mac or CPU workstation

In an unpacked archive or generated checkout, use Python 3.11+:

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m enginetailor substrate --output /tmp/enginetailor-substrate.json
```

The archive needs no Git history for this example. To check the Llama gate and
the optimizer without other model families, run `python -m pytest -q
tests/test_minimal_substrate.py tests/test_gate_source_contract.py`.
Cross-model acceptance tests stay on `main`. Use a full Git checkout for
campaigns, real target presets, serving and export. The archive's
`.base-source.json` identifies the source revision and file inventory.

The default workload runs two real Llama layers with seeded **synthetic**
BF16 weights on CPU. It needs no checkpoint download, CUDA, Metal, model
service, Agent subscription, or C++ extension. It exercises checkpoint-shaped
weights → preparation → prefill → KV append → decode → greedy generation,
compares every step's logits to the existing frozen Llama reference, checks
split prefill and independent requests, convicts corrupted predictions, and
reports five warmed CPU wall-time samples. `SUBSTRATE CHECK PASS` is a
structural rehearsal result, **not** full-model `GATE PASS`, an M4 engine
qualification, or a speedup claim.

The existing op portfolio also includes optional `torch.compile` experiments.
Full smoke exercises those when installed; it can require a working host C++
toolchain. On the inspected M4/macOS 27 host, the stock linker could not parse
the new SDK's `arm64e.x1` stubs. Selecting the installed compatible SDK for the
process made the unchanged smoke pass:

```bash
SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk python -m enginetailor.smoke
```

This is a host-specific workaround, not a globally required SDK or permission
to hide compiler failures. The complete Llama example itself never compiles.

You can exercise the same portable path with a **local Llama checkpoint**:

```bash
python -m enginetailor.substrate \
  --snapshot /absolute/local/llama-snapshot \
  --sha256-manifest /absolute/checkpoint-sha256.json \
  --prompt-ids 1,2,3,4 --steps 16 --output /tmp/llama-cpu-check.json
```

The manifest maps each checkpoint/config/tokenizer filename to its SHA256.
The command validates bytes, never downloads, uses BF16 CPU weights and numeric
token IDs, and explicitly retains its rehearsal scope. A large checkpoint can
exceed laptop memory. The original real-model Llama gates remain available for
their declared CUDA target; they do not silently become Mac gates.

## What is complete, and why each part remains

| Part | Existing source and responsibility |
|---|---|
| Selected forward | `enginetailor/models/llama/sm103_bf16_b1/forward.py`: ordered attention and MLP; the portable example selects eager reference norm at construction |
| Weights and state | `weights.py`, `engine.py`, `enginetailor/checkpoint.py`, `kv_cache.py`, `sequence.py`: packing, checkpoint identity, cache length and request lifetime |
| Permanent reference | `enginetailor/models/llama/model.py`, `gate.py`, `gate_hf.py`: frozen oracle, independent HF cross-check, original target acceptance |
| Search and measurement | `enginetailor/harness.py`, `ops/registry.py`, `smoke.py`, `substrate.py`: reusable op experiments, import checks, complete CPU execution and phase timing |
| Governance | `orchestrate/`: contracts, intake, Manager/Worker/Supervisor lifecycle, guard, independent verify, archive, integrate and publish |
| Memory | `recipes/INDEX.md` for reusable mechanisms. Per-run evidence stays local |
| Selection contracts | `engine_plan.py`, Llama `plan.py`, `quantization/`: existing plan and task-contract dependencies, not a new runtime superclass |

The historical directory name `sm103_bf16_b1` is retained to preserve imports.
Its pure Torch binding is reused for the portable example. This does not
publish the SM103 kernel binding, graph policy, or precision as a Mac target.
The three retained backend modules are actual dependencies of Llama's existing
compatibility path; upstream CUDA libraries remain optional. The `gdn` op is
part of the existing shared smoke registry, not a second model engine.

Unrelated model families, native CUDA sources, service/deployment platform,
external-provider overlays, active campaigns and historical measurement tools
are excluded. Model runtime closure is distinct from method workspace size:
the latter deliberately includes the reusable recipe library and control tests.
The guard, gate, change-policy and exporter tables are derived from the family
manifests (`enginetailor/models/<family>/family.py`); the generic projection ships
`enginetailor/models/_manifest.py` and only the Llama manifest, so the absent
families contribute no entries and pull in no runtime.

## Review and generate the base safely

From a full checkout with `environments/requirements-substrate.txt` installed,
build an archive from the committed tree, not your working files. This runs the
same checks as `--check`, leaves branches alone and refuses an existing output.

```bash
bash scripts/make_base.sh --source-ref HEAD --archive dist/EngineTailor-core.tar.gz
```

From a committed infrastructure branch, review the actual projection without
moving `base` or `main`:

```bash
ENGINETAILOR_PYTHON=/absolute/venv/bin/python \
  bash scripts/make_base.sh --check --tests --source-ref HEAD
```

After the infrastructure change is reviewed and landed on `main`:

```bash
ENGINETAILOR_PYTHON=/absolute/venv/bin/python bash scripts/make_base.sh
git worktree add --detach ../enginetailor-base base
```

Keep `--detach`. `make_base.sh` updates `base` in its own temporary worktree,
and Git refuses that while another worktree has the branch checked out.

Generation checks the exact reviewed path inventory and runs smoke plus the
complete CPU example **inside the projected checkout before committing base**.
It fails on newly unclassified paths. `base` retains its forward history and
receipt; existing campaigns keep their old immutable substrate commits.
The receipt also binds the two presentation copies: this guide becomes base's
`README.md`, and the portable dependencies become base's `requirements.txt`.
No runtime, reference or judge source is generated or rewritten.

## From substrate to one real target

This checkout shows what a target engine needs; it is not where a new target
is developed. Campaigns launch from a clean `main` checkout of the full
repository, because the launch adapters, target definitions and semantic
runtimes live there. The full repository's `README.md`, section "Optimize your
own target", lists everything to prepare and the steps. In short:

1. Bring up the model on a branch of `main` with `tasks/TEMPLATE.bringup.md`:
   environment check, oracle, gate with a negative control, an independent
   cross-check against the Hugging Face reference, baseline, and profile. You
   review this stage yourself. Agents may not change the gate that judges them.
2. Add the launch configuration, objective, questions, ecosystem intake,
   environment lock, launch adapter and semantic runtime, then merge to `main`.
3. Run `bash scripts/optimize.sh --config <config> --check`, then launch
   without `--check`, and follow it with `--status`. Each candidate passes
   guard, smoke, the gate, the negative control and paired timing before it is
   merged. Every outcome is archived.
4. Qualify the exact final campaign tip, then promote and publish it.

`enginetailor/models/llama/` here is the smallest complete model family to copy.
Retrieve recipes before proposing a mechanism, and re-test it on your device;
a different device inherits no previous verdict. `docs/TARGET-LIFECYCLE.md`
describes the branch lifecycle and `AGENTS.md` the rules agents follow.
