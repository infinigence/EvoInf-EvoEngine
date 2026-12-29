<div align="center">

<h1>
  <img src="./assets/EvoEngine.svg" width="360" alt="EvoInf · EvoEngine" />
</h1>

<p><b>One model, one engine — an agent-driven optimization foundry for inference runtimes.</b></p>

<p>
  <img src="./assets/evoengine-hero.webp" width="100%" alt="A model graph passes through the violet EvoEngine mark and a verification plane to reach a single chip." />
</p>

<p>
<a href="https://arxiv.org/abs/2611.37129"><img src="https://img.shields.io/badge/arXiv-2611.37129-b31b1b.svg" alt="arXiv:2611.37129"></a>
<a href="#citation"><img src="https://img.shields.io/badge/DAI-'26-4b8bbe.svg" alt="DAI '26"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License: Apache-2.0"></a>
<a href="#python-versions"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+"></a>
</p>

<p>
<a href="#news">Latest News</a> ·
<a href="#supported-targets">Targets</a> ·
<a href="#quick-start">Quick start</a> ·
<a href="#run-a-model">Run a model</a> ·
<a href="#demo">Demo</a> ·
<a href="#how-it-works">How it works</a> ·
<a href="#benchmarks">Benchmarks</a> ·
<a href="#usage">Usage</a> ·
<a href="docs/README.md">Docs</a> ·
<a href="#citation">Citation</a> ·
<a href="README.zh-CN.md">中文</a>
</p>

</div>

**EvoEngine is an upstream optimization foundry for coding agents.**
It isolates a single model, device, and workload inside a minimal complete engine
sandbox so an agent can read the full forward pass, KV/state path, and generation
loop without wrestling with a multi-backend serving monolith. An independent
read-only verifier checks every change against a fixed reference and paired
end-to-end timing. Verified optimizations can ship directly as a standalone
target engine, be [contributed upstream as PRs](docs/PORT-AN-OPTIMIZATION.md) to
mature open-source serving engines (such as [ApxInf](https://github.com/infinigence/ApxInf),
vLLM, or SGLang), or be adapted into custom runtimes — using the minimal sandbox
to tame agent exploration and mature engines to carry production serving.

The [supported targets](#supported-targets) cover language generation, multimodal
prediction, video and audio generation, robot control, and world simulation on
Apple silicon, NVIDIA GPUs, and Jetson devices.

The [DAI ’26 paper](https://arxiv.org/abs/2611.37129) introduced EvoEngine as
**EngineTailor**. The [Python package and CLI](docs/NAMING.md) still use
`enginetailor`. See the [paper-to-code map](PAPER.md) for the original experiments
and the [recipe index](recipes/INDEX.md) for techniques to try on another target.

<a name="news"></a>

## Latest News 🔥

- [2026/12] Enabling DFlash-2 in oMLX 0.8.8 for [Muse Glimmer 1.5 30B](docs/cases/MUSE-GLIMMER-M5ULTRA.md) on M5 Ultra cut median server time per output token by **61.98%**, from 19.055 to **7.244 ms**, on one short chat prompt.
- [2026/12] [Pi0.5 on Jetson AGX Orin](docs/cases/PI05-ORIN.md) cut single-request action latency from 866.2 to **190.3 ms** in strict BF16, **4.55×** the speed of the initial implementation.
- [2026/12] [Qwen3.5-2B on an 8 GB RTX 5070 Laptop GPU](docs/cases/QWEN35-2B-RTX5070.md) reached **68.4 tok/s** in BF16 decode after a 4K prompt, **2.09×** its eager baseline of 32.8 tok/s.
- [2026/12] [Qwen4-35B-A3B-FP8](https://github.com/infinigence/ApxInf/pull/283) peaked at **214.4 tok/s** in single-stream decoding on M5 Ultra (ApxInf `q4_ultra`, 1K prompt).
- [2026/12] [Inkling-2-Mini](https://github.com/infinigence/ApxInf/pull/284) peaked at **355.9 tok/s** in single-stream decoding on M5 Ultra (ApxInf, Q8 dense weights, OpenCode).
- [2026/12] [MiniMax-H3 Fast](#benchmarks) generated a 107-frame clip **1.92× faster** than stock `h3.c` on M5 Ultra.

## How it works

<p align="center">
  <img src="docs/assets/evoengine-foundry.png" width="100%" alt="EvoEngine Optimization Foundry: isolated target sandboxes feed Manager and Worker agents in Git worktrees; a read-only acceptance plane runs guard, correctness, negative control and independent rerun checks before admitting verified paths to standalone engines, upstream serving PRs (ApxInf, vLLM, SGLang), or custom runtimes, while curating verdicts into recipes/.">
</p>

<details>
<summary>Original paper diagrams (sandbox rationale and control-plane flow)</summary>

<img src="docs/assets/enginetailor-overview.png" width="100%" alt="A target engine keeps one model's full execution path together.">

<img src="docs/assets/enginetailor-architecture.png" width="100%" alt="The Manager Agent dispatches bounded tasks to fresh Worker Agents in isolated worktrees. Their changes queue for a protected acceptance plane that runs guard, correctness, rerun and admit in series, and returns ADMIT, REJECT or STOP. Verdicts are curated into a shared substrate of ledger, runnable variants and conditional recipes.">

</details>

1. Set the workload, correctness checks, performance threshold and budget.
2. The manager profiles the engine and assigns each bottleneck to a worker.
3. The verifier checks correctness and reruns the benchmark. A `WIN` meets the
   target set before the experiment. An `ENABLE` requires a stable speedup
   confirmed by independent paired measurements. Both must pass all checks.
4. After a merge, workers rebase and repeat the checks. The project records
   which changes worked, which failed and under what conditions.
5. Deliver the verified path as a standalone target engine, open an upstream PR
   to a mature serving engine, or adapt it into a custom runtime using the
   [porting guide](docs/PORT-AN-OPTIMIZATION.md) and curated [recipes](recipes/INDEX.md).

For example, [screening the output vocabulary](recipes/certified-quantized-screen-for-exact-argmax.md)
cut the output stage of Inkling-2-Mini’s verification pass from 1,092.5 to 510.5 µs, but saved
only 2.30 s across six requests. The first run also exceeded the first-token
latency limit. The [porting guide](docs/PORT-AN-OPTIMIZATION.md)
shows how the team retested the change and what to check in another engine.

### From sandbox to production engines (ApxInf track record)

Optimizations discovered and verified in EvoEngine sandboxes have been ported
into mature serving and native runtimes, including upstream ApxInf PRs and the
standalone Metal runtime:

| Model | Upstream delivery | Verified highlight |
|---|---|---|
| Qwen4-35B-A3B-FP8 | [ApxInf PR #283](https://github.com/infinigence/ApxInf/pull/283) | Peaked at **214.4 tok/s** single-stream decode on M5 Ultra (`q4_ultra`, 1K prompt) |
| Inkling-2-Mini | [ApxInf PR #284](https://github.com/infinigence/ApxInf/pull/284) | Peaked at **355.9 tok/s** single-stream decode on M5 Ultra (Q8 dense weights, OpenCode; includes certified argmax screen) |
| MiniMax-H3 | [ApxInf PR #290](https://github.com/infinigence/ApxInf/pull/290) | Metal port matched all 601 reference frames and all 8 decoded audio tracks |
| Clef-Flash 9B | [`apxinf-metal`](https://github.com/qhy991/apxinf-metal) · [`apxinf-mario-demo`](https://github.com/qhy991/apxinf-mario-demo) | M1 Pro decision latency **2458 ms → 1446 ms** (**1.70×**, `gpu-ane-columns`) |

## Benchmarks

| Model and hardware | Workload | Baseline | EvoEngine | Change |
|---|---|---:|---:|---:|
| [Qwen3-4B](PAPER.md) · SM100 | BF16, 16 concurrent requests | Previous build: 3,078.6 tok/s | 4,654.8 tok/s | **51.2% higher throughput** |
| [Pi0.5](docs/cases/PI05-ORIN.md) · Jetson AGX Orin | Strict BF16, one action request | Initial implementation · 866.2 ms | 190.3 ms | **4.55× faster** |
| [Qwen3.5-2B](docs/cases/QWEN35-2B-RTX5070.md) · RTX 5070 Laptop | BF16, one 4K prompt, 128 output tokens | Eager decode · 32.8 tok/s | 68.4 tok/s | **2.09× faster** |
| [Inkling-2-Mini](docs/cases/INKLING2-M5ULTRA.md) · M5 Ultra | Six requests, 1K to 100K input tokens | oMLX 0.8.2, MTP off: 703.78 s | 305.30 s | **2.31× faster** |
| [Qwen4-35B-A3B-FP8](docs/cases/QWEN4-M5ULTRA.md) · M5 Ultra | Decode after the first token, 1K / 4K / 16K inputs | oMLX 0.8.2: 13.543 ms/token | 8.460 ms/token | **1.60× faster** |
| [MiniMax-H3](docs/cases/MINIMAX-H3-M5ULTRA.md) · M5 Ultra | Six 22-frame shots with audio | `h3.c` with a determinism fix: 336.41 s | 240.01 s | **1.40× faster** |

The Qwen3-4B row comes from the [paper](PAPER.md). Pi0.5 and Qwen3.5-2B
each use the same engine's earlier implementation as the baseline.
The [same-session Pi0.5 comparison](docs/cases/PI05-ORIN.md#latency)
measured **313.27 ms** for EvoEngine and **333.88 ms** for PhyAI.
The later 190.3 ms run had no simultaneous PhyAI measurement.

The last three rows cover Mac Studio experiments (80 GPU cores, 96 GB).
Qwen4 is a historical comparison. Its engine is absent from `main`.

**MiniMax-H3:** The byte-exact path in the table reduced generation time by
2.92% on a separate 107-frame shot. In a later experiment on that shot, the
Fast preset combined BF16 video decoding with reuse across denoising steps.
Median time across two paired runs fell from 561.41 s with stock `h3.c` to
292.81 s (**1.92×**). The samples passed human review, not byte-for-byte comparison.
The separate [ApxInf Metal port](https://github.com/infinigence/ApxInf/pull/290)
matched all 601 reference frames and all 8 decoded audio tracks.

## Supported targets

<p align="center">
  <img src="docs/assets/evoengine-multibackend-delivery.png" width="100%" alt="Decoupled multi-backend sandboxes and any-to-any delivery: a backend-agnostic control plane drives isolated hardware sandboxes via a thin CLI contract, and any sandbox can deliver verified wins as a standalone engine, an upstream serving PR (ApxInf, vLLM, SGLang), or a custom native runtime.">
</p>

Each hardware sandbox stays decoupled behind the thin CLI contract so one
backend's dependencies never leak into another. Any sandbox can deliver via
standalone export, upstream serving PRs, or custom runtimes; additional
accelerators plug in through the same contract, while currently qualified
targets on `main` are listed below:

| Model | Type | Device | Edge | Source | Launch configuration |
|---|---|---|:-:|---|---|
| Qwen3-4B | LLM | NVIDIA SM100 | | [`models/qwen3`](enginetailor/models/qwen3/) | [Broker config](targets/qwen3-4b-sm100-b1-bf16-pp4k8k-tg128/experiment.json) · [Single-GPU local config](targets/qwen3-4b-sm100-b1-bf16-pp4k8k-tg128/experiment-local.json) |
| Llama-3.1-8B | LLM | NVIDIA SM100 | | [`models/llama`](enginetailor/models/llama/) | Source only |
| Oasis-500M | World model | NVIDIA SM100 | | [`models/oasis`](enginetailor/models/oasis/) | Source only |
| Qwen3.5-2B | LLM | RTX 5070 Laptop | ✓ | [`models/qwen35`](enginetailor/models/qwen35/) | [Case study](docs/cases/QWEN35-2B-RTX5070.md) |
| Pi0.5 | VLA | Jetson AGX Orin | ✓ | [`models/pi05`](enginetailor/models/pi05/) | [Case study](docs/cases/PI05-ORIN.md) |
| Wall-OSS-0.5 | VLA | Jetson AGX Thor | ✓ | [`models/walloss`](enginetailor/models/walloss/) | Source only |
| Qwen3-0.6B | LLM | Apple M4 | ✓ | [`models/mlx`](enginetailor/models/mlx/) | [Apple silicon config](targets/qwen3-06b-m4-bf16/optimization-v2.json) |
| MiniCPM5-2B | LLM (speculative) | Apple M4 | ✓ | [`models/minicpm`](enginetailor/models/minicpm/) | [M4 target](targets/minicpm5-2b-m4-bf16-agent-v1/) |
| d3-lite | Decision model | Apple M1 Pro | ✓ | [`models/d3lite`](enginetailor/models/d3lite/) | Source only |
| Qwen3.5-4B + DLite | LLM (speculative) | Apple M4 | ✓ | [`models/qwen35_dlite`](enginetailor/models/qwen35_dlite/) | [M4 target](targets/qwen35-4b-dlite-m4-bf16-v1/) |
| MiniMax-H3 | Video+Audio DiT | Apple M5 Ultra | ✓ | [`models/minimax_h3`](enginetailor/models/minimax_h3/) | [M5 Ultra target](targets/minimax-h3-native-m5ultra-v1/) · [Case study](docs/cases/MINIMAX-H3-M5ULTRA.md) |
| Inkling-2-Mini | LLM (100K ctx) | Apple M5 Ultra | ✓ | [`models/inkling2`](enginetailor/models/inkling2/) | [M5 Ultra target](targets/inkling2-native-m5ultra-v1/) · [Case study](docs/cases/INKLING2-M5ULTRA.md) |
| Clef-Flash 9B | LLM (4-bit, vision) | Apple M1 Pro / M4 | ✓ | [`models/clef_flash`](enginetailor/models/clef_flash/) | [M1 Pro target](targets/clef-flash9b-4bit-m1pro-text-b1-4k/) · [M4 target](targets/clef-flash9b-4bit-m4-text-b1-4k-v1/) · [Case study](docs/cases/CLEF-FLASH-APPLE.md) |

**Muse Glimmer 1.5 30B** has [verification tools](enginetailor/models/muse_glimmer/)
on `main` and `base-metal`. The [M5 Ultra case study](docs/cases/MUSE-GLIMMER-M5ULTRA.md)
covers the optional oMLX DFlash-2 configuration and explains why the separate
native Metal path remains unqualified. [ApxInf PR #318](https://github.com/infinigence/ApxInf/pull/318)
proposes text generation with optional speculative decoding.

For Qwen3-0.6B, [the runner](enginetailor/models/mlx/runner.py) loads the
model with `mlx-lm` and patches that instance. The paper used an M1 Pro;
the example configuration targets an M4.

These commands check the two Qwen3 examples:

| Launch configuration | Gate | Benchmark |
|---|---|---|
| Qwen3-0.6B, Apple M4 | `python -m enginetailor.models.mlx.gate_questions --candidate-variant fusion` | The same command; it reports `median_ms_per_token` |
| Qwen3-4B, SM100 | `python -m enginetailor.models.qwen3.gate` | `python -m enginetailor.models.qwen3.bench_pp_tg --depths 4096,8192` |

Add `--negative-control` to a gate to check that it rejects corrupted output.
Each shipped launch configuration pins the exact device name and memory it was
last run on; set your own before launching. Source-only targets ship their model code,
gates and benchmarks; you write the launch configuration as in
[Optimize your own target](#optimize-your-own-target).
[PAPER.md](PAPER.md) maps each part of the paper to its code.

## Quick start

| Goal | Start here |
|---|---|
| Run a qualified model or inspect an optimization | `main` · [Model implementations](enginetailor/models/README.md) |
| Bring up a model from a minimal example | `base` · [Llama and CPU checks](docs/SUBSTRATE.md) |
| Reuse Apple silicon kernels, tools and recipes | [Metal base](docs/TARGET-LIFECYCLE.md#metal) · [Metal sources](docs/METAL-HISTORY.md) |

Clone the repository from [infinigence](https://github.com/infinigence) into
`EvoInf-EvoEngine`. Start on `main` with the CPU example. It needs no GPU or model weights.

### Python versions

| Lane | Python |
|---|---|
| Substrate and CPU checks (`python -m enginetailor.smoke`, `python -m enginetailor.substrate`) | 3.11 or newer |
| macOS CPU example (recommended) | 3.12 |
| Apple MLX lane (`environments/requirements-mac.lock`) | 3.14 |
| CUDA target lanes (`targets/common.env`) | 3.12 |
| CI matrix (`.github/workflows/ci.yml`) | 3.11 and 3.12 |

`requirements-dev.txt` pulls a pinned third-party package from the public
repository [`github.com/qhy991/metalinfer`](https://github.com/qhy991/metalinfer),
so the CPU example needs no GPU or weights, but it does need network access to
that repository.

On macOS, `/usr/bin/python3` is 3.9 and cannot install `torch==2.13.0`, whose
macOS wheels also need macOS 14 or newer. There, replace the
`python3 -m venv .venv` line below with `uv venv --seed --python 3.12 .venv`
([uv](https://docs.astral.sh/uv/)), or run `brew install python@3.12` and use
`python3.12 -m venv .venv`.

```bash
git clone https://github.com/infinigence/EvoInf-EvoEngine.git
cd EvoInf-EvoEngine
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-dev.txt

python -m enginetailor.smoke        # imports and the CPU operator harness
python -m enginetailor.substrate    # two real Llama layers with synthetic weights
python -m pytest -q                 # tests that need CUDA, MLX or a device skip themselves
```

`smoke` ends with `SMOKE PASS` and `substrate` with `SUBSTRATE CHECK PASS`.
They confirm the code runs; they are not a model qualification or a speed
claim.

## Run a model

On an Apple silicon Mac, build the locked MLX environment once
([Python versions](#python-versions) names its interpreter), download the
pinned weights with `hf` from the Quick start environment, and ask a question:

```bash
uv venv --python 3.14 ~/.venvs/enginetailor-mac
uv pip install --python ~/.venvs/enginetailor-mac/bin/python -r environments/requirements-mac.lock -r environments/requirements-metalinfer.txt
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca
~/.venvs/enginetailor-mac/bin/python -m enginetailor run "What is the capital of France?"
```

The default variant, `fusion`, is the optimized engine the Mac campaign
works on. `--variant public` runs the unmodified `mlx-lm` reference, and
`--max-tokens N` caps the answer. The lock is the one `scripts/optimize.sh`
installs for the Apple target, so you can reuse this interpreter there with
`ENGINETAILOR_PYTHON=~/.venvs/enginetailor-mac/bin/python`.

The lock omits `cryptography`, which the export, release and signed-serving
paths use. This interpreter therefore cannot run `python -m pytest -q`: collection
imports 18 test modules that require `cryptography` and stops before any test
executes. To run the suite there, install it into that environment
(`uv pip install --python ~/.venvs/enginetailor-mac/bin/python cryptography`).
The lock itself is unchanged.

On an NVIDIA GPU, in the CUDA environment from the
[user guide](docs/USER-GUIDE.md#install), the same command runs Qwen3-4B
(`--variant eager` is the unoptimized reference):

```bash
hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c
python -m enginetailor run "What is the capital of France?"
```

## Demo

The standalone cross-engine showcase lives in the companion repository
[`qhy991/apxinf-mario-demo`](https://github.com/qhy991/apxinf-mario-demo).
The demo uses optimizations from EvoEngine in the standalone Metal
runtime [`qhy991/apxinf-metal`](https://github.com/qhy991/apxinf-metal)
(`clef-decide-server`), driving Super Mario Bros. World 1-1 locally on Apple
Silicon via three visual yes/no (`noul`) questions per decision (`./run.sh`;
no ROM or model weights are distributed). On Apple M1 Pro, per-request latency
drops from **2458 ms** (`reference`) to **1853 ms** (`auto`) and **1446 ms**
(`gpu-ane-columns`, 1.70× faster).

## Usage

Start with a **target** in [`targets/`](targets/): it fixes the model, device,
precision, workload and acceptance criteria. Each **campaign** runs against one
target with its own budget. The manager writes one **task** per experiment in
`campaigns/<name>/tasks/<slug>.md`. Start from a [task template](tasks/),
not a previous campaign. Find the verdict locally in `runs/<slug>/RESULT.md`.
Keep qualified model implementations, reproducible target inputs and reusable
[recipes](recipes/INDEX.md) on `main`. [Trial reports and traces](docs/ARCHIVE.md) stay local.

| Goal | You need | Time |
|---|---|---|
| [Inspect a change before porting it](docs/PORT-AN-OPTIMIZATION.md) | Python and Git, no accelerator | Seconds |
| [Reproduce a paper target](#reproduce-a-paper-target) | The target device, its weights, a signed-in agent CLI (`codex`, `claude`, or `agy`), tmux | Hours |
| [Optimize your own target](#optimize-your-own-target) | A correct baseline and a gate you trust, plus the items listed below | Days |

### Reproduce a paper target

```bash
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --check
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --agent codex
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --agent claude
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --agent agy
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --agent-profile ~/.config/enginetailor/agents.json
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --status
```

`--check` validates the environment, device and weights without starting a
campaign. The launch generates the original answers once, starts the Manager
in tmux, and returns. Prepare the machine first:

<details>
<summary><b>Before you launch</b></summary>

1. Install [tmux](https://github.com/tmux/tmux) and at least one supported
   coding-agent CLI:
   - **`codex`** ([Codex CLI](https://github.com/openai/codex) with Goal mode; default backend, default `--model gpt-6.1-sol`, `--effort xhigh`; the paper used `gpt-5.6-sol`)
   - **`claude`** (Claude Code CLI; `--agent claude`, default `--model claude-opus-5-5[1m]`)
   - **`agy`** (Antigravity CLI; `--agent agy`, default `--model gemini-4-neon-high`)
   - Campaign task templates default to [EvoKernel's Hiker scheduler](orchestrate/campaign/README.md#hiker-workers).
     Set up its Python environment before dispatch. Each round runs a Codex Goal.
   - **Mixed agent pools & Humanize (`hmz`)**: pass `--agent-profile /abs/path/to/agents.json`
     (a private schema-1 pool file outside the repo, with mode-`0600` `env_file`
     credentials) to assign different backends/models to `manager`, `worker`,
     and multi-role [Humanize (`hmz`)](docs/HUMANIZE-EXECUTOR.md) task packages.
2. Install [uv](https://docs.astral.sh/uv/). The launcher builds the
   target's locked Python environment from the configuration; its interpreter
   is in [Python versions](#python-versions), and `--check` prints the one it
   used. To use your own environment, such as the one from
   [Run a model](#run-a-model), set `ENGINETAILOR_PYTHON=/path/to/env/bin/python`;
   its Python version and every package must match the lock exactly.
3. Download the pinned weights into the Hugging Face cache. The `hf` command
   comes with `requirements.txt`.

   ```bash
   hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca  # Apple target
   hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c   # SM100 target
   ```

4. Run `--check`. The launcher compares the device name and memory literally.
   On a mismatch it names every file in the target directory that pins the
   device and the exact `"hardware"` value to set there.

5. Commit the edited configuration. A campaign launches only from a clean
   `main` checkout, so every input it uses is pinned to a commit. `--check`
   warns when the checkout is not on `main`, has uncommitted changes, or has
   no Codex CLI.

The SM100 target supports two resource modes: `experiment.json` uses a site GPU
lease broker (`resources.mode: broker`, configured via `ENGINETAILOR_GPU_RUN`,
`ENGINETAILOR_BROKER_SOCKET`, and `ENGINETAILOR_BROKER_OWNER`), while
[`experiment-local.json`](targets/qwen3-4b-sm100-b1-bf16-pp4k8k-tg128/experiment-local.json)
uses local file locking (`resources.mode: lock`) for dedicated single-GPU
NVIDIA hosts without `gpu-run`.

Relaunching resumes the same campaign. Changing `--model`, `--effort` or the
budget requires a new `--name`, and `--status` then takes the same `--name`.

</details>

### Optimize your own target

Start with a working baseline and a way to judge correctness. EvoEngine's
agents search for faster implementations. An independent verifier checks each
candidate against your baseline.

1. **Bring up the model** on a branch of `main`. Copy
   [`tasks/TEMPLATE.bringup.md`](tasks/TEMPLATE.bringup.md) and work through
   it: environment check, oracle, gate, an independent cross-check against the
   Hugging Face reference, baseline measurement, and profile. You run or
   closely supervise this stage yourself, because agents may not write the
   gate that judges them.
2. **Add the launch inputs** listed below. Use
   `"source": {"kind": "existing", "ref": "main"}` in the configuration.
3. **Review and merge** the change into `main`.
4. **Check and launch** with `bash scripts/optimize.sh --config targets/<target-id>/<name>.json`,
   first with `--check`.
5. **Follow** it with `--status`. Every outcome, including failures, is
   archived. When the budget runs out, qualify and promote the final source as
   described in [TARGET-LIFECYCLE.md](docs/TARGET-LIFECYCLE.md).

<details>
<summary><b>What to prepare</b></summary>

| Item | What it is | Where it goes |
|---|---|---|
| Launch configuration | Schema 2: model repo, revision and manifest hash, device name and memory, workload shape, budget, adapter, Python version, resource mode, question suite, intake. Field reference in [PORTABLE-EXPERIMENTS.md](docs/reproduction/PORTABLE-EXPERIMENTS.md) | `targets/<target-id>/<name>.json` |
| Objective | The metric, its direction, the gain worth accepting, the gate and benchmark commands, and what agents may change. Start from `campaigns/templates/OBJECTIVE.example.md` | `targets/<target-id>/OBJECTIVE.md` |
| Weights | A complete Hugging Face snapshot at the pinned revision, including the tokenizer | Hugging Face cache, or `--snapshot PATH` |
| Environment lock | Exact `name==version` pins for the target's Python | `targets/<target-id>/requirements.lock` |
| Baseline model | An unoptimized, correct forward: the frozen oracle every candidate is compared with | `enginetailor/models/<family>/model.py` |
| Gate | Compares a candidate with the oracle and prints exactly one `GATE PASS` or `GATE FAIL` line. With `--negative-control` it corrupts its own input and must print `CONTROL PASS` | `enginetailor/models/<family>/gate.py` |
| Benchmark | Measures the metric over repeated runs and keeps every sample | `enginetailor/models/<family>/bench.py` |
| Real questions | Prompts in the languages you serve. Original and optimized answers must mean the same | `targets/<target-id>/questions.json` |
| Ecosystem intake | A reviewed survey of existing engines and kernels for this model and device. Format in [ECOSYSTEM-INTAKE.md](docs/ECOSYSTEM-INTAKE.md) | `targets/<target-id>/ecosystem/` |
| Launch adapter | Validates the configuration, checks the device, resolves weights | `targets/<target-id>/adapter.py`, or a reviewed entry in `orchestrate/experiment_adapters/` |
| Semantic runtime | Runs the original and the candidate on the real questions | A runtime entry in `orchestrate/semantic_compare.py` |
| Family manifest | One `MANIFEST` naming the family's gates, frozen oracle functions, protected paths and model loader. The gate registry, guard, change policy, exporter and runtime registry read it; no central table is edited. Copy `enginetailor/models/llama/family.py` | `enginetailor/models/<family>/family.py` |
| Agent access | tmux and a signed-in `codex`, `claude`, or `agy` CLI (or `--agent-profile`) on the machine with the accelerator | Your shell |

Copy from the closest existing target instead of starting empty.
`enginetailor/models/llama/` is the smallest complete model family, and the
two Qwen3 examples show every other item. Their adapters are `mlx_qwen3`
and `cuda_qwen3`.

</details>

<details>
<summary><b>The minimal substrate (<code>base</code>)</b></summary>

Both bases use committed source. Preview the inventories without moving branches:

```bash
bash scripts/make_base.sh --check --source-ref HEAD
bash scripts/make_base.sh --profile metal --check --source-ref HEAD
```

`base` contains the shared method and Llama. Metal adds MLX, Clef, Inkling-2,
MiniMax-H3, Muse Glimmer verification tools and profiling tools. Both
branches are generated from reviewed `main`. Read the [branch guide](docs/TARGET-LIFECYCLE.md#metal) before starting a campaign.

</details>

<details>
<summary><b>Terms</b></summary>

| Term | Meaning |
|---|---|
| Oracle | The frozen, unoptimized forward. Candidates are compared with its outputs |
| Gate | The trusted script that decides whether a candidate is correct. Agents cannot edit it |
| Negative control | A gate run on deliberately corrupted output. It must report `CONTROL PASS`, showing the gate catches a real error |
| Acceptance plane | Guard, gate, negative control and paired timing, run independently of the Worker that made the change |
| WIN / ENABLE | The [acceptance rule](AGENTS.md#if-you-are-the-orchestrator-issuing-tasks) specifies a performance target for a WIN or a stability test for an ENABLE. An ENABLE has no fixed minimum speedup. |
| `base` | The minimal substrate generated from `main`. Nobody develops on it |
| Intake | The reviewed survey of prior engines and kernels a campaign starts from |
| Recipe | A recorded optimization mechanism or failure, with the conditions under which it held |

</details>

## Repository layout

```text
enginetailor/   engine: shared operators, runtime, kernels, quantization, models/<family>/
orchestrate/    control plane: task contracts, campaign loop, guard, verification, archive, promotion
native/         standalone CUDA operators with build provenance
targets/        reusable target definitions and launch configurations
campaigns/      one directory per run: objective, plan, task drafts and state
tasks/          shared templates for bring-up, optimization and quantization
runs/           local task results and evidence (ignored)
recipes/        reusable mechanisms and recorded failures, indexed in recipes/INDEX.md
skills/         agent skills, mirrored into .agents/ and .claude/
scripts/        launchers, environment probes, base projection
docs/           guides and design records
```

## Documentation

- [Documentation index](docs/README.md): every guide and design record, ordered by when you need it
- [User guide](docs/USER-GUIDE.md): install, sanity checks, running and benchmarking the engine
- [Humanize executor & agent pools](docs/HUMANIZE-EXECUTOR.md): multi-agent profiles (`codex`/`claude`/`agy`) and bounded `hmz` task flows
- [Port an optimization](docs/PORT-AN-OPTIMIZATION.md): follow the Inkling example into ApxInf
- [Portable experiments](docs/reproduction/PORTABLE-EXPERIMENTS.md): launch configuration reference
- [Target lifecycle](docs/TARGET-LIFECYCLE.md): how `main`, `base`, campaign and target branches relate
- [AGENTS.md](AGENTS.md): the rules agents follow. Read it before changing the acceptance plane
- [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md)

## Citation

If you use EvoEngine, cite the [EngineTailor paper](https://arxiv.org/abs/2611.37129)
published at DAI '26.

```bibtex
@inproceedings{qin2026enginetailor,
  title     = {EngineTailor: Minimal Complete Inference Engines for Agent-Driven Optimization},
  author    = {Qin, Haiyan and Wan, Rui and Han, Jinchen and Zeng, Shulin and Dai, Guohao and Wang, Yu and Kang, Wang},
  booktitle = {Proceedings of the Eighth International Conference on Distributed Artificial Intelligence (DAI '26)},
  address   = {Hong Kong, China},
  year      = {2026}
}

@misc{qin2026enginetailorarXiv,
  title         = {EngineTailor: Minimal Complete Inference Engines for Agent-Driven Optimization},
  author        = {Qin, Haiyan and Wan, Rui and Han, Jinchen and Zeng, Shulin and Dai, Guohao and Wang, Yu and Kang, Wang},
  year          = {2026},
  eprint        = {2611.37129},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2611.37129}
}
```

## Acknowledgments

We thank the [Humanize](https://github.com/humanfia/humanize) team for the
`hmz` SDK. EvoEngine uses it to [coordinate agents with different roles](docs/HUMANIZE-EXECUTOR.md)
and checks correctness and performance independently.

We thank the authors of [SGLang](https://github.com/sgl-project/sglang),
[DeepGEMM](https://github.com/deepseek-ai/DeepGEMM),
[LeRobot](https://github.com/huggingface/lerobot),
[openpi](https://github.com/Physical-Intelligence/openpi),
[Transformers](https://github.com/huggingface/transformers), Open Oasis,
[h3.c](https://github.com/antirez/h3.c), [oMLX](https://github.com/jundot/omlx),
[MLX](https://github.com/ml-explore/mlx) and [MLX-VLM](https://github.com/Blaizzy/mlx-vlm).
[NOTICE](NOTICE) identifies the reused code, bundled data, original authors
and licenses. The CUDA kernels also use [CUTLASS](https://github.com/NVIDIA/cutlass)
headers at build time.

## License

EvoEngine is licensed under the [Apache License, Version 2.0](LICENSE).
Third-party material retains its [original terms](NOTICE). Check the model
and dataset licenses separately before using or redistributing them.
