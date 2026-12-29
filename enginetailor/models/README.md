# Model implementations

Start with the workload and hardware in the [public target table](https://github.com/infinigence/EvoInf-EvoEngine/blob/main/README.md#supported-targets).
On `main`, follow the files below inside each family directory. The generic
`base` includes the Llama example. The Metal profile also includes MLX, CLEF,
Inkling-2, MiniMax-H3 and the Muse Glimmer verification tools. A generated
checkout contains only its selected files.

## Follow a request

| Family | Execution path | Verification and measurement |
| --- | --- | --- |
| Qwen3-4B · SM100 | `qwen3/run.py` loads the model. `graph_decode.py` owns prefill, capture and replay. `model.py` holds the reference. | `gate.py` and `bench_pp_tg.py` |
| Llama-3.1-8B · SM100 | `llama/model.py` contains the worked example. The separate `sm103_bf16_b1/` directory targets SM103. | `gate.py` and `bench.py` |
| Qwen3.5-2B | `qwen35/run.py` runs the eager reference. For optimized prefill and replay, see `prefill.py`, `cache.py` and `graph_decode.py`. | `gate.py` for dense, `gate_moe.py` for MoE |
| Oasis-500M | `oasis/model.py` owns the rollout. See `runtime.py` and `graphs.py` for execution. | `gate.py` and `bench.py` |
| Pi0.5 | `pi05/runtime.py` and `graph.py` implement the candidate stages alongside `model.py`. | `gate.py` and `bench.py` |
| Wall-OSS-0.5 | `walloss/runtime.py` selects the execution path. `flow.py` handles action generation. | `gate.py` and `bench.py` |
| Qwen3-0.6B · Apple | `mlx/runner.py` installs variants. `runtime.py` owns each session. The standalone M4 path starts in `m4/engine.py`. | `gate_questions.py` for the M4 launch example, `gate_m4.py` for standalone delivery |
| CLEF-Flash 9B | `clef_flash/run.py` enters `engine.py`. See `reference.py` for the comparison path. | `gate.py` and `bench.py` |
| Inkling-2-Mini | `inkling2/native.py` runs in process. `runner.py` is the oMLX adapter. | `gate_native_judge.py` and `native_e2e.py` for native execution |
| MiniMax-H3 | `minimax_h3/runner.py` invokes the native binary. `contracts.py` locates the frozen cells and frames. | `gate.py`, `gate_judge.py` and `bench.py` |
| MiniCPM5-2B · M4 | `minicpm/engine.py` owns the session and baseline. `dspark.py` adds speculative decoding. | `gate.py` for agent stability, `gate_dspark_final.py` and `bench_dspark.py` for DSpark |
| d3-lite · M1 Pro | `d3lite/engine.py` scores the options in one forward pass. `kernels.py` loads the selected kernels. | `gate_final.py` and `bench.py` |
| Qwen3.5-4B + DLite · M4 | `qwen35_dlite/engine.py` owns the session, the Gated DeltaNet state restore and the 8-row verification. `contract.py` pins both snapshots. | `gate_final.py` is the registered gate, `bench.py` the paired ABBA timing, `window.py` the host-window guard |
| Qwen3-8B · Enflame GCU | `gcu/runner.py` runs the CPU eager reference against `torch_gcu`. `runtime.py` owns device readiness and `snapshot.py` verifies BF16 weights. | `gate.py`, `bench.py` and `check.py` |

### Verification tools for external engines

Muse Glimmer 1.5 30B has four text checks on `main` and `base-metal`.
See `muse_glimmer/README.md` for inputs and commands. This family
registers no Runtime Host loader or export profile.

| Entry point | What it checks |
| --- | --- |
| `muse_glimmer/gate.py` | MLX affine Q4 projections against FP32 dequantization and multiplication |
| `muse_glimmer/decode_gate.py` | Greedy mlx-lm decode with a fresh cache and a repeated reference |
| `muse_glimmer/dflash_gate.py` | oMLX with and without DFlash-2, using paired server timings and three factual probes |
| `muse_glimmer/apxinf_gate.py` | Ordinary greedy IDs and optional warm decode speed from an external ApxInf build |

For a new family, keep the selected execution path here. Put the public
launch preset, objective and workload under `targets/<id>/`. Keep per-run
state and raw trials outside Git. Each workload uses its own registered
gate and hardware evidence.

## Registration

Each family directory ships a `family.py` that exports one module-level
`MANIFEST` (a `FamilyManifest` from `enginetailor.models._manifest`). It is the
single place a family declares what the control plane otherwise hard-codes:

- `gates`: the family's acceptance-gate modules and their `GateCapability`
  (precision, allowed flags, control invocation).
- `oracles`: the frozen oracle functions per guarded module (the guard spec).
- `protected_paths`: extra whole-file protected paths for the change policy.
- `model_family`: the Runtime Host registry name and its `module:attribute`
  loader.
- `exporter_profiles`: reviewed source closures, only for exportable families.

The gate registry, oracle guard, change policy, exporter and runtime registry
all read these manifests instead of a central table, so adding a model family
plus its `targets/<id>/` needs no edit to any `orchestrate/` table. Importing a
manifest must stay dependency-light: it never imports torch or mlx. An
unclaimed `enginetailor/models/<lane>/model*.py`, or a gate module absent from
the registry, still fails closed.
