# EvoEngine architecture

EvoEngine builds one complete inference engine per target. The public Python
namespace is `enginetailor`, with implementation files under `enginetailor/`.
**A target's complete inference path is the unit of organization.**
The method, verification tools, and reusable kernels are shared; the execution
schedule belongs to the target.

This is the organization policy for new work. The current tree is only partly
aligned: `enginetailor/models/` groups model families and runtime adapters, not fully
isolated targets. [The source map](../enginetailor/models/README.md) describes what exists;
[the migration plan](https://github.com/infinigence/EvoInf-EvoEngine/blob/main/docs/TARGET-ENGINE-MIGRATION.md) records the gaps and
acceptance requirements. A proposed directory is not a qualified engine.

## 1. What counts as one target

The identity is `(model revision, hardware/topology, precision, workload)`.
Workload includes the input/output regime, batch or concurrency, generation or
other output semantics, and any service/SLA requirements. Changing these facts
requires a new qualification; a family name or hardware name alone is not an
engine identity.

A target may support a **declared range**, such as several context lengths or
captured row counts. It need not have one directory per shape. Split the source
when execution order, state ownership, or kernel selection actually differs.
Two target contracts can point to the same implementation if both are
qualified; different numbers in a contract do not justify copying the code.

Three entities must stay distinct:

| Entity | Responsibility | Canonical location |
|---|---|---|
| Model family | checkpoint semantics and trusted reference behavior | `enginetailor/models/<family>/` |
| Target engine | selected compute path, state layout, and execution schedule | a bounded implementation in that family |
| Optimization campaign | hypotheses, budget, tasks, verification, and history | `orchestrate/`, `campaigns/`, `tasks/`, `runs/` |

## 2. What to learn from glm52-min

The reference is ENGINETAILOR's
[`glm52-min` at fd2df81e1 (archived)](ARCHIVE.md).
It fixes GLM-5.2-FP8, SM103 TP8, batch 1. The target and draft forwards each
show their kernel order; weights, collectives, graph capture, and speculative
generation have separate, concrete responsibilities.

Adopt these properties:

- A reader can follow the forward in execution order, including tensor shapes,
  precision conversions, cache writes, collectives, and synchronization.
- Backend selection is resolved before the hot path. Calling an upstream
  kernel directly is valid; routing every call through an `Op` registry is not
  required. `Op` remains an exploration and checking tool.
- A Module earns its Interface when it owns meaningful behavior: weight
  loading, cache allocation, graph replay, or generation state. A one-line
  wrapper that only conceals the next operation usually reduces Locality.
- Reuse upstream implementations where appropriate. Inline execution order
  does not mean copying library kernels, unrolling every transformer layer,
  or reimplementing an upstream VAE or MLX model.
- A supported range, a required rollback, and a measured conditional path have
  explicit selection rules. A past trial alone is not a reason to keep a
  runtime switch.

Do not generalize GLM's TP8, batch size, sparse attention, or speculative loop
to every target. Its CPU fake-model test checks the speculative algorithm; it
does not replace real-model qualification. Its results report also records
long-context nondeterminism and row-count-dependent numerical differences.
The [archived report](ARCHIVE.md)
is evidence for that experiment, not a guarantee for the open-source lanes.

## 3. Source organization

Keep one repository and the existing `enginetailor.models` namespace. Do not create a
parallel `engines/` tree containing copies of the same runtime, or move every
historical path in one change.

The following is an **illustrative destination**, not a runnable package today:

```text
enginetailor/models/<family>/
  README.md                  current targets, limits, commands, evidence links
  family.py                  the family's single registration manifest
  model.py                   existing guarded oracle; retain during migration
  loader.py                  checkpoint loading, only if genuinely shared
  gate.py                    current trusted comparison entry
  <target_slug>/              add when this target has a distinct execution path
    forward.py               ordered compute, explicit prefill/decode or other stages
    weights.py               target layout, packing, sharding; only if needed
    cache.py                 target-owned buffers and lifetime; only if needed
    graphs.py                capture/replay policy; only if used
    generate.py              decode/speculation/rollout loop; name for the real task
    run.py                   usable target entry, initialization outside timing
    bench.py                 measurement adapter to the existing protocol
    README.md                exact support envelope and reproduction instructions
    tests/                   tests of this target's state and interfaces
```

A family registers itself in one place. Its `family.py` exports a manifest that
the gate registry, oracle guard, change policy, exporter and runtime registry
all read, so adding a model family and its `targets/<id>/` edits no central
`orchestrate/` table. The manifest stays dependency-light: importing it never
loads torch or mlx.

A small complete engine may keep fewer files. Multi-device engines may need
`collective.py`; a speculative engine may use `target.py`, `draft.py`, and
`spec.py`; VLA may expose `vision`, `prefix`, and `action` stages; VAE may expose
only `decode`. There is no mandatory universal `BaseEngine` or token interface.

`<target_slug>` is an importable name mapped explicitly to the existing stable
`target_id`. It does not replace campaign identity. Keep target intent and
receipts in `targets/<target-id>/` using the existing contracts. A target README
links to them; it must not introduce a second selection schema or independently
maintained acceptance thresholds.

### Data and state ownership

| State | Owner | Lifetime |
|---|---|---|
| Checkpoint identity, layout and transformed weights | target loader | engine instance; immutable after preparation |
| Standalone KV / latent / action / speculative state | target engine | request or rollout, reset explicitly |
| Serving lifecycle and cancellation | Runtime Host, delegating execution policy to the serving executor | admitted request / service instance |
| Serving page storage, block tables and scheduling | shared serving executor/storage Modules | admitted request / service instance |
| Graph buffers and captured executable | target graph Module | engine instance, with explicit shape and address invariants |
| Reference inputs / teacher trajectory / noise / tolerances | trusted target gate | qualification run; candidate cannot change them |
| Candidate decisions and experiment state | campaign manager and supervisor | bounded task/campaign; never consulted by a forward |

For a served target, preserve the existing shared executor/storage ownership
and explicit cache-view Interface to the model. Currently `serve_openai.Engine`
constructs page storage and the serving scheduler; the Host wraps lifecycle and
delegates policy. Separating engine construction from HTTP must preserve those
semantics, not introduce a competing allocator or scheduler. A standalone
batch-1 engine can own a contiguous cache without importing service machinery.

## 4. Shared code and dependency direction

![Target engine and shared infrastructure](diagrams/target-engine-organization.svg)

The diagram shows permitted dependencies, not a claim that all existing paths
already satisfy them. In particular, construction registries legitimately load
model implementations. Computational primitives must not import model policy.

| Existing zone | What belongs here | What does not |
|---|---|---|
| `enginetailor/harness.py`, family gates, `orchestrate/guard.py` | trusted checks and protocol enforcement | candidate-owned acceptance decisions |
| `enginetailor/ops/` | references and bounded operator portfolios for exploration | mandatory per-call engine routing |
| `enginetailor/backends/`, `enginetailor/kernels/`, `native/` | reusable library/ABI bindings and kernels with provenance | model-layer scheduling or a flag for each past experiment |
| `enginetailor/engine_plan.py`, family `plan.py` | existing typed target and selection contracts | active request state or search policy |
| `enginetailor/quantization/` | artifact, execution, quality and admission contracts across precision choices | treating a successful import or faster kernel as model-quality evidence |
| `enginetailor/runtime/`, `enginetailor/serve_openai.py` | existing serving lifecycle and adapters | a prerequisite for every standalone target |
| `enginetailor/artifacts/`, `enginetailor/control_plane/`, `orchestrate/exporter/` | qualification, packaging, deployment control | dependencies of a compute forward |
| `orchestrate/` | one implementation of dispatch, verify, archive, integrate and publish | a model runtime dispatcher |
| `runs/`, `recipes/` | run evidence, generated index, transferable mechanisms | code imported by a running engine |

Promote a helper to shared code when real consumers need the same semantics and
its Interface is smaller than duplicating that behavior. Two independent
consumers provide evidence for a reusable Seam. A one-target helper stays local
unless it implements an established external ABI. Apply the deletion test:
removing a shallow pass-through should reduce navigation, while removing a
useful shared Module would duplicate substantial behavior.

Existing cross-family imports are migration obligations, not patterns to copy.
Llama's gates and benchmark now directly use the identical shared checkpoint
reader, and standalone graph mechanics live in `enginetailor.backends.decode_graph`.
The exporter and legacy consumers retain their own explicit compatibility
closure. Do not replace real dependencies with empty wrappers and call the
engines isolated.

## 5. One selection, several execution shapes

For existing plan-aware lanes, preserve:

`TargetSpec -> CapabilitySnapshot -> ExecutionPlan -> qualified source closure`

The plan binds the selected implementation, precision, memory policy, and
supported shape rules. Source implements those decisions. Loading must reject
an incompatible plan; it must not silently reinterpret it using ambient
`ENGINETAILOR_*` or `ENGINETAILOR_*` settings. Legacy selectors are construction-time
compatibility inputs with an explicit removal path, not a new policy channel.

Standalone lanes without a plan adapter keep their existing strict task and
gate contracts while migrating. Do not advertise plan-bound export until the
exporter actually supports and qualifies that lane. Do not invent a second
universal configuration object just to give every target the same filenames.

Sharing one source path across shapes is appropriate when a documented,
measured rule selects the kernel. Keeping a universal backend registry in the
token loop to accommodate unknown future targets is not. A new experiment
lives on `task/<slug>`; only an accepted implementation, required rollback, or
measured conditional alternative remains live after integration.

Precision specialization retains the existing
[quantization contracts](../targets/quantization/README.md): implementation
agreement against a precision-matched reference and model quality against the
declared baseline/floor are distinct obligations. Artifact resolution and
execution are separate Adapters. A faster quantized candidate still needs
quality, hardware-fit and target E2E acceptance; directory organization does
not change those rules.

## 6. Standalone inference and serving

The first deliverable for a target is a complete, reproducible workload entry:
weights and inputs in, declared outputs and measurements out. It can be a CLI
or the existing benchmark entry; it does not need an HTTP service.

When the workload requires multi-request serving, use the existing Runtime
Host and protocol adapter. Shared admission, cancellation, scheduling,
observability and deployment policy remain maintained once. The target keeps
its compute schedule and graph policy. Extending the Host is a separate
infrastructure change with cross-lane conformance checks.

The [platform roadmap](https://github.com/infinigence/EvoInf-EvoEngine/blob/main/docs/ENGINETAILOR-ENGINE-PLATFORM.md) remains applicable to
serving and deployment infrastructure. It is not the entry curriculum or a
required dependency for all target engines. Existing ABI and artifact readers
remain compatibility obligations; this organization policy does not delete
them or claim new model coverage.

Because each target keeps its forward pass, state ownership, and acceptance
gate explicit and decoupled from other hardware lanes, delivery is not locked
to one runtime: a verified target can ship as a standalone closure, be ported
upstream via PR into an external serving engine (such as ApxInf, vLLM, or
SGLang) with post-migration serving checks, or be adapted into a custom native
runtime.

## 7. Source, experiments and publication

The [existing lifecycle](TARGET-LIFECYCLE.md) remains authoritative:

- `main` owns trusted infrastructure, qualified source and durable evidence.
- `base` is a generated, inventory-locked starting substrate; never develop on
  it or merge its deletions back.
- `campaign/<name>` integrates verified source for one fixed target.
- `task/<slug>` contains one bounded experiment and is archived before cleanup.
- `target/<target-id>` publishes the qualified, manifest-bound orphan closure.

A target export contains the selected runtime and required external dependency
closure, weight/dependency contracts, and qualification receipt. It excludes
manager state, unrelated models and rejected trials. Source export can still
depend on pinned SGLang, FlashInfer, MLX, or an external engine: a small wrapper
is not evidence of a small dependency closure.

`runs/<slug>/RESULT.md` records each outcome. Reports stay local;
`recipes/` keeps transferable mechanisms. Preserve historical paths
and commands in archived evidence. Update live entrypoints, guard registrations,
export profiles and projection manifests together during source migration.

The base projection now excludes model families by the current package layout
and retains one complete Llama path. The exact lock includes method tooling,
its tests and the reusable recipe library. `enginetailor.substrate` exercises the
portable eager selection with seeded weights; it does not qualify a hardware
target. See [the substrate guide](SUBSTRATE.md). Projection checks run inside
the narrowed checkout before updating `base`; existing campaign pins stay fixed.

## 8. When a target migration is done

The smallest acceptable result is a **complete target**, not a folder rename:

1. Its README identifies the target, support limits, dependencies, source entry,
   exact gate/benchmark contract and evidence. Unsupported modes fail explicitly.
2. A reader can trace the actual compute and state lifetime from that entry;
   runtime selection is fixed before execution or follows a qualified shape rule.
3. Its import/source closure is known, including dynamic imports and native
   assets. A clean target environment can load it without unrelated families.
4. The protected oracle and gate semantics remain unchanged. Any oracle path
   move is a separate reviewed infrastructure change with guard coverage and
   equivalence evidence, never part of an optimization candidate.
5. CPU structure checks pass; independent target E2E quality and paired timing
   pass on the specified hardware. CPU tests do not establish numerical or
   performance parity. A structural refactor claims no speedup without a new
   measurement.
6. Existing callers, selected rollback paths, export profiles and branch
   manifests resolve to the new closure. Rejected runtime code is archived
   before removal; its historical evidence remains usable.

The [Llama pilot design](https://github.com/infinigence/EvoInf-EvoEngine/blob/main/docs/LLAMA-TARGET-DESIGN.md) specifies concrete
interfaces, state ownership, compatibility and timing for the first target.
It does not require reorganizing HTTP serving before standalone execution.

The staged plan specifies which obligations apply to each family. Work proceeds
one target at a time, starting with Llama as the smaller complete path and then
Qwen3, rather than multiplying frameworks or rewriting every lane at once.
