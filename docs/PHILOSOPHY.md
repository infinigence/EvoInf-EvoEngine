# Philosophy — an agent-native engine substrate

**The engine is not the product. The method is.**

**EvoEngine** builds one complete engine for each fixed target. It provides
a **substrate** that lets an AI agent build the *best possible*
engine for one specific target — a given model, on given hardware, under a given
workload — by reusing what already exists and writing custom code only where
measurement proves there is headroom.

**One-sentence vision:** build an agent-driven **optimization foundry** on a
minimal but complete inference-engine substrate, so an Agent can understand one
target's full inference closure and use accumulated experience to generate,
validate, and deliver high-performance paths — either as a standalone target
engine or as upstream PRs back into mature multi-backend serving engines.

## The minimal inference engine substrate

The substrate is intentionally smaller than an industrial general-purpose
framework, but it is not a toy kernel collection. For one target it must still
make the complete inference path legible:

```text
Model graph
    |
Operator scheduling
    |
Memory and KV-cache management
    |
Kernel backends
    |
Hardware interface
```

It omits breadth that does not help the pinned target: universal parsers,
unrelated hardware backends, legacy compatibility layers, and product-level
policy. The point is not the fewest lines at any cost. The point is the
smallest **complete** system in which an Agent can read the relevant whole,
locate a measured bottleneck, change an implementation, verify correctness,
measure the result, and iterate.

That complete system is the target's execution path: selected kernels, weight
layout, state lifetime and generation or rollout schedule. Organize source so
the Agent can follow that path directly. Shared verification and campaign tools
surround it; they do not require a universal runtime abstraction for every
model. Standalone inference and multi-request serving have different state
needs. The concrete source policy and current migration limits live in
[docs/ARCHITECTURE.md](ARCHITECTURE.md).

### Foundry, not a competing monolith

Keeping each target isolated is also how EvoEngine stays clean across hardware
backends without rebuilding another universal serving framework. The minimal
sandbox absorbs the complexity of autonomous agent search, profiling, and
verification; once an execution path clears the acceptance gate, it can either
ship standalone or be contributed upstream as PRs to mature serving engines
(such as ApxInf, vLLM, or SGLang) that already own multi-backend maintenance,
continuous batching, and production serving. Every backend stays decoupled
inside EvoEngine, and every delivery path reuses the same verified evidence.

---

## The split: substrate, campaign, and publication

There are two kinds of code, but five branch roles. The roles are enforced by
the [target lifecycle](TARGET-LIFECYCLE.md), not left as naming folklore.

**Infrastructure — the invariant. Canonical on `main`, projected onto `base`:**

- **Measurement harness** — benchmark + profile. The thing that says *"this is
  the number"* and *"here is the bottleneck."*
- **Correctness oracle** — the naive, obviously-correct reference engine plus the
  operator- and end-to-end checkers. The slow reference is **permanent**: it is
  the trajectory the end-to-end acceptance gate compares every optimization
  against (teacher-forced top-1 ≥98%). It is not a phase to delete — it is the
  ground truth.
- **Contracts** — the operator-testing interface every candidate (reused *or*
  custom) must satisfy: input-generator + reference + checker + benchmarker.

**Target implementation — the variable. Isolated while it is experimental:**

- The actual chosen implementations for *this* target — which kernels, which
  paths, which community code, which custom code.

A new target campaign starts from one immutable commit on the generated minimal
`base` branch. Its experiments use disposable `task/<slug>` worktrees and
integrate verified source into one `campaign/<name>` lane. Every outcome is
archived locally, including intermediate implementations. After a final
read-only qualification, the campaign's bounded post-base delta is promoted to
`main`; `base` is refreshed; and a manifest-bound orphan `target/<target-id>`
branch publishes only that target's runtime closure. Nothing experimental
touches the trusted core, no projection deletion can replay onto `main`, and an
exact reviewed path inventory prevents new target files from silently bloating
the next campaign's substrate.

---

## What a "task" is

A task is pinned by **three** things — optimization is meaningless without all
three:

- **model** — e.g. Qwen3-4B
- **hardware** — e.g. SM100
- **workload SLA** — prefill/decode ratio, batch size, sequence lengths, and the
  goal (latency vs. throughput)

The task becomes a deployable engine through one explicit compilation path:

```text
TargetSpec -> CapabilitySnapshot -> ExecutionPlan -> Exported Engine
```

- **`TargetSpec`** says what must be optimized: model, hardware identity,
  precision, workload identity, and service shape. Numeric SLA thresholds
  remain in the task/benchmark contract for now.
- **`CapabilitySnapshot`** records what the actual target environment can
  provide: device properties and available library/native backends.
- **`ExecutionPlan`** fixes how this target will run: selected model path,
  scheduler, memory/KV layout, kernels, precision policy, and service shape.
  It is deterministic, serializable, diffable, and hashable.
- **Exported Engine** is the minimal runtime closure plus the immutable plan,
  weights contract, dependency lock, and qualification receipt that proved the
  exact selection.

An Agent's **`OptimizationPlan` is not the `ExecutionPlan`**. The former is a
mutable research proposal: hypotheses, candidates, measurements, rejected
directions, and the next experiment. The latter is a runtime contract produced
only from owner-selected, verified choices. Search policy and discarded ideas
belong to the control and knowledge planes; they are not shipped into the
token loop.

The manager records prospective experiment decisions and attributed outcome
interpretations through the [planning feedback Interface](AGENT-OPTIMIZATION.md).
Predictions and costs inform the next experiment; they never replace the
independent performance gate or alter an immutable task contract.

---

## The Agent workflow

```text
User -> task.md -> Manager Agent
                       |
             +---------+----------+
             |                    |
       Task Analyzer      Knowledge Retrieval
             \                    /
              `-> Optimization Planner
                         |
               Specialized Optimization Agent
                         |
              Minimal Runtime -> Benchmark
                         |             |
                         `--- feedback-'
                                |
                             Manager
```

The Manager owns iteration and the evidence trail, not runtime policy. Task
analysis produces the target contract; retrieval proposes relevant structured
experience; the planner ranks experiments; specialized agents modify one
bounded slice; oracle, gates, and benchmark decide the result. Only the
owner-selected verified result is compiled into an `ExecutionPlan`.

---

## The swap contract (layered)

Every swappable unit sits behind a stable contract, so the agent can plug in
candidate A / B / C and let the harness pick the winner for *this* task.

- **Op-level** *(start here)* — kernels: attention, mlp, rmsnorm, rope, sampling,
  behind the `Op` contract.
- **Path-level** *(next)* — decode / prefill / kv-cache as swappable subsystems
  behind their own contract.

---

## The loop the agent runs, per task

1. **Reuse first.** Wire in what the community already built — torch `sdpa`,
   FlashInfer, sgl-kernel, Triton kernels, whole existing paths.
2. **Measure.** The harness says whether that is already at the roofline or
   leaves headroom.
3. **Optimize only where measured headroom exists.** Custom code is *earned* by a
   gap, never assumed.
4. **Accept only on the end-to-end test.** The op-level harness is a fast
   *filter*; the full-engine e2e gate (`python -m enginetailor.models.qwen3.gate`: teacher-
   forced top-1 ≥98%, the "Paris" probe, batched/prefix regression — one
   command, one model load) is the sole **acceptance authority**, run every
   time before trusting a win. Record the e2e before→after numbers in markdown
   (`RESULT.md`) — an accepted win without its e2e performance written down does
   not count.
5. **Keep the winner** on the target campaign lane. Once the complete target
   tip passes an exact read-only qualification, promote its bounded delta to
   `main` and publish the strict target source branch. Keep unsuccessful source
   out of `main`; keep its evidence and transferable lesson.

---

## Non-negotiables

- The reference oracle stays on `main`. Forever. It **is** the oracle.
- **Numerical correctness is measured by the trusted gate; semantic regression
  requires a recorded agent review of real answers.** Follow the real-question
  protocol in [AGENTS.md](../AGENTS.md): each experiment freezes its own original
  outputs once and compares every candidate against them. Equivalent wording
  and unchanged original factual mistakes are not optimization regressions;
  unresolved or regressed answers block acceptance. These corpora are experiment
  evidence on `main`, not contents of the minimal `base`. The numerical gate is
  **teacher-forced top-1 agreement** (≥98%): both paths driven by the *same*
  reference trajectory, compared per step — so a faithful fused kernel's rare
  1-ULP argmax flip is one isolated step, not a cascade. This is what makes
  aggressive reuse and rewriting safe. *(Lesson learned: free-running token
  identity is the WRONG bar — over a long decode it fails even the correct engine
  once any kernel's rounding differs by a last bit, and it rejected every
  legitimate faster kernel. Bit-exact `--strict` stays only for
  algebraically-identical changes like weight fusion.)*
- Nothing unverified touches `main`: an experiment passes independent verify
  before campaign integration, and the whole campaign tip passes a final
  read-only qualification before promotion.
- Reuse beats reinvention until measurement says otherwise.
- **Source portfolios are curated, not append-only.** Keep a variant live only
  when it is the accepted implementation, a required rollback, or a measured
  conditional alternative with an explicit selection rule. A routine reject
  leaves the maintained source tree when its task is cleaned; its exact diff
  and measurements remain in `runs/`, and its transferable mechanism belongs
  in `recipes/`. This preserves the ability to revisit a hypothesis without
  making every failed experiment a permanent runtime/API/test obligation.

The **Experience Database** is a logical, queryable index over that durable
memory, not a replacement for it. `runs/` remains the experiment dataset,
`Op.variants` the bounded runnable portfolio,
and `recipes/` the transferable mechanism. The index may connect
`Hardware × Model × Operator × Problem × Optimization × Implementation ×
Result × Constraint`, but provenance continues to resolve to those canonical
artifacts.

---

## What we build next (the infrastructure *is* the work)

The optimizations are the agent's job. Ours is the substrate that makes them
safe and cheap:

1. **Operator-testing infra** — generalize `Op` into a robust, reusable component
   contract: any candidate declares inputs / reference / check / bench and is
   auto-scored.
2. **Component registry + selection harness** — given N candidates for a unit,
   run all, keep the correct-and-fastest for the task's workload shape.
3. **Task spec** — a small declarative `(model, hardware, workload SLA)` that
   parameterizes the harness and binds one campaign target.
4. **Branch/worktree lifecycle** — immutable substrate pin, one target campaign
   lane, disposable experiment worktrees, safe cleanup, final qualification,
   promotion, and strict publication.
5. **Target compiler** — the Qwen3 serving vertical slice now turns
   `TargetSpec + CapabilitySnapshot` and verified selections into one immutable
   `ExecutionPlan`; extend this family by family without rebuilding a global
   mega-config.
6. **Target-slice exporter** — Qwen3 export V3 now binds the canonical plan and
   Runtime ABI to its minimal source/dependency closure and qualification
   evidence. Extend the same contract to Llama and materialized native/AOT
   assets without deleting the oracle, variants, gates, runs, or recipes from
   the learning substrate.

---

*Core principles locked in 2026-07-11; the target-compilation boundary was
clarified in 2026-07-31; the target branch lifecycle was made explicit in
2026-08-01.*

## Recursive improvement requires evidence

Each optimization round starts from the latest independently verified best, keeps
the original correctness reference, and records the evidence that changes the next
decision. Failed candidates remain research data, not the default runtime. Repeated
status reports or unchanged blockers are not progress. See the
[iteration contract](EVIDENCE-DRIVEN-EVOLUTION.md).
