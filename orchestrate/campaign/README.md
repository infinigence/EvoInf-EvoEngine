# Campaigns

A campaign runs a budgeted series of experiments on one target. The manager
uses [experiment plans and feedback](../../docs/AGENT-OPTIMIZATION.md) to choose
the next task. The supervisor verifies each result, integrates eligible changes
on the campaign branch and archives every outcome locally.

Draft each task in `campaigns/<name>/tasks/<slug>.md` using a [template](../../tasks/).
`dispatch` and `dispatch-many` look there first, then in `tasks/<slug>.md` for
older workflows. An explicit `dispatch --task <path>` overrides both paths.

```
Human
  └─ target id + OBJECTIVE.md + optimization floor + a budget
        │
        ▼
base@immutable → campaign/<name> (one fixed model/hardware/workload)
        │
        ▼
Campaign loop daemon (`enginetailor-loop-<name>`)
  ├─ keeps manager + supervisor sessions present while campaign is non-terminal
  └─ checks the manager's durable backend-specific launch binding
        │
        ▼
Manager Codex or Claude  (tmux: enginetailor-mgr-<name>, owns planning)
  ├─ writes PLAN.md and tasks/<slug>.md under campaigns/<name>/
  ├─ reads one compact deterministic `status --manager-json` projection
  ├─ dispatch-many --slug a --slug b ... (atomic parallel fan-out)
  └─ reads compact events + advisory memory notes + cited evidence
        │
        ▼
orchestrate/spawn.sh  →  Hiker, native or Humanize worker (enginetailor-<slug>, isolated worktree)
        │
        ▼
Supervisor daemon  (deterministic; no LLM)
  ├─ poll RESULT.md / TASK-DONE + expose waiting_reason
  ├─ handoff.py → reject committed RESULT/runs before expensive verify
  ├─ collect.py → canonical compact events/<id>.json + rebuilt events.jsonl view
  ├─ verify.sh  (guard + smoke + gate + negative control)
  ├─ memory_hook.py → advisory evidence/reflection note (no recommendation)
  ├─ merge.py   (§3b: integrate to campaign lane / archive locally / escalate)
  └─ notify.py  → one short tmux line to the manager
```

**Hard rule:** the manager decides *what to try next*; scripts enforce the
fixed target identity, immutable substrate/dispatch commits, GPU admission,
worktrees, timeouts, the gate, destination ownership, cleanup, and git hygiene.
The complete branch contract is
[docs/TARGET-LIFECYCLE.md](../../docs/TARGET-LIFECYCLE.md).

## Hiker workers

The v2/v3 task templates set `worker_executor: hiker`. By default,
EvoKernel runs `ralph_loop_variants/basic` with the selected Codex worker.
Each turn starts a fresh Codex Goal in the same task worktree. Use a Codex
CLI with app-server support for `thread/inject_items` and `thread/goal/set`
(tested with 0.177.3). For native execution, set `worker_executor: spawn`.
Existing tasks that omit the field keep native execution.

For read-only measurements or final qualification that may need more than
three turns, set `worker_executor: spawn` before compiling the task.
The basic Hiker loop stops after three consecutive idle turns. Measurement
tasks have no editable source paths, so collecting measurements alone
leaves a successful turn idle. A worker must complete its handoff by the
third such turn. A longer deadline does not change this limit.

For a shared Metal device, create the regular file named by
`ENGINETAILOR_ACCELERATOR_LOCK` before dispatch. Use the same absolute path
for every worker and the verifier. Hiker preflight rejects a missing file
or a symbolic link when you set this variable.

The [development requirements](../../requirements-dev.txt) install a tested
[EvoKernel revision](https://github.com/infinigence/EvoInf-EvoKernel/pull/3)
in editable mode so Hiker can load its `flows/` directory. If you use this
environment, set `ENGINETAILOR_HIKER_PYTHON` to its Python executable.
For a separate Hiker environment, run these commands before the campaign.

```bash
git clone https://github.com/infinigence/EvoInf-EvoKernel.git ../EvoInf-EvoKernel
kernel=$(cd ../EvoInf-EvoKernel && pwd)
git -C "$kernel" fetch origin refs/pull/3/head
git -C "$kernel" switch --detach FETCH_HEAD
uv venv --python 3.12 "$kernel/.venv"
export ENGINETAILOR_HIKER_PYTHON="$kernel/.venv/bin/python"
uv pip install --python "$ENGINETAILOR_HIKER_PYTHON" -e "$kernel"
```

To let a second Codex agent advise the writer after a stall, bind roles to
members of the campaign's [private agent pool](../../docs/HUMANIZE-EXECUTOR.md).
For example, use these TASK front matter fields with members named `writer`
and `advisor`.

```yaml
worker_executor: hiker
hiker_flow: predict_then_calibrate
hiker_agents: large_model=writer,small_model=advisor
```

Hiker validates the flow and roles before launch. The same bindings work
with `fix_across_workloads`. For `flame_chase_variants/basic`, bind at least
two roles. The compiled contract sorts role names, which sets the relay order.
Missing dependencies or invalid bindings fail dispatch.

Hiker sets the turn order and time budget and tracks idle turns. EvoEngine
enforces turn timeouts, the task deadline, device leases and the measurement
queue. Only changes to declared source paths count as progress.

Inspect `runs/<slug>/hiker/` for the SDK revision, Goal receipts, shared
state and flow summary. A flow that ends without a valid handoff fails the
worker. The supervisor checks the candidate and runs the registered verifier
before integration.

## Humanize workers

New v2/v3 TASKs may select `worker_executor: hmz` with the manager's own
`hmz_flow`, `hmz_agents` pool binding, `hmz_max_cost` and `hmz_protect`
([docs/HUMANIZE-EXECUTOR.md](../../docs/HUMANIZE-EXECUTOR.md)); the fixed
`hmz_ralph_loop` and `hmz_flame_chase` remain. Omission retains native spawn. Declared
Humanize workers use the dispatch-pinned deadline, observed activity and
deterministic finalizer instead of a Goal row. Worktree preparation, physical
leases, session locks and independent registered verification stay the same.
See [Humanize execution](../../docs/HUMANIZE-EXECUTOR.md#governed-workers) for
profile roles, the SDK interpreter and the approved archive-only inconclusive
handoff.

## Human SOP — how to start (anti dual-controller)

**One human ↔ campaign channel: `enginetailor-mgr-<name>`.** Do not keep a second
long-lived Codex/Claude that also dispatches, hand-runs `verify.sh`, or edits
PLAN/BACKLOG in parallel with the manager (that is how bootstrap agents become
a second Manager).

| Who | Does | Does not |
|---|---|---|
| **Human** | OBJECTIVE + budget; rare overrides via mgr attach / `cli notify` | Spawn workers by hand; treat Cursor/bootstrap chat as Manager |
| **Manager** (`enginetailor-mgr-<name>`) | PLAN, `dispatch`, react to compact events | Open worker transcripts |
| **Supervisor** (`enginetailor-sup-<name>`) | collect → verify → merge → notify | Plan or dispatch |
| **Worker** (`enginetailor-<slug>`) | One TASK → RESULT / TASK-DONE | Self-extend into the next TASK |
| **Bootstrap agent** (optional) | Run the commands below once | Stay resident after mgr/sup are up |

```bash
cd /path/to/EngineTailor
# optional Phase-0 pin
# python scripts/probe_vendor_env.py --require --out runs/<name>/vendor-env.md

# 1) init from objective + floor
python -m enginetailor campaign init \
  --name <name> \
  --target-id <target-id> \
  --objective targets/<target-id>/OBJECTIVE.md \
  --floor docs/OPTIMIZATION-FLOOR-checklist.md \
  --substrate-ref base

# The default lifecycle is:
# base@pinned -> campaign/<name> -> task/<slug>
#             -> final promotion -> target/<target-id>.
# Existing campaign branches require an audited --resume-integration.
# To continue a qualified target already on reviewed main, replace
# --substrate-ref base with --existing-target-ref <full-main-commit-SHA>.
# This keeps the existing model path while pinning an immutable seed.

# New campaigns default to generic ecosystem policy v1. If a canonical intake
# already exists, add --optimization-intake targets/<target>/ecosystem/intake.json.
# Otherwise the manager's first action is broad retrieval + explicit review,
# followed by:
# python -m enginetailor campaign register-intake --name <name> \
#   --path targets/<target>/ecosystem/intake.json --sha256 <digest>

# 2) start the one durable control-plane loop: manager + supervisor together.
# Codex managers retain /goal; Claude managers use durable transcript health.
export ENGINETAILOR_MANAGER=codex
export ENGINETAILOR_MANAGER_MODEL=gpt-6.1-sol
export ENGINETAILOR_MANAGER_EFFORT=xhigh
# Workers follow ENGINETAILOR_CAMPAIGN_WORKER* (default: same backend as manager)
export ENGINETAILOR_CAMPAIGN_WORKER=codex
export ENGINETAILOR_CAMPAIGN_WORKER_MODEL=gpt-6.1-sol
export ENGINETAILOR_CAMPAIGN_WORKER_EFFORT=xhigh
export ENGINETAILOR_CODEX_FAST=0                 # non-fast unless explicitly changed
export ENGINETAILOR_MODEL_DIR=...                  # model weights if not default
python -m enginetailor campaign start <name>

# 3) talk only to the manager
# tmux target normalizes dots in <name> to underscores.
tmux attach -t enginetailor-mgr-<name>
# or: python -m enginetailor campaign notify --name <name> --message '...'

# Manual dispatch (inherits $ENGINETAILOR_CAMPAIGN_WORKER* from manager shell, or flags):
# python -m enginetailor campaign dispatch --name <name> --slug <slug> \
#   --worker codex --model gpt-6.1-sol --effort xhigh

# Parallel fan-out for independent, same-phase tasks:
# python -m enginetailor campaign dispatch-many --name <name> \
#   --slug <slug-a> --slug <slug-b> --slug <slug-c>

# status anytime (read-only OK from anywhere)
python -m enginetailor campaign status --name <name>
# compact per-turn manager Interface (obligations + legal operations only)
python -m enginetailor campaign status --name <name> --manager-json
```

After step 2: **stop any bootstrap Codex/Cursor agent** that was only used to
type these commands. Mid-campaign GPU contamination: notify the **manager** to
abandon the lease and re-dispatch (let `lease()` pick a free GPU) — do not open
a second planner.

One-shot tasks without a campaign still use `orchestrate/spawn.sh` — they will
**not** self-continue; continuous optimization requires this outer loop. The
loop is a durable shell monitor, not an assumption that a `/loop` slash command
exists. It restarts a missing manager from campaign artifacts and makes the
manager's `/goal` completion condition the campaign terminal state.

For Codex, launch binds the exact fresh Goal row and thread in
`manager-launch.json`. Every loop pass checks that row and writes
`manager-health.json`; `manager-health-events.jsonl` preserves status transitions.
A tmux session alone no longer counts as healthy. A missing manager or an empty
shell with an active Goal can be recreated. A surviving process outside its
session, an ambiguous Goal, an inactive Goal, or ten minutes without Goal activity
and without a registered worker/preparation job requires owner review. The loop
does not send `/goal resume`, change task counts, or extend the campaign clock.
Existing campaigns without an exact launch binding require an intentional owner
recovery before this check can certify their manager.
For Claude, launch assigns a fresh session UUID and binds the transcript under
the selected configuration directory. Every loop pass reads activity metadata
from that exact transcript. Ten minutes without activity follows the same
worker/preparation decision rules as Codex. Three consecutive assistant records
whose model is `<synthetic>` require owner review with `agent_api_failing`.
Transcript text is not copied into health receipts. Missing or unreadable
transcripts cannot certify health. The loop does not resume a blocked agent or
extend its campaign clock.

### Select agents with a private profile

Set `ENGINETAILOR_AGENT_PROFILE` or pass `--agent-profile` to `scripts/optimize.sh`.
The external JSON file uses schema 1:

```json
{
  "schema_version": 1,
  "agents": {
    "planner": {"backend": "claude", "model": "model-a[1m]", "effort": "xhigh",
                "env_file": "/absolute/private/agent.env",
                "config_dir": "/absolute/private/agent-config"},
    "builder": {"backend": "codex", "model": "model-b", "effort": "high"}
  },
  "roles": {"manager": "planner", "worker": "builder"}
}
```

`env_file` and `config_dir` are optional. The environment file must be a regular
file with mode `0600` and literal `KEY=VALUE` lines. Shell expansion is not run.
Allowed keys are `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_API_KEY`,
`ANTHROPIC_DEFAULT_OPUS_MODEL`, `ANTHROPIC_DEFAULT_SONNET_MODEL`,
`ANTHROPIC_DEFAULT_HAIKU_MODEL`, `ANTHROPIC_SMALL_FAST_MODEL`, `OPENAI_BASE_URL`,
and `OPENAI_API_KEY`. The configuration directory selects `CLAUDE_CONFIG_DIR`
or `CODEX_HOME`. Use an isolated directory when user-level CLI settings would
override the selected environment.

The shared loader's `env` command emits only non-secret shell settings. Its
`exec` command reads the selected role's private settings directly into the
child environment. A profiled worker does not inherit its manager's credentials
or configuration directory. Launch metadata records backend, model, effort,
configuration directory, and environment-key names. It omits environment values
and the environment-file path. Without a profile, the existing backend environment
settings and user CLI configuration remain available. `--agent codex|claude`
selects the manager; explicit overrides that contradict a profile are rejected.

Use the finite preparation wrapper for owner diagnostics or original-corpus
collection that happens before a registered worker exists:

```bash
python -m orchestrate.campaign.manager_health run-preparation \
  --name <campaign> --job-id <unique-job> --owner <owner> \
  --deadline-utc <UTC-time-inside-campaign-window> -- <command> <arguments>
```

The wrapper records its PID/start identity, command, child identity and log in
`manager-preparation/<unique-job>/`. It stops its own process group at the fixed
deadline and writes `result.json` with exit code and timeout status. Commands must
keep their services in that group. Existing accelerator leases and acceptance
rules still apply; this wrapper is not a worker dispatch or a source-acceptance
path. A job id cannot be reused. A live finite job explains quiet Goal activity;
a dead process, deadline, or completed result requires a recorded handoff.

On completion the loop sends an active manager one notification to review the
result and take the next legal action. For a blocked/paused/limited Goal it writes
`action: owner_required` instead. The owner monitor must consume that state and
review the concrete blocker, including any protected-tool or approval boundary.
Preparation success alone does not authorize resuming a blocked Goal. After
review, record the exact result-to-next-action handoff:

```bash
python -m orchestrate.campaign.manager_health acknowledge-preparation \
  --name <campaign> --job-id <unique-job> --evidence <review-file>
```

The handoff binds hashes of the result and review. A failed job also needs a
reviewed disposition; acknowledging it never turns it into a pass. The owner
explicitly resumes the same Goal after its blocker is resolved, or confirms the
old manager has stopped before using `manager_start.sh --replace`. The manager
reconciles existing workers and preparation before dispatch. The supervisor
continues deadline cleanup while owner review is pending.

`loop_start.sh` owns the supervisor in normal operation. Invoke
`cli supervisor --once` only for bounded debugging or test passes; a
stand-alone supervisor deliberately does not plan or dispatch.

If a target's correct gate invocation cannot be expressed by the reviewed gate
registry, keep the direction blocked and do not dispatch against a different
candidate. The owner can terminally record the infrastructure blocker on a
quiescent campaign with `cli owner-escalate --name <name> --reason <reason>
--evidence-path <repo-relative-file>`. After an owner-reviewed correction,
start a new campaign from the corrected substrate; the old snapshot remains
auditable.

## Files

| File | Role |
|---|---|
| `cli.py` | binds command names to their handlers and runs campaign commands |
| `cli_options.py` | declares arguments, defaults and validation shared by both CLI entry points |
| `state.py` | load/save `campaign_state.json` (atomic; the source of truth) |
| `iteration.py` | compact read-only manager projection + dispatch/dependency blockers; no planning policy |
| `lifecycle.py` | target identity, immutable substrate pin, campaign branch/worktree, and destination checks |
| `events.py` | canonical immutable `events/*.json`; atomically rebuilt `events.jsonl` projection; one-line render |
| `memory_hook.py` | best-effort campaign-start / post-verify evidence reminders; never plans or gates |
| `collect.py` | `RESULT.md` → compact summary (front-matter + body fallback) |
| `dispatch.py` | GPU lease + compose TASK (+ WORKER_ADDENDUM) + wrap `spawn.sh` |
| `commit_pin.py` | cross-check trusted base/candidate commits and task snapshots |
| `handoff.py` | one shared worker/orchestrator artifact boundary + clean-input policy |
| `worker_handoff.py` | worker-side final preflight before printing `TASK-DONE` |
| `merge.py` | §3b policy + target-lane integration + main provenance + post-integration smoke/revert |
| `cleanup.py` | archive/ref/worktree-bound safe deletion of terminal task branches |
| `promotion.py` | final qualification check + bounded campaign-delta promotion + base refresh |
| `target_publish.py` | manifest-bound orphan target tree + structural validation + atomic ref update |
| `supervisor.py` | poll loop: collect → verify → merge → notify → stop rules |
| `notify.py` | `tmux send-keys` one short event line to `enginetailor-mgr-<name>` |
| `gpu.py` | lease/release over `/tmp/enginetailor-sm100-gpu-{0..3}.lock` |
| `loop.sh` | durable manager/supervisor reconciliation while campaign is non-terminal |
| `loop_start.sh` | start `loop.sh` in `enginetailor-loop-<name>` with the launch env pinned |
| `manager_start.sh` | launch the manager (Codex default / Claude) in tmux |
| `manager_health.py` | exact Codex Goal or Claude transcript health, finite preparation receipts and result-bound handoff; never dispatches |
| `agent_profile.py` | private agent pool (members, manager/worker and other named roles, subagent aliases), non-secret launch metadata, and process-environment injection |
| `templates/MANAGER.md` | manager system prompt (isolation + merge + vendor rules) |
| `templates/WORKER_ADDENDUM.md` | appended to every TASK: verdict contract, vendor rights, RESULT front-matter |
| `templates/AUDITOR.md` | optional independent auditor prompt |
| `templates/event.schema.json` | compact-event shape |
| `templates/RESULT.schema.md` | required RESULT front-matter + semantics |

Reused (not replaced): `orchestrate/spawn.sh`, `verify.sh`, `archive.sh`,
`guard.py`, `watch.sh`.

## Auto-merge policy (deterministic — TASK §3b)

`merge.py` runs **only after `verify.sh` is ALL GREEN** (guard → smoke → gate →
negative control). It parses RESULT front-matter (`verdict`, `default_on`,
`win_bar_met`, `strategic_merge`, `regressions`) and applies:

| RESULT | Action |
|---|---|
| **WIN** + `default_on=true` + recomputed numeric bar + L2/L3 + no guardrail regression | pre-archive → integrate source into campaign lane → smoke → verify the local archive → safe cleanup |
| **ENABLE** + gate PASS + no tip regression + `strategic_merge=true` | **integrate** a task-qualified stable paired positive gain below the optional major-WIN bar, or durable substrate such as an env-gated fuse/vendor hook |
| **STOP** (env-gated OFF, no default change) | archive RESULT/diff; tip defaults unchanged |
| **FAIL** / verify red | no merge; archive |
| WIN claimed but missing paired A/B or win bar | treated as STOP / evidence-insufficient; no merge |
| WIN + guardrail regression | **escalate** (human) |

Integration mechanics:

- A compatibility-named global flock `/tmp/enginetailor-main-merge.lock` serializes
  source integration and `main` provenance writes across campaigns.
- Dispatch records the full `base_commit`, SHA-256 pins and trusted snapshots
  for `TASK.md` / `.task-contract.json`, and an allowlisted verifier
  environment in campaign state. The worker-owned `.task-base` is only a
  witness and must equal that state pin.
- Completion stops the worker session without releasing its GPU reservation,
  then pins one full `candidate_commit`. Independent verification and merge
  both reject legacy records without these pins or any later HEAD/branch,
  task, or compiled-contract movement.
- The branch archive is captured against its `.task-base` SHA **before** the
  source destination moves, so `diff.patch` cannot collapse after integration.
- Lifecycle v1 source is sanitized and squash-committed to the campaign's
  persistent clean integration worktree. Legacy-v0 campaigns retain the old
  `main` destination. A conflict aborts and escalates; it is never forced.
- After integration, the smoke registered for the task's gate (`smoke_module`,
  default `enginetailor.smoke`) runs on the exact destination under
  `ENGINETAILOR_PYTHON`. On failure the exact new commit is reverted and the task
  escalates. Promotion and target publication run the smoke registered for the
  final qualification task's gate the same way.
- The supervisor records local archive hashes in the campaign state. Terminal cleanup deletes a task worktree/ref only after archive,
  candidate, branch, and residue checks all pass.

**ENABLE is first-class substrate, not a loophole.** It still requires gate
PASS, smoke PASS, no oracle edits, and no tip regression beyond the documented
noise threshold. The manager evaluates whether and when a consumer experiment
is justified and records that reasoning in the campaign plan.

## Vendor / dependency source edits (explicitly allowed — TASK §3c)

First-class, not a last resort. Workers and the manager may **patch DeepGEMM /
FlashInfer / sgl-kernel / Triton** and similar tip-path libraries when
measurement shows the installed binary/API leaves headroom or blocks a correct
fuse. Prefer a vendored/editable pin under repo control; record the exact
package + commit/hash in RESULT. Upstream PR is optional — **the EngineTailor merge does
not wait on upstream.** The guard (`guard.py`) allows vendor trees; the only
forbidden surface is the EngineTailor **oracle / gate / harness** semantics. This is
encoded in `templates/MANAGER.md` and `templates/WORKER_ADDENDUM.md` so every
spawned TASK inherits it.

## GPU leasing

Set `campaign init --worker-timeout-hours 1` when a bounded campaign cannot
spend the default eight hours waiting for one Worker. The deterministic
Supervisor enforces this existing budget field even when an agent is waiting
for its inference connection. TASK trial/handoff limits and the campaign wall
budget remain separate, and independent verification retains its own bound.

For Qwen3-4B CUDA campaigns, set `ENGINETAILOR_SEMANTIC_RUNTIME=qwen3-cuda`
and `ENGINETAILOR_SEMANTIC_SUITE` to the experiment's frozen real-question
JSON (160 output tokens, 2048 context limit). Prepare its original corpus once
with `python -m orchestrate.semantic_compare --prepare-reference --runtime
qwen3-cuda --suite <path> --baseline <full-source-SHA> --snapshot <local-model>
--output <reference-directory>` inside a broker job. Pin that directory through
`ENGINETAILOR_SEMANTIC_REFERENCE` and enable
`ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED=1`. Each Worker collects against that
corpus and reviews every full answer; independent verification validates the
source/checkpoint/input/output binding and rejects unresolved/regressed reviews.
This supplements the unchanged numerical gate; it does not certify absolute
factual accuracy. `CODEX_HOME` is forwarded explicitly so an experiment can use
its own private login cache without inheriting another tmux session's account.

For a broker-managed host, set `ENGINETAILOR_GPU_ALLOCATOR=broker`, `ENGINETAILOR_GPU_RUN` to
the absolute `gpu-run` executable, `ENGINETAILOR_BROKER_SOCKET` to its socket, and
`ENGINETAILOR_BROKER_OWNER` to the authorized owner before `loop_start.sh`. The manager
and workers stay CPU-shielded with `CUDA_VISIBLE_DEVICES=-1`; the campaign's
one logical slot does not designate a physical GPU. Each worker CUDA command
uses `python -m orchestrate.campaign.broker --mode shared|exclusive --label
<slug>-<phase> -- <command>`; the supervisor obtains a fresh exclusive broker
job for independent `verify.sh`. Broker job IDs and terminal states belong in
the task evidence. Do not use the local GPU lock route on this host.

The following local allocator applies only when the host is not broker-managed.

A GPU is *free* when it has neither an atomic cross-campaign `.reserve`
sidecar nor a live external `flock`. `spawn.sh` holds the per-GPU flock for the
worker tmux shell's lifetime and explicitly exports `CUDA_VISIBLE_DEVICES`.
At completion the supervisor pins the candidate, stops that shell, retains the
reservation, and acquires the same device flock around verification. It checks
commit, task/contract hashes, and worktree cleanliness before and after the
gate. Merge, archive, escalation, spawn failure, and timeout paths release the
reservation. Dry-run dispatch is non-mutating.

Campaign state mutations are serialized with `campaigns/<name>/.state.lock`,
so a manager dispatch cannot overwrite a concurrent supervisor update.

`dispatch-many` validates the whole batch and records all `queued` workers
under that lock, then releases it before invoking `spawn.sh` concurrently.
This removes TUI startup from the campaign-state critical section. If any
contract, budget slot, or GPU lease is unavailable, no worker in the batch is
launched. Once spawning begins, one launch can fail without cancelling its
siblings; every outcome is recorded separately.

On a one-device lock-mode host, a reviewed target may declare
`experiment.resources.device_access: queue`. Workers then
use worker/task capacity without a physical lease or session device lock. Each
TASK must declare a compiled `measurement_plan`; every worker model/device job
uses its named, prospectively budgeted queue entry. The supervisor obtains its
own exclusive verification through that queue. Initial controller preparation
retains its existing exclusive lock by owner decision. Targets without the
declaration retain one-worker admission. See
[measurement queue](../../docs/MEASUREMENT-QUEUE.md) for source policies, receipts,
fixed request allowances and the existing worker trust boundary.

## Budget, replanning, and scientific completion

`campaign_state.json.budget`:

- `max_parallel_workers` — dispatch refuses beyond this (not an error).
- `max_tasks` — hard cap on dispatches; v1 campaign exhaustion becomes
  `stopped_incomplete` when coverage is open.
- `max_wall_hours` — campaign wall; v1 exhaustion becomes
  `stopped_incomplete`, never scientific completion.
  The manager may end a quiescent campaign before its wall with
  `cli stop-early --name ... --reason ... --evidence-path ...` once every task
  is terminal and archived. It records the same `stopped_incomplete` status
  and a `stopped` event, preserving clock, counters and direction coverage,
  so `continue` can start the next stage immediately.
- `min_e2e_gain` — the optional major-WIN bar the manager plans against
  (default 0.05). It does not block a verified `ENABLE` admitted by the task's
  explicit stable-gain or strategic-substrate rule.
- `max_consecutive_stops` — N consecutive STOP/FAIL or rejected ENABLE →
  v1 status `replan_required`; a verified merged WIN/ENABLE resets the
  sequence. The manager documents a new profile/memory-based plan and runs
  `resume-replan --reason ... --evidence-path ...`.
- `worker_timeout_hours` (default 8) — a worker with no `RESULT.md` past this →
  `worker_timeout` event, task failed.
- New v2/v3 TASKs may explicitly declare `worker_wall_minutes: 180` (positive
  integer) to replace that task's default timeout. Dispatch pins an absolute
  clock, checks the complete duration fits the active campaign end and a
  continuation's source cutoff for candidate tasks, and passes the deadline to
  the worker Goal/directive/environment. The supervisor checks its immutable
  compiled binding and must observe/stop the completed worker before expiry.
  Include lock queues, setup, collection, report and at least one supervisor
  poll; independent verification has the separately bounded campaign window.
  Missing optional field preserves old contract bytes and timeout behavior.
  This never edits an old/active contract, campaign clock, historical counter,
  acceptance sample count or quality gate.
- `auto_merge` — ON by default. When false, a green merge-eligible task stops
  in terminal `verified` state for an explicit `cli merge`.

## Dispatch preflight and phases

Campaign dispatch fails closed unless TASK front matter declares the current
`campaign_phase`, `campaign_cell_status: OPEN`, an `ELIGIBLE` backlog item, a
filled budget/headroom citation, an explicit acceptance rule (for example a
stable paired positive-gain anchor or a numeric/external SLA), the
model/precision gate, an exact current checklist `floor_item`, existing
`recipe_ids`, a registered active `direction_id`, and
`direction_policy_version: 1`. Ecosystem policy v1 additionally requires the
exact registered `optimization_intake_path`/`optimization_intake_sha256`,
`ecosystem_policy_version: 1`, and admitted `ecosystem_candidate_ids` (or
explicit `none`). This is the common pre-campaign retrieval boundary for every
runtime, not an SGLang-only step. New tasks use
`task_contract_version: 1` (or `2` to also declare the source-change scope and
integration policy); either version pins the model/hardware/workload, exact
benchmark and gate commands, metric direction, and repeats.

Lifecycle-v1 campaigns additionally require `lifecycle_policy_version: 1` and
the campaign's exact `target_id`. The first task binds the full
model/hardware/workload tuple; every later task must match it. Dispatch resolves
the campaign integration ref to one immutable commit and `spawn.sh` refuses a
reused worktree from a different base. New campaigns use lifecycle v1 by
default. `--lifecycle-policy legacy-main` is compatibility-only; historical v0
state remains readable and is never silently migrated.

Campaigns created before commit/task pinning remain readable, but their active
task records are deliberately not grandfathered into verification or merge.
They emit an explicit provenance escalation and must be re-dispatched so the
orchestrator—not a worker-owned file—can establish the trust anchors.

Before leaving a phase, record an existing repository artifact. A skip also
requires the concrete incompatibility mechanism:

```bash
python -m enginetailor campaign record-floor --name <campaign> \
  --status complete --evidence-path runs/<slug>/RESULT.md
python -m enginetailor campaign advance-phase --name <campaign>
```

Campaigns whose `phase_index` predates this ledger must backfill each earlier
phase with its existing run/PLAN evidence before their next dispatch; phase
index alone is deliberately not grandfathered as proof.

Search directions are separate from task verdicts:

```bash
python -m enginetailor campaign set-direction --name <campaign> \
  --id cuda-graph --status in_progress --origin experience \
  --reason 'Phase 1 floor'

# Register prerequisites first. A terminal tested/justified-skip disposition
# satisfies the edge; active, parked, blocked, or missing prerequisites do not.
python -m enginetailor campaign set-direction --name <campaign> \
  --id cuda-graph-replay --status todo --origin experience \
  --depends-on cuda-graph --reason 'consume the completed capture probe'

# Implementation trouble: returnable only with a trigger + new evidence.
python -m enginetailor campaign set-direction --name <campaign> \
  --id cuda-graph --status parked --origin experience \
  --reason 'capture never replayed' \
  --reopen-trigger 'instrumentation identifies why replay stays at zero'

# Direction-level rejection: mechanism and cited artifact are mandatory.
python -m enginetailor campaign set-direction --name <campaign> \
  --id continuous-batch --status abandoned --origin experience \
  --reason 'incompatible with the fixed workload' \
  --reason-code PRECONDITION_FALSE \
  --mechanism 'objective fixes batch=1, so batching cannot raise active rows' \
  --evidence-path campaigns/<campaign>/OBJECTIVE.md
```

New campaigns snapshot every `recipes/INDEX.md` entry into
`direction_manifest.json`. The inventory requires an explicit disposition for
each recipe; it does not mean running every recipe blindly. The Manager starts
with a baseline/profile, tries recipes whose preconditions and measured
headroom hold on this target, and evidence-closes the rest. It then explores
new directions from the residual profile and source, repeating independent
verification, integration or archival, and re-profiling until the frontier or
budget closes. The Manager follows this search order; the CLI enforces
direction registration, dependency, budget, and completion rules, but does not
encode recipe priority as a separate dispatch gate:

```bash
python -m enginetailor campaign sync-memory --name <campaign>

# A relevant prior must link to a registered direction.
python -m enginetailor campaign classify-memory --name <campaign> \
  --id prefill-bucket-graph-capture --status relevant \
  --reason-code PRECONDITION_MATCH \
  --reason 'fixed prompt buckets match this target; evaluate the mechanism' \
  --direction-id prefill-graph \
  --evidence-path recipes/prefill-bucket-graph-capture.md

# A non-adoption is legal only with an explicit mechanism/evidence class.
python -m enginetailor campaign classify-memory --name <campaign> \
  --id attention-decode-kernel-swap --status not_applicable \
  --reason-code TARGET_MISMATCH \
  --reason 'recipe targets short-context B=1 decode, objective is fixed prefill' \
  --evidence-path campaigns/<campaign>/OBJECTIVE.md
```

The manager retains a discovery queue. A profile/source/composition direction
can be registered even when no recipe covers it:

```bash
python -m enginetailor campaign set-direction --name <campaign> \
  --id native-gqa-attention --status eligible \
  --origin manager_profile_hypothesis \
  --reason 'current residual profile exposes repeated KV materialization' \
  --hypothesis 'consume two KV heads directly and clear the 5% e2e bar' \
  --falsifier 'paired A/B saves less than the registered bar' \
  --headroom-citation runs/<profile>/role-times.json
```

Such a v1 TASK may declare `recipe_ids: none`; historical/recipe directions
may not silently omit their recipes. Every v1 RESULT binds
`direction_outcome`, `direction_reason_code`, reason, and existing evidence to
the dispatch-time direction snapshot. The supervisor applies the conclusion
only after independent verification and archive.

Scientific completion is a coverage gate:

```bash
python -m enginetailor campaign close-frontier --name <campaign> \
  --summary 'final accepted-state profile has no uncovered material lever' \
  --evidence-path runs/<final-profile>/profile.json
```

The command refuses while any memory item is unassessed, any registered
direction is active/PARKED/BLOCKED, any task is active, or the manifest
snapshot is stale. Passing sets `complete` or `complete_with_skips`; a new
direction or changed recipe invalidates the certificate.

Existing campaigns remain v0 by default so in-flight TASK/RESULT contracts do
not change underneath workers. A quiescent campaign can opt in explicitly:

```bash
python -m enginetailor campaign migrate-direction-policy \
  --name <campaign> --reason 'adopt audited coverage termination' \
  --evidence-path campaigns/<campaign>/PLAN.md
```

Migration snapshots current recipes and reopens ambiguous legacy
`done`/`abandoned` direction labels as `unassessed`; they need v1
reason-code/evidence backfill before closure.

`RESULT.md` must classify every TASK recipe id in the structured
`recipe_outcomes` field. Worker handoff and the supervisor both check the exact
set before spending time on independent verification.

The supervisor waits for the literal `TASK-DONE` marker; merely creating a
partial `RESULT.md` no longer starts verification. `cli status` exposes the
current `waiting_reason` (missing report, bad marker/identity, uncommitted
source, committed runtime artifact, worker-stop failure, or busy leased GPU).

The final handoff has one ownership rule: source/tests/recipes belong in the
candidate worker commit; a read-only measurement keeps the dispatch-base HEAD;
root `RESULT.md` and `runs/**` remain untracked. The worker runs
`python -m orchestrate.campaign.worker_handoff --slug <slug>` before announcing
completion. `archive.sh` later copies root task/report files plus the complete
worktree `runs/<slug>/` tree into `runs/<slug>/evidence/` (symlinks rejected,
subject to the retention and size contract in `runs/README.md`).

## Model- and precision-aware verification

TASK/RESULT front matter selects `gate_module` and `precision`. FP8 requires
`fp8_baseline_attr` and independent verification runs the precision-matched
dual gate plus its negative control. Unregistered `model_*.py`, model loaders,
and run/gate judges are guard violations until the owner adds them as trusted
infrastructure. Independent verify also promotes model-module review warnings
(including `__init__` edits that can feed the oracle) to hard failures; such
changes require an owner-reviewed infrastructure landing before optimization
branches may build on them.

For legacy campaigns the supervisor retains the historical `done` behavior.
For v1 campaigns it distinguishes `complete`/`complete_with_skips`,
`replan_required`, `stopped_incomplete`, and `escalated`; no human approval is
inserted into deterministic verification or merge.

## Target completion, promotion, and publication

Routine task integration is not target promotion. A lifecycle-v1 campaign must
be scientifically terminal and have a read-only `measurement` task with
`integration_policy: archive_only` independently pass at the exact current
campaign tip. Then run:

```bash
python -m enginetailor campaign promote-target \
  --name <campaign> --qualification-task <final-task> --dry-run
python -m enginetailor campaign promote-target \
  --name <campaign> --qualification-task <final-task>
python -m enginetailor campaign publish-target \
  --name <campaign> --spec targets/<target>/target-spec.json --dry-run
python -m enginetailor campaign publish-target \
  --name <campaign> --spec targets/<target>/target-spec.json
```

Promotion applies only the qualified delta after the campaign's pinned
substrate commit to `main`, smoke-checks it, and refreshes `base`. Publication
then creates an atomically updated orphan `target/<target-id>` tree containing
only manifest-listed source. The target ref remains explicitly pending exact
hardware requalification after structural validation. New publications require
the schema-3 [target delivery contract](../../docs/TARGET-DELIVERY.md), which
generates a default-selected inference interface and complete usage guide.
Finish delivery using:

```bash
python -m orchestrate.campaign.cli qualify-target \
  --name <campaign> --snapshot /absolute/path/to/pinned/weights
```

This executes the exact target's public entry, preserves evidence on main,
registers a qualification note without changing tested source, and updates
`publication_status` to `hardware_qualified` only on PASS. See the canonical
[target lifecycle](../../docs/TARGET-LIFECYCLE.md) for the projection spec and
recovery invariants.

## Escalate to a human only on

Merge conflict, post-merge smoke revert, guard-violation storms, GPU lock
deadlock. Everything else — including routine campaign stop — is automatic.

## RESULT contract (worker-facing)

Every worker leads `RESULT.md` with the front-matter block in
`templates/RESULT.schema.md`. `collect.py` parses it; missing fields fall back
to body scans (`VERDICT: X`, `GATE PASS`). A WIN without the merge-policy fields
collects as evidence-insufficient and is archived, not merged — always write
the block.

## Manager context isolation (first-class)

The manager is fed **compact events only** — never worker panes/transcripts.
`notify.py` injects a single line like:

```
EVENT [merged] qwen3-4b-sm100-b28 verdict=WIN gate=PASS default_ON pp8k_ms 52.95->51.40 :: down-proj DeepGEMM default-on
```

For worker-specific detail, it reads the `RESULT.md` named in the event's
`artifacts`; a `memory_note` may additionally point to normalized first-party
campaign, run, and recipe evidence. Worker panes/transcripts remain off-limits.

## Advisory memory hooks (manager attention, not routing)

`manager_start.sh` refreshes
`campaigns/<name>/memory-hooks/campaign-start.md`. After each independent
`verify_pass` or `verify_fail`, the supervisor writes an idempotent note keyed
by task dispatch and verification outcome, then adds its path to the compact
event as `memory_note`.
Manager restarts can discover prior verify notes from the refreshed start note.

The notes expose first-party source paths, distinguish worker claims from
independent verification, and pose reflection questions. They do not embed
free-form worker summaries, score/rank candidates, recommend a next task,
acknowledge memory as a dispatch prerequisite, or affect verification/merge.
Generation is best-effort: a missing note never blocks manager launch or the
deterministic control plane.

## Event authority and repair

`events/<id>.json` is the only event fact owner. `events.jsonl` is a
convenience projection for shell tools and may be deleted/rebuilt without
losing an event. All Python readers use the canonical files. If a historical
or interrupted write left the projection stale, repair it with:

```bash
python -m enginetailor campaign rebuild-events --name <campaign>
```

New events are runtime-validated against the vocabulary in `events.py`; the
JSON schema is a tested documentation projection of that same Interface.
