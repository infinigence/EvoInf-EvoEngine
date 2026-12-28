---
task_contract_version: 2
worker_executor: hiker                 # use spawn for long read-only measurements or qualification
change_class: candidate                     # candidate | measurement | protected_infrastructure
source_change_paths: "enginetailor/ops/{{OP}}.py,tests/test_{{OP}}.py"
integration_policy: automated               # automated | archive_only | owner_review
model: "{{MODEL}}"
hardware: "{{HARDWARE}}"
accelerator_count: 1                    # physical accelerators leased atomically
workload: "{{WORKLOAD}}"
primary_metric: "{{PRIMARY}}"
metric_direction: "{{DIRECTION}}"           # lower | higher
benchmark_command: "scripts/tip_board.sh --level L1 --cell {{CELL}} --dtype {{DTYPE}}"
benchmark_repeats: {{BENCHMARK_REPEATS}}     # this target's registered count
guardrail_command: "scripts/tip_board.sh --level L2 --cell {{CELL}} --dtype {{DTYPE}} --gate"
noise_budget: "{{NOISE}}"
metric_level: L2
cell: "{{CELL}}"
campaign_phase: {{PHASE}}             # must equal campaign_state current phase
campaign_cell_status: OPEN            # dispatch is legal only for OPEN cells
backlog_id: {{BACKLOG_ID}}
backlog_status: ELIGIBLE               # dispatch is legal only for ELIGIBLE items
floor_item: "{{FLOOR_ITEM}}"           # exact current checklist id, e.g. 1.3 or 4.1
recipe_ids: "{{RECIPE_IDS}}"           # comma-separated existing recipes/INDEX.md ids
direction_id: "{{DIRECTION_ID}}"       # registered via campaign cli set-direction
direction_policy_version: 1            # new campaigns: direction outcome + coverage gate
lifecycle_policy_version: 1            # base -> campaign target lane -> strict target
target_id: "{{TARGET_ID}}"              # must equal campaign_state target_identity.id
ecosystem_policy_version: 1            # generic pre-campaign discovery/review gate
optimization_intake_path: "{{OPTIMIZATION_INTAKE_PATH}}"
optimization_intake_sha256: "{{OPTIMIZATION_INTAKE_SHA256}}"
ecosystem_candidate_ids: "{{ECOSYSTEM_CANDIDATE_IDS}}" # admitted ids used here, or none
win_bar: {{WIN_BAR}}                   # explicit acceptance rule: stable paired
                                       # positive-gain anchor for ENABLE, or a
                                       # numeric/external SLA for major WIN
                                       # No minimum gain % for ENABLE; require
                                       # predeclared stability + independent pairs
headroom_citation: {{HEADROOM}}
budget_limit: {{BUDGET}}
gate_module: {{GATE_MODULE}}          # e.g. enginetailor.models.qwen3.gate, enginetailor.models.qwen35.gate
gate_command: "{{GATE_COMMAND}}"      # exact acceptance command; include fp8 env/attr
precision: {{PRECISION}}              # registered precision; see docs/TASK-CONTRACT.md
fp8_baseline_attr: {{FP8_ATTR}}       # required for fp8 dual gate; blank for bf16
---

# TASK: Optimize {{MODEL}} on {{HARDWARE}} for {{WORKLOAD_NAME}}

Fill the {{placeholders}} and dispatch it through its target campaign. The
orchestrator pins the exact campaign commit, writes `TASK.md` into the task
worktree, and hands it to a worker subagent. Keep the method open; pin the
target hard.

## 1. Target (the task spec — fixed; do not change)
- Model:     {{MODEL}}            e.g. Qwen/Qwen3-4B (bf16, weights cached locally)
- Hardware:  {{HARDWARE}}         e.g. 1x NVIDIA SM100
- Workload:  {{WORKLOAD}}         Pin all supported cases, shapes and generation settings.
- Success metric:  {{METRIC}}     Name the timing start/end and included preparation,
                                  synchronization and output materialization.
- Goal:      {{GOAL}}             e.g. ship a correctness-clean stable paired gain vs
                                  the immutable dispatch baseline, with the exact
                                  noise/pairing/directional rule stated in `win_bar`;
                                  optionally label a larger numeric/SLA result as WIN.
                                  (A4: the acceptance rule must be falsifiable — no
                                  open-ended "improve". `>=5%` is not an integration
                                  minimum.)
- Headroom:  {{HEADROOM}}         REQUIRED (EXPERIMENT §5c A4): evidence for the work
                                  this task can remove at the measured boundary.
                                  If the cause is unknown, propose a bounded diagnostic
                                  through the manager; do not invent a recoverable share.
- Budget:    {{BUDGET}}           REQUIRED (A4): e.g. one worker session, <=6h wall,
                                  <=5 candidates. Bar missed within budget -> record
                                  STOP in RESULT.md and finish; do NOT self-extend or
                                  pivot to a new goal — new levers go to BACKLOG.md.
- Out of scope: {{OUT_OF_SCOPE}}  e.g. throughput/batching, other models, training.

## 1b. Metric block (REQUIRED — the e2e ladder, `docs/METRIC-CONTRACT.md`)
The front matter is the machine source of truth for the campaign cell, exact
L1/L2 commands, metric direction, repeats, and noise budget. Do not restate a
different command in prose. `orchestrate/spawn.sh` validates it before creating
a worktree and writes `.task-contract.json`; the worker reads that file first.
`source_change_paths` is an exact comma-separated list, not a glob. Ordinary
campaign dispatch rejects protected benchmark/profile/judge paths before
leasing an accelerator; those require a separate Owner-review workflow.
The RESULT must echo the same `cell` / `metric_level`.

The optimization-intake fields are runtime-neutral. They must match the intake
registered on the campaign, and `ecosystem_candidate_ids` may name only
admitted trial candidates. Use `none` for a baseline/measurement task or when
the recorded search was offline/no-match/all-rejected; never omit the search.

- L1 = primary only; L2 = primary + guardrails + gate; L3 = full board (owner/phase-switch).
- Quality uses this target's registered numerical gate and frozen real-input
  protocol. State precision-specific checks here when applicable; do not inherit
  another target's top-1 threshold, text probe or repeat count.

## 1c. Phase and fusion hypothesis (fill for this experiment)

Use `skills/enginetailor-engine-design/SKILL.md`. Name the affected phase and
batch/query/KV shapes, measured bottleneck, selected implementation and expected
effect at the registered boundary. For autoregressive targets, distinguish
prefill, decode and their handoff; other targets name their actual stages.
For fusion, identify the producer/consumer region, work removed, added resource
and synchronization costs, relevant alternatives and falsifier. Cite the
prospective plan/evidence; keep estimates separate from measured results.
Explain which diagnostics test the mechanism and how the compiled contract
checks the full workload and applicable phase guardrails. No fusion proposal
is required when a different measured lever is selected.

Before the first candidate, answer in the private task record:

- Which real request hits this path? What observation would show it is not
  on the critical path? If retrying a rejection, which premise changed?
- Which existing implementation or pinned library did you compare? For a
  source move, check the installed package, bindings, shapes, casts, reduction
  order and dispatch. A semantic change needs its own candidate and gate.
- Do process lifetime, cache state and timing boundaries match the judge?
  For feedback loops, compare full trajectories. For speculative decoding,
  check multiple input types and lengths, acceptance and time per output token.
  State the stop condition before measuring. Keep screening results separate
  from independent acceptance.

## 1d. Readiness and evidence stages (fill before dispatch)

These are manager-reviewed execution instructions, not additional v2 front-matter
fields or automatic compiler checks. They must agree with the compiled commands,
budget, source permissions and registered protocol. Missing authorization for a
stage means it is not permitted; this table does not grant a new GPU/profiler API.
This template is for the compiled campaign path and still requires its registered
gate/command fields for a screening task. If a service has no supported mapping,
record that preparation gap; do not invent a gate command or calibrated noise
value. A separately authorized native package uses its actual pinned service
contract and may reuse these preparation tables without claiming compiler support.

- Ready inputs: {{EXACT_BASE_AND_SOURCE_PATHS}}, {{INSTALLED_RUNTIME_AND_API_EVIDENCE}},
  {{FROZEN_SUITE_AND_ORIGINALS}}, {{RELEVANT_RECIPE_IDS_AND_TRANSFER_CONDITIONS}}.
  Identify unavailable evidence and the decision it blocks. A source declaration
  establishes an API contract, not successful device execution or performance.
- Intended outcome: {{SCREENING_OR_DIAGNOSIS_OR_CONFIRMATION_OR_QUALIFICATION}}.
  A screening result is a candidate observation; source admission requires the
  registered acceptance protocol and independent verification. A screening-only
  task uses `integration_policy: archive_only`; align this choice with the front
  matter before compilation.

| Stage permitted by this task | Exact command or existing service request | Owner and lease/lock | Time, resource and attempt cap | Artifact and next decision |
|---|---|---|---|---|
| {{CPU_CHECK_OR_DEVICE_CANARY_OR_SCREEN_OR_CONFIRMATION_OR_QUALIFICATION}} | {{COMMAND_OR_REQUEST}} | {{OWNER_AND_LOCK}} | {{LIMITS_AND_TOTAL_BUDGET_CHARGE}} | {{OUTPUT_AND_DECISION}} |

Add only the stages this task permits. Record the timing boundary, fresh/reused
state, completion synchronization, compilation/check/observer overhead, case
selection and failure policy for each. Specify what other work must pause during
timing. A device canary uses the same authorized owner and resource accounting as
other accelerator work; it cannot replace the full-workload gate.

For confirmation, pin {{PAIRING_ORDER_AND_STATISTICAL_RULE}} and reserve
{{SAMPLES_AND_WALL_TIME}} for independent confirmation and final qualification.
Check before dispatch that the permitted samples can satisfy the stated rule
(including the attainable significance level when relevant) within the remaining
budget. If this is screening-only, cite the manager's separate confirmation plan
or explicitly state that acceptance is outside this task. Do not add unbudgeted
repeats or relax the rule after seeing results.

Reproduction entry: {{EXISTING_COMMAND_OR_DOCUMENT_PATH}}. Bind every measured
case to its exact candidate commit and source digest; a later commit or another
shape needs its own evidence. Keep separate rows for unmeasured cases.

## 1e. Operator/layer evidence contract (when optimizing a bounded region)

Load the `enginetailor-measurement-design` skill and follow
`docs/OPERATOR-TASK-DESIGN.md` from the repository root. These are reviewed
preparation records, not new compiled fields or service actions.
Keep this section brief for other task types and state why it is not applicable.

| Required record | Fill with this target's evidence and existing authority |
|---|---|
| Boundary and ABI | {{CALL_SITE_AND_PHASE}}; {{LIVE_LAYOUT_STATE_AND_LIFETIME_EVIDENCE}}; {{SUPPORTED_CASES_AND_PREPARATION_COST}} |
| Workload cells | {{PRODUCTION_CORPUS_OR_SCHEDULE_AND_HASH}}; {{CELLS_WEIGHTS_AND_GUARDS}}; {{STATE_AND_SYNCHRONIZATION_UNIT}} |
| Oracle and budget | {{HIGHER_PRECISION_ORACLE_AND_FREEZE_HASH}}; {{BUDGET_VS_INCUMBENT_AND_STOCK}}; {{REAL_AND_SYNTHETIC_CASES}}; {{KNOWN_ANSWER_AND_NEGATIVE_CONTROLS}} |
| Skills and tools | {{WORKER_VISIBLE_SKILL_PATHS_AND_HASHES}}; {{CPU_SMOKE_RECEIPT}}; {{READ_SKILLS_AND_RECIPES}}; {{MISSING_CAPABILITIES}} |
| Profiling | {{EXISTING_AUTHORIZED_COLLECT_AND_REPLAY_COMMANDS}}; {{CASE_SOURCE_BINDING}}; {{RAW_EXPORT_AND_SCHEMA}}; {{CAPS_AND_CLEANUP}} |
| Apparatus and inference | {{NATIVE_NATIVE_CALIBRATION}}; {{PRE_POST_DRIFT_RULE}}; {{PAIRING_AND_DIRECTIONAL_RULE}}; {{INDEPENDENT_CONFIRMATION_RESERVE}} |
| Admission power | {{ADMISSION_PROBABILITY_AT_TARGET_EFFECT}}; {{AA_FALSE_ADMISSION_RATE}}; {{BLOCK_INVALIDATION_AND_REPLACEMENT_CAP}}; {{FRONTIER_BASELINE}} |
| Iteration and recovery | {{TRIAL_IDS_AND_PARENT_BINDINGS}}; {{FAILED_ATTEMPT_ACCOUNTING}}; {{INCUMBENT_ROLLBACK_AND_RESUME_RECORD}} |
| Promotion boundary | {{REGISTERED_FULL_TARGET_GATE_AND_REAL_OUTPUT_REVIEW}}; {{INDEPENDENT_VERIFICATION}} |

Put exact permitted stage commands and budgets in section 1d; reference them
here instead of defining a second set. Keep throughput/latency boundaries and
instrumented/unprofiled runs separate. Layout-normalized saved inputs are not
proof of a production ABI. Apparatus noise tolerance is not a minimum speedup;
use the declared stable-positive rule without a universal effect-size floor.
Operator evidence only nominates a candidate for complete-target verification.

## 2. Ground rules (non-negotiable)
- Work ONLY in this worktree. Never change the reference oracle (the reference
  path in model.py), harness.py, or the bench_*/profile tools — they are the judges.
- REUSE BEFORE YOU BUILD. Prefer a suitable implementation or complete execution
  path available on the pinned backend. Custom code needs a measured gap.
- Pass this target's registered numerical and real-output checks before claiming
  acceptance. Operator checks and semantic review do not replace the registered
  gate. Preserve its precision, thresholds and oracle. Faster-but-wrong is a
  failed candidate; missing checks remain unverified. Keep diffs surgical.

## 3. Infrastructure you must use (the judges)
- Structural floor:     python -m enginetailor.smoke    (CPU, seconds — run first and after every edit)
- Find the bottleneck: use the pinned backend's authorized tools and existing
  evidence per `skills/enginetailor-profiling/SKILL.md`; list any new collection
  in section 1d. A tool named by a skill is not a granted execution permission.
- Vendor edits: only when included in `source_change_paths`, under `vendor/`
  or a documented editable pin. Never mutate stock `site-packages`.
  Pin package version + path (+ vendor hash)
  in RESULT. See `docs/library-source-fusion.md` + floor G12.
- Env is pinned: do **not** install or upgrade packages in-session. Cite this
  backend's environment readiness report. If required imports or capabilities
  fail, preserve the failure and report the blocked stage without changing pins.
- Serving tasks: verify the actual selected request path and completion boundary
  using the registered service protocol; do not assume a particular graph counter.
- ACCEPTANCE GATE: {{GATE_COMMAND}}, exactly as compiled in the front matter.
  Its registered verdict, workload, repeats and evidence requirements govern.
- Diagnostics can isolate a red stage; they are not substitutes for that gate.
- Bind baseline evidence to the immutable dispatch base and identical workload
  before source edits. Collect only the baseline draws authorized by this task;
  reused historical data must retain its source, collection time and pairing status.

## 4. The loop (repeat per candidate)
1. Record one hypothesis, its evidence and the decision each possible result changes.
2. Reuse or implement one candidate within the permitted source paths. If factors
   must change together, name them and limit causal attribution accordingly.
3. Run the authorized evidence stages in order. Preserve compiler, correctness,
   resource and timing failures separately; never record an aborted run as full latency.
4. Record the exact-case result, including rejects and unknowns. Only a complete
   registered gate and independent verification can admit source.
5. Finish when this bounded task's declared evidence goal, falsifier or budget
   endpoint is reached. A screening result does not end the parent campaign.
   Report proposed next work to the manager; do not self-extend, add unchanged
   reruns beyond the sampling plan, or close a direction from achieved throughput
   or a flat sample.

## 5. Option space (reuse-first menu — edit for this target)
{{CANDIDATES — list implementations to try, cheapest -> hardest. For each: first
check the library is importable here; if not, note it and move on.}}

## 6. Report (write to RESULT.md)
- Target metric, timing boundary and immutable dispatch baseline binding.
- One row per exact candidate commit/source digest and workload case: attempted
  evidence stage, numerical/semantic/resource verdicts, completed metric samples,
  paired or unpaired comparison, acceptance state and raw artifact paths. Include
  rejects, aborted runs and unmeasured cases; do not combine different tips into
  one version's performance table.
- Phase/fusion outcome: compare the predicted removable work with measured
  phase, handoff and full-workload results; explain added costs and unresolved
  attribution. Local improvement alone does not establish source admission.
- Disposition: observed candidate, independently accepted source, or rejected/
  incomplete; name the supporting authority. Do not call a screening point a win.
- Remaining headroom: distinguish measured limits, inferred causes and unknown
  scopes. Cite any proposed closure and its reopen evidence for manager review.
- The gate's environment manifest for the actual runtime and accelerator.
- Reproduction commands and pinned inputs for each reported workload case.
- Cost: wall-clock (`.task-started` -> now, UTC), candidates tried, gate runs.
- Recipes: ids consulted (held / didn't hold on this target); drafts written
  (or "none — no generalizable lesson").
- RESULT front matter must map every task `recipe_ids` entry in
  `recipe_outcomes`, using `id=HELD`, `id=DID_NOT_HOLD`, or
  `id=NOT_APPLICABLE` separated by semicolons. Handoff fails closed on a
  missing, extra, or unclassified recipe.
- RESULT front matter must also bind the conclusion to `direction_id` with
  `direction_outcome`, `direction_reason_code`, a concrete reason, and existing
  `direction_evidence`. For a novel manager-generated direction,
  `recipe_ids: none` is legal only when the registered direction carries a
  falsifiable hypothesis, falsifier, and headroom citation.
- Measured results must come from the cited raw evidence. Keep the original
  forecasts in a separately labelled prediction comparison; never present
  estimates, sampled work shares or unpaired differences as verified gain.

## 7. Finish (completion protocol — the orchestrator polls for this)
When this bounded task reaches its declared evidence goal, falsifier or budget:
1. Write the full report from section 6 to `RESULT.md` in this directory.
2. Commit candidate changes on this branch. A read-only measurement task leaves
   HEAD at its immutable dispatch base and preserves evidence through its contract.
3. Print, on its own line:  `TASK-DONE {{SLUG}}`

## 8. Environment
- {{HARDWARE}}, {{PINNED_BACKEND_RUNTIME}}, {{WEIGHT_SNAPSHOT_AND_CACHE_STATE}}.
- Loading, compilation and collection costs come from this target's evidence;
  include them in section 1d and the task budget. Use the declared runner and
  completion signal; do not launch duplicate work because a process is quiet.
- Run all commands from this repo root; the module is `enginetailor`.
