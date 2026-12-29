#!/usr/bin/env bash
# Spawn a WORKER subagent to run an optimization task, agent-to-agent.
#
#   orchestrate/spawn.sh <slug> [task-file]
#
# Creates a git worktree from an immutable dispatch commit, drops the task as
# TASK.md, opens a tmux session with an *interactive* worker TUI, then delivers
# the task via
# `tmux send-keys` (Codex uses /goal; Claude receives a normal directive).
#
# Worker backends (env):
#   ENGINETAILOR_WORKER=codex    (default) — interactive TUI; send-keys /goal + directive
#   ENGINETAILOR_WORKER=claude             — interactive TUI; normal directive (no /goal)
#
# Model knobs:
#   ENGINETAILOR_MODEL=...               codex default: gpt-6.1-sol
#                               claude default: claude-opus-5-5[1m]
#   ENGINETAILOR_REASONING_EFFORT=...    Codex + Claude (--effort)
#                               codex default: xhigh ; claude default: xhigh
#   ENGINETAILOR_EFFORT=...              alias for ENGINETAILOR_REASONING_EFFORT
#   ENGINETAILOR_CODEX_FAST=1            start Codex with the Fast service tier and
#                               issue `/fast on` before the worker goal
#   ENGINETAILOR_CODEX_BIN=...          exact executable path; default: codex
#
# Python environment:
#   ENGINETAILOR_VENV=/absolute/path/to/.venv
#     Activates that venv instead of the historical ENGINETAILOR_CONDA_ENV. This is the
#     supported path for macOS/MLX workers.
#   ENGINETAILOR_PIP_CACHE_DIR=/absolute/path
#     Overrides the historical shared-box pip cache.
#
# Watch: orchestrate/watch.sh <slug>
set -euo pipefail

# A campaign environment is a closed dependency input. Never let ~/.local
# packages silently override the selected conda/venv ABI.
export PYTHONNOUSERSITE=1
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# A dispatch may name one pool member for this launch; the role stays the default.
WORKER_MEMBER="${ENGINETAILOR_WORKER_MEMBER:-${ENGINETAILOR_AGENT_MEMBER:-}}"
PROFILE_MEMBER=()
if [ -n "$WORKER_MEMBER" ]; then
  PROFILE_MEMBER=(--member "$WORKER_MEMBER")
fi
PROFILE_SETTINGS="$(python3 "$REPO/orchestrate/campaign/agent_profile.py" env --role worker "${PROFILE_MEMBER[@]+"${PROFILE_MEMBER[@]}"}")"
eval "$PROFILE_SETTINGS"
printf -v AGENT_PREFIX '%q ' "${ENGINETAILOR_PYTHON:-python3}" "$REPO/orchestrate/campaign/agent_profile.py" exec --role worker "${PROFILE_MEMBER[@]+"${PROFILE_MEMBER[@]}"}" --

SLUG="${1:?usage: spawn.sh <slug> [task-file]}"
[[ "$SLUG" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && "$SLUG" != *..* ]] || {
  echo "invalid slug: $SLUG" >&2
  exit 1
}
TASKFILE="${2:-tasks/TEMPLATE.md}"
REQUESTED_EXECUTOR="${3:-}"
DEVICE_ACCESS="${ENGINETAILOR_DEVICE_ACCESS:-direct}"
if [ "$DEVICE_ACCESS" = queue ] && { [ -z "${ENGINETAILOR_MEASUREMENT_BINDING:-}" ] || [ -z "${ENGINETAILOR_MEASUREMENT_BINDING_SHA256:-}" ]; }; then
  echo 'queue author requires its controller-owned measurement binding' >&2
  exit 1
fi
WORKER="${ENGINETAILOR_WORKER:-codex}"
CODEX_BIN="${ENGINETAILOR_CODEX_BIN:-codex}"
case "$WORKER" in
  codex|claude|agy) ;;
  *) echo "ENGINETAILOR_WORKER must be 'codex', 'claude', or 'agy' (got: $WORKER)" >&2; exit 1 ;;
esac
# Model/checkpoint and Conda identities are optional target facts.  Keep the
# historical sglang Conda environment only as an activation fallback when no
# explicit venv or shell setup is supplied.
MODEL_DIR="${ENGINETAILOR_MODEL_DIR:-}"
MODEL_REPO="${ENGINETAILOR_MODEL_REPO:-}"
CONDA_ENV="${ENGINETAILOR_CONDA_ENV:-}"
VENV="${ENGINETAILOR_VENV:-}"
TASK_TMPDIR="${ENGINETAILOR_TMPDIR:-${TMPDIR:-/tmp}}"
# Respect an explicit cache override (Mac ENGINETAILOR_PIP_CACHE_DIR or standard
# PIP_CACHE_DIR), falling back to a per-task dir under TMPDIR (portable across
# GPU boxes and macOS).
TASK_PIP_CACHE="${ENGINETAILOR_PIP_CACHE_DIR:-${PIP_CACHE_DIR:-$TASK_TMPDIR/pip-cache}}"
GPU_VISIBLE="${CUDA_VISIBLE_DEVICES:-}"
ACCELERATOR_KIND="${ENGINETAILOR_ACCELERATOR_KIND:-cuda}"
VISIBLE_DEVICES_ENV="${ENGINETAILOR_VISIBLE_DEVICES_ENV:-CUDA_VISIBLE_DEVICES}"
DEVICE_VISIBLE_VALUE="$GPU_VISIBLE"
if [ -n "$VISIBLE_DEVICES_ENV" ] && [ "$VISIBLE_DEVICES_ENV" != "CUDA_VISIBLE_DEVICES" ]; then
  DEVICE_VISIBLE_VALUE="${!VISIBLE_DEVICES_ENV:-}"
fi
GPU_ALLOCATOR="${ENGINETAILOR_GPU_ALLOCATOR:-local}"
GPU_LOCK="${ENGINETAILOR_GPU_LOCK:-}"
GPU_LOCKS="${ENGINETAILOR_GPU_LOCKS:-$GPU_LOCK}"
if [ "$DEVICE_ACCESS" = queue ] && { [ -n "$GPU_LOCKS" ] || [ "$GPU_VISIBLE" != -1 ]; }; then
  echo 'queue authors require a CPU shield and no session device locks' >&2
  exit 1
fi
CAMPAIGN_GPUS="${ENGINETAILOR_CAMPAIGN_GPUS:-}"
GPU_BUSY_MEM_MIB="${ENGINETAILOR_GPU_BUSY_MEM_MIB:-}"
GPU_BUSY_UTIL_PCT="${ENGINETAILOR_GPU_BUSY_UTIL_PCT:-}"
GPU_EXPORT=""
[ -n "$GPU_VISIBLE" ] && GPU_EXPORT=" CUDA_VISIBLE_DEVICES='$GPU_VISIBLE'"
if [ -n "$VISIBLE_DEVICES_ENV" ] && [ "$VISIBLE_DEVICES_ENV" != "CUDA_VISIBLE_DEVICES" ] && [ -n "$DEVICE_VISIBLE_VALUE" ]; then
  GPU_EXPORT+=" ${VISIBLE_DEVICES_ENV}='${DEVICE_VISIBLE_VALUE}'"
fi
BROKER_EXPORT=""
if [ "$GPU_ALLOCATOR" = broker ]; then
  BROKER_EXPORT=" ENGINETAILOR_GPU_ALLOCATOR=$(printf %q "$GPU_ALLOCATOR") ENGINETAILOR_GPU_RUN=$(printf %q "${ENGINETAILOR_GPU_RUN:-}") ENGINETAILOR_BROKER_SOCKET=$(printf %q "${ENGINETAILOR_BROKER_SOCKET:-}") ENGINETAILOR_BROKER_OWNER=$(printf %q "${ENGINETAILOR_BROKER_OWNER:-}")"
fi
if [[ "$WORKER" == "codex" ]]; then
  MODEL="${ENGINETAILOR_MODEL:-gpt-6.1-sol}"
  EFFORT="${ENGINETAILOR_REASONING_EFFORT:-${ENGINETAILOR_EFFORT:-xhigh}}"
  SERVICE_TIER="${ENGINETAILOR_SERVICE_TIER:-${ENGINETAILOR_WORKER_SERVICE_TIER:-}}"
elif [[ "$WORKER" == "agy" ]]; then
  MODEL="${ENGINETAILOR_MODEL:-gemini-4-neon-high}"
  EFFORT="${ENGINETAILOR_REASONING_EFFORT-${ENGINETAILOR_EFFORT:-}}"
  SERVICE_TIER=""
else
  MODEL="${ENGINETAILOR_MODEL:-claude-opus-5-5[1m]}"
  EFFORT="${ENGINETAILOR_REASONING_EFFORT-${ENGINETAILOR_EFFORT:-xhigh}}"
  SERVICE_TIER=""
fi
CODEX_FAST="${ENGINETAILOR_CODEX_FAST:-0}"
case "$CODEX_FAST" in
  1|true|yes|on) CODEX_FAST=1 ;;
  0|false|no|off|'') CODEX_FAST=0 ;;
  *) echo "ENGINETAILOR_CODEX_FAST must be 0/1, false/true, no/yes, or off/on (got: $CODEX_FAST)" >&2; exit 1 ;;
esac
CODEX_FAST_CONFIG=""
if [[ "$CODEX_FAST" == "1" ]]; then
  CODEX_FAST_CONFIG=' -c service_tier="fast" -c features.fast_mode=true'
fi
# "Tracked goal", not "Codex". Both backends now provide one: Codex via its
# durable goal store, Claude Code via /goal + a session-scoped Stop hook.
REQUIRE_TRACKED_GOAL="${ENGINETAILOR_REQUIRE_TRACKED_GOAL:-${ENGINETAILOR_REQUIRE_CODEX_GOAL:-0}}"
REQUIRE_CODEX_GOAL="$REQUIRE_TRACKED_GOAL"
case "$REQUIRE_CODEX_GOAL" in
  1|true|yes|on) REQUIRE_CODEX_GOAL=1 ;;
  0|false|no|off|'') REQUIRE_CODEX_GOAL=0 ;;
  *) echo "ENGINETAILOR_REQUIRE_CODEX_GOAL must be 0/1, false/true, no/yes, or off/on (got: $REQUIRE_CODEX_GOAL)" >&2; exit 1 ;;
esac

WT="$(cd "$REPO/.." && pwd)/enginetailor-$SLUG"
SESSION="enginetailor-$SLUG"

if [ -n "$VENV" ]; then
  [ -f "$VENV/bin/activate" ] || {
    echo "ENGINETAILOR_VENV has no bin/activate: $VENV" >&2
    exit 1
  }
  ENV_ACTIVATE="source '$VENV/bin/activate'"
  ENV_LABEL="venv $VENV"
else
  SELECTED_CONDA_ENV="${CONDA_ENV:-sglang}"
  ENV_ACTIVATE="source \"\$HOME/miniconda3/etc/profile.d/conda.sh\" && conda activate '$SELECTED_CONDA_ENV'"
  ENV_LABEL="conda env $SELECTED_CONDA_ENV"
fi
# Orin / no-conda / login-shell boxes: ENGINETAILOR_SHELL_SETUP overrides the derived
# activation snippet (e.g. a full venv activate or a custom conda path). When
# unset, fall back to the Mac-venv-or-conda choice computed above.
SHELL_SETUP="${ENGINETAILOR_SHELL_SETUP:-${ENV_ACTIVATE}}"

if [[ "$TASKFILE" = /* ]]; then
  TASK_SRC="$TASKFILE"
else
  TASK_SRC="$REPO/$TASKFILE"
fi
[ -f "$TASK_SRC" ] || { echo "no task file: $TASK_SRC" >&2; exit 1; }

# Campaigns pass both the human-readable lane and the exact immutable commit.
# One-shot callers may keep using ENGINETAILOR_TASK_BASE; it is resolved once here.
TASK_BASE_REF="${ENGINETAILOR_TASK_BASE_REF:-${ENGINETAILOR_TASK_BASE:-main}}"
TASK_BASE_COMMIT="${ENGINETAILOR_TASK_BASE_COMMIT:-}"
if [ -z "$TASK_BASE_COMMIT" ]; then
  TASK_BASE_COMMIT="$(git -C "$REPO" rev-parse --verify "${TASK_BASE_REF}^{commit}" 2>/dev/null)" || {
    echo "task base ref does not resolve to a commit: $TASK_BASE_REF" >&2
    exit 1
  }
else
  RESOLVED_TASK_BASE="$(git -C "$REPO" rev-parse --verify "${TASK_BASE_COMMIT}^{commit}" 2>/dev/null)" || {
    echo "ENGINETAILOR_TASK_BASE_COMMIT does not resolve: $TASK_BASE_COMMIT" >&2
    exit 1
  }
  [ "$RESOLVED_TASK_BASE" = "$TASK_BASE_COMMIT" ] || {
    echo "ENGINETAILOR_TASK_BASE_COMMIT must be one canonical full commit id" >&2
    exit 1
  }
fi

# Compile the human task into the machine-readable brief the worker will read.
# This happens before worktree/session mutation. Strict v1 tasks fail closed;
# historical tasks remain usable but print migration warnings.
TASK_CONTRACT_TMP="$(mktemp)"
cleanup_task_contract() {
  rm -f "$TASK_CONTRACT_TMP"
}
trap cleanup_task_contract EXIT
(
  cd "$REPO"
  python3 -m orchestrate.task_contract "$TASK_SRC" \
    --repo-root "$REPO" \
    --gate-source-commit "$TASK_BASE_COMMIT" \
    --json-out "$TASK_CONTRACT_TMP"
)
EXECUTOR="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("policy", {}).get("worker_executor", "spawn"))' "$TASK_CONTRACT_TMP")"
case "$EXECUTOR" in
  spawn|hiker|hmz|hmz_ralph_loop|hmz_flame_chase) ;;
  *) echo 'unsupported compiled worker executor' >&2; exit 1 ;;
esac
if [ -n "$REQUESTED_EXECUTOR" ] && [ "$REQUESTED_EXECUTOR" != "$EXECUTOR" ]; then
  echo 'requested executor differs from the compiled task' >&2
  exit 1
fi
if [ "$EXECUTOR" != spawn ] && [ -z "${ENGINETAILOR_TASK_DEADLINE_UTC:-}" ]; then
  echo "$EXECUTOR dispatch requires an absolute task deadline" >&2
  exit 1
fi
if [ "$DEVICE_ACCESS" = queue ]; then
  python3 "$REPO/orchestrate/measurement_queue.py" validate-author \
    --contract "$TASK_CONTRACT_TMP" --workspace "$WT" --slug "$SLUG" --base "$TASK_BASE_COMMIT"
fi

# Fail closed on an incomplete vendor stack before a worktree and a TUI exist.
# Campaign dispatch does this in dispatch.py before the GPU lease; the one-shot
# path had only a sentence in the worker prompt telling the agent to run it,
# which is not a check. Every recorded Phase-0 failure on a new target in this
# repo was a vendor closure failure (flash_attn, qwen_vl_utils, torchdiffeq,
# flashinfer, PYTHONPATH). Waive with ENGINETAILOR_REQUIRE_VENDOR_CLOSURE=0 on lines with
# no CUDA tip-critical stack.
if [ "${ENGINETAILOR_REQUIRE_VENDOR_CLOSURE:-1}" != "0" ]; then
  VENDOR_REPORT="${ENGINETAILOR_TMPDIR:-/tmp}/vendor-env-${SLUG}.md"
  if ! bash -lc "${SHELL_SETUP} && cd '$REPO' && python scripts/probe_vendor_env.py --require --out '$VENDOR_REPORT'" >/dev/null 2>&1; then
    echo "vendor closure probe failed for $SLUG; fix the shared env (do not pip install per task) or waive with ENGINETAILOR_REQUIRE_VENDOR_CLOSURE=0" >&2
    bash -lc "${SHELL_SETUP} && cd '$REPO' && python scripts/probe_vendor_env.py --require" 2>&1 | tail -3 >&2
    exit 1
  fi
  echo "vendor closure: OK ($VENDOR_REPORT)"
fi

NEW_WORKTREE=0
if [ ! -d "$WT" ]; then
  git -C "$REPO" worktree add "$WT" -b "task/$SLUG" "$TASK_BASE_COMMIT"
  NEW_WORKTREE=1
  echo "base: $TASK_BASE_REF @ ${TASK_BASE_COMMIT:0:12}"
else
  ACTUAL_BRANCH="$(git -C "$WT" rev-parse --abbrev-ref HEAD)"
  [ "$ACTUAL_BRANCH" = "task/$SLUG" ] || {
    echo "existing worktree $WT is on $ACTUAL_BRANCH, expected task/$SLUG" >&2
    exit 1
  }
  if [ -s "$WT/.task-base" ] && [ "$(head -n 1 "$WT/.task-base")" != "$TASK_BASE_COMMIT" ]; then
    echo "existing $WT was dispatched from a different immutable base" >&2
    exit 1
  fi
  # A same-slug redispatch used to reuse a worktree the failed worker had already
  # committed on, so the next run measured against a HEAD that was never its base
  # (issue #153: jev-m1pro-20261102g reused 6b33127 over base 9f5fa7b). The check
  # above only catches a *different* base; same base + moved HEAD walked straight
  # through. hmz_worker.py already requires HEAD == .task-base, so this adds no
  # new criterion — it moves the existing one to dispatch, where the worker slot
  # is not yet burned, and where the spawn executor (which never reaches
  # hmz_worker) is still covered.
  REUSED_HEAD="$(git -C "$WT" rev-parse HEAD)"
  if [ "$REUSED_HEAD" != "$TASK_BASE_COMMIT" ] && [ "${ENGINETAILOR_SPAWN_REUSE_MOVED_HEAD:-0}" != 1 ]; then
    {
      echo "existing worktree $WT is not at its dispatch base"
      echo "  HEAD   $REUSED_HEAD"
      echo "  base   $TASK_BASE_COMMIT ($TASK_BASE_REF)"
      echo "  ahead  $(git -C "$WT" rev-list --count "$TASK_BASE_COMMIT..$REUSED_HEAD" 2>/dev/null || echo '?') commit(s) / behind $(git -C "$WT" rev-list --count "$REUSED_HEAD..$TASK_BASE_COMMIT" 2>/dev/null || echo '?')"
      echo "branch task/$SLUG and its commits are left untouched for forensics."
      echo "Dispatch under a new slug, or reuse this HEAD deliberately with"
      echo "ENGINETAILOR_SPAWN_REUSE_MOVED_HEAD=1 (the run is then NOT on its dispatch base)."
    } >&2
    exit 1
  fi
  # The other half of the same invariant. The check above compares HEAD, which
  # is blind to content: a worker that died mid-edit leaves HEAD exactly at
  # .task-base and the tracked tree modified, and that walked straight through.
  # An uncommitted edit is the COMMONER wreck of the two -- a timed-out worker
  # rarely gets as far as committing. hmz_worker.py:124 already refuses this
  # ('clean tracked inputs'), so this adds no new criterion; it moves the
  # existing one to dispatch, where the worker slot is not yet burned and where
  # the spawn executor (which never reaches hmz_worker) is finally covered too.
  #
  # Untracked files are deliberately NOT counted: a reused worktree legitimately
  # carries in-progress evidence (RESULT.md and friends are untracked), and the
  # comment below promises to leave it alone.
  REUSED_DIRTY="$(git -C "$WT" status --porcelain --untracked-files=no)"
  if [ -n "$REUSED_DIRTY" ] && [ "${ENGINETAILOR_SPAWN_REUSE_DIRTY_TREE:-0}" != 1 ]; then
    {
      echo "existing worktree $WT is at its dispatch base but its tracked tree is modified"
      echo "  base   $TASK_BASE_COMMIT ($TASK_BASE_REF)"
      printf '%s\n' "$REUSED_DIRTY" | sed 's/^/  /'
      echo "HEAD alone cannot see this: the run would measure these edits while"
      echo ".task-base claims it measured $TASK_BASE_COMMIT."
      echo "The edits are left untouched for forensics. Dispatch under a new slug,"
      echo "or reuse this tree deliberately with ENGINETAILOR_SPAWN_REUSE_DIRTY_TREE=1"
      echo "(the run is then NOT measuring its dispatch base)."
    } >&2
    exit 1
  fi
fi

# A task worktree is a reproducible snapshot of its committed dispatch base.
# Never rsync the orchestrator's live (possibly dirty) working tree over it.
# Only the explicit task contract is an allowed out-of-tree input.
# Historical main commits accidentally tracked the root runtime RESULT.md.
# Clear it only for a newly-created worktree; reused worktrees may contain
# legitimate in-progress evidence and are left untouched.
if [ "$NEW_WORKTREE" -eq 1 ] && { [ -f "$WT/RESULT.md" ] || [ -L "$WT/RESULT.md" ]; }; then
  rm -f -- "$WT/RESULT.md"
fi
if [ -f "$WT/TASK.md" ] && ! cmp -s "$TASK_SRC" "$WT/TASK.md"; then
  echo "existing $WT/TASK.md differs from $TASK_SRC; refusing to overwrite worker state" >&2
  exit 1
fi
cp "$TASK_SRC" "$WT/TASK.md"
cp "$TASK_CONTRACT_TMP" "$WT/.task-contract.json"
printf '%s\n' "$TASK_BASE_COMMIT" > "$WT/.task-base"

MEMORY_STEP='skim recipes/INDEX.md and, when present, local run records for this op-class; treat ANTI/REJECTED as default-skip unless preconditions flipped.'
if [ -f "$WT/ABLATION.md" ] && grep -qE '^arm:[[:space:]]*A[[:space:]]*$' "$WT/ABLATION.md"; then
  MEMORY_STEP='Arm A: use the task and code only. Do not consult prior results, recipes, or Git history.'
fi

date -u +%Y-%m-%dT%H:%M:%SZ > "$WT/.task-started"
printf '%s\n' "$GPU_VISIBLE" > "$WT/.gpu-lease"

TARGET_ENV_COMMAND="unset ENGINETAILOR_MODEL_DIR ENGINETAILOR_MODEL_REPO ENGINETAILOR_CONDA_ENV"
if [ -n "$MODEL_DIR" ]; then
  TARGET_ENV_COMMAND+="; export ENGINETAILOR_MODEL_DIR=$(printf %q "$MODEL_DIR")"
fi
if [ -n "$MODEL_REPO" ]; then
  TARGET_ENV_COMMAND+="; export ENGINETAILOR_MODEL_REPO=$(printf %q "$MODEL_REPO")"
fi
if [ -n "$CONDA_ENV" ]; then
  TARGET_ENV_COMMAND+="; export ENGINETAILOR_CONDA_ENV=$(printf %q "$CONDA_ENV")"
fi
ENV_HINT="${TARGET_ENV_COMMAND}; export TMPDIR=$(printf %q "$TASK_TMPDIR"); ${SHELL_SETUP}"

# Lightweight decision protocol: agent chooses levers; must not skip evidence.
# Not a hardcoded kernel router — method stays open inside TASK.md constraints.
# A skill that is only listed by name went unread, so the worker is pointed at
# the skills and KernelWiki of the task's own backend. The backend comes from the
# task (execution_platform, else its declared hardware), never from the host:
# a Mac controller can dispatch a CUDA task.
PLATFORM="$(python3 - "$TASK_CONTRACT_TMP" <<'PY'
import json, re, sys
contract = json.load(open(sys.argv[1]))
platform = (contract.get("execution_platform") or "").strip().lower()
hardware = ((contract.get("target") or {}).get("hardware") or "").lower()
if not platform and hardware:
    if re.search(r"apple|\bm[1-9]\b|applegpu|metal", hardware):
        platform = "metal"
    elif re.search(r"nvidia|cuda|\bsm_?\d+|\b[abhl]\d{2,3}\b|rtx|jetson|orin", hardware):
        platform = "cuda"
print(platform)
PY
)"
case "$PLATFORM" in
  metal)
    EVIDENCE_STEP='read skills/enginetailor-profiling/SKILL.md, skills/metal-profile-report/SKILL.md and skills/enginetailor-measurement-design/SKILL.md with its references/metal.md (and .claude/skills/apple-ane/SKILL.md for Neural Engine work); measure as those skills direct'
    KERNELWIKI="${ENGINETAILOR_METAL_KERNELWIKI:-}"
    if [ -n "$KERNELWIKI" ] && [ -x "$KERNELWIKI/mwiki" ]; then
      EVIDENCE_STEP+="; query the Metal KernelWiki for the symptom first ($(printf %q "$KERNELWIKI/mwiki") query '<symptom>' --limit 5, CPU-only) and cite the pages you used"
    fi ;;
  cuda)
    EVIDENCE_STEP='read skills/enginetailor-profiling/SKILL.md (and nsys-enginetailor / ncu-report-skill when needed); measure with enginetailor.models.qwen3.profile / enginetailor.models.qwen3.profile_ops / nsys / ncu as that skill directs' ;;
  *)
    EVIDENCE_STEP='read skills/enginetailor-profiling/SKILL.md and the backend rows of "Knowledge sources every optimization agent uses" in AGENTS.md that match TASK.md hardware; measure as those skills direct' ;;
esac
DECISION_PROTOCOL="Decision protocol (YOU choose the levers; do not skip steps): (1) MEMORY — ${MEMORY_STEP} (2) EVIDENCE — before coding a speedup, ${EVIDENCE_STEP}; name the top kernels or wall share in RESULT."
DECISION_PROTOCOL+=' (3) HYPOTHESIS — pick 1-2 levers yourself (reuse backend, fusion, bitwidth, layout, graph, epilogue, vendor deepen, …) and write the falsifiable claim. (4) TRY — smoke after every edit; gate is the only accept authority; keep variants with VERDICT. (5) JUDGE — you decide MERGED-PARTIAL vs STOP vs next candidate; if STOP, say what evidence would reopen it. Do not stall after GATE PASS — commit worker-owned source/tests/recipes, finish the uncommitted RESULT.md, run the handoff check, then print TASK-DONE.'

if [ -n "$VENV" ]; then
  VENDOR_POLICY='Portable-venv policy: honor TASK.md as the environment source of truth. Do not run the CUDA vendor probe unless TASK.md explicitly targets CUDA. The shared venv is immutable inside workers: do not pip install, uninstall, or upgrade anything, including small runtime dependencies, and never mutate stock site-packages. If an import is missing, STOP and escalate so the manager can repair and re-freeze the environment before any parallel fan-out. Prefer public backend APIs before custom code.'
else
  VENDOR_POLICY='Vendor/env policy: tip packages (FlashInfer, DeepGEMM, sgl-kernel, Triton, FA4) live in the shared pinned conda env — do NOT pip install or upgrade them in-session. If imports fail, STOP and escalate. Prefer API reuse; deepen only under vendor/ (or a documented editable pin), never stock site-packages. Cite docs/library-source-fusion.md + scripts/probe_vendor_env.py. If TASK is Phase-0 / bring-up, run: python scripts/probe_vendor_env.py --require --out runs/'"${SLUG}"'/vendor-env.md'
fi

if [ "$DEVICE_ACCESS" = queue ]; then
  DELIVERY_POLICY="Queue author boundary: author, compile and run CPU checks only. Every model load, correctness check, timing run, end-to-end collection and profile MUST use a named job from the compiled measurement_plan: python '$REPO/orchestrate/measurement_queue.py' request --id <unique-id> --job <declared-job> --candidate <exact-commit>. Never load a model or run a device command directly. Jobs with source_policy=task preserve canonical evidence paths: commit first, wait for the receipt, and do not edit your worktree while that request is pending. Other authors remain independent. Frozen jobs measure the exact committed snapshot. Queue waiting consumes the dispatch deadline. Keep RESULT.md and runs/** uncommitted, pass worker_handoff and finish TASK-DONE ${SLUG}."
elif [ "$GPU_ALLOCATOR" = broker ]; then
  DELIVERY_POLICY="Delivery boundary: commit worker-owned source/tests/recipes only; keep RESULT.md and runs/** untracked. This shell is CPU-shielded with CUDA_VISIBLE_DEVICES=-1. Every CUDA/model/gate/benchmark/profiler command MUST run through the broker: python -m orchestrate.campaign.broker --mode shared|exclusive --label ${SLUG}-<phase> -- <command> (exclusive for timing/profile). The broker alone assigns physical GPU visibility. Preserve the gpuq job id and terminal state in RESULT.md. Never unset the CPU shield or run CUDA directly. Complete worker_handoff, then print TASK-DONE ${SLUG}."
else
  DELIVERY_POLICY="Delivery boundary (machine-enforced): the task branch owns source/tests/recipes only. RESULT.md and every runs/** measurement are orchestrator-owned runtime artifacts: leave them present but UNTRACKED/IGNORED; never git add -f, commit, move, or delete them. Commit all worker-owned changes first. The physical GPU lease is CUDA_VISIBLE_DEVICES='${GPU_VISIBLE}' recorded in .gpu-lease; never inspect/select another GPU or override CUDA_VISIBLE_DEVICES. Finish RESULT.md with exact final non-empty line 'TASK-DONE ${SLUG}', then run: python -m orchestrate.campaign.worker_handoff --slug ${SLUG}. Fix every HANDOFF BLOCKED error before printing TASK-DONE in the TUI."
fi

DIRECTIVE="Read .task-contract.json first (machine source of truth), then TASK.md for rationale, and carry the task out fully and autonomously. Do not ask questions — decide and act. The package is enginetailor (One Model One Engine), formerly mini_engine. Follow the exact target, benchmark command, metric direction, repeats, budget, and acceptance gate in .task-contract.json; if a legacy-contract warning leaves one of those unknown, resolve it from TASK.md and record the ambiguity in RESULT.md. Follow the reuse->measure->optimize->verify loop and honor every non-negotiable. ${DECISION_PROTOCOL} ${VENDOR_POLICY} ${DELIVERY_POLICY} Environment for this box: ${ENV_HINT}. Run python -m enginetailor.smoke first and after any edit — it must PASS. The op-level harness is only a fast filter; ACCEPT a win only when the model/precision gate declared in TASK.md prints GATE PASS and record before->after numbers in RESULT.md. Never edit the reference oracle. Keep every variant with a VERDICT docstring."

GOAL_ENV_PROMPT="Use ${ENV_LABEL}"
if [ -n "$MODEL_DIR" ]; then
  GOAL_ENV_PROMPT="${GOAL_ENV_PROMPT}, ENGINETAILOR_MODEL_DIR=${MODEL_DIR}"
fi
if [ "$DEVICE_ACCESS" = queue ]; then
  GOAL_ENV_PROMPT="${GOAL_ENV_PROMPT}, CPU authoring and queue-only model/device jobs"
elif [ "$GPU_ALLOCATOR" = broker ]; then
  GOAL_ENV_PROMPT="${GOAL_ENV_PROMPT}, CPU shield CUDA_VISIBLE_DEVICES=-1, and broker-owned GPU jobs"
elif [ -n "$GPU_VISIBLE" ]; then
  GOAL_ENV_PROMPT="${GOAL_ENV_PROMPT}, and only the dispatch-leased CUDA_VISIBLE_DEVICES=${GPU_VISIBLE}"
fi
GOAL_TEXT="Complete TASK.md for slug ${SLUG} on this box. ${GOAL_ENV_PROMPT}. Follow TASK.md model, hardware, workload, gate, and metric targets exactly. You choose optimization levers, but follow the five-step decision protocol in the directive (memory -> evidence -> hypothesis -> try -> judge). Accept only the TASK's configured GATE PASS; never stall after a green gate — write RESULT.md, commit, print TASK-DONE ${SLUG}. Commit worker-owned code only; keep RESULT.md and runs/** uncommitted, pass worker_handoff, then print TASK-DONE ${SLUG}."

if [ -n "${ENGINETAILOR_TASK_DEADLINE_UTC:-}" ]; then
  WORKER_CLOCK=" Dispatch-pinned worker deadline: ${ENGINETAILOR_TASK_DEADLINE_UTC}. This includes setup, lock waits, complete collection and supervisor-observed handoff; reserve report time and at least one supervisor poll. Never extend this clock or shorten the registered acceptance set."
  DIRECTIVE+="$WORKER_CLOCK"
  # Long slash commands can become a paste chip and reach Codex as ordinary
  # prompt text. Keep this new-clock Goal compact; TASK and DIRECTIVE retain
  # the complete target, environment, evidence and timing requirements.
  GOAL_TEXT="Complete TASK.md for slug ${SLUG}, verified by its exact registered quality/performance evidence and worker_handoff. Preserve its source, oracle, frozen answers, environment and complete acceptance sets. Commit worker-owned code only; leave RESULT.md and runs/** uncommitted. Finish TASK-DONE ${SLUG} before dispatch-pinned deadline ${ENGINETAILOR_TASK_DEADLINE_UTC}; reserve handoff time. Never extend the deadline."
fi

printf '%s\n' "$DIRECTIVE" > "$WT/.worker-prompt.txt"
printf '%s\n' "$GOAL_TEXT" > "$WT/.worker-goal.txt"

# A resident tmux server can carry an older shell environment. Pass target
# controls as separate arguments so paths and values never become shell code.
SESSION_ENV=(
  -e "ENGINETAILOR_DEVICE_ACCESS=$DEVICE_ACCESS"
  -e "ENGINETAILOR_MEASUREMENT_BINDING=${ENGINETAILOR_MEASUREMENT_BINDING:-}"
  -e "ENGINETAILOR_MEASUREMENT_BINDING_SHA256=${ENGINETAILOR_MEASUREMENT_BINDING_SHA256:-}"
  -e "ENGINETAILOR_AGENT_PROFILE=${ENGINETAILOR_AGENT_PROFILE:-}"
  -e "ENGINETAILOR_WORKER_MEMBER=$WORKER_MEMBER"
  -e "ENGINETAILOR_AGENT_MEMBER=${ENGINETAILOR_AGENT_MEMBER:-}"
  -e "CLAUDE_CONFIG_DIR=${CLAUDE_CONFIG_DIR:-$HOME/.claude}"
  -e "ENGINETAILOR_CODEX_BIN=$CODEX_BIN"
  -e "CODEX_HOME=${CODEX_HOME:-$HOME/.codex}"
  -e "SDKROOT=${SDKROOT:-}"
  -e "HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-}"
  -e "TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-}"
  -e "ENGINETAILOR_PYTHON=${ENGINETAILOR_PYTHON:-$(command -v python3)}"
  -e "ENGINETAILOR_TASK_DEADLINE_UTC=${ENGINETAILOR_TASK_DEADLINE_UTC:-}"
  -e "ENGINETAILOR_ACCELERATOR_KIND=$ACCELERATOR_KIND"
  -e "ENGINETAILOR_VISIBLE_DEVICES_ENV=$VISIBLE_DEVICES_ENV"
  -e "ENGINETAILOR_ACCELERATOR_LOCK=${ENGINETAILOR_ACCELERATOR_LOCK:-}"
  -e "ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED=${ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED:-0}"
  -e "ENGINETAILOR_SEMANTIC_BASELINE=${ENGINETAILOR_SEMANTIC_BASELINE:-}"
  -e "ENGINETAILOR_SEMANTIC_BASELINE_VARIANT=${ENGINETAILOR_SEMANTIC_BASELINE_VARIANT:-public}"
  -e "ENGINETAILOR_SEMANTIC_REFERENCE=${ENGINETAILOR_SEMANTIC_REFERENCE:-}"
  -e "ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT=${ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT:-public}"
  -e "ENGINETAILOR_SEMANTIC_RUNTIME=${ENGINETAILOR_SEMANTIC_RUNTIME:-mlx}"
  -e "ENGINETAILOR_SEMANTIC_SUITE=${ENGINETAILOR_SEMANTIC_SUITE:-}"
  -e "ENGINETAILOR_DSPARK_DRAFT_DIR=${ENGINETAILOR_DSPARK_DRAFT_DIR:-}"
  -e "ENGINETAILOR_JEV_WORKLOAD=${ENGINETAILOR_JEV_WORKLOAD:-}"
  -e "ENGINETAILOR_JEV_ANCHORS=${ENGINETAILOR_JEV_ANCHORS:-}"
  -e "ENGINETAILOR_CLAUDE_WORKER_PERMISSION=${ENGINETAILOR_CLAUDE_WORKER_PERMISSION:-}"
  -e "ENGINETAILOR_CLAUDE_SETTINGS=${ENGINETAILOR_CLAUDE_SETTINGS:-}"
  -e "ENGINETAILOR_AGY_WORKER_PERMISSION=${ENGINETAILOR_AGY_WORKER_PERMISSION:-}"
  -e "ENGINETAILOR_AGY_SETTINGS=${ENGINETAILOR_AGY_SETTINGS:-}"
  -e "ENGINETAILOR_METAL_KERNELWIKI=${ENGINETAILOR_METAL_KERNELWIKI:-}"
  -e "ENGINETAILOR_EXTERNAL_TARGET_ENGINE=${ENGINETAILOR_EXTERNAL_TARGET_ENGINE:-}"
  -e "ENGINETAILOR_EXTERNAL_TARGET_REPO=${ENGINETAILOR_EXTERNAL_TARGET_REPO:-}"
  -e "ENGINETAILOR_EXTERNAL_TARGET_BRANCH=${ENGINETAILOR_EXTERNAL_TARGET_BRANCH:-}"
  -e "ENGINETAILOR_EXTERNAL_SOURCE_COMMIT=${ENGINETAILOR_EXTERNAL_SOURCE_COMMIT:-}"
)
if [ -n "$VISIBLE_DEVICES_ENV" ] && [ "$VISIBLE_DEVICES_ENV" != "CUDA_VISIBLE_DEVICES" ] && [ -n "$DEVICE_VISIBLE_VALUE" ]; then
  SESSION_ENV+=(-e "${VISIBLE_DEVICES_ENV}=${DEVICE_VISIBLE_VALUE}")
fi
SESSION_COMMAND=()
if [ "$EXECUTOR" != spawn ]; then
  HOST_ARGS=(--workspace "$WT" --slug "$SLUG" --deadline "$ENGINETAILOR_TASK_DEADLINE_UTC")
  if [ "$EXECUTOR" = hiker ]; then
    HOST_DIR=hiker
    HOST_READY=turn-1.json
    HIKER_PYTHON="${ENGINETAILOR_HIKER_PYTHON:-${ENGINETAILOR_PYTHON:-$(command -v python3)}}"
    HOST=("$HIKER_PYTHON" -I "$REPO/orchestrate/campaign/hiker_worker.py" "${HOST_ARGS[@]}"
          --backend "$WORKER" --model "$MODEL" --effort "$EFFORT")
    "${HOST[@]}" --check
  else
    HOST_DIR=humanize
    HOST_READY=worker-host.json
    HMZ_PYTHON="${ENGINETAILOR_HMZ_PYTHON:-${ENGINETAILOR_PYTHON:-python3}}"
    HMZ_AGENT="$WORKER/$MODEL"
    [ -n "$EFFORT" ] && HMZ_AGENT+=":$EFFORT"
    HOST=("$HMZ_PYTHON" "$REPO/orchestrate/campaign/hmz_worker.py" "${HOST_ARGS[@]}"
          --agent "$HMZ_AGENT" --python "$HMZ_PYTHON")
  fi
  printf -v HOST_COMMAND '%q ' "${HOST[@]}"
  SESSION_ENV+=(-e "ENGINETAILOR_SHELL_SETUP=$SHELL_SETUP"
               -e "ENGINETAILOR_MODEL_DIR=$MODEL_DIR" -e "ENGINETAILOR_MODEL_REPO=$MODEL_REPO"
               -e "CUDA_VISIBLE_DEVICES=$GPU_VISIBLE" -e "ENGINETAILOR_CAMPAIGN_GPUS=$CAMPAIGN_GPUS"
               -e "ENGINETAILOR_GPU_ALLOCATOR=$GPU_ALLOCATOR"
               -e "ENGINETAILOR_GPU_RUN=${ENGINETAILOR_GPU_RUN:-}"
               -e "ENGINETAILOR_BROKER_SOCKET=${ENGINETAILOR_BROKER_SOCKET:-}"
               -e "ENGINETAILOR_BROKER_OWNER=${ENGINETAILOR_BROKER_OWNER:-}"
               -e "TMPDIR=$TASK_TMPDIR" -e "PIP_CACHE_DIR=$TASK_PIP_CACHE")
  SESSION_COMMAND=(bash -lc "eval \"\$ENGINETAILOR_SHELL_SETUP\" && exec $HOST_COMMAND")
fi
tmux kill-session -t "$SESSION" 2>/dev/null || true
if [ -n "$GPU_LOCKS" ]; then
  IFS=':' read -r -a GPU_LOCK_ARRAY <<< "$GPU_LOCKS"
  GPU_LOCK_COMMAND=("${ENGINETAILOR_PYTHON:-python3}" "$REPO/orchestrate/lock_run.py")
  for ((lock_index=0; lock_index<${#GPU_LOCK_ARRAY[@]}; lock_index++)); do
    [ -n "${GPU_LOCK_ARRAY[$lock_index]}" ] || continue
    GPU_LOCK_COMMAND+=(--lock "${GPU_LOCK_ARRAY[$lock_index]}")
  done
  if [ "$EXECUTOR" = spawn ]; then SESSION_COMMAND=(bash -l); fi
  GPU_LOCK_COMMAND+=(-- "${SESSION_COMMAND[@]}")
  tmux new-session -d -s "$SESSION" -x 220 -y 50 -c "$WT" \
    "${SESSION_ENV[@]}" \
    "${GPU_LOCK_COMMAND[@]}"
else
  tmux new-session -d -s "$SESSION" -x 220 -y 50 -c "$WT" "${SESSION_ENV[@]}" ${SESSION_COMMAND[@]+"${SESSION_COMMAND[@]}"}
fi

if [ "$EXECUTOR" != spawn ]; then
  for _ in $(seq 1 50); do
    if [ -f "$WT/runs/$SLUG/$HOST_DIR/$HOST_READY" ]; then
      echo "started bounded $HOST_DIR worker: $SESSION ($EXECUTOR)"
      exit 0
    fi
    sleep .2
  done
  tmux kill-session -t "$SESSION" 2>/dev/null || true
  echo "$HOST_DIR host did not produce its startup receipt" >&2
  exit 1
fi

# Shell env before TUI
PROXY_EXPORT=""
if [ -n "${HTTP_PROXY:-}" ]; then
  PROXY_EXPORT=" HTTP_PROXY='$HTTP_PROXY' HTTPS_PROXY='${HTTPS_PROXY:-$HTTP_PROXY}' http_proxy='$HTTP_PROXY' https_proxy='${HTTPS_PROXY:-$HTTP_PROXY}' ALL_PROXY='${ALL_PROXY:-$HTTP_PROXY}' all_proxy='${ALL_PROXY:-$HTTP_PROXY}'"
fi
tmux send-keys -t "$SESSION" "export PYTHONNOUSERSITE=1 ENGINETAILOR_CAMPAIGN_GPUS='$CAMPAIGN_GPUS' ENGINETAILOR_GPU_BUSY_MEM_MIB='$GPU_BUSY_MEM_MIB' ENGINETAILOR_GPU_BUSY_UTIL_PCT='$GPU_BUSY_UTIL_PCT' TMPDIR='$TASK_TMPDIR' PIP_CACHE_DIR='$TASK_PIP_CACHE'$GPU_EXPORT$BROKER_EXPORT$PROXY_EXPORT; ${TARGET_ENV_COMMAND}; mkdir -p \"\$TMPDIR\" \"\$PIP_CACHE_DIR\"; ${SHELL_SETUP} && echo SHELL_READY" Enter
# wait for SHELL_READY (fail closed — Orin login shells / Mac venv paths can be slow)
shell_ready=false
for _ in $(seq 1 60); do
  sleep 1
  pane="$(tmux capture-pane -t "$SESSION" -p)"
  if printf '%s\n' "$pane" | grep -Eq '^SHELL_READY[[:space:]]*$'; then
    shell_ready=true
    break
  fi
done
$shell_ready || { echo "worker shell not ready (no SHELL_READY); attach: tmux attach -t $SESSION" >&2; exit 1; }

if [[ "$WORKER" == "codex" ]]; then
  # --yolo alone (do NOT also pass --dangerously-bypass-approvals-and-sandbox)
  CODEX_COMMAND_ARGS=("$CODEX_BIN" --yolo -m "$MODEL" -c "model_reasoning_effort=\"$EFFORT\"")
  printf -v CODEX_COMMAND '%q ' "${CODEX_COMMAND_ARGS[@]}"
  tmux send-keys -t "$SESSION" "${AGENT_PREFIX}${CODEX_COMMAND}${CODEX_FAST_CONFIG}" Enter

  ready=false
  for _ in $(seq 1 90); do
    sleep 2
    pane="$(tmux capture-pane -t "$SESSION" -p)"
    if printf '%s' "$pane" | grep -qiE 'cannot be used multiple times|error: the argument'; then
      echo "Codex CLI error:" >&2
      exit 1
    fi
    if printf '%s' "$pane" | grep -qi 'Hooks need review' &&
       printf '%s' "$pane" | grep -qi 'Continue without trusting'; then
      # Decline optional unreviewed hooks; the repository owns verification.
      tmux send-keys -t "$SESSION" Down Down Enter
      continue
    fi
    if printf '%s' "$pane" | grep -qiE 'trust this|Do you trust'; then
      tmux send-keys -t "$SESSION" Enter
      continue
    fi
    if printf '%s' "$pane" | grep -qi 'Update available!' &&
       printf '%s' "$pane" | grep -qi 'Skip' &&
       ! printf '%s' "$pane" | grep -qi 'OpenAI Codex'; then
      # A CLI update is outside the task contract; choose the second item.
      tmux send-keys -t "$SESSION" Down Enter
      continue
    fi
    # Interactive TUI markers (must NOT still be a bare zsh prompt only)
    if printf '%s' "$pane" | grep -qiE 'gpt-[0-9]|OpenAI Codex|/goal|ask codex|sandbox:|danger-full-access|ctrl\+c' &&
      ! printf '%s' "$pane" | grep -qiE 'model:[[:space:]]+loading'; then
      # Ensure we are not still looking at a failed shell command line
      if ! printf '%s' "$pane" | grep -qiE 'Usage: codex|zsh:'; then
        case "$EFFORT" in
          low|medium|high|xhigh)
            printf '%s' "$pane" | grep -Fqi "$MODEL $EFFORT" || continue ;;
        esac
        ready=true; break
      fi
    fi
  done
  $ready || { echo "Codex TUI not ready; attach: tmux attach -t $SESSION" >&2; exit 1; }

  case "$EFFORT" in
    low|medium|high|xhigh)
      pane="$(tmux capture-pane -t "$SESSION" -p)"
      if ! printf '%s' "$pane" | grep -Fqi "$MODEL $EFFORT"; then
        echo "worker Codex TUI did not retain requested model/effort: $MODEL $EFFORT" >&2
        exit 1
      fi
      ;;
  esac

  sleep 1
  if [[ "$CODEX_FAST" == "1" ]]; then
    tmux send-keys -t "$SESSION" -l "/fast on"
    tmux send-keys -t "$SESSION" Enter
    sleep 1
  fi
  # send-keys: /goal first, then the full directive
  GOAL_SENT_AT_MS="$(python3 -c 'import time; print(time.time_ns() // 1_000_000)')"
  tmux send-keys -t "$SESSION" -l "/goal ${GOAL_TEXT}"
  sleep 0.5
  tmux send-keys -t "$SESSION" Enter
  # Codex may buffer long /goal as a paste chip; give it a beat then Enter again.
  sleep 2
  tmux send-keys -t "$SESSION" Enter
  sleep 2
  tmux send-keys -t "$SESSION" -l "$DIRECTIVE"
  sleep 0.5
  tmux send-keys -t "$SESSION" Enter
  sleep 1
  tmux send-keys -t "$SESSION" Enter

  if [[ "$REQUIRE_CODEX_GOAL" == "1" ]]; then
    goal_ready=false
    for _ in $(seq 1 30); do
      sleep 1
      pane="$(tmux capture-pane -t "$SESSION" -p)"
      # Codex versions render the persistent state as either "Goal active"
      # or the current TUI wording "Pursuing goal".
      if printf '%s' "$pane" | grep -qiE 'Pursuing goal|Goal (active|achieved|paused|blocked|pursuing)'; then
        goal_ready=true
        break
      fi
      # Rendering is transient: once work begins the status can scroll out of
      # the pane. The exact fresh row in Codex's durable store is equivalent
      # evidence that /goal was accepted; this helper is strictly read-only.
      if python3 "$REPO/orchestrate/codex_goal_state.py" \
          --objective-file "$WT/.worker-goal.txt" \
          --created-after-ms "$GOAL_SENT_AT_MS"; then
        goal_ready=true
        break
      fi
    done
    if ! $goal_ready; then
      echo "Codex /goal was not observed; refusing to launch an untracked worker: $SESSION" >&2
      tmux kill-session -t "$SESSION" 2>/dev/null || true
      exit 1
    fi
  fi

  echo "spawned interactive Codex (tmux send-keys /goal + directive)"
  echo "  model   : $MODEL (reasoning_effort=$EFFORT)"
  echo "  fast    : $CODEX_FAST"
  [[ "$REQUIRE_CODEX_GOAL" == "1" ]] && echo "  goal    : verified"
elif [[ "$WORKER" == "agy" ]]; then
  AGY_SETTINGS=""
  if [ -n "${ENGINETAILOR_AGY_SETTINGS:-}" ]; then
    printf -v AGY_SETTINGS ' --settings %q' "$ENGINETAILOR_AGY_SETTINGS"
  fi
  case "${EFFORT}" in
    ''|none|off|-) AGY_CMD="agy --model '$MODEL'${AGY_SETTINGS} --dangerously-skip-permissions" ;;
    *) AGY_CMD="agy --model '$MODEL' --effort '$EFFORT'${AGY_SETTINGS} --dangerously-skip-permissions" ;;
  esac
  tmux send-keys -t "$SESSION" "${AGENT_PREFIX}${AGY_CMD}" Enter
  ready=false
  for _ in $(seq 1 120); do
    sleep 2
    pane="$(tmux capture-pane -t "$SESSION" -p)"
    if printf '%s' "$pane" | grep -qi "trust this"; then
      tmux send-keys -t "$SESSION" Enter; continue
    fi
    # Wait for the real agy TUI footer ("? for shortcuts") rather than matching
    # the model flag echoed on the shell command line before agy finishes booting.
    if printf '%s' "$pane" | grep -qF "? for shortcuts" &&
       ! printf '%s' "$pane" | grep -qiE "Usage: agy|zsh:|Open the URL below in your browser|authorization code"; then
      ready=true; break
    fi
  done
  $ready || { echo "agy TUI not ready; attach: tmux attach -t $SESSION" >&2; exit 1; }
  # Let gateway model discovery finish before pasting so agy does not clear the input box.
  sleep 4
  tmux send-keys -t "$SESSION" -l "${GOAL_TEXT} ${DIRECTIVE}"
  sleep 1
  tmux send-keys -t "$SESSION" Enter
  sleep 2
  # Verify agy started processing; if prompt is still buffered, hit Enter once more.
  pane_after="$(tmux capture-pane -t "$SESSION" -p)"
  if ! printf '%s' "$pane_after" | grep -qiE "Thought for|Thinking|Explored|Ran |Running|esc to cancel|Model unavailable"; then
    tmux send-keys -t "$SESSION" Enter
  fi
  echo "spawned interactive agy (plain prompt)"
  echo "  model   : $MODEL (effort=${EFFORT:-omit})"
else
  # Match local working launch: omit --effort when empty/none/off (Claude CLI
  # only accepts low|medium|high|xhigh|max). Pass session-scoped --settings by
  # default so Claude skips the bypass warning and never enters or promotes
  # classifier-gated Auto Mode during unattended runs.
  DEFAULT_CLAUDE_SETTINGS='{"skipDangerousModePermissionPrompt":true,"permissions":{"disableAutoMode":"disable"}}'
  CLAUDE_SETTINGS_VALUE="${ENGINETAILOR_CLAUDE_SETTINGS:-$DEFAULT_CLAUDE_SETTINGS}"
  CLAUDE_SETTINGS=""
  if [ -n "$CLAUDE_SETTINGS_VALUE" ] && [ "$CLAUDE_SETTINGS_VALUE" != "none" ] && [ "$CLAUDE_SETTINGS_VALUE" != "off" ]; then
    printf -v CLAUDE_SETTINGS ' --settings %q' "$CLAUDE_SETTINGS_VALUE"
  fi
  case "${EFFORT}" in
    ''|none|off|-) CLAUDE_CMD="claude --model '$MODEL'${CLAUDE_SETTINGS} --dangerously-skip-permissions" ;;
    *) CLAUDE_CMD="claude --model '$MODEL' --effort '$EFFORT'${CLAUDE_SETTINGS} --dangerously-skip-permissions" ;;
  esac
  tmux send-keys -t "$SESSION" "${AGENT_PREFIX}${CLAUDE_CMD}" Enter
  ready=false
  for _ in $(seq 1 120); do
    sleep 2
    pane="$(tmux capture-pane -t "$SESSION" -p)"
    if printf '%s' "$pane" | grep -qF "No, exit" &&
       printf '%s' "$pane" | grep -qF "Yes, I trust this folder"; then
      # This Claude dialog defaults to the first option, No, exit.
      tmux send-keys -t "$SESSION" Down Enter; continue
    fi
    if printf '%s' "$pane" | grep -qi "trust this folder"; then
      tmux send-keys -t "$SESSION" Enter; continue
    fi
    if printf '%s' "$pane" | grep -q "Yes, I accept"; then
      tmux send-keys -t "$SESSION" '2'; sleep 0.3; tmux send-keys -t "$SESSION" Enter; continue
    fi
    if printf '%s' "$pane" | grep -qiE "Make auto mode your default|No, keep bypass|use auto mode next time"; then
      # Decline the Auto Mode promotion dialog so the session stays in bypass
      # mode instead of waiting on classifier approvals.
      if printf '%s' "$pane" | grep -qiF "No, keep bypass"; then
        tmux send-keys -t "$SESSION" Down Enter
      else
        tmux send-keys -t "$SESSION" Escape
      fi
      continue
    fi
    if printf '%s' "$pane" | grep -qiE "Enter to confirm|Esc to cancel"; then
      continue
    fi
    if printf '%s' "$pane" | grep -qiE "bypass permissions on|API Usage Billing|Claude Pro|/login"; then
      ready=true; break
    fi
  done
  $ready || { echo "Claude TUI not ready; attach: tmux attach -t $SESSION" >&2; exit 1; }
  sleep 1
  if [[ "$REQUIRE_TRACKED_GOAL" == "1" ]]; then
    # Claude Code's /goal arms a session-scoped Stop hook that blocks the agent
    # from stopping until the condition holds -- the same "survives its own
    # turn" invariant Codex gets from its durable goal store.
    tmux send-keys -t "$SESSION" -l "/goal ${GOAL_TEXT}"
    sleep 3
    tmux send-keys -t "$SESSION" Enter
    sleep 3
    tmux send-keys -t "$SESSION" Enter
    sleep 2
    tmux send-keys -t "$SESSION" -l "$DIRECTIVE"
    sleep 0.5
    tmux send-keys -t "$SESSION" Enter
    sleep 1
    tmux send-keys -t "$SESSION" Enter
    goal_ready=false
    for _ in $(seq 1 60); do
      sleep 1
      pane="$(tmux capture-pane -t "$SESSION" -p)"
      if printf '%s' "$pane" | grep -qiE 'Goal (set|achieved|cleared)|/goal active'; then
        goal_ready=true; break
      fi
    done
    if ! $goal_ready; then
      echo "Claude /goal was not observed; refusing to launch an untracked worker: $SESSION" >&2
      tmux kill-session -t "$SESSION" 2>/dev/null || true
      exit 1
    fi
    echo "spawned interactive Claude (/goal + directive)"
  else
    tmux send-keys -t "$SESSION" -l "${GOAL_TEXT} ${DIRECTIVE}"
    sleep 0.5
    tmux send-keys -t "$SESSION" Enter
    sleep 1
    tmux send-keys -t "$SESSION" Enter
    echo "spawned interactive Claude (plain prompt)"
  fi
  echo "  model   : $MODEL (effort=${EFFORT:-omit})"
  [[ "$REQUIRE_TRACKED_GOAL" == "1" ]] && echo "  goal    : verified"
fi

echo "  session : $SESSION"
echo "  worktree: $WT   (branch task/$SLUG)"
echo "  watch   : orchestrate/watch.sh $SLUG"
echo "  attach  : tmux attach -t $SESSION"
