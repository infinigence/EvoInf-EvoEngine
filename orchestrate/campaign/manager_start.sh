#!/usr/bin/env bash
# Start the long-lived MANAGER for a campaign in tmux `enginetailor-mgr-<name>`.
#
#   orchestrate/campaign/manager_start.sh <name> [--attach] [--replace]
#
# The manager owns planning: it reads OBJECTIVE + the optimization floor
# checklist, writes campaigns/<name>/PLAN.md, and dispatches workers ONLY via
#   python -m orchestrate.campaign.cli dispatch ...
# It never opens worker transcripts (context isolation, TASK §4.11) and never
# waits on a human to merge — the supervisor + merge.py own that.
#
# Manager backends (env):
#   ENGINETAILOR_MANAGER=codex    (default) — interactive Codex TUI; /goal + directive
#   ENGINETAILOR_MANAGER=claude             — interactive Claude TUI; session-bound transcript
#
# Manager model knobs:
#   ENGINETAILOR_MANAGER_MODEL=...          codex default: gpt-6.1-sol
#                                  claude default: claude-opus-5-5[1m]
#   ENGINETAILOR_MANAGER_EFFORT=...         codex default: xhigh
#                                  claude default: xhigh
#   ENGINETAILOR_MANAGER_SERVICE_TIER=...   Codex service tier override, e.g. standard
#   ENGINETAILOR_CODEX_BIN=...              exact executable path; default: codex
#
# Worker backends (dispatched by the manager; independent of ENGINETAILOR_MANAGER):
#   ENGINETAILOR_CAMPAIGN_WORKER=codex|claude   (default: same as ENGINETAILOR_MANAGER)
#   ENGINETAILOR_CAMPAIGN_WORKER_MODEL=...
#   ENGINETAILOR_CAMPAIGN_WORKER_EFFORT=...
#   ENGINETAILOR_CODEX_FAST=1                enable Fast tier for both Codex manager
#                                   and every Codex worker it dispatches
#
# Python environment:
#   ENGINETAILOR_VENV=/absolute/path/to/.venv
#     Activates that venv for the manager and all spawned workers instead of
#     the historical `conda activate sglang`.
set -euo pipefail

# Keep the manager, its preflights, and every inherited worker outside ambient
# user-site packages that can override the selected environment ABI.
export PYTHONNOUSERSITE=1

NAME="${1:?usage: manager_start.sh <name> [--attach] [--replace]}"
shift
ATTACH=false
REPLACE=false
while [ "$#" -gt 0 ]; do
  case "$1" in
    --attach) ATTACH=true ;;
    --replace) REPLACE=true ;;
    *) echo "unknown option: $1" >&2; exit 1 ;;
  esac
  shift
done

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# tmux rewrites dots in session names to underscores, while an unsanitized dot
# in a later -t target is parsed as a pane delimiter. Compute the actual name
# once so new-session, send-keys, notify.py, and user-facing commands agree.
SESSION_NAME="${NAME//./_}"
SESSION="enginetailor-mgr-$SESSION_NAME"
CDIR="$REPO/campaigns/$NAME"
STATE="$CDIR/campaign_state.json"
MANAGER_TMPL="$REPO/orchestrate/campaign/templates/MANAGER.md"
PROFILE_SETTINGS="$(python3 "$REPO/orchestrate/campaign/agent_profile.py" env --role manager --member "${ENGINETAILOR_MANAGER_MEMBER:-${ENGINETAILOR_AGENT_MEMBER:-}}")"
eval "$PROFILE_SETTINGS"
printf -v AGENT_PREFIX '%q ' "${ENGINETAILOR_PYTHON:-python3}" "$REPO/orchestrate/campaign/agent_profile.py" exec --role manager --member "${ENGINETAILOR_MANAGER_MEMBER:-${ENGINETAILOR_AGENT_MEMBER:-}}" --

MANAGER="${ENGINETAILOR_MANAGER:-codex}"
CODEX_BIN="${ENGINETAILOR_CODEX_BIN:-codex}"
case "$MANAGER" in
  codex|claude|agy) ;;
  *) echo "ENGINETAILOR_MANAGER must be 'codex', 'claude', or 'agy' (got: $MANAGER)" >&2; exit 1 ;;
esac
# Codex retains its tracked Goal requirement. Claude manager health uses an
# exact session transcript. Keep the existing tracked-goal setting for workers.
REQUIRE_TRACKED_GOAL="${ENGINETAILOR_REQUIRE_TRACKED_GOAL:-${ENGINETAILOR_REQUIRE_CODEX_GOAL:-0}}"
REQUIRE_CODEX_GOAL="$REQUIRE_TRACKED_GOAL"
case "$REQUIRE_CODEX_GOAL" in
  1|true|yes|on) REQUIRE_CODEX_GOAL=1 ;;
  0|false|no|off|'') REQUIRE_CODEX_GOAL=0 ;;
  *) echo "ENGINETAILOR_REQUIRE_CODEX_GOAL must be 0/1, false/true, no/yes, or off/on (got: $REQUIRE_CODEX_GOAL)" >&2; exit 1 ;;
esac

if [ "$MANAGER" = codex ]; then
  MANAGER_MODEL="${ENGINETAILOR_MANAGER_MODEL:-gpt-6.1-sol}"
  MANAGER_EFFORT="${ENGINETAILOR_MANAGER_EFFORT:-xhigh}"
  MANAGER_SERVICE_TIER="${ENGINETAILOR_MANAGER_SERVICE_TIER:-}"
elif [ "$MANAGER" = agy ]; then
  MANAGER_MODEL="${ENGINETAILOR_MANAGER_MODEL:-gemini-4-neon-high}"
  _raw_effort="${ENGINETAILOR_MANAGER_EFFORT-}"
  case "${_raw_effort}" in
    ''|none|off|-) MANAGER_EFFORT="" ;;
    *) MANAGER_EFFORT="$_raw_effort" ;;
  esac
  MANAGER_SERVICE_TIER=""
else
  MANAGER_MODEL="${ENGINETAILOR_MANAGER_MODEL:-claude-opus-5-5[1m]}"
  # Empty / none / off → omit --effort (matches local working: model + skip-permissions only).
  _raw_effort="${ENGINETAILOR_MANAGER_EFFORT-xhigh}"
  case "${_raw_effort}" in
    ''|none|off|-) MANAGER_EFFORT="" ;;
    *) MANAGER_EFFORT="$_raw_effort" ;;
  esac
  MANAGER_SERVICE_TIER=""
fi

# Workers default to the same backend/model family as the manager, but can
# be overridden independently (e.g. Codex manager + Claude workers).
CAMPAIGN_WORKER="${ENGINETAILOR_CAMPAIGN_WORKER:-$MANAGER}"
case "$CAMPAIGN_WORKER" in
  codex|claude|agy) ;;
  *) echo "ENGINETAILOR_CAMPAIGN_WORKER must be 'codex', 'claude', or 'agy' (got: $CAMPAIGN_WORKER)" >&2; exit 1 ;;
esac
if [ "$CAMPAIGN_WORKER" = codex ]; then
  WORKER_MODEL="${ENGINETAILOR_CAMPAIGN_WORKER_MODEL:-gpt-6.1-sol}"
  WORKER_EFFORT="${ENGINETAILOR_CAMPAIGN_WORKER_EFFORT:-xhigh}"
  WORKER_SERVICE_TIER="${ENGINETAILOR_CAMPAIGN_WORKER_SERVICE_TIER:-$MANAGER_SERVICE_TIER}"
elif [ "$CAMPAIGN_WORKER" = agy ]; then
  WORKER_MODEL="${ENGINETAILOR_CAMPAIGN_WORKER_MODEL:-gemini-4-neon-high}"
  WORKER_EFFORT="${ENGINETAILOR_CAMPAIGN_WORKER_EFFORT:-}"
  WORKER_SERVICE_TIER=""
else
  WORKER_MODEL="${ENGINETAILOR_CAMPAIGN_WORKER_MODEL:-claude-opus-5-5[1m]}"
  WORKER_EFFORT="${ENGINETAILOR_CAMPAIGN_WORKER_EFFORT:-xhigh}"
  WORKER_SERVICE_TIER=""
fi
CODEX_FAST="${ENGINETAILOR_CODEX_FAST:-0}"
case "$CODEX_FAST" in
  1|true|yes|on) CODEX_FAST=1 ;;
  0|false|no|off|'') CODEX_FAST=0 ;;
  *) echo "ENGINETAILOR_CODEX_FAST must be 0/1, false/true, no/yes, or off/on (got: $CODEX_FAST)" >&2; exit 1 ;;
esac
CODEX_FAST_CONFIG=""
if [ "$CODEX_FAST" = "1" ]; then
  CODEX_FAST_CONFIG=' -c service_tier="fast" -c features.fast_mode=true'
fi

# Model/checkpoint and Conda identities are optional target facts.  Never
# synthesize Qwen defaults for a weight-free or non-Qwen campaign.
MODEL_DIR="${ENGINETAILOR_MODEL_DIR:-}"
MODEL_REPO="${ENGINETAILOR_MODEL_REPO:-}"
TASK_TMPDIR="${ENGINETAILOR_TMPDIR:-${TMPDIR:-/tmp}}"
TASK_PIP_CACHE="${ENGINETAILOR_PIP_CACHE_DIR:-${PIP_CACHE_DIR:-$TASK_TMPDIR/pip-cache}}"
VENV="${ENGINETAILOR_VENV:-}"
ACCELERATOR_LOCK="${ENGINETAILOR_ACCELERATOR_LOCK:-}"
CAMPAIGN_GPUS="${ENGINETAILOR_CAMPAIGN_GPUS:-}"
GPU_ALLOCATOR="${ENGINETAILOR_GPU_ALLOCATOR:-local}"
GPU_RUN="${ENGINETAILOR_GPU_RUN:-}"
BROKER_SOCKET="${ENGINETAILOR_BROKER_SOCKET:-}"
BROKER_OWNER="${ENGINETAILOR_BROKER_OWNER:-}"
MANAGER_VISIBLE=""
if [ "$GPU_ALLOCATOR" = broker ]; then MANAGER_VISIBLE="-1"; fi
GPU_BUSY_MEM_MIB="${ENGINETAILOR_GPU_BUSY_MEM_MIB:-}"
GPU_BUSY_UTIL_PCT="${ENGINETAILOR_GPU_BUSY_UTIL_PCT:-}"
CONDA_ENV="${ENGINETAILOR_CONDA_ENV:-}"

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
# activation snippet. When unset, fall back to the Mac-venv-or-conda choice.
SHELL_SETUP="${ENGINETAILOR_SHELL_SETUP:-${ENV_ACTIVATE}}"

[ -f "$STATE" ] || { echo "no campaign state: $STATE (run \`cli init\` first)" >&2; exit 1; }
[ -f "$MANAGER_TMPL" ] || { echo "no manager template: $MANAGER_TMPL" >&2; exit 1; }

OBJ_PATH="$(python3 -c "import json,sys;print(json.load(open('$STATE'))['objective_path'])")"
FLOOR_PATH="$(python3 -c "import json,sys;print(json.load(open('$STATE'))['floor_path'])")"
MEMORY_NOTE="campaigns/$NAME/memory-hooks/campaign-start.md"
if GENERATED_MEMORY_NOTE="$(cd "$REPO" && python3 -m orchestrate.campaign.memory_hook \
  --name "$NAME" --kind campaign-start)"; then
  MEMORY_NOTE="$GENERATED_MEMORY_NOTE"
else
  echo "[memory-hook] WARN: campaign-start note unavailable; manager launch continues" >&2
fi

# The manager is a CPU control-plane process. Pin every inherited target value
# on the new tmux session, including empty values that clear stale server state.
# Do not paste long exports (or proxy credentials) into the interactive shell:
# tmux can truncate the paste before the readiness marker is sent.
SESSION_ENV=(
  -e "PYTHONNOUSERSITE=1"
  -e "ENGINETAILOR_DEVICE_ACCESS=${ENGINETAILOR_DEVICE_ACCESS:-direct}"
  -e "ENGINETAILOR_MEASUREMENT_CONFIG=${ENGINETAILOR_MEASUREMENT_CONFIG:-}"
  -e "ENGINETAILOR_MEASUREMENT_CONFIG_SHA256=${ENGINETAILOR_MEASUREMENT_CONFIG_SHA256:-}"
  -e "ENGINETAILOR_WORKER=$CAMPAIGN_WORKER"
  -e "ENGINETAILOR_MODEL=$WORKER_MODEL"
  -e "ENGINETAILOR_REASONING_EFFORT=$WORKER_EFFORT"
  -e "ENGINETAILOR_CAMPAIGN_WORKER=$CAMPAIGN_WORKER"
  -e "ENGINETAILOR_CAMPAIGN_WORKER_MODEL=$WORKER_MODEL"
  -e "ENGINETAILOR_CAMPAIGN_WORKER_EFFORT=$WORKER_EFFORT"
  -e "ENGINETAILOR_CODEX_FAST=$CODEX_FAST"
  -e "ENGINETAILOR_CODEX_BIN=$CODEX_BIN"
  -e "ENGINETAILOR_REQUIRE_CODEX_GOAL=$REQUIRE_CODEX_GOAL"
  -e "ENGINETAILOR_VENV=$VENV"
  -e "ENGINETAILOR_ACCELERATOR_LOCK=$ACCELERATOR_LOCK"
  -e "ENGINETAILOR_CAMPAIGN_GPUS=$CAMPAIGN_GPUS"
  -e "ENGINETAILOR_GPU_ALLOCATOR=$GPU_ALLOCATOR"
  -e "ENGINETAILOR_GPU_RUN=$GPU_RUN"
  -e "ENGINETAILOR_BROKER_SOCKET=$BROKER_SOCKET"
  -e "ENGINETAILOR_BROKER_OWNER=$BROKER_OWNER"
  -e "ENGINETAILOR_GPU_BUSY_MEM_MIB=$GPU_BUSY_MEM_MIB"
  -e "ENGINETAILOR_GPU_BUSY_UTIL_PCT=$GPU_BUSY_UTIL_PCT"
  -e "ENGINETAILOR_TMPDIR=$TASK_TMPDIR"
  -e "ENGINETAILOR_PIP_CACHE_DIR=$TASK_PIP_CACHE"
  -e "TMPDIR=$TASK_TMPDIR"
  -e "PIP_CACHE_DIR=$TASK_PIP_CACHE"
  -e "ENGINETAILOR_SHELL_SETUP=$SHELL_SETUP"
  -e "ENGINETAILOR_MODEL_DIR=$MODEL_DIR"
  -e "ENGINETAILOR_MODEL_REPO=$MODEL_REPO"
  -e "ENGINETAILOR_CONDA_ENV=$CONDA_ENV"
  -e "CUDA_VISIBLE_DEVICES=$MANAGER_VISIBLE"
)
for key in CODEX_HOME ENGINETAILOR_PYTHON ENGINETAILOR_ACCELERATOR_KIND ENGINETAILOR_VISIBLE_DEVICES_ENV ENGINETAILOR_REQUIRE_VENDOR_CLOSURE ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED ENGINETAILOR_SEMANTIC_BASELINE ENGINETAILOR_SEMANTIC_BASELINE_VARIANT ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT ENGINETAILOR_SEMANTIC_REFERENCE ENGINETAILOR_SEMANTIC_RUNTIME ENGINETAILOR_SEMANTIC_SUITE ENGINETAILOR_DSPARK_DRAFT_DIR ENGINETAILOR_JEV_WORKLOAD ENGINETAILOR_JEV_ANCHORS ENGINETAILOR_CLAUDE_WORKER_PERMISSION ENGINETAILOR_CLAUDE_SETTINGS ENGINETAILOR_AGY_WORKER_PERMISSION ENGINETAILOR_AGY_SETTINGS ENGINETAILOR_METAL_KERNELWIKI SDKROOT HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy NO_PROXY no_proxy; do
  if [ "${!key+x}" = x ]; then
    SESSION_ENV+=(-e "$key=${!key}")
  fi
done
SESSION_ENV+=(-e "ENGINETAILOR_AGENT_PROFILE=${ENGINETAILOR_AGENT_PROFILE:-}"
             -e "ENGINETAILOR_MANAGER_MEMBER=${ENGINETAILOR_MANAGER_MEMBER:-}"
             -e "ENGINETAILOR_WORKER_MEMBER=${ENGINETAILOR_WORKER_MEMBER:-}"
             -e "ENGINETAILOR_AGENT_MEMBER=${ENGINETAILOR_AGENT_MEMBER:-}"
             -e "ENGINETAILOR_HMZ_PYTHON=${ENGINETAILOR_HMZ_PYTHON:-}"
             -e "ENGINETAILOR_HIKER_PYTHON=${ENGINETAILOR_HIKER_PYTHON:-}"
             -e "CODEX_HOME=${CODEX_HOME:-$HOME/.codex}"
             -e "CLAUDE_CONFIG_DIR=${CLAUDE_CONFIG_DIR:-$HOME/.claude}")

# Full manager brief lives on disk. Codex TUI collapses long tmux paste into
# "[Pasted Content 1024 chars]" chips; Enter during buffering truncates the
# prompt and ENGINETAILOR_REQUIRE_CODEX_GOAL then kills the session. Keep /goal short.
GOAL_FILE="$REPO/campaigns/$NAME/.manager-goal.txt"
DIRECTIVE_FILE="$REPO/campaigns/$NAME/.manager-directive.txt"
GOAL_TEXT="Manage campaign '$NAME' until CampaignState reaches a legitimate terminal state. The canonical operating contract is orchestrate/campaign/templates/MANAGER.md; dispatching one worker is not completion."

DIRECTIVE="Read orchestrate/campaign/templates/MANAGER.md, $OBJ_PATH, $FLOOR_PATH, and campaigns/$NAME/OBJECTIVE.md. Then run python -m orchestrate.campaign.cli status --name $NAME --manager-json. If present, read $MEMORY_NOTE as advisory evidence. Continue the canonical manager loop now; worker defaults are $CAMPAIGN_WORKER/$WORKER_MODEL/$WORKER_EFFORT and fast=$CODEX_FAST."

# A recovered manager must read the current owner epoch before historical
# clocks/freeze decisions. This is read-only metadata from the supported API.
CONTINUATION_SPEC="$(python3 - "$STATE" <<'PY'
import json, sys
st = json.load(open(sys.argv[1], encoding="utf-8"))
epochs = st.get("continuations", [])
print(epochs[-1]["spec_path"] if epochs else "")
PY
)"
if [ -n "$CONTINUATION_SPEC" ]; then
  DIRECTIVE="First read $CONTINUATION_SPEC and its committed authorization and budget, then $(dirname "$CONTINUATION_SPEC")/COMPARISON-BRIEF.md and PLAN.md. The active owner epoch supersedes historical clock/freeze prohibitions; preserve old history and originals. $DIRECTIVE"
fi

printf '%s\n' "$GOAL_TEXT" > "$GOAL_FILE"
printf '%s\n' "$DIRECTIVE" > "$DIRECTIVE_FILE"
printf '%s\n' "Read manager-health.json and manager-preparation/ if present. Reconcile existing tasks and finite preparation before dispatch. Completed preparation needs a result-bound review and acknowledge-preparation handoff; protected infrastructure changes still require owner authority. Preserve all clocks and task counts." >> "$DIRECTIVE_FILE"
GOAL_TEXT="Manage campaign '$NAME' until campaign_state is terminal. Read and obey campaigns/$NAME/.manager-goal.txt and campaigns/$NAME/.manager-directive.txt (full brief on disk)."
DIRECTIVE="Start now: open campaigns/$NAME/.manager-goal.txt and campaigns/$NAME/.manager-directive.txt, then execute them."
# The durable goal verifier reads GOAL_FILE, so it must contain the exact
# text sent to `/goal` rather than the earlier, longer explanatory draft.
printf '%s\n' "$GOAL_TEXT" > "$GOAL_FILE"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  if [ "$REPLACE" = true ]; then
    tmux kill-session -t "$SESSION"
  else
    echo "manager session already exists: $SESSION (use --replace only for an intentional restart)"
    if [ "$ATTACH" = true ]; then
      tmux attach -t "$SESSION"
    fi
    exit 0
  fi
fi
tmux new-session -d -s "$SESSION" -x 220 -y 50 -c "$REPO" "${SESSION_ENV[@]}"

# Worker knobs and proxy variables are inherited through the tmux environment.
# The only interactive paste is a short, credential-free command.
tmux send-keys -t "$SESSION" 'mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" && eval "$ENGINETAILOR_SHELL_SETUP" && echo MGR_SHELL_READY' Enter
manager_shell_ready=false
for _ in $(seq 1 30); do
  sleep 1
  if tmux capture-pane -t "$SESSION" -p |
    grep -Eq '^MGR_SHELL_READY[[:space:]]*$'; then
    manager_shell_ready=true
    break
  fi
done
$manager_shell_ready || {
  echo "manager shell not ready (no standalone MGR_SHELL_READY); attach: tmux attach -t $SESSION" >&2
  exit 1
}

if [ "$MANAGER" = codex ]; then
  # --yolo alone (do NOT also pass --dangerously-bypass-approvals-and-sandbox)
  CODEX_COMMAND_ARGS=("$CODEX_BIN" --yolo -m "$MANAGER_MODEL" -c "model_reasoning_effort=\"$MANAGER_EFFORT\"")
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
      # Optional external hooks are outside this campaign's trusted tools.
      # Decline new hook execution; never auto-trust arbitrary hook changes.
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
      # A CLI update is outside campaign scope; choose the second menu item.
      tmux send-keys -t "$SESSION" Down Enter
      continue
    fi
    # Legacy models can open a two-step "Select Model and Effort" picker even
    # when -m and model_reasoning_effort were supplied.  Do not mistake the
    # picker header for a ready prompt: accepting the model alone resets the
    # effort to Medium.  The picker highlights the requested -m model and the
    # reasoning list starts on Medium, so select the requested level explicitly.
    if printf '%s' "$pane" | grep -qi 'Select Model and Effort'; then
      tmux send-keys -t "$SESSION" Enter
      continue
    fi
    if printf '%s' "$pane" | grep -qi 'Select Reasoning Level'; then
      case "$MANAGER_EFFORT" in
        low) tmux send-keys -t "$SESSION" Up Enter ;;
        medium) tmux send-keys -t "$SESSION" Enter ;;
        high) tmux send-keys -t "$SESSION" Down Enter ;;
        xhigh|ultra) tmux send-keys -t "$SESSION" Down Down Enter ;;
        *)
          echo "unsupported Codex picker effort: $MANAGER_EFFORT" >&2
          exit 1
          ;;
      esac
      continue
    fi
    if printf '%s' "$pane" | grep -qiE 'OpenAI Codex|danger-full-access|YOLO mode'; then
      if printf '%s' "$pane" | grep -qiE 'gpt-[0-9]|/model to change|ask codex' &&
        ! printf '%s' "$pane" | grep -qiE 'model:[[:space:]]+loading' &&
        ! printf '%s' "$pane" | grep -qiE 'Select Model and Effort|Select Reasoning Level'; then
        if ! printf '%s' "$pane" | grep -qiE 'Usage: codex|zsh:'; then
          # Newer TUIs draw the welcome screen before model metadata arrives.
          # Wait for the requested model/effort instead of failing on that frame.
          case "$MANAGER_EFFORT" in
            low|medium|high|xhigh)
              printf '%s' "$pane" | grep -Fqi "$MANAGER_MODEL $MANAGER_EFFORT" || continue ;;
          esac
          ready=true; break
        fi
      fi
    fi
  done
  $ready || { echo "manager Codex TUI not ready; attach: tmux attach -t $SESSION" >&2; exit 1; }
  case "$MANAGER_EFFORT" in
    low|medium|high|xhigh)
      pane="$(tmux capture-pane -t "$SESSION" -p)"
      if ! printf '%s' "$pane" | grep -Fqi "$MANAGER_MODEL $MANAGER_EFFORT"; then
        echo "manager Codex TUI did not retain requested model/effort: $MANAGER_MODEL $MANAGER_EFFORT" >&2
        exit 1
      fi
      ;;
  esac
elif [ "$MANAGER" = agy ]; then
  AGY_STARTED_AT_MS="$(python3 -c 'import time; print(time.time_ns() // 1_000_000)')"
  AGY_SETTINGS=""
  if [ -n "${ENGINETAILOR_AGY_SETTINGS:-}" ]; then
    printf -v AGY_SETTINGS ' --settings %q' "$ENGINETAILOR_AGY_SETTINGS"
  fi
  AGY_CMD="agy --model '$MANAGER_MODEL'${AGY_SETTINGS} --dangerously-skip-permissions"
  if [ -n "${MANAGER_EFFORT}" ]; then
    AGY_CMD="agy --model '$MANAGER_MODEL' --effort '$MANAGER_EFFORT'${AGY_SETTINGS} --dangerously-skip-permissions"
  fi
  tmux send-keys -t "$SESSION" "${AGENT_PREFIX}${AGY_CMD}" Enter
  ready=false
  for _ in $(seq 1 60); do
    sleep 2
    pane="$(tmux capture-pane -t "$SESSION" -p)"
    if printf '%s' "$pane" | grep -qi "trust this"; then
      tmux send-keys -t "$SESSION" Enter; continue
    fi
    if printf '%s' "$pane" | grep -qiE "Antigravity|gemini-|claude-|bypass permissions|auto|/help|Type your message|ctrl\+c" &&
       ! printf '%s' "$pane" | grep -qiE "Usage: agy|zsh:"; then
      ready=true; break
    fi
  done
  $ready || { echo "manager agy TUI not ready; attach: tmux attach -t $SESSION" >&2; exit 1; }
else
  # Effort is optional. Bind the session UUID before sending any directive.
  CLAUDE_SESSION_ID="$(python3 -c 'import uuid; print(uuid.uuid4())')"
  CLAUDE_STARTED_AT_MS="$(python3 -c 'import time; print(time.time_ns() // 1_000_000)')"
  DEFAULT_CLAUDE_SETTINGS='{"skipDangerousModePermissionPrompt":true,"permissions":{"disableAutoMode":"disable"}}'
  CLAUDE_SETTINGS_VALUE="${ENGINETAILOR_CLAUDE_SETTINGS:-$DEFAULT_CLAUDE_SETTINGS}"
  CLAUDE_SETTINGS=""
  if [ -n "$CLAUDE_SETTINGS_VALUE" ] && [ "$CLAUDE_SETTINGS_VALUE" != "none" ] && [ "$CLAUDE_SETTINGS_VALUE" != "off" ]; then
    printf -v CLAUDE_SETTINGS ' --settings %q' "$CLAUDE_SETTINGS_VALUE"
  fi
  CLAUDE_CMD="claude --session-id '$CLAUDE_SESSION_ID' --model '$MANAGER_MODEL'${CLAUDE_SETTINGS} --dangerously-skip-permissions"
  if [ -n "${MANAGER_EFFORT}" ]; then
    CLAUDE_CMD="claude --session-id '$CLAUDE_SESSION_ID' --model '$MANAGER_MODEL' --effort '$MANAGER_EFFORT'${CLAUDE_SETTINGS} --dangerously-skip-permissions"
  fi
  tmux send-keys -t "$SESSION" "${AGENT_PREFIX}${CLAUDE_CMD}" Enter
  ready=false
  for _ in $(seq 1 60); do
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
      # Decline the Auto Mode promotion dialog so the manager stays in bypass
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
    if printf '%s' "$pane" | grep -qiE "bypass permissions on|API Usage Billing|Claude (Code|Pro)|/login"; then
      # /login prompt still counts as TUI up — human may finish auth in-pane.
      ready=true; break
    fi
  done
  $ready || { echo "manager Claude TUI not ready; attach: tmux attach -t $SESSION" >&2; exit 1; }
fi

sleep 1
if [ "$MANAGER" = codex ]; then
  if [ "$CODEX_FAST" = "1" ]; then
    tmux send-keys -t "$SESSION" -l "/fast on"
    tmux send-keys -t "$SESSION" Enter
    sleep 1
  fi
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
  if [ "$REQUIRE_CODEX_GOAL" = "1" ]; then
    goal_ready=false
    # Allow paste chips + model boot; dismiss chips with Enter if still shown.
    for _ in $(seq 1 60); do
      sleep 1
      pane="$(tmux capture-pane -t "$SESSION" -p)"
      if printf '%s' "$pane" | grep -qiE 'Pasted Content'; then
        tmux send-keys -t "$SESSION" Enter
        continue
      fi
      # Codex versions render the persistent state as either "Goal active"
      # or the current TUI wording "Pursuing goal".
      if printf '%s' "$pane" | grep -qiE 'Pursuing goal|Goal (active|achieved|paused|blocked|pursuing)'; then
        goal_ready=true
        break
      fi
      # Rendering is transient: once work begins the status can scroll out of
      # the pane. Accept the exact fresh row from Codex's durable read-only
      # goal store as equivalent proof that /goal was accepted.
      if python3 "$REPO/orchestrate/codex_goal_state.py" \
          --objective-file "$GOAL_FILE" \
          --created-after-ms "$GOAL_SENT_AT_MS"; then
        goal_ready=true
        break
      fi
    done
    if ! $goal_ready; then
      echo "Codex /goal was not observed; refusing to run an untracked manager: $SESSION" >&2
      tmux kill-session -t "$SESSION" 2>/dev/null || true
      exit 1
    fi
  fi
elif [ "$MANAGER" = agy ]; then
  tmux send-keys -t "$SESSION" -l "${GOAL_TEXT} ${DIRECTIVE}"
  sleep 0.5
  tmux send-keys -t "$SESSION" Enter
  sleep 1
  tmux send-keys -t "$SESSION" Enter
  bound=false
  for _ in $(seq 1 90); do
    if (cd "$REPO" && python3 -m orchestrate.campaign.manager_health bind-launch \
        --name "$NAME" --backend agy \
        --created-after-ms "$AGY_STARTED_AT_MS" --model "$MANAGER_MODEL" --effort "$MANAGER_EFFORT" 2>/dev/null); then
      bound=true
      break
    fi
    sleep 2
  done
  $bound || { echo "agy manager conversation binding failed; owner review required: $SESSION" >&2; exit 1; }
else
  # Completion instructions are on disk; durable health binds this exact
  # session's transcript rather than interpreting a transient TUI banner.
  tmux send-keys -t "$SESSION" -l "${GOAL_TEXT} ${DIRECTIVE}"
  sleep 0.5
  tmux send-keys -t "$SESSION" Enter
  sleep 1
  tmux send-keys -t "$SESSION" Enter
  bound=false
  for _ in $(seq 1 90); do
    if (cd "$REPO" && python3 -m orchestrate.campaign.manager_health bind-launch \
        --name "$NAME" --backend claude --session-id "$CLAUDE_SESSION_ID" \
        --created-after-ms "$CLAUDE_STARTED_AT_MS" --model "$MANAGER_MODEL" --effort "$MANAGER_EFFORT" 2>/dev/null); then
      bound=true
      break
    fi
    sleep 2
  done
  $bound || { echo "Claude manager transcript binding failed; owner review required: $SESSION" >&2; exit 1; }
fi

if [ "$MANAGER" = codex ]; then
  # Bind the exact fresh durable row for ongoing health checks. A transient
  # TUI banner proves launch, but cannot distinguish an active Goal from a
  # blocked manager hours later.
  if ! (cd "$REPO" && python3 -m orchestrate.campaign.manager_health bind-launch \
      --name "$NAME" --created-after-ms "$GOAL_SENT_AT_MS" --model "$MANAGER_MODEL" --effort "$MANAGER_EFFORT"); then
    echo "manager Goal launch binding failed; owner review required: $SESSION" >&2
    exit 1
  fi
fi

echo "started MANAGER ($MANAGER)"
echo "  session : $SESSION"
echo "  campaign: $NAME  ($STATE)"
echo "  manager : $MANAGER / $MANAGER_MODEL (effort=$MANAGER_EFFORT)"
echo "  workers : $CAMPAIGN_WORKER / $WORKER_MODEL / $WORKER_EFFORT"
echo "  fast    : $CODEX_FAST"
echo "  health  : durable launch binding ($MANAGER)"
echo "  python  : $ENV_LABEL"
echo "  tmp     : $TASK_TMPDIR"
echo "  pip     : $TASK_PIP_CACHE"
[ -n "$ACCELERATOR_LOCK" ] && echo "  accel   : serialized commands via $ACCELERATOR_LOCK"
echo "  memory  : $MEMORY_NOTE (advisory only)"
echo "  attach  : tmux attach -t $SESSION"
echo "  notify  : python -m orchestrate.campaign.cli notify --name $NAME --message '...'"

if [ "$ATTACH" = true ]; then
  tmux attach -t "$SESSION"
fi
