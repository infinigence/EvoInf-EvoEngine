#!/usr/bin/env bash
# Reconcile the two campaign control-plane agents.
#
#   orchestrate/campaign/loop.sh <campaign-name> [--once] [--interval SEC]
#
# This is intentionally a shell loop, not an undocumented Codex `/loop`
# command. It starts a deterministic supervisor and the selected manager
# together, then recreates either missing session while the campaign remains
# non-terminal. The manager still decides the next experiment; this script
# never plans or dispatches a worker itself.
set -euo pipefail

export PYTHONNOUSERSITE=1

NAME="${1:?usage: loop.sh <campaign-name> [--once] [--interval SEC]}"
shift
ONCE=false
INTERVAL="${ENGINETAILOR_CAMPAIGN_LOOP_INTERVAL:-20}"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --once) ONCE=true ;;
    --interval)
      shift
      INTERVAL="${1:?--interval requires seconds}"
      ;;
    *) echo "unknown option: $1" >&2; exit 1 ;;
  esac
  shift
done

[[ "$NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && "$NAME" != *..* ]] || {
  echo "invalid campaign name: $NAME" >&2
  exit 1
}
[[ "$INTERVAL" =~ ^[0-9]+([.][0-9]+)?$ ]] || {
  echo "interval must be a positive number of seconds: $INTERVAL" >&2
  exit 1
}

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PROFILE_SETTINGS="$(python3 "$REPO/orchestrate/campaign/agent_profile.py" env --role manager)"
eval "$PROFILE_SETTINGS"
STATE="$REPO/campaigns/$NAME/campaign_state.json"
[ -f "$STATE" ] || { echo "no campaign state: $STATE" >&2; exit 1; }
SESSION_SUFFIX="${NAME//./_}"
SUPERVISOR_SESSION="enginetailor-sup-$SESSION_SUFFIX"
MANAGER_SESSION="enginetailor-mgr-$SESSION_SUFFIX"
CONDA_ENV="${ENGINETAILOR_CONDA_ENV:-}"
VENV="${ENGINETAILOR_VENV:-}"
SUPERVISOR_PYTHON="${ENGINETAILOR_CAMPAIGN_SUPERVISOR_PYTHON:-python}"
if [ -n "${ENGINETAILOR_SHELL_SETUP:-}" ]; then
  SHELL_SETUP="$ENGINETAILOR_SHELL_SETUP"
elif [ -n "$VENV" ]; then
  [ -f "$VENV/bin/activate" ] || {
    echo "ENGINETAILOR_VENV has no bin/activate: $VENV" >&2
    exit 1
  }
  SHELL_SETUP="source '$VENV/bin/activate'"
else
  SELECTED_CONDA_ENV="${CONDA_ENV:-sglang}"
  SHELL_SETUP="source \"\$HOME/miniconda3/etc/profile.d/conda.sh\" && conda activate '$SELECTED_CONDA_ENV'"
fi

campaign_status() {
  python3 - "$STATE" <<'PY'
import json
import sys
print(json.load(open(sys.argv[1], encoding="utf-8")).get("status", ""))
PY
}

campaign_window_open() {
  "$SUPERVISOR_PYTHON" - "$REPO" "$STATE" <<'PY'
import datetime
import json
import sys
sys.path.insert(0, sys.argv[1])
from orchestrate.campaign.state import CampaignState
with open(sys.argv[2], encoding="utf-8") as handle:
    st = CampaignState.from_dict(json.load(handle))
print("yes" if datetime.datetime.now(datetime.timezone.utc) < st.wall_window()[1] else "no")
PY
}

session_exists() {
  tmux has-session -t "$1" 2>/dev/null
}

start_supervisor() {
  if session_exists "$SUPERVISOR_SESSION"; then
    return
  fi
  local supervisor_env
  local key
  local forwarded=()
  for key in ENGINETAILOR_PYTHON ENGINETAILOR_REQUIRE_VENDOR_CLOSURE ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED ENGINETAILOR_SEMANTIC_BASELINE ENGINETAILOR_SEMANTIC_BASELINE_VARIANT ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT ENGINETAILOR_SEMANTIC_REFERENCE ENGINETAILOR_DSPARK_DRAFT_DIR ENGINETAILOR_JEV_WORKLOAD ENGINETAILOR_JEV_ANCHORS ENGINETAILOR_CLAUDE_WORKER_PERMISSION ENGINETAILOR_CLAUDE_SETTINGS ENGINETAILOR_AGY_WORKER_PERMISSION ENGINETAILOR_AGY_SETTINGS ENGINETAILOR_METAL_KERNELWIKI SDKROOT HF_HUB_OFFLINE TRANSFORMERS_OFFLINE; do
    if [ "${!key+x}" = x ]; then
      forwarded+=(-e "$key=${!key}")
    fi
  done
  supervisor_visible=""
  if [ "${ENGINETAILOR_GPU_ALLOCATOR:-local}" = broker ]; then supervisor_visible="-1"; fi
  supervisor_env="unset ENGINETAILOR_MODEL_DIR ENGINETAILOR_MODEL_REPO ENGINETAILOR_CONDA_ENV CUDA_VISIBLE_DEVICES; export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$(printf %q "$supervisor_visible") ENGINETAILOR_CAMPAIGN_GPUS=$(printf %q "${ENGINETAILOR_CAMPAIGN_GPUS:-}") ENGINETAILOR_GPU_BUSY_MEM_MIB=$(printf %q "${ENGINETAILOR_GPU_BUSY_MEM_MIB:-}") ENGINETAILOR_GPU_BUSY_UTIL_PCT=$(printf %q "${ENGINETAILOR_GPU_BUSY_UTIL_PCT:-}") ENGINETAILOR_GPU_ALLOCATOR=$(printf %q "${ENGINETAILOR_GPU_ALLOCATOR:-local}") ENGINETAILOR_GPU_RUN=$(printf %q "${ENGINETAILOR_GPU_RUN:-}") ENGINETAILOR_BROKER_SOCKET=$(printf %q "${ENGINETAILOR_BROKER_SOCKET:-}") ENGINETAILOR_BROKER_OWNER=$(printf %q "${ENGINETAILOR_BROKER_OWNER:-}");"
  if ! tmux new-session -d -s "$SUPERVISOR_SESSION" -x 220 -y 50 -c "$REPO" ${forwarded[@]+"${forwarded[@]}"} \
    "${supervisor_env} ${SHELL_SETUP} && exec ${SUPERVISOR_PYTHON} -m orchestrate.campaign.cli supervisor --name '$NAME'"; then
    echo "[campaign-loop] failed to start supervisor: $SUPERVISOR_SESSION" >&2
    return 1
  fi
  if ! session_exists "$SUPERVISOR_SESSION"; then
    echo "[campaign-loop] supervisor exited during launch: $SUPERVISOR_SESSION" >&2
    return 1
  fi
  echo "[campaign-loop] started supervisor: $SUPERVISOR_SESSION"
}

start_manager() {
  if session_exists "$MANAGER_SESSION"; then
    return
  fi
  # Each backend binds durable launch evidence. Codex additionally requires
  # its tracked Goal; Claude activity comes from its exact session transcript.
  # Scripts are intentionally runnable via `bash` even when a checkout does
  # not preserve executable bits.  Do not turn a missing mode bit into a
  # false-positive healthy loop with no manager.
  if [ "${ENGINETAILOR_MANAGER:-codex}" = codex ]; then
    export ENGINETAILOR_REQUIRE_CODEX_GOAL=1
  else
    export ENGINETAILOR_REQUIRE_CODEX_GOAL=0
  fi
  if ! ENGINETAILOR_REQUIRE_TRACKED_GOAL=1 \
      bash "$REPO/orchestrate/campaign/manager_start.sh" "$NAME"; then
    echo "[campaign-loop] failed to start manager: $MANAGER_SESSION" >&2
    return 1
  fi
  if ! session_exists "$MANAGER_SESSION"; then
    echo "[campaign-loop] manager exited during launch: $MANAGER_SESSION" >&2
    return 1
  fi
  echo "[campaign-loop] started manager: $MANAGER_SESSION"
}

reconcile_manager() {
  local action
  action="$(cd "$REPO" && "$SUPERVISOR_PYTHON" -m orchestrate.campaign.manager_health check --name "$NAME")" || return 1
  case "$action" in
    start) start_manager || return 1 ;;
    restart)
      # Health permits replacement only for an empty shell/dead pane with no
      # descendants and an active Goal. Recheck just before removing it.
      action="$(cd "$REPO" && "$SUPERVISOR_PYTHON" -m orchestrate.campaign.manager_health check --name "$NAME")" || return 1
      if [ "$action" = restart ]; then
        tmux kill-session -t "$MANAGER_SESSION" || return 1
        start_manager || return 1
      fi
      ;;
    none) ;;
    owner_required)
      echo "[campaign-loop] owner action required: campaigns/$NAME/manager-health.json" >&2
      return 1
      ;;
    *) echo "[campaign-loop] unknown manager health action: $action" >&2; return 1 ;;
  esac
}

reconcile_once() {
  local status window_open
  status="$(campaign_status)"
  case "$status" in
    complete|complete_with_skips|stopped_incomplete|escalated|done)
      echo "[campaign-loop] campaign '$NAME' is terminal: $status"
      return 2
      ;;
    running|replan_required)
      start_supervisor || return 1
      # The supervisor still owns deadline shutdown and evidence preservation.
      # Do not resurrect a manager while its terminal-state update is pending.
      window_open="$(campaign_window_open)" || return 1
      if [ "$window_open" = no ]; then
        echo "[campaign-loop] hard deadline reached; supervisor cleanup only"
        return 0
      fi
      reconcile_manager || return 1
      echo "[campaign-loop] healthy status=$status sup=$SUPERVISOR_SESSION mgr=$MANAGER_SESSION"
      ;;
    *)
      echo "[campaign-loop] campaign '$NAME' has unsupported status: $status" >&2
      return 1
      ;;
  esac
}

while true; do
  if reconcile_once; then
    rc=0
  else
    rc=$?
  fi
  if [ "$rc" -eq 2 ]; then
    exit 0
  fi
  if "$ONCE"; then
    exit "$rc"
  fi
  sleep "$INTERVAL"
done
