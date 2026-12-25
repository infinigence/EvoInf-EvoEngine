#!/usr/bin/env bash
# Start the durable campaign reconciliation loop in tmux.
#
#   orchestrate/campaign/loop_start.sh <campaign-name>
set -euo pipefail

export PYTHONNOUSERSITE=1
# Keep an unset override from inheriting an old executable from the tmux server.
export ENGINETAILOR_CODEX_BIN="${ENGINETAILOR_CODEX_BIN:-codex}"
export ENGINETAILOR_HIKER_PYTHON="${ENGINETAILOR_HIKER_PYTHON:-}"

NAME="${1:?usage: loop_start.sh <campaign-name>}"
[[ "$NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && "$NAME" != *..* ]] || {
  echo "invalid campaign name: $NAME" >&2
  exit 1
}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PROFILE_SETTINGS="$(python3 "$REPO/orchestrate/campaign/agent_profile.py" env --role manager)"
eval "$PROFILE_SETTINGS"
[ -f "$REPO/campaigns/$NAME/campaign_state.json" ] || {
  echo "no campaign state: $REPO/campaigns/$NAME/campaign_state.json" >&2
  exit 1
}
SESSION="enginetailor-loop-${NAME//./_}"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "campaign loop already exists: $SESSION"
  exit 0
fi

# tmux servers can outlive the shell that starts this script. Forward the
# campaign-specific launch contract explicitly rather than depending on the
# server's stale global environment.
FORWARD=(
  ENGINETAILOR_MANAGER ENGINETAILOR_MANAGER_MODEL ENGINETAILOR_MANAGER_EFFORT ENGINETAILOR_MANAGER_SERVICE_TIER
  ENGINETAILOR_AGENT_PROFILE ENGINETAILOR_MANAGER_MEMBER ENGINETAILOR_WORKER_MEMBER ENGINETAILOR_AGENT_MEMBER CLAUDE_CONFIG_DIR
  ENGINETAILOR_HMZ_PYTHON ENGINETAILOR_HIKER_PYTHON
  ENGINETAILOR_DEVICE_ACCESS ENGINETAILOR_MEASUREMENT_CONFIG ENGINETAILOR_MEASUREMENT_CONFIG_SHA256
  ENGINETAILOR_CAMPAIGN_WORKER ENGINETAILOR_CAMPAIGN_WORKER_MODEL ENGINETAILOR_CAMPAIGN_WORKER_EFFORT
  ENGINETAILOR_CODEX_BIN ENGINETAILOR_CODEX_FAST ENGINETAILOR_MODEL_DIR ENGINETAILOR_MODEL_REPO ENGINETAILOR_CONDA_ENV ENGINETAILOR_VENV ENGINETAILOR_SHELL_SETUP
  ENGINETAILOR_TMPDIR ENGINETAILOR_PIP_CACHE_DIR ENGINETAILOR_ACCELERATOR_LOCK
  ENGINETAILOR_CAMPAIGN_SUPERVISOR_PYTHON ENGINETAILOR_CAMPAIGN_LOOP_INTERVAL
  ENGINETAILOR_CAMPAIGN_GPUS ENGINETAILOR_GPU_BUSY_MEM_MIB ENGINETAILOR_GPU_BUSY_UTIL_PCT
  ENGINETAILOR_GPU_ALLOCATOR ENGINETAILOR_GPU_RUN ENGINETAILOR_BROKER_SOCKET ENGINETAILOR_BROKER_OWNER
  ENGINETAILOR_REQUIRE_CODEX_GOAL
  ENGINETAILOR_REQUIRE_TRACKED_GOAL
  ENGINETAILOR_PYTHON ENGINETAILOR_REQUIRE_VENDOR_CLOSURE
  ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED ENGINETAILOR_SEMANTIC_BASELINE ENGINETAILOR_SEMANTIC_BASELINE_VARIANT ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT
  ENGINETAILOR_SEMANTIC_REFERENCE ENGINETAILOR_SEMANTIC_RUNTIME ENGINETAILOR_SEMANTIC_SUITE
  ENGINETAILOR_DSPARK_DRAFT_DIR ENGINETAILOR_JEV_WORKLOAD ENGINETAILOR_JEV_ANCHORS ENGINETAILOR_CLAUDE_WORKER_PERMISSION ENGINETAILOR_AGY_WORKER_PERMISSION ENGINETAILOR_AGY_SETTINGS ENGINETAILOR_METAL_KERNELWIKI
  SDKROOT HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
  PYTHONNOUSERSITE CODEX_HOME
  HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy NO_PROXY no_proxy
)
CMD="env"
for key in "${FORWARD[@]}"; do
  # macOS still ships Bash 3.2, which has indirect expansion but not ``[[ -v ]]``.
  if [ "${!key+x}" = x ]; then
    value="${!key}"
    CMD+=" $key=$(printf '%q' "$value")"
  fi
done
CMD+=" bash $(printf '%q' "$REPO/orchestrate/campaign/loop.sh") $(printf '%q' "$NAME")"
tmux new-session -d -s "$SESSION" -x 220 -y 50 -c "$REPO" "$CMD"
echo "started campaign loop: $SESSION"
echo "  manager    : enginetailor-mgr-${NAME//./_} (durable health required)"
echo "  supervisor : enginetailor-sup-${NAME//./_}"
echo "  attach     : tmux attach -t $SESSION"
