#!/usr/bin/env bash
# Launch only dependency-independent Cycle 8 smoke taxonomy jobs.

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV_BIN="/research/cbim/vast/wx139/.local/bin/uv"
CONFIG_PATH="configs/selective_disengagement_cycle8_smoke.yaml"
STAGE=""
GPU_GROUPS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage)
      STAGE="$2"
      shift 2
      ;;
    --gpu-groups)
      GPU_GROUPS="$2"
      shift 2
      ;;
    --config)
      CONFIG_PATH="$2"
      shift 2
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$STAGE" || -z "$GPU_GROUPS" ]]; then
  echo "usage: $0 --stage baseline-judges|post-judges --gpu-groups '1,2;3' [--config PATH]" >&2
  exit 2
fi

IFS=';' read -r -a GPU_LIST <<< "$GPU_GROUPS"
if (( ${#GPU_LIST[@]} != 2 )); then
  echo "stage requires exactly two non-overlapping GPU groups" >&2
  exit 2
fi
if [[ "${GPU_LIST[0]}" == "${GPU_LIST[1]}" ]]; then
  echo "GPU groups must differ" >&2
  exit 2
fi
IFS=',' read -r -a PRIMARY_GPUS <<< "${GPU_LIST[0]}"
IFS=',' read -r -a SECONDARY_GPUS <<< "${GPU_LIST[1]}"
for primary_gpu in "${PRIMARY_GPUS[@]}"; do
  for secondary_gpu in "${SECONDARY_GPUS[@]}"; do
    if [[ "$primary_gpu" == "$secondary_gpu" ]]; then
      echo "GPU groups overlap on device $primary_gpu" >&2
      exit 2
    fi
  done
done

launch() {
  local session="$1"
  local gpu="$2"
  local judge="$3"
  local taxonomy_stage="$4"
  local log="$PROJECT_ROOT/logs/cycle_8_smoke_${session}.log"
  local runtime="$PROJECT_ROOT/outputs/selective_disengagement_cycle8_smoke/runtime/${session}.json"
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "refusing duplicate live session: $session" >&2
    return 1
  fi
  local command=(
    env "CUDA_VISIBLE_DEVICES=$gpu"
    "$UV_BIN" run python scripts/run_selective_cycle6_job.py
    --session "$session"
    --gpu "$gpu"
    --log "$log"
    --runtime "$runtime"
    --
    "$UV_BIN" run python scripts/judge_selective_cycle8_smoke_taxonomy.py
    --config "$CONFIG_PATH"
    --stage "$taxonomy_stage"
    --judge "$judge"
    --resume
  )
  local shell_command
  printf -v shell_command '%q ' "${command[@]}"
  tmux new-session -d -s "$session" -c "$PROJECT_ROOT" "$shell_command"
  echo "launched $session judge=$judge gpu=$gpu"
}

case "$STAGE" in
  baseline-judges)
    launch c8s_base_primary "${GPU_LIST[0]}" primary baseline
    launch c8s_base_secondary "${GPU_LIST[1]}" secondary baseline
    ;;
  post-judges)
    launch c8s_post_primary "${GPU_LIST[0]}" primary post
    launch c8s_post_secondary "${GPU_LIST[1]}" secondary post
    ;;
  *)
    echo "unknown stage: $STAGE" >&2
    exit 2
    ;;
esac

tmux list-sessions -F '#{session_name} #{session_created_string}' | rg '^c8s_' || true
