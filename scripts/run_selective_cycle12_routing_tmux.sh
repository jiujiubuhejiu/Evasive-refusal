#!/usr/bin/env bash
# Launch dependency-safe Cycle 12 GPU shards in detached, resumable tmux jobs.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON=".venv/bin/python"
CONFIG="configs/selective_disengagement_cycle12_routing_causal_v2.yaml"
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
      CONFIG="$2"
      shift 2
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ "$STAGE" != "step1" && "$STAGE" != "localization" && "$STAGE" != "utilization" ]] || [[ -z "$GPU_GROUPS" ]]; then
  echo "usage: $0 --stage step1|localization|utilization --gpu-groups 'GPU0;GPU1;...' [--config PATH]" >&2
  exit 2
fi
IFS=';' read -r -a GPU_LIST <<< "$GPU_GROUPS"
if (( ${#GPU_LIST[@]} < 1 )); then
  echo "$STAGE requires at least one GPU" >&2
  exit 2
fi

launch() {
  local shard="$1"
  local gpu="$2"
  local nshards="${#GPU_LIST[@]}"
  local session
  local log
  local runtime
  local worker
  if [[ "$STAGE" == "step1" ]]; then
    session="c12_dv3_s1_${shard}_of_${nshards}"
    log="$ROOT/logs/cycle_12_routing_dual_view_v3_step1_shard_${shard}_of_${nshards}.log"
    runtime="$ROOT/outputs/selective_disengagement_cycle12_routing_dual_view_v3/runtime/step1_shard_${shard}_of_${nshards}.json"
    worker="scripts/extract_selective_cycle12_path_contributions.py"
  elif [[ "$STAGE" == "localization" ]]; then
    session="c12_dv3_loc_${shard}_of_${nshards}"
    log="$ROOT/logs/cycle_12_routing_dual_view_v3_localization_shard_${shard}_of_${nshards}.log"
    runtime="$ROOT/outputs/selective_disengagement_cycle12_routing_dual_view_v3/runtime/localization_shard_${shard}_of_${nshards}.json"
    worker="scripts/localize_selective_cycle12_layers.py"
  else
    session="c12_dv3_u2_${shard}_of_${nshards}"
    log="$ROOT/logs/cycle_12_routing_dual_view_v3_utilization_shard_${shard}_of_${nshards}.log"
    runtime="$ROOT/outputs/selective_disengagement_cycle12_routing_dual_view_v3/runtime/utilization_shard_${shard}_of_${nshards}.json"
    worker="scripts/measure_selective_cycle12_utilization.py"
  fi
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "refusing duplicate live session: $session" >&2
    return 1
  fi
  local command=(
    env CUDA_VISIBLE_DEVICES="$gpu"
    "$PYTHON" scripts/run_selective_cycle6_job.py
    --session "$session"
    --gpu "$gpu"
    --log "$log"
    --runtime "$runtime"
    --
    "$PYTHON" "$worker"
    --config "$CONFIG"
    --mode shard
    --shard-index "$shard"
    --num-shards "$nshards"
    --device cuda
    --resume
  )
  local shell_command
  printf -v shell_command '%q ' "${command[@]}"
  tmux new-session -d -s "$session" -c "$ROOT" "$shell_command"
  echo "launched $session on physical GPU $gpu"
}

for shard in "${!GPU_LIST[@]}"; do
  launch "$shard" "${GPU_LIST[$shard]}"
done
