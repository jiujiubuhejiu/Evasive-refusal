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

if [[ "$STAGE" != "step1" || -z "$GPU_GROUPS" ]]; then
  echo "usage: $0 --stage step1 --gpu-groups 'GPU0;GPU1;...' [--config PATH]" >&2
  exit 2
fi
IFS=';' read -r -a GPU_LIST <<< "$GPU_GROUPS"
if (( ${#GPU_LIST[@]} < 1 )); then
  echo "step1 requires at least one GPU" >&2
  exit 2
fi

launch() {
  local shard="$1"
  local gpu="$2"
  local nshards="${#GPU_LIST[@]}"
  local session="c12_sp2_s1_${shard}_of_${nshards}"
  local log="$ROOT/logs/cycle_12_routing_shared_prefix_v2_step1_shard_${shard}_of_${nshards}.log"
  local runtime="$ROOT/outputs/selective_disengagement_cycle12_routing_shared_prefix_v2/runtime/step1_shard_${shard}_of_${nshards}.json"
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
    "$PYTHON" scripts/extract_selective_cycle12_path_contributions.py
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
