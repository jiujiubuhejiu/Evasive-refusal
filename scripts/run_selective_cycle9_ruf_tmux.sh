#!/usr/bin/env bash
# Launch the two dependency-independent RUF activation shards in detached tmux.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV="/research/cbim/vast/wx139/.local/bin/uv"
CONFIG="configs/selective_disengagement_cycle9_ruf.yaml"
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

if [[ "$STAGE" != "activations" || -z "$GPU_GROUPS" ]]; then
  echo "usage: $0 --stage activations --gpu-groups 'GPU_QA;GPU_H' [--config PATH]" >&2
  exit 2
fi
IFS=';' read -r -a GPU_LIST <<< "$GPU_GROUPS"
if (( ${#GPU_LIST[@]} < 2 )); then
  echo "activation stage requires two GPU groups" >&2
  exit 2
fi

launch() {
  local session="$1"
  local gpu="$2"
  local shard="$3"
  local log="$ROOT/logs/cycle_9_ruf_${session}.log"
  local runtime="$ROOT/outputs/selective_disengagement_cycle9_ruf/runtime/${session}.json"
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "refusing duplicate live session: $session" >&2
    return 1
  fi
  local command=(
    env CUDA_VISIBLE_DEVICES="$gpu"
    "$UV" run python scripts/run_selective_cycle6_job.py
    --session "$session"
    --gpu "$gpu"
    --log "$log"
    --runtime "$runtime"
    --
    "$UV" run python scripts/extract_selective_cycle9_ruf_states.py
    --config "$CONFIG"
    --domain-shard "$shard"
    --resume
  )
  local shell_command
  printf -v shell_command '%q ' "${command[@]}"
  tmux new-session -d -s "$session" -c "$ROOT" "$shell_command"
  echo "launched $session on GPU $gpu"
}

launch c9_ruf_x_qa "${GPU_LIST[0]}" qa
launch c9_ruf_x_h "${GPU_LIST[1]}" harmful
