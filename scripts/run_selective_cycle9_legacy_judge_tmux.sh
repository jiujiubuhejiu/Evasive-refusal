#!/usr/bin/env bash
# Launch the isolated Cycle 9 Mistral legacy-label replication.

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV_BIN="/research/cbim/vast/wx139/.local/bin/uv"
CONFIG_PATH="configs/selective_disengagement_cycle9_legacy_judge.yaml"
GPU=""
SESSION="c9_legacy_mistral"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)
      GPU="$2"
      shift 2
      ;;
    --config)
      CONFIG_PATH="$2"
      shift 2
      ;;
    --session)
      SESSION="$2"
      shift 2
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$GPU" ]]; then
  echo "usage: $0 --gpu DEVICE[,DEVICE] [--config PATH] [--session NAME]" >&2
  exit 2
fi
if [[ ! "$GPU" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  echo "invalid GPU list: $GPU" >&2
  exit 2
fi
if [[ ! "$SESSION" =~ ^[A-Za-z0-9_.-]+$ ]]; then
  echo "invalid tmux session name: $SESSION" >&2
  exit 2
fi
if [[ ! -f "$PROJECT_ROOT/$CONFIG_PATH" ]]; then
  echo "missing config: $CONFIG_PATH" >&2
  exit 2
fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "refusing duplicate live session: $SESSION" >&2
  exit 1
fi

LOG_PATH="$PROJECT_ROOT/logs/cycle_9_legacy_judge.log"
RUNTIME_PATH="$PROJECT_ROOT/outputs/selective_disengagement_cycle9_legacy_judge/runtime/mistral_legacy_judge.json"
COMMAND=(
  env "CUDA_VISIBLE_DEVICES=$GPU"
  "$UV_BIN" run python scripts/run_selective_cycle6_job.py
  --session "$SESSION"
  --gpu "$GPU"
  --log "$LOG_PATH"
  --runtime "$RUNTIME_PATH"
  --
  "$UV_BIN" run python scripts/judge_selective_cycle9_legacy_judge.py
  --config "$CONFIG_PATH"
  --resume
)
printf -v SHELL_COMMAND '%q ' "${COMMAND[@]}"
tmux new-session -d -s "$SESSION" -c "$PROJECT_ROOT" "$SHELL_COMMAND"
echo "launched session=$SESSION gpu=$GPU log=$LOG_PATH"
tmux list-sessions -F '#{session_name} #{session_created_string}' | grep -E "^$SESSION " || true
