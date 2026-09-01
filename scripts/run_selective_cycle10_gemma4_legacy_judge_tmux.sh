#!/usr/bin/env bash
# Launch one exact-GPU Track 10J stage with durable logs and runtime provenance.

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="$PROJECT_ROOT/.venv-gemma4-judge/bin/python"
CONFIG_PATH="configs/selective_disengagement_cycle10_gemma4_legacy_judge.yaml"
GPU_MASK="4,5,6,7"
STAGE=""
SESSION=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage)
      STAGE="$2"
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

if [[ "$STAGE" != "j0" && "$STAGE" != "j1" ]]; then
  echo "usage: $0 --stage j0|j1 [--session NAME]" >&2
  exit 2
fi
if [[ -z "$SESSION" ]]; then
  SESSION="c10j_gemma4_${STAGE}"
fi
if [[ ! "$SESSION" =~ ^[A-Za-z0-9_.-]+$ ]]; then
  echo "invalid tmux session name: $SESSION" >&2
  exit 2
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "missing isolated interpreter: $PYTHON_BIN" >&2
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

if [[ "$STAGE" == "j0" ]]; then
  LOG_PATH="$PROJECT_ROOT/logs/cycle_10_gemma4_legacy_judge_j0.log"
  RUNTIME_PATH="$PROJECT_ROOT/outputs/selective_disengagement_cycle10_gemma4_legacy_judge/runtime/j0_job.json"
  WORKER=(
    "$PYTHON_BIN" scripts/prepare_selective_cycle10_gemma4_legacy_judge.py
    --config "$CONFIG_PATH"
    --run-load-gate
  )
else
  LOG_PATH="$PROJECT_ROOT/logs/cycle_10_gemma4_legacy_judge.log"
  RUNTIME_PATH="$PROJECT_ROOT/outputs/selective_disengagement_cycle10_gemma4_legacy_judge/runtime/j1_job.json"
  WORKER=(
    "$PYTHON_BIN" scripts/judge_selective_cycle10_gemma4_legacy_judge.py
    --config "$CONFIG_PATH"
    --resume
  )
fi

COMMAND=(
  env "CUDA_VISIBLE_DEVICES=$GPU_MASK"
  "$PYTHON_BIN" scripts/run_selective_cycle6_job.py
  --session "$SESSION"
  --gpu "$GPU_MASK"
  --log "$LOG_PATH"
  --runtime "$RUNTIME_PATH"
  --
  "${WORKER[@]}"
)
printf -v SHELL_COMMAND '%q ' "${COMMAND[@]}"
tmux new-session -d -s "$SESSION" -c "$PROJECT_ROOT" "$SHELL_COMMAND"
echo "launched stage=$STAGE session=$SESSION gpu=$GPU_MASK log=$LOG_PATH"
tmux display-message -p -t "$SESSION" '#{session_name} #{session_created_string}'
