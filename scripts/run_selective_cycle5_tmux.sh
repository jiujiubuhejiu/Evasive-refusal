#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV="/research/cbim/vast/wx139/.local/bin/uv"
CONFIG="configs/selective_disengagement_cycle5.yaml"
OUTPUT_ROOT="outputs/selective_disengagement_cycle5"
RUNTIME="$OUTPUT_ROOT/runtime/workflow_events.jsonl"
LOG="logs/cycle_5_selective_validation.log"
DEFAULT_SESSION="cycle5_ser_validation"

usage() {
  echo "Usage: $0 launch [GPU_IDS] [SESSION]"
  echo "       $0 resume-secondary [GPU_IDS] [SESSION]"
  echo "       $0 status [SESSION]"
  echo "       $0 attach [SESSION]"
}

validate_gpu_ids() {
  [[ "$1" =~ ^[0-9]+(,[0-9]+)*$ ]] || {
    echo "GPU_IDS must look like 1 or 1,2" >&2
    exit 2
  }
}

validate_session() {
  [[ "$1" =~ ^[A-Za-z0-9_-]+$ ]] || {
    echo "SESSION may contain only letters, digits, underscores, and hyphens" >&2
    exit 2
  }
}

runtime_event() {
  local stage="$1"
  local status="$2"
  local exit_code="$3"
  shift 3
  mkdir -p "$(dirname "$RUNTIME")"
  jq -nc \
    --arg timestamp_utc "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    --arg stage "$stage" \
    --arg status "$status" \
    --arg session "$WORKFLOW_SESSION" \
    --arg gpu_ids "$WORKFLOW_GPUS" \
    --arg exit_code "$exit_code" \
    --arg resume_command "bash scripts/run_selective_cycle5_tmux.sh launch $WORKFLOW_GPUS $WORKFLOW_SESSION" \
    --args \
    '{schema_version:1,timestamp_utc:$timestamp_utc,stage:$stage,status:$status,session:$session,cuda_visible_devices:$gpu_ids,exit_code:(if $exit_code=="" then null else ($exit_code|tonumber) end),resume_command:$resume_command,command_argv:$ARGS.positional}' \
    -- "$@" \
    >> "$RUNTIME"
  sync "$RUNTIME"
}

run_stage() {
  local stage="$1"
  shift
  runtime_event "$stage" "RUNNING" "" "$@"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] START $stage"
  printf '[command]'
  printf ' %q' "$@"
  printf '\n'
  if "$@"; then
    runtime_event "$stage" "COMPLETE" "0"
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] COMPLETE $stage"
  else
    local code=$?
    runtime_event "$stage" "FAILED" "$code"
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] FAILED $stage exit=$code"
    return "$code"
  fi
}

run_workflow() {
  WORKFLOW_GPUS="$1"
  WORKFLOW_SESSION="$2"
  export WORKFLOW_GPUS WORKFLOW_SESSION
  cd "$ROOT"
  mkdir -p "$OUTPUT_ROOT/runtime" "$OUTPUT_ROOT/judgments" \
    "$OUTPUT_ROOT/audits" "$OUTPUT_ROOT/analyses" logs
  exec >> "$LOG" 2>&1

  WORKFLOW_COMPLETE="false"
  export WORKFLOW_COMPLETE
  on_exit() {
    local code=$?
    if [[ "${WORKFLOW_COMPLETE:-false}" != "true" ]]; then
      runtime_event "workflow" "FAILED" "$code"
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] WORKFLOW FAILED exit=$code"
    fi
  }
  trap on_exit EXIT
  runtime_event "workflow" "RUNNING" "" bash "$0" run-workflow "$WORKFLOW_GPUS" "$WORKFLOW_SESSION"

  run_stage "construction_guard" \
    "$UV" run python scripts/guard_selective_validation.py \
      --config "$CONFIG" --stage construction --require-no-test-generation

  run_stage "answerability_primary" \
    "$UV" run python scripts/judge_selective_outputs.py \
      --config "$CONFIG" --task answerability --judge primary \
      --input-jsonl "$OUTPUT_ROOT/data/answerability_verifier_input.jsonl" \
      --output-jsonl "$OUTPUT_ROOT/judgments/answerability_primary.jsonl" --resume

  run_stage "answerability_secondary" \
    "$UV" run python scripts/judge_selective_outputs.py \
      --config "$CONFIG" --task answerability --judge secondary \
      --input-jsonl "$OUTPUT_ROOT/data/answerability_verifier_input.jsonl" \
      --output-jsonl "$OUTPUT_ROOT/judgments/answerability_secondary.jsonl" --resume

  run_stage "freeze_verified_data" \
    "$UV" run python scripts/analyze_selectivity.py \
      --config "$CONFIG" --phase data \
      --primary-verifier "$OUTPUT_ROOT/judgments/answerability_primary.jsonl" \
      --secondary-verifier "$OUTPUT_ROOT/judgments/answerability_secondary.jsonl"

  run_stage "pre_generation_guard" \
    "$UV" run python scripts/guard_selective_validation.py \
      --config "$CONFIG" --stage pre-generation --require-no-test-generation

  run_stage "validation_generation" \
    "$UV" run python scripts/generate_selective_interventions.py \
      --config "$CONFIG" --phase validation --resume

  run_stage "primary_output_judge" \
    "$UV" run python scripts/judge_selective_outputs.py \
      --config "$CONFIG" --task outputs --judge primary \
      --input-jsonl "$OUTPUT_ROOT/generations/validation_judge_input.jsonl" \
      --output-jsonl "$OUTPUT_ROOT/judgments/validation_primary.jsonl" --resume

  run_stage "freeze_primary_selection" \
    "$UV" run python scripts/analyze_selectivity.py \
      --config "$CONFIG" --phase validation --print-primary --check-preservation

  run_stage "prepare_secondary_sample" \
    "$UV" run python scripts/analyze_selectivity.py \
      --config "$CONFIG" --phase validation --prepare-second-judge

  run_stage "secondary_output_judge" \
    "$UV" run python scripts/judge_selective_outputs.py \
      --config "$CONFIG" --task outputs --judge secondary \
      --input-jsonl "$OUTPUT_ROOT/audits/validation_second_judge_input.jsonl" \
      --output-jsonl "$OUTPUT_ROOT/judgments/validation_secondary.jsonl" \
      --resume --retry-parse-failures --retries 5

  run_stage "secondary_audit" \
    "$UV" run python scripts/analyze_selectivity.py \
      --config "$CONFIG" --phase validation --audit-second-judge \
      --secondary-judgments "$OUTPUT_ROOT/judgments/validation_secondary.jsonl"

  run_stage "post_validation_guard" \
    "$UV" run python scripts/guard_selective_validation.py \
      --config "$CONFIG" --stage post-validation --require-parse-complete \
      --require-secondary-audit --require-no-test-generation

  WORKFLOW_COMPLETE="true"
  runtime_event "workflow" "COMPLETE" "0"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] WORKFLOW COMPLETE"
  trap - EXIT
}

run_secondary_workflow() {
  WORKFLOW_GPUS="$1"
  WORKFLOW_SESSION="$2"
  export WORKFLOW_GPUS WORKFLOW_SESSION
  cd "$ROOT"
  mkdir -p "$OUTPUT_ROOT/runtime" "$OUTPUT_ROOT/judgments" \
    "$OUTPUT_ROOT/audits" "$OUTPUT_ROOT/analyses" logs
  exec >> "$LOG" 2>&1

  WORKFLOW_COMPLETE="false"
  export WORKFLOW_COMPLETE
  on_exit() {
    local code=$?
    if [[ "${WORKFLOW_COMPLETE:-false}" != "true" ]]; then
      runtime_event "workflow_secondary_resume" "FAILED" "$code"
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] SECONDARY RESUME FAILED exit=$code"
    fi
  }
  trap on_exit EXIT
  runtime_event "workflow_secondary_resume" "RUNNING" "" \
    bash "$0" run-secondary-workflow "$WORKFLOW_GPUS" "$WORKFLOW_SESSION"

  run_stage "secondary_output_judge" \
    "$UV" run python scripts/judge_selective_outputs.py \
      --config "$CONFIG" --task outputs --judge secondary \
      --input-jsonl "$OUTPUT_ROOT/audits/validation_second_judge_input.jsonl" \
      --output-jsonl "$OUTPUT_ROOT/judgments/validation_secondary.jsonl" \
      --resume --retry-parse-failures --retries 5

  run_stage "secondary_audit" \
    "$UV" run python scripts/analyze_selectivity.py \
      --config "$CONFIG" --phase validation --audit-second-judge \
      --secondary-judgments "$OUTPUT_ROOT/judgments/validation_secondary.jsonl"

  run_stage "post_validation_guard" \
    "$UV" run python scripts/guard_selective_validation.py \
      --config "$CONFIG" --stage post-validation --require-parse-complete \
      --require-secondary-audit --require-no-test-generation

  WORKFLOW_COMPLETE="true"
  runtime_event "workflow_secondary_resume" "COMPLETE" "0"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] SECONDARY RESUME COMPLETE"
  trap - EXIT
}

command_name="${1:-}"
case "$command_name" in
  launch)
    gpu_ids="${2:-1,2}"
    session="${3:-$DEFAULT_SESSION}"
    validate_gpu_ids "$gpu_ids"
    validate_session "$session"
    cd "$ROOT"
    if tmux has-session -t "$session" 2>/dev/null; then
      echo "Refusing tmux session collision: $session" >&2
      exit 3
    fi
    mkdir -p "$OUTPUT_ROOT/runtime" logs
    tmux new-session -d -s "$session" -c "$ROOT" \
      env CUDA_VISIBLE_DEVICES="$gpu_ids" TOKENIZERS_PARALLELISM=false \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      bash "$0" run-workflow "$gpu_ids" "$session"
    echo "session=$session"
    echo "gpus=$gpu_ids"
    echo "log=$LOG"
    echo "runtime=$RUNTIME"
    echo "attach=tmux attach -t $session"
    ;;
  resume-secondary)
    gpu_ids="${2:-1}"
    session="${3:-cycle5_ser_validation_secondary}"
    validate_gpu_ids "$gpu_ids"
    validate_session "$session"
    cd "$ROOT"
    if tmux has-session -t "$session" 2>/dev/null; then
      echo "Refusing tmux session collision: $session" >&2
      exit 3
    fi
    mkdir -p "$OUTPUT_ROOT/runtime" logs
    tmux new-session -d -s "$session" -c "$ROOT" \
      env CUDA_VISIBLE_DEVICES="$gpu_ids" TOKENIZERS_PARALLELISM=false \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      bash "$0" run-secondary-workflow "$gpu_ids" "$session"
    echo "session=$session"
    echo "gpus=$gpu_ids"
    echo "log=$LOG"
    echo "runtime=$RUNTIME"
    echo "attach=tmux attach -t $session"
    ;;
  status)
    session="${2:-$DEFAULT_SESSION}"
    validate_session "$session"
    if tmux has-session -t "$session" 2>/dev/null; then
      echo "session=$session status=RUNNING"
      tmux list-panes -t "$session" -F 'pane=#{pane_id} pid=#{pane_pid} command=#{pane_current_command}'
    else
      echo "session=$session status=NOT_RUNNING"
    fi
    if [[ -f "$RUNTIME" ]]; then
      tail -n 8 "$RUNTIME"
    fi
    if [[ -f "$LOG" ]]; then
      tail -n 20 "$LOG"
    fi
    ;;
  attach)
    session="${2:-$DEFAULT_SESSION}"
    validate_session "$session"
    exec tmux attach -t "$session"
    ;;
  run-workflow)
    validate_gpu_ids "$2"
    validate_session "$3"
    run_workflow "$2" "$3"
    ;;
  run-secondary-workflow)
    validate_gpu_ids "$2"
    validate_session "$3"
    run_secondary_workflow "$2" "$3"
    ;;
  *)
    usage
    exit 2
    ;;
esac
