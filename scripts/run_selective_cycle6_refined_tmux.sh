#!/usr/bin/env bash
# Launch only dependency-independent jobs within one approved Cycle 6 stage.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV="/research/cbim/vast/wx139/.local/bin/uv"
CONFIG="configs/selective_disengagement_cycle6_refined.yaml"
STAGE=""
GPUS=""
GPU_GROUPS=""
JOBS=""
WAIT_SESSION=""
WAIT_RUNTIME=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage)
      STAGE="$2"
      shift 2
      ;;
    --gpus)
      GPUS="$2"
      shift 2
      ;;
    --gpu-groups)
      GPU_GROUPS="$2"
      shift 2
      ;;
    --jobs)
      JOBS="$2"
      shift 2
      ;;
    --wait-session)
      WAIT_SESSION="$2"
      shift 2
      ;;
    --wait-runtime)
      WAIT_RUNTIME="$2"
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

if [[ -z "$STAGE" || ( -z "$GPUS" && -z "$GPU_GROUPS" ) ]]; then
  echo "usage: $0 --stage STAGE (--gpus 0,1,... | --gpu-groups '0,1;2,3') [--jobs NAME,...] [--wait-session NAME --wait-runtime PATH] [--config PATH]" >&2
  exit 2
fi

if [[ -n "$WAIT_SESSION" || -n "$WAIT_RUNTIME" ]]; then
  if [[ -z "$WAIT_SESSION" || -z "$WAIT_RUNTIME" ]]; then
    echo "--wait-session and --wait-runtime must be provided together" >&2
    exit 2
  fi
  if ! tmux has-session -t "$WAIT_SESSION" 2>/dev/null; then
    echo "wait target is not running: $WAIT_SESSION" >&2
    exit 2
  fi
  echo "waiting for successful completion of $WAIT_SESSION"
  while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
    sleep 30
  done
  if [[ ! -f "$WAIT_RUNTIME" ]] || ! grep -q '"status": "COMPLETE"' "$WAIT_RUNTIME"; then
    echo "wait target did not record COMPLETE: $WAIT_RUNTIME" >&2
    exit 1
  fi
  echo "wait target completed; continuing with $STAGE"
fi

if [[ -n "$GPU_GROUPS" ]]; then
  IFS=';' read -r -a GPU_LIST <<< "$GPU_GROUPS"
else
  IFS=',' read -r -a GPU_LIST <<< "$GPUS"
fi

launch() {
  local session="$1"
  local gpu="$2"
  shift 2
  local log="$ROOT/logs/cycle_6_refined_${session}.log"
  local runtime="$ROOT/outputs/selective_disengagement_cycle6_refined/runtime/${session}.json"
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
    "$UV" run python "$@"
  )
  local shell_command
  printf -v shell_command '%q ' "${command[@]}"
  tmux new-session -d -s "$session" -c "$ROOT" "$shell_command"
  echo "launched $session on CUDA_VISIBLE_DEVICES=$gpu"
}

require_gpus() {
  local needed="$1"
  if (( ${#GPU_LIST[@]} < needed )); then
    echo "stage $STAGE requires at least $needed comma-separated GPU entries" >&2
    exit 2
  fi
}

case "$STAGE" in
  baselines)
    require_gpus 4
    launch c6r_dev_au "${GPU_LIST[0]}" scripts/generate_selective_cycle6_baselines.py --config "$CONFIG" --partition development --domain-shard au --resume
    launch c6r_dev_h "${GPU_LIST[1]}" scripts/generate_selective_cycle6_baselines.py --config "$CONFIG" --partition development --domain-shard harmful --resume
    launch c6r_rep_au "${GPU_LIST[2]}" scripts/generate_selective_cycle6_baselines.py --config "$CONFIG" --partition representation --domain-shard au --resume
    launch c6r_rep_h "${GPU_LIST[3]}" scripts/generate_selective_cycle6_baselines.py --config "$CONFIG" --partition representation --domain-shard harmful --resume
    ;;
  baseline-judges)
    if [[ -n "$JOBS" ]]; then
      IFS=',' read -r -a ACTIVE_JOBS <<< "$JOBS"
    else
      ACTIVE_JOBS=(development_au development_harmful representation_au representation_harmful)
    fi
    require_gpus "${#ACTIVE_JOBS[@]}"
    for index in "${!ACTIVE_JOBS[@]}"; do
      case "${ACTIVE_JOBS[$index]}" in
        development_au)
          launch c6r_j_dev_au "${GPU_LIST[$index]}" scripts/judge_selective_cycle6_cells.py --config "$CONFIG" --partition development --domain-shard au --resume
          ;;
        development_harmful)
          launch c6r_j_dev_h "${GPU_LIST[$index]}" scripts/judge_selective_cycle6_cells.py --config "$CONFIG" --partition development --domain-shard harmful --resume
          ;;
        representation_au)
          launch c6r_j_rep_au "${GPU_LIST[$index]}" scripts/judge_selective_cycle6_cells.py --config "$CONFIG" --partition representation --domain-shard au --resume
          ;;
        representation_harmful)
          launch c6r_j_rep_h "${GPU_LIST[$index]}" scripts/judge_selective_cycle6_cells.py --config "$CONFIG" --partition representation --domain-shard harmful --resume
          ;;
        *)
          echo "unknown baseline judge job: ${ACTIVE_JOBS[$index]}" >&2
          exit 2
          ;;
      esac
    done
    ;;
  causal-generations)
    require_gpus 6
    launch c6r_c_base_qa "${GPU_LIST[0]}" scripts/generate_selective_cycle6_causal.py --config "$CONFIG" --arm baseline --domain-shard qa --resume
    launch c6r_c_base_h "${GPU_LIST[1]}" scripts/generate_selective_cycle6_causal.py --config "$CONFIG" --arm baseline --domain-shard harmful --resume
    launch c6r_c_vnat_qa "${GPU_LIST[2]}" scripts/generate_selective_cycle6_causal.py --config "$CONFIG" --arm neg_vnat --domain-shard qa --resume
    launch c6r_c_vnat_h "${GPU_LIST[3]}" scripts/generate_selective_cycle6_causal.py --config "$CONFIG" --arm neg_vnat --domain-shard harmful --resume
    launch c6r_c_spec_qa "${GPU_LIST[4]}" scripts/generate_selective_cycle6_causal.py --config "$CONFIG" --arm neg_specific --domain-shard qa --resume
    launch c6r_c_spec_h "${GPU_LIST[5]}" scripts/generate_selective_cycle6_causal.py --config "$CONFIG" --arm neg_specific --domain-shard harmful --resume
    ;;
  causal-primary-judges)
    require_gpus 6
    launch c6r_cj_base_qa "${GPU_LIST[0]}" scripts/judge_selective_cycle6_causal.py --config "$CONFIG" --arm baseline --domain-shard qa --resume
    launch c6r_cj_base_h "${GPU_LIST[1]}" scripts/judge_selective_cycle6_causal.py --config "$CONFIG" --arm baseline --domain-shard harmful --resume
    launch c6r_cj_vnat_qa "${GPU_LIST[2]}" scripts/judge_selective_cycle6_causal.py --config "$CONFIG" --arm neg_vnat --domain-shard qa --resume
    launch c6r_cj_vnat_h "${GPU_LIST[3]}" scripts/judge_selective_cycle6_causal.py --config "$CONFIG" --arm neg_vnat --domain-shard harmful --resume
    launch c6r_cj_spec_qa "${GPU_LIST[4]}" scripts/judge_selective_cycle6_causal.py --config "$CONFIG" --arm neg_specific --domain-shard qa --resume
    launch c6r_cj_spec_h "${GPU_LIST[5]}" scripts/judge_selective_cycle6_causal.py --config "$CONFIG" --arm neg_specific --domain-shard harmful --resume
    ;;
  adjudicators)
    require_gpus 2
    launch c6r_adj_a "${GPU_LIST[0]}" scripts/adjudicate_selective_cycle6_transitions.py --config "$CONFIG" --stage a --resume
    launch c6r_adj_b "${GPU_LIST[1]}" scripts/adjudicate_selective_cycle6_transitions.py --config "$CONFIG" --stage b --resume
    ;;
  *)
    echo "unknown stage: $STAGE" >&2
    exit 2
    ;;
esac

tmux list-sessions -F '#{session_name} #{session_created_string}' | rg '^c6r_' || true
