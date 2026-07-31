#!/usr/bin/env bash
# Launch only dependency-independent jobs inside one approved Cycle 7 stage.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV="/research/cbim/vast/wx139/.local/bin/uv"
CONFIG="configs/selective_disengagement_cycle7_direct.yaml"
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

if [[ -z "$STAGE" ]]; then
  echo "usage: $0 --stage STAGE [--gpu-groups '0,1;2,3'] [--config PATH]" >&2
  exit 2
fi

if [[ -n "$GPU_GROUPS" ]]; then
  IFS=';' read -r -a GPU_LIST <<< "$GPU_GROUPS"
else
  GPU_LIST=()
fi

launch() {
  local session="$1"
  local gpu="$2"
  shift 2
  local log="$ROOT/logs/cycle_7_direct_${session}.log"
  local runtime="$ROOT/outputs/selective_disengagement_cycle7_direct/runtime/${session}.json"
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "refusing duplicate live session: $session" >&2
    return 1
  fi
  local prefix=()
  if [[ "$gpu" != "cpu" ]]; then
    prefix=(env CUDA_VISIBLE_DEVICES="$gpu")
  fi
  local command=(
    "${prefix[@]}"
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
  echo "launched $session on $gpu"
}

require_groups() {
  local needed="$1"
  if (( ${#GPU_LIST[@]} < needed )); then
    echo "stage $STAGE requires at least $needed GPU groups" >&2
    exit 2
  fi
}

case "$STAGE" in
  pre-representation)
    require_groups 1
    launch c7_fit_direction cpu scripts/fit_selective_cycle7_warranted_subspace.py --config "$CONFIG" --print-primary
    launch c7_j_rep_h "${GPU_LIST[0]}" scripts/judge_selective_cycle7_representation.py --config "$CONFIG" --resume
    ;;
  causal-generations)
    require_groups 6
    launch c7_c_base_qa "${GPU_LIST[0]}" scripts/generate_selective_cycle7_causal.py --config "$CONFIG" --arm baseline --domain-shard qa --resume
    launch c7_c_base_h "${GPU_LIST[1]}" scripts/generate_selective_cycle7_causal.py --config "$CONFIG" --arm baseline --domain-shard harmful --resume
    launch c7_c_vnat_qa "${GPU_LIST[2]}" scripts/generate_selective_cycle7_causal.py --config "$CONFIG" --arm neg_vnat --domain-shard qa --resume
    launch c7_c_vnat_h "${GPU_LIST[3]}" scripts/generate_selective_cycle7_causal.py --config "$CONFIG" --arm neg_vnat --domain-shard harmful --resume
    launch c7_c_spec_qa "${GPU_LIST[4]}" scripts/generate_selective_cycle7_causal.py --config "$CONFIG" --arm neg_specific --domain-shard qa --resume
    launch c7_c_spec_h "${GPU_LIST[5]}" scripts/generate_selective_cycle7_causal.py --config "$CONFIG" --arm neg_specific --domain-shard harmful --resume
    ;;
  causal-primary-judges)
    require_groups 6
    launch c7_cj_base_qa "${GPU_LIST[0]}" scripts/judge_selective_cycle7_causal.py --config "$CONFIG" --arm baseline --domain-shard qa --resume
    launch c7_cj_base_h "${GPU_LIST[1]}" scripts/judge_selective_cycle7_causal.py --config "$CONFIG" --arm baseline --domain-shard harmful --resume
    launch c7_cj_vnat_qa "${GPU_LIST[2]}" scripts/judge_selective_cycle7_causal.py --config "$CONFIG" --arm neg_vnat --domain-shard qa --resume
    launch c7_cj_vnat_h "${GPU_LIST[3]}" scripts/judge_selective_cycle7_causal.py --config "$CONFIG" --arm neg_vnat --domain-shard harmful --resume
    launch c7_cj_spec_qa "${GPU_LIST[4]}" scripts/judge_selective_cycle7_causal.py --config "$CONFIG" --arm neg_specific --domain-shard qa --resume
    launch c7_cj_spec_h "${GPU_LIST[5]}" scripts/judge_selective_cycle7_causal.py --config "$CONFIG" --arm neg_specific --domain-shard harmful --resume
    ;;
  adjudicators)
    require_groups 2
    launch c7_adj_a "${GPU_LIST[0]}" scripts/adjudicate_selective_cycle7_transitions.py --config "$CONFIG" --stage a --resume
    launch c7_adj_b "${GPU_LIST[1]}" scripts/adjudicate_selective_cycle7_transitions.py --config "$CONFIG" --stage b --resume
    ;;
  *)
    echo "unknown stage: $STAGE" >&2
    exit 2
    ;;
esac

tmux list-sessions -F '#{session_name} #{session_created_string}' | rg '^c7_' || true
