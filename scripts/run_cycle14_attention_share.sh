#!/usr/bin/env bash
set -euo pipefail
cd /common/users/wx139/code/LazyMode
for shard in 0 1 2; do
  gpu=$((shard + 5))
  session="c14_attention_${shard}"
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "Existing live session: $session" >&2
    exit 1
  fi
done
for shard in 0 1 2; do
  gpu=$((shard + 5))
  session="c14_attention_${shard}"
  command=(env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
    .venv/bin/python scripts/run_selective_cycle6_job.py
    --session "$session" --gpu "$gpu"
    --log "logs/cycle_14_attention_share_${shard}.log"
    --runtime "outputs/cycle14_attention_share/runtime_${shard}.json"
    -- .venv/bin/python scripts/measure_cycle14_attention_share.py worker
    --shard "$shard" --num-shards 3)
  printf -v shell_command '%q ' "${command[@]}"
  tmux new-session -d -s "$session" -c "$PWD" "$shell_command"
  echo "Started $session on GPU $gpu"
done
