#!/bin/bash
# Run a sequence of run_cycle40.py stage invocations on one GPU set; each line of "$@" is one stage.
# Usage: chain.sh <worker_name> "<args1>" "<args2>" ...
set -u
cd "$(dirname "$0")/../.."
name="$1"; shift
log="logs/cycle40_${name}.log"
for a in "$@"; do
  echo "=== $(date -Is) START $a" >> "$log"
  .venv/bin/python scripts/rebuttal/run_cycle40.py $a >> "$log" 2>&1
  rc=$?
  echo "=== $(date -Is) END rc=$rc $a" >> "$log"
done
echo "=== $(date -Is) CHAIN DONE" >> "$log"
