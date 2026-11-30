#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
budget="$1"
shift
pids=()
for group in "$@"; do
  bash wsl.sh train.py "../../outputs/m1m2/$group" "$group" --replay-dir ../../outputs/m1m2 --until "$budget" --jobs 3 > "train_${group}_${budget}.log" 2>&1 &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do
  wait "$pid" || rc=1
done
exit "$rc"

