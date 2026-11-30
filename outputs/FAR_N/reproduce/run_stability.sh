#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
pids=()
for g in MR2 MR3 MR1; do
  bash wsl.sh stability.py "$g" "../M0-R/$g" ../.. > "../../../work/far_n_$g.log" 2>&1 &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"

