#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
bash wsl.sh recover_cost.py ../../outputs/m1m2/replay_left.pt ../../outputs/review_m3/cost_left.npz > recover_left.log 2>&1 &
left=$!
bash wsl.sh recover_cost.py ../../outputs/m1m2/replay_right.pt ../../outputs/review_m3/cost_right.npz > recover_right.log 2>&1 &
right=$!
rc=0
wait "$left" || rc=1
wait "$right" || rc=1
exit "$rc"

