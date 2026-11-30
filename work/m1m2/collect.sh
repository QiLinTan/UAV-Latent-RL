#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
bash wsl.sh collect.py ../../outputs/m1m2/replay_left.pt --steps 2000 --left > collect_left.log 2>&1 &
left=$!
bash wsl.sh collect.py ../../outputs/m1m2/replay_right.pt --steps 4000 > collect_right.log 2>&1 &
right=$!
rc=0
wait "$left" || rc=1
wait "$right" || rc=1
exit "$rc"

