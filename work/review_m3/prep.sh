#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
bash ../m1m2/wsl.sh review.py ../../outputs/m1m2 ../../outputs/review_m3/review --workers 5 > review.log 2>&1 &
review=$!
bash recover_cost.sh &
costs=$!
rc=0
wait "$review" || rc=1
wait "$costs" || rc=1
exit "$rc"

