#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
bash wsl.sh audit.py ../../outputs/m1m2/m2_geometry.json > m2_audit.log 2>&1 &
audit=$!
bash wsl.sh parent_eval.py ../../outputs/m1m2/parent_challenges.json > parent_eval.log 2>&1 &
parent=$!
bash paired.sh 5000 E0 E1 &
training=$!
rc=0
wait "$audit" || rc=1
wait "$parent" || rc=1
wait "$training" || rc=1
exit "$rc"

