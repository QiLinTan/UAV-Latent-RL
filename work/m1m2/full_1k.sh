#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
bash wsl.sh full_1k.py E0 ../../outputs/m1m2/E0 --jobs 3 > full_1k_E0.log 2>&1 &
left=$!
bash wsl.sh full_1k.py E1 ../../outputs/m1m2/E1 --jobs 3 > full_1k_E1.log 2>&1 &
right=$!
rc=0
wait "$left" || rc=1
wait "$right" || rc=1
exit "$rc"

