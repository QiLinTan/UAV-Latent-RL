#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
arm="$1"
bash wsl.sh train.py "../../outputs/review_m3/$arm" E0 --arm "$arm" --cost-dir ../../outputs/review_m3 \
  --replay-dir ../../outputs/m1m2 --until 5000 --jobs 3 > "m3_$arm.log" 2>&1

