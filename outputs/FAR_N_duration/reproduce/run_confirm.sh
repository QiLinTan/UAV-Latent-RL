#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
bash wsl.sh analysis.py .. lock
bash wsl.sh duration.py ../confirmation confirm --locked ../locked.json --workers 8
bash wsl.sh analysis.py .. report
bash wsl.sh plots.py ..
bash wsl.sh verify.py .. ../../FAR_N
bash wsl.sh report.py ..
