#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
bash wsl.sh report_data.py .. ../..
bash wsl.sh verify_final.py .. ../.. > ../reports/verification.log

