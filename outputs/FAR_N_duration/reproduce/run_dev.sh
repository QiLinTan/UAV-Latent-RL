#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
bash wsl.sh duration.py ../engineering.json engineering --old ../../FAR_N
bash wsl.sh duration.py ../development dev --workers 8

