#!/usr/bin/env bash
set -eu
base=/mnt/e/Postgraduate/Codex_documents/2026-11-10/files-pasted-by-the-user-codex/outputs
repo=/mnt/e/Postgraduate/Codex_documents/2026-11-02/uav-latent-rl-u-tequila-1/work/prepared-check/project
export PYTHONPATH="$base/m2_vcrgp_projection/vendor:$base/m2_vcrgp_projection/source:$base/vc_rg_async_td3/source:$repo"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$(dirname "$0")"
exec /opt/uav-training-20261103/venv/bin/python -B -u "$@"

