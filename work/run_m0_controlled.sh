#!/usr/bin/env bash
set -eu
base=/mnt/e/Postgraduate/Codex_documents/2026-11-10/files-pasted-by-the-user-codex/outputs
source_repo=/mnt/e/Postgraduate/Codex_documents/2026-11-02/uav-latent-rl-u-tequila-1/work/prepared-check/project
export PYTHONPATH="$base/m2_vcrgp_projection/vendor:$base/m2_vcrgp_projection/source:$base/vc_rg_async_td3/source:$source_repo"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/.."
exec /opt/uav-training-20261103/venv/bin/python -B -u work/run_m0_controlled.py "$@"

