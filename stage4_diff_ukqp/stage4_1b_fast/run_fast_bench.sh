#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
previous=$(dirname -- "$here")
root=$(dirname -- "$previous")
vendor=/mnt/e/Postgraduate/Codex_documents/2026-11-10/files-pasted-by-the-user-codex/outputs/m2_vcrgp_projection/vendor
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$here:$previous:$root/uk_qp_v2_ff:$root/uk_qp_stage1:$vendor"
export TMPDIR="$here/.tmp" TRITON_CACHE_DIR="$here/.triton" TORCHINDUCTOR_CACHE_DIR="$here/.inductor"
export CUDA_CACHE_PATH="$here/.cuda_cache"
export MPLBACKEND=Agg MPLCONFIGDIR="$here/matplotlib_cache"
cd "$here"
mkdir -p "$TMPDIR"
exec 9>"$here/bench.lock"
flock -n 9
py=/opt/uav-training-20261103/venv/bin/python
if [[ ${1:-} == --profile-only ]]; then
    exec "$py" -B -u profile_original.py
fi
if [[ ! -s env_and_profile.json ]]; then
    "$py" -B -u profile_original.py
fi
if [[ $# == 0 ]]; then
    a_status=0
    "$py" -B -u run_fast_gates.py --track track_a || a_status=$?
    if [[ $a_status != 0 && $a_status != 2 ]]; then
        exit "$a_status"
    fi
    exec "$py" -B -u run_fast_gates.py --track track_b
fi
exec "$py" -B -u run_fast_gates.py "$@"
