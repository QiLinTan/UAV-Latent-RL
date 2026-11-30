#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname -- "$here")
base=/opt/uav-training-20261103
old=/mnt/e/Postgraduate/Codex_documents/2026-11-10/files-pasted-by-the-user-codex/outputs
perception="$(dirname -- "$root")/感知/work/msgp_conv7_circ16"
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MPLBACKEND=Agg MPLCONFIGDIR="$here/matplotlib_cache"
export TMPDIR="$here/.tmp" CUDA_CACHE_PATH="$here/.cuda_cache"
export PYTHONPATH="$here:$base/rv1_project:$perception:$perception/t4_benchmark:$root/stage4_diff_ukqp/stage4_1b_fast:$root/stage4_diff_ukqp:$root/uk_qp_v2_2_decoupled:$root/uk_qp_v2_1:$root/uk_qp_v2_ff:$root/uk_qp_ff_stage1:$root/uk_qp_stage1:$old/m2_vcrgp_projection/vendor:$old/m2_vcrgp_projection/source:$old/m2_vcrgp_formal/source:$old/vc_rg_async_td3_r1/source:$old/vc_rg_async_td3/source"
cd "$here"
mkdir -p "$TMPDIR"
if [[ ${1:-} == --unit-only ]]; then
    shift
    exec flock -n "$here/smoke.lock" "$base/venv/bin/python" -B -u "$here/wiring_tests.py" "$@"
fi
exec flock -n "$here/smoke.lock" "$base/venv/bin/python" -B -u "$here/run_smoke.py" "$@"
