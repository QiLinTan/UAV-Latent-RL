#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_root=$(dirname -- "$here")
base=/opt/uav-training-20261103
archive=/mnt/e/Postgraduate/Codex_documents
middleware_assets="$archive/2026-11-10/files-pasted-by-the-user-codex/outputs"
perception="$(dirname -- "$project_root")/感知/work/msgp_conv7_circ16"
runtime="$base/rv1_project"

export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$here/matplotlib_cache"
export SUITE_D_BASE="$base" SUITE_D_PROJECT="$runtime"
export PYTHONPATH="$runtime:$perception:$perception/t4_benchmark:$perception/t4_benchmark/suite_d:$perception/t5_phase3:$project_root/uk_qp_v2_2_decoupled:$project_root/uk_qp_v2_1:$project_root/uk_qp_v2_ff:$project_root/uk_qp_ff_stage1:$project_root/uk_qp_stage1:$middleware_assets/m2_vcrgp_projection/vendor:$middleware_assets/m2_vcrgp_projection/source:$middleware_assets/m2_vcrgp_formal/source:$middleware_assets/vc_rg_async_td3_r1/source:$middleware_assets/vc_rg_async_td3/source"
cd "$here"
if [[ ${1:-} == --audit ]]; then
    shift
    exec flock -n "$here/audit.lock" "$base/venv/bin/python" -B -u "$here/audit.py" "$@"
fi
if [[ ${1:-} == --prepare-direct ]]; then
    shift
    exec flock -n "$here/direct_import.lock" "$base/venv/bin/python" -B -u "$here/summarize_cross_layer.py" "$@"
fi
exec flock -n "$here/evaluation.lock" "$base/venv/bin/python" -B -u "$here/resume_tier2.py" "$@"
