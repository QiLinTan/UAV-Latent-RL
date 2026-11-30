#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname -- "$here")
base=/opt/uav-training-20261103
old=/mnt/e/Postgraduate/Codex_documents/2026-11-10/files-pasted-by-the-user-codex/outputs
perception="$(dirname -- "$root")/感知/work/msgp_conv7_circ16"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$here/matplotlib_cache" TMPDIR="$here/.tmp"
export SUITE_D_BASE="$base" SUITE_D_PROJECT="$base/rv1_project"
export PYTHONPATH="$here:$base/rv1_project:$perception:$perception/t4_benchmark:$perception/t4_benchmark/suite_d:$perception/t5_phase3:$root/stage3_5_cross_layer_eval:$root/uk_qp_v2_2_decoupled:$root/uk_qp_v2_1:$root/uk_qp_v2_ff:$root/uk_qp_ff_stage1:$root/uk_qp_stage1:$old/m2_vcrgp_projection/vendor:$old/m2_vcrgp_projection/source:$old/m2_vcrgp_formal/source:$old/vc_rg_async_td3_r1/source:$old/vc_rg_async_td3/source"
cd "$here"
mkdir -p "$TMPDIR"
exec 9>"$here/bench.lock"
flock -n 9
if [[ ${1:-} != --gates-only || ! -s real_frames_1000.npz ]]; then
    CUDA_VISIBLE_DEVICES="" "$base/venv/bin/python" -B -u "$here/collect_frames.py"
fi
if [[ ${1:-} == --collect-only ]]; then
    exit
fi
if [[ ${1:-} == --gates-only ]]; then
    shift
fi
CUDA_VISIBLE_DEVICES=0 exec "$base/venv/bin/python" -B -u "$here/run_bench_gates.py" "$@"
