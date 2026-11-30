#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
archive=/mnt/e/Postgraduate/Codex_documents
base="$archive/2026-11-10/files-pasted-by-the-user-codex/outputs"
project="$archive/2026-11-02/uav-latent-rl-u-tequila-1/work/prepared-check/project"
python=/opt/uav-training-20261103/venv/bin/python
export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$here/../uk_qp_v2_ff:$here/../uk_qp_ff_stage1:$here/../uk_qp_stage1:$base/m2_vcrgp_projection/vendor:$base/m2_vcrgp_projection/source:$base/m2_vcrgp_formal/source:$base/vc_rg_async_td3_r1/source:$base/vc_rg_async_td3/source:$project"
export MPLBACKEND=Agg MPLCONFIGDIR="$here/matplotlib_cache"
cd "$here"
args=(
    --rv1 /mnt/e/Codex-UAV-Workspace/archives/rv1_240k_transfer/checkpoint_240000.pt
    --parent "$archive/2026-11-15/rv1_p_long240k/run/checkpoint_240000.pt"
    --model "$base/m2_vcrgp_formal/E1/model.json"
    --gate "$base/vc_rg_async_td3_r1/gate_fast/metrics/gate_a.json"
)
if [[ "${1:-}" == "--diagnose-only" ]]; then
    exec "$python" -B -u diagnose_narrow.py "${args[@]}"
fi
if [[ ! -f narrow_gap_diagnosis.json ]]; then
    "$python" -B -u diagnose_narrow.py "${args[@]}"
fi
"$python" -B -u run_v21.py "${args[@]}"
exec "$python" -B plot_v21.py
