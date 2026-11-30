#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
archive=/mnt/e/Postgraduate/Codex_documents
base="$archive/2026-11-10/files-pasted-by-the-user-codex/outputs"
project="$archive/2026-11-02/uav-latent-rl-u-tequila-1/work/prepared-check/project"
python=/opt/uav-training-20261103/venv/bin/python
export PYTHONPATH="$base/m2_vcrgp_projection/vendor:$base/m2_vcrgp_projection/source:$base/m2_vcrgp_formal/source:$base/vc_rg_async_td3_r1/source:$base/vc_rg_async_td3/source:$project"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg MPLCONFIGDIR="$here/matplotlib_cache"
cd "$here"
"$python" -B -u run_stage1.py \
    --rv1 /mnt/e/Codex-UAV-Workspace/archives/rv1_240k_transfer/checkpoint_240000.pt \
    --parent "$archive/2026-11-15/rv1_p_long240k/run/checkpoint_240000.pt" \
    --model "$base/m2_vcrgp_formal/E1/model.json" \
    --gate "$base/vc_rg_async_td3_r1/gate_fast/metrics/gate_a.json" "$@"
for argument in "$@"; do
    if [[ "$argument" == --local-only ]]; then
        exec "$python" -B plot_results.py
    fi
done
"$python" -B verify_results.py
exec "$python" -B plot_results.py
