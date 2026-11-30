#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname -- "$here")
base=/opt/uav-training-20261103
old=/mnt/e/Postgraduate/Codex_documents/2026-11-10/files-pasted-by-the-user-codex/outputs
perception="$(dirname -- "$root")/感知/work/msgp_conv7_circ16"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MPLBACKEND=Agg MPLCONFIGDIR="$here/matplotlib_cache"
export TMPDIR="$here/.tmp" CUDA_CACHE_PATH="$here/.cuda_cache"
export SUITE_D_BASE="$base" SUITE_D_PROJECT="$base/rv1_project"
export PYTHONPATH="$here:$root/stage4_2_td3_wiring:$root/stage3_5_cross_layer_eval:$base/rv1_project:$perception:$perception/t4_benchmark:$perception/t4_benchmark/suite_d:$perception/t5_phase3:$root/stage4_diff_ukqp/stage4_1b_fast:$root/stage4_diff_ukqp:$root/uk_qp_v2_2_decoupled:$root/uk_qp_v2_1:$root/uk_qp_v2_ff:$root/uk_qp_ff_stage1:$root/uk_qp_stage1:$old/m2_vcrgp_projection/vendor:$old/m2_vcrgp_projection/source:$old/m2_vcrgp_formal/source:$old/vc_rg_async_td3_r1/source:$old/vc_rg_async_td3/source"
cd "$here"
mkdir -p "$TMPDIR"
mode=${1:-all}
lock=tier1
if [[ "$mode" == preflight ]]; then lock=archive_preflight; fi
exec 8>"$here/$lock.lock"
flock -n 8 || { printf '%s\n' 'Stage 5A runner already holds its lock' >&2; exit 2; }
python="$base/venv/bin/python"
case "$mode" in
    all)
        CUDA_VISIBLE_DEVICES=0 "$python" -B -u "$here/train_stage5a.py"
        CUDA_VISIBLE_DEVICES='' "$python" -B -u "$here/eval_stage5a.py"
        ;;
    resume-blackbox)
        CUDA_VISIBLE_DEVICES='' "$python" -B -u "$here/retry_probe.py"
        CUDA_VISIBLE_DEVICES=0 "$python" -B -u "$here/train_stage5a.py" --resume-blackbox
        CUDA_VISIBLE_DEVICES='' "$python" -B -u "$here/eval_stage5a.py"
        ;;
    eval)
        CUDA_VISIBLE_DEVICES='' "$python" -B -u "$here/eval_stage5a.py"
        ;;
    preflight)
        CUDA_VISIBLE_DEVICES='' "$python" -B -u "$here/eval_stage5a.py" --preflight
        ;;
    repair-probe)
        CUDA_VISIBLE_DEVICES='' "$python" -B -u "$here/fallback_probe.py"
        ;;
    restore-probe)
        CUDA_VISIBLE_DEVICES='' "$python" -B -u "$here/restore_probe.py" "${@:2}"
        ;;
    timing-probe)
        CUDA_VISIBLE_DEVICES='' "$python" -B -u "$here/timeout_probe.py"
        ;;
    *) printf '%s\n' 'Expected all, resume-blackbox, eval, preflight, repair-probe, restore-probe, or timing-probe' >&2; exit 2 ;;
esac
