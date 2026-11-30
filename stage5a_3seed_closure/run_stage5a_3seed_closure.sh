#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname -- "$here")
base=/opt/uav-training-20261103
old=/mnt/e/Postgraduate/Codex_documents/2026-11-10/files-pasted-by-the-user-codex/outputs
perception="$(dirname -- "$root")/感知/work/msgp_conv7_circ16"
export CUDA_VISIBLE_DEVICES=''
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MPLBACKEND=Agg MPLCONFIGDIR="$here/matplotlib_cache"
export TMPDIR="$here/.tmp" CUDA_CACHE_PATH="$here/.cuda_cache"
export SUITE_D_BASE="$base" SUITE_D_PROJECT="$base/rv1_project"
export PYTHONPATH="$here:$root/stage5a_t5_synergy/diag_t5_240k_zpatch_xy:$root/stage5a_t5_synergy:$root/stage5a_t3_synergy/diag_z_halfspace_patch:$root/stage5a_t3_synergy:$root/stage4_2_td3_wiring:$root/stage3_5_cross_layer_eval:$base/rv1_project:$perception:$perception/t4_benchmark:$perception/t4_benchmark/suite_d:$perception/t5_phase3:$root/stage4_diff_ukqp/stage4_1b_fast:$root/stage4_diff_ukqp:$root/uk_qp_v2_2_decoupled:$root/uk_qp_v2_1:$root/uk_qp_v2_ff:$root/uk_qp_ff_stage1:$root/uk_qp_stage1:$old/m2_vcrgp_projection/vendor:$old/m2_vcrgp_projection/source:$old/m2_vcrgp_formal/source:$old/vc_rg_async_td3_r1/source:$old/vc_rg_async_td3/source"
cd "$here"
mkdir -p "$TMPDIR"
python="$base/venv/bin/python"
exec 8>"$here/closure.lock"
flock -n 8 || { printf '%s\n' 'Closure queue already active' >&2; exit 2; }
brake=0.3885208556164234

cpu() {
  CUDA_VISIBLE_DEVICES='' "$python" -B -u "$@"
}
gpu() {
  CUDA_VISIBLE_DEVICES=0 "$python" -B -u "$@"
}
if ! cpu -c 'import json; from pathlib import Path; p=Path("seed43_backfill/run_status.json"); exit(not(p.is_file() and json.loads(p.read_text())["status"]=="complete"))'; then
  cpu "$here/closure_eval.py"
fi
if ! cpu -c 'import json; from pathlib import Path; p=Path("template_timer_selfcheck.jsonl"); exit(not(p.is_file() and json.loads(p.read_text().splitlines()[-1])["passed"]))'; then
  cpu "$here/timer_selfcheck.py"
fi

arm() {
  gpu "$here/closure_train.py" "$1" "$2" 160000 --brake "$brake"
  cpu "$here/closure_eval.py" --arm "$1" --seed "$2" --gate160
  gpu "$here/closure_train.py" "$1" "$2" 240000 --brake "$brake"
  cpu "$here/closure_eval.py" --arm "$1" --seed "$2"
}

arm T5-Diff-UKQP 44
arm T3-Diff-UKQP 44
cpu "$here/closure_report.py" --seed44-milestone
printf '%s\n' 'Batch 1A complete; starting Batch 1B'
arm T5-Diff-UKQP 45
arm T3-Diff-UKQP 45
arm T3-Blackbox-UKQP 44
arm T3-Blackbox-UKQP 45
cpu "$here/closure_report.py"
