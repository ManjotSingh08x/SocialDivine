#!/usr/bin/env bash
# Queue of Jetson tests that must not disturb a running benchmark. Run from a SECOND mirror
# (REMOTE_DIR=socialdivine_mirror2 jetson_ablations/jetson_sync.sh push), no sudo:
#   <mirror>/submission/scripts/jetson_ablations/queue_jetson.sh            # waits, then the timing tests
#   ACCURACY=1 <mirror>/submission/scripts/jetson_ablations/queue_jetson.sh # + the large held-out accuracy run
# 0. waits until the sweep logged in $WAIT_LOG has ended (SWEEP_DONE/FAILED) and no worker process is left
# TIMING (small runs are enough):
#   A. XoFTR per-module breakdown, BREAKDOWN_MODES (default autocast_bf16) -> runs/queue/breakdown.txt
#   B. batching: B = BATCHES (1,2,3,4) for BATCH_BACKENDS (autocast_bf16)  -> runs/queue/batch_check.{txt,csv}
# STEPS="A B C" (default) picks which timing steps run, e.g. STEPS="B C".
#   C. settings timing under pipemon (20 frames): bf16 K=8 with CROP_MARGIN_TILES 0.35 and/or MATCH_UPSAMPLE 1.25
#                                                            -> runs/profiling_settings/
# ACCURACY (hundreds of held-out frames; hours), STEPS=none to skip the timing steps:
#   D. fp32_k8, bf16_k8, bf16_k12, fp16_k8 on runs/devset_heldout (offset dev set minus the 60 tuning frames),
#      MIN_INLIERS calibrated per variant (2-fold)          -> runs/profiling_accuracy/{runs,analysis}
#   E. charts + archive                                      -> runs/accuracy_results.tgz
set -uo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
sub="$(cd -- "$here/../.." && pwd)"
q="$sub/runs/queue"
mkdir -p "$q"
log="$q/queue.log"
exec > >(tee -a "$log") 2>&1
export SD_CODE="$sub/code" SD_MAP="${SD_MAP:-$HOME/dataset/small_sat_area}" SD_MODELS="$sub/models" \
       SD_PREPROCESS="$sub/preprocess" PYTHONDONTWRITEBYTECODE=1 PY="${PY:-$HOME/uav_env/bin/python}"
WAIT_LOG="${WAIT_LOG:-$HOME/socialdivine_mirror/submission/runs/profiling_compile.log}"
busy() { ps -eo pid=,comm=,args= | awk '$2 ~ /^(python[0-9.]*|trtexec)$/' \
         | grep -E 'code/run serve|profile_run.py|evaluate.py|4-2_table_6_backend_compare.py|xoftr_trt.py|4-2_table_6_compile_shapes.py|4-2_table_6_batch_check.py|4-2_text_xoftr_breakdown.py' || true; }
filt() { grep --line-buffered -vE "Warning|warn\(|meshgrid"; }

echo "[$(date +%H:%M)] queue: waiting for $WAIT_LOG to end and the GPU to be free"
until { [ ! -f "$WAIT_LOG" ] || grep -qE "SWEEP_DONE|SWEEP_FAILED" "$WAIT_LOG"; } && [ -z "$(busy)" ]; do sleep 30; done
sleep 20
[ -z "$(busy)" ] || { echo "GPU became busy again, stopping the queue"; busy; exit 1; }
echo "[$(date +%H:%M)] QUEUE_START"

STEPS="${STEPS:-A B C}"
step() { [[ " $STEPS " == *" $1 "* ]]; }
if step A; then
echo "=== A breakdown"
"$PY" -u "$here/4-2_text_xoftr_breakdown.py" "$HOME/sd_test/dev_sc" --frames 6 --reps 4 \
  --modes "${BREAKDOWN_MODES:-autocast_bf16}" 2>&1 | filt | tee "$q/breakdown.txt"
fi
if step B; then
echo "=== B batch_check"
"$PY" -u "$here/4-2_table_6_batch_check.py" "$HOME/sd_test/dev_sc" --frames 8 --k 8 --batches "${BATCHES:-1,2,3,4}" \
  --backends "${BATCH_BACKENDS:-autocast_bf16}" --out "$q/batch_check.csv" 2>&1 | filt | tee "$q/batch_check.txt"
fi
if step C; then
echo "=== C settings timing"
A="XOFTR_BACKEND=autocast_bf16"
PIPEMON_NOROOT=1 VARIANTS="bf16_k8:TOP_K=8,$A bf16m35_k8:TOP_K=8,$A,CROP_MARGIN_TILES=0.35 \
bf16u125_k8:TOP_K=8,$A,MATCH_UPSAMPLE=1.25 bf16m35u125_k8:TOP_K=8,$A,CROP_MARGIN_TILES=0.35,MATCH_UPSAMPLE=1.25" \
  TORCH_PROFILE_IMAGES=0 bash "$here/sweep.sh" "$HOME/sd_test/dev_sc" "$sub/runs/profiling_settings" 20
fi
echo "[$(date +%H:%M)] TIMING_DONE"

if [ -n "${ACCURACY:-}" ]; then
  # D. accuracy + accept-rule calibration: each variant runs ONCE on every held-out frame with a low MIN_INLIERS
  #    (ACC_FLOOR_T); candidates.jsonl logs every candidate, so 4-4_figure_5_threshold_calibration.py replays any MIN_INLIERS >= the
  #    floor exactly, calibrates on one half and scores on the other (2-fold). Analysis re-runs after each
  #    variant, so partial results exist if a later variant fails.
  heldout="$sub/runs/devset_heldout"
  acc="${ACC_OUT:-$sub/runs/profiling_accuracy}"
  [ -s "$heldout/metadata.csv" ] || { echo "missing $heldout/metadata.csv (pushed from the workstation)"; exit 1; }
  echo "=== D accuracy on $(($(wc -l < "$heldout/metadata.csv") - 1)) held-out frames"
  F="MIN_INLIERS=${ACC_FLOOR_T:-10}"
  ACC_VARIANTS="${ACC_VARIANTS:-fp32_k8:TOP_K=8,$F bf16_k8:TOP_K=8,$F,XOFTR_BACKEND=autocast_bf16 \
bf16_k12:TOP_K=12,$F,XOFTR_BACKEND=autocast_bf16 fp16_k8:TOP_K=8,$F,XOFTR_BACKEND=autocast_fp16}"
  for v in $ACC_VARIANTS; do
    echo "[$(date +%H:%M)] D variant ${v%%:*} start"
    PIPEMON_NOROOT=1 VARIANTS="$v" TORCH_PROFILE_IMAGES=0 bash "$here/sweep.sh" "$heldout" "$acc" "${ACC_LIMIT:-100000}" \
      || echo "!!! D variant ${v%%:*} failed"
    cp "$acc/sweep.log" "$acc/sweep_${v%%:*}.log" 2>/dev/null || true
    echo "[$(date +%H:%M)] D variant ${v%%:*} end"
    "$PY" "$here/4-4_figure_5_threshold_calibration.py" "$acc" > "$acc/analysis_last.txt" 2>&1 \
      && echo "[$(date +%H:%M)] analysis updated ($acc/analysis)" || echo "!!! analysis failed, see $acc/analysis_last.txt"
  done
  # E. charts: accuracy/calibration (analysis/) + timing (report/), then one archive to pull and view
  "$PY" "$here/4-2_figure_1_timing_report.py" "$acc" > "$acc/report_last.txt" 2>&1 || echo "!!! timing report failed, see $acc/report_last.txt"
  tar -C "$acc" -czf "$sub/runs/accuracy_results.tgz" analysis report sweep_*.log \
      $(cd "$acc" && ls runs/*/per_image.csv runs/*/run_info.json runs/*/candidates.jsonl 2>/dev/null) 2>/dev/null \
    && echo "[$(date +%H:%M)] ACCURACY_RESULTS $sub/runs/accuracy_results.tgz"
  echo "[$(date +%H:%M)] ACCURACY_DONE"
fi
echo "[$(date +%H:%M)] QUEUE_DONE"
