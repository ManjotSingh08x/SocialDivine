#!/usr/bin/env bash
# Jetson ablations around the fp16 K=8 solution, one GPU job at a time, no sudo. Start detached:
#   setsid nohup bash ~/socialdivine_manjot2/submission/scripts/queue_ablations.sh >/dev/null 2>&1 </dev/null &
# Waits until no other pipeline job runs (queue_jetson.sh / profile_run.py / harness evaluate.py), then:
#   T60 the 60 tuning frames (runs/devset_tune60, the frames the frozen MIN_INLIERS=40 was tuned on) for every
#       variant already run on the 440 (fp32_k8 bf16_k8 bf16_k12 fp16_k8 fp16_k16) -> runs/profiling_tune60;
#       accuracy_tune60.py then tunes on the 60 and tests on the 440. Every ablation below also runs on the 60.
#   N5  DINOv3 precision: query tokens fp32 vs bf16 vs fp16 (dino_precision.py), then an fp32 preprocess and
#       retrieval recall bf16 vs fp32 on the 440 held-out queries (retrieval_eval.py --ranks, paired per query)
#   N2  matching geometry, accuracy on the 440 held-out frames (each changes ONE setting of fp16_k8):
#       fp16_up100 MATCH_UPSAMPLE=1.0, fp16_up125 MATCH_UPSAMPLE=1.25, fp16_m035 CROP_MARGIN_TILES=0.35,
#       fp16_ls800 MATCH_LONG_SIDE=800
#   N6  fp16_x840: the XoFTR 840 checkpoint
#   N5' fp16_dino32: DINOv3 in fp32 end to end (fp32 index), only if N5 shows a retrieval recall change >= 1 point
#   N8  noise floor: fp16_k8 again on the first 100 held-out frames (compare with the same frames of fp16_k8)
# The accuracy variants land next to fp16_k8 in runs/profiling_accuracy (accuracy_calib.py re-runs after each);
# everything is archived in runs/ablation_results.tgz; the log ends with ABLATIONS_DONE.
#   ONLY="up100 x840 ..." runs a subset of the accuracy variants; SKIP_N5=1 / SKIP_N8=1 skip those steps.
set -uo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
sub="$(cd -- "$here/.." && pwd)"
q="$sub/runs/queue"; mkdir -p "$q"
exec > >(tee -a "$q/ablations.log") 2>&1
export SD_CODE="$sub/code" SD_MAP="${SD_MAP:-$HOME/dataset/small_sat_area}" SD_MODELS="$sub/models" \
       SD_PREPROCESS="$sub/preprocess" PYTHONDONTWRITEBYTECODE=1 PY="${PY:-$HOME/uav_env/bin/python}"
heldout="$sub/runs/devset_heldout"; acc="$sub/runs/profiling_accuracy"; n5="$sub/runs/ablation_n5"
pre32="$sub/runs/preprocess_dino_fp32"; noise="$sub/runs/profiling_noise"
tune="$sub/runs/devset_tune60"; acc60="$sub/runs/profiling_tune60"
X840="${X840:-$HOME/SocialDivine/pipeline/fine_matching/weights/weights_xoftr_840.ckpt}"
B="TOP_K=8,MIN_INLIERS=10,XOFTR_BACKEND=autocast_fp16"
ts() { date +%H:%M; }

echo "[$(ts)] ABLATIONS queued; waiting for other GPU jobs to end"
while pgrep -f "queue_jetson.sh|resume_accuracy.sh|profiling/profile_run.py|harness/evaluate.py" >/dev/null; do sleep 60; done
sleep 30
pgrep -f "queue_jetson.sh|resume_accuracy.sh|profiling/profile_run.py|harness/evaluate.py" >/dev/null \
  && { echo "[$(ts)] !!! another GPU job started, stopping"; exit 1; }
nvpmodel -q 2>/dev/null | grep -q "15W" || { echo "[$(ts)] !!! not in 15 W mode, stopping"; exit 1; }
echo "[$(ts)] ABLATIONS start"

run_t60() {  # name sets [env...]: the 60 tuning frames, then tune-on-60 / test-on-440
  local name="$1" sets="$2"; shift 2
  echo "[$(ts)] tune60 $name start"
  env "$@" PIPEMON_NOROOT=1 VARIANTS="$name:$sets" TORCH_PROFILE_IMAGES=0 \
    bash "$here/profiling/sweep.sh" "$tune" "$acc60" 100000 || echo "!!! tune60 $name failed"
  echo "[$(ts)] tune60 $name end ($(wc -l < "$acc60/runs/$name/candidates.jsonl" 2>/dev/null || echo 0) frames)"
  "$PY" "$here/profiling/accuracy_tune60.py" "$acc" "$acc60" > "$acc/analysis_tune60_last.txt" 2>&1 \
    || echo "!!! tune60 analysis failed, see $acc/analysis_tune60_last.txt"
}

run_acc() {  # name sets [env...]: one accuracy variant on the 440 held-out frames and on the 60 tuning frames
  local name="$1" sets="$2"; shift 2
  run_t60 "$name" "$sets" "$@"
  echo "[$(ts)] variant $name start ($sets $*)"
  env "$@" PIPEMON_NOROOT=1 VARIANTS="$name:$sets" TORCH_PROFILE_IMAGES=0 \
    bash "$here/profiling/sweep.sh" "$heldout" "$acc" 100000 || echo "!!! $name failed"
  cp "$acc/sweep.log" "$acc/sweep_$name.log" 2>/dev/null || true
  echo "[$(ts)] variant $name end ($(wc -l < "$acc/runs/$name/candidates.jsonl" 2>/dev/null || echo 0) frames)"
  "$PY" "$here/profiling/accuracy_calib.py" "$acc" > "$acc/analysis_last.txt" 2>&1 \
    || echo "!!! analysis failed, see $acc/analysis_last.txt"
}
want() { [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $1 "* ]]; }

if [ -z "${SKIP_T60:-}" ]; then
  F="MIN_INLIERS=10"
  for v in "fp32_k8:TOP_K=8,$F" "bf16_k8:TOP_K=8,$F,XOFTR_BACKEND=autocast_bf16" \
           "bf16_k12:TOP_K=12,$F,XOFTR_BACKEND=autocast_bf16" "fp16_k8:TOP_K=8,$F,XOFTR_BACKEND=autocast_fp16" \
           "fp16_k16:TOP_K=16,$F,XOFTR_BACKEND=autocast_fp16"; do
    [ -s "$acc60/runs/${v%%:*}/candidates.jsonl" ] || run_t60 "${v%%:*}" "${v#*:}"
  done
fi

dino32=0
if [ -z "${SKIP_N5:-}" ]; then
  mkdir -p "$n5"
  echo "[$(ts)] N5 DINOv3 precision probe"
  "$PY" "$sub/tools/dino_precision.py" "$heldout" --n 440 --out "$n5/dino_precision.csv" 2>&1 | grep -v Warning | tee "$n5/dino_precision.txt"
  echo "[$(ts)] N5 fp32 preprocess -> $pre32"
  [ -f "$pre32/index.json" ] || SD_DINO_DTYPE=fp32 SD_PREPROCESS="$pre32" "$PY" "$sub/code/preprocess" 2>&1 | grep -v Warning | tail -3
  echo "[$(ts)] N5 retrieval bf16 vs fp32 (440 queries)"
  "$PY" "$sub/tools/retrieval_eval.py" "$heldout" "bf16=$sub/preprocess@bf16" "fp32=$pre32@fp32" --n 440 \
    --out "$n5/retrieval_dtype.csv" --ranks "$n5/retrieval_dtype_ranks.csv" 2>&1 | grep -v Warning | tee "$n5/retrieval_dtype.txt"
  dino32=$("$PY" - "$n5/retrieval_dtype.csv" <<'EOF'
import csv, sys
r = {x["variant"]: x for x in csv.DictReader(open(sys.argv[1]))}
d = max(abs(float(r["fp32"][k]) - float(r["bf16"][k])) for k in ("recall@8", "recall@16", "recall@32"))
print(1 if d >= 0.01 else 0)
EOF
) || dino32=0
  echo "[$(ts)] N5 done (end-to-end fp32 DINOv3 run: $([ "$dino32" = 1 ] && echo yes || echo "no, recall unchanged"))"
fi

want up100 && run_acc fp16_up100 "$B,MATCH_UPSAMPLE=1.0"
want up125 && run_acc fp16_up125 "$B,MATCH_UPSAMPLE=1.25"
want m035  && run_acc fp16_m035  "$B,CROP_MARGIN_TILES=0.35"
want ls800 && run_acc fp16_ls800 "$B,MATCH_LONG_SIDE=800"
if want x840; then
  [ -r "$X840" ] && run_acc fp16_x840 "$B,XOFTR_CKPT=$X840" || echo "!!! no 840 checkpoint at $X840"
fi
if [ "$dino32" = 1 ] && want dino32; then
  run_acc fp16_dino32 "$B" SD_DINO_DTYPE=fp32 SD_PREPROCESS="$pre32"
fi

if [ -z "${SKIP_N8:-}" ]; then
  echo "[$(ts)] N8 noise floor: fp16_k8 repeat on 100 frames"
  PIPEMON_NOROOT=1 VARIANTS="fp16_k8_rep:$B" TORCH_PROFILE_IMAGES=0 \
    bash "$here/profiling/sweep.sh" "$heldout" "$noise" 100 || echo "!!! noise run failed"
fi

tar -czf "$sub/runs/ablation_results.tgz" -C "$sub/runs" \
  --exclude='*/pipemon/*' --exclude='*/viz/*' --exclude='*.png.raw' \
  profiling_accuracy/analysis profiling_accuracy/runs $(cd "$sub/runs" && ls -d profiling_accuracy/analysis_tune60 \
  profiling_tune60/runs ablation_n5 profiling_noise/runs 2>/dev/null) \
  queue/ablations.log 2>/dev/null
echo "[$(ts)] archive -> $sub/runs/ablation_results.tgz"
echo "[$(ts)] ABLATIONS_DONE"
