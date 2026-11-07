#!/usr/bin/env bash
# Resume the held-out accuracy run (queue_jetson.sh step D) after an interruption, no sudo:
#   setsid nohup bash ~/socialdivine_manjot2/submission/scripts/resume_accuracy.sh >/dev/null 2>&1 </dev/null &
# 1. RESUME variants: run only the frames missing from runs/<v>/candidates.jsonl, append them to it
#    (per_image.csv / run_info.json of the resumed part are kept as *_rest; the jsonl has every frame's total_s)
# 2. then the remaining variants through queue_jetson.sh (STEPS=none ACCURACY=1), which also re-runs the analysis
#    and writes runs/accuracy_results.tgz
#   RESUME="name:SETS ..."   (default fp32_k8)       REST_VARIANTS="name:SETS ..." (default bf16_k8 bf16_k12 fp16_k8)
set -uo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
sub="$(cd -- "$here/.." && pwd)"
q="$sub/runs/queue"; mkdir -p "$q"
exec > >(tee -a "$q/queue.log") 2>&1
export SD_CODE="$sub/code" SD_MAP="${SD_MAP:-$HOME/dataset/small_sat_area}" SD_MODELS="$sub/models" \
       SD_PREPROCESS="$sub/preprocess" PYTHONDONTWRITEBYTECODE=1 PY="${PY:-$HOME/uav_env/bin/python}"
acc="$sub/runs/profiling_accuracy"; heldout="$sub/runs/devset_heldout"
F="MIN_INLIERS=${ACC_FLOOR_T:-10}"
RESUME="${RESUME:-fp32_k8:TOP_K=8,$F}"
REST_VARIANTS="${REST_VARIANTS:-bf16_k8:TOP_K=8,$F,XOFTR_BACKEND=autocast_bf16 \
bf16_k12:TOP_K=12,$F,XOFTR_BACKEND=autocast_bf16 fp16_k8:TOP_K=8,$F,XOFTR_BACKEND=autocast_fp16}"
echo "[$(date +%H:%M)] RESUME_START"
for v in $RESUME; do
  name="${v%%:*}"; sets="${v#*:}"
  done_f="$acc/runs/$name/candidates.jsonl"
  rest="$sub/runs/devset_heldout_rest_$name"
  mkdir -p "$rest"; ln -sfn "$(readlink -f "$heldout/images")" "$rest/images"
  "$PY" - "$heldout/metadata.csv" "$done_f" "$rest/metadata.csv" <<'EOF'
import csv, json, os, sys
meta, done, out = sys.argv[1:4]
have = {json.loads(l)["filename"] for l in open(done)} if os.path.isfile(done) else set()
rows = list(csv.DictReader(open(meta)))
left = [r for r in rows if r["filename"] not in have]
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(left)
print(f"{len(have)} frames done, {len(left)} to run")
EOF
  n_left=$(($(wc -l < "$rest/metadata.csv") - 1))
  [ "$n_left" -gt 0 ] || { echo "$name complete"; continue; }
  echo "[$(date +%H:%M)] D variant ${name} resume start ($n_left frames)"
  PIPEMON_NOROOT=1 VARIANTS="${name}_rest:$sets" TORCH_PROFILE_IMAGES=0 \
    bash "$here/profiling/sweep.sh" "$rest" "$acc/resume" 100000 || echo "!!! ${name} resume failed"
  r="$acc/resume/runs/${name}_rest"
  if [ -s "$r/candidates.jsonl" ]; then
    cat "$r/candidates.jsonl" >> "$done_f"
    for x in per_image.csv run_info.json; do [ -f "$r/$x" ] && cp "$r/$x" "$acc/runs/$name/${x%.*}_rest.${x##*.}"; done
    # timing tables read per_image.csv: the resumed part's (the first part's per-image timing is in the jsonl)
    [ -f "$r/per_image.csv" ] && cp "$r/per_image.csv" "$acc/runs/$name/per_image.csv"
    [ -f "$r/run_info.json" ] && cp "$r/run_info.json" "$acc/runs/$name/run_info.json"
  fi
  echo "[$(date +%H:%M)] D variant ${name} end (merged: $(wc -l < "$done_f") frames)"
done
# queue_jetson.sh tees into queue.log itself: drop its stdout here or every line is logged twice
STEPS=none ACCURACY=1 ACC_VARIANTS="$REST_VARIANTS" bash "$here/queue_jetson.sh" >/dev/null 2>&1
echo "[$(date +%H:%M)] RESUME_DONE"
