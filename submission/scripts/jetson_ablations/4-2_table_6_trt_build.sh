#!/usr/bin/env bash
# On the Jetson (no sudo), in the mirror made by jetson_sync.sh push, when nothing else uses the GPU:
#   cd <mirror>/submission/scripts/jetson_ablations/jetson_ablations && ./4-2_table_6_trt_build.sh [FRAMES]
# 1. engines OUTSIDE Docker via the solution's get_engine(mode=cache) into submission/trt_models/:
#    PRECISIONS (default "fp32 bf16"; fp32 = reference, bf16 = target; add fp16 to compare)
#    (built once, reused afterwards; the trt sweep preset uses the same cache)
# 2. only with WITH_STARTUP_BUILD=1: one cold bf16 build in mode=startup (into /tmp), as a container start
# 3. trtexec latency of each engine alone at the typical shapes
# 4. 4-2_table_6_backend_compare.py on real pairs: torch fp32 / autocast bf16 / each engine (ms, matches, decisions, position)
# Outputs: submission/runs/trt/{build.log, trtexec_*.log, bench_compare.csv, bench_compare.txt}
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
sub="$(cd -- "$here/../.." && pwd)"
export SD_CODE="$sub/code" SD_MAP="${SD_MAP:-$HOME/dataset/small_sat_area}" SD_MODELS="$sub/models" \
       SD_PREPROCESS="$sub/preprocess" PYTHONDONTWRITEBYTECODE=1
PY="${PY:-$HOME/uav_env/bin/python}"
data="${DATA:-$HOME/sd_test/dev_sc}"
frames="${1:-12}"
onnx="$sub/trt_models/xoftr_static.onnx"
out="$sub/runs/trt"
mkdir -p "$out"
for p in "$onnx" "$SD_CODE/XoFTR" "$SD_MODELS/xoftr" "$SD_PREPROCESS/index.json"; do
  [ -e "$p" ] || { echo "missing $p (run jetson_sync.sh push from the workstation)" >&2; exit 1; }
done
[ "$(nvpmodel -q 2>/dev/null | sed -nE 's/^NV Power Mode: *//p')" = 15W ] || { echo "not in 15 W mode" >&2; exit 1; }
busy="$(ps -eo pid=,comm=,args= | awk '$2 ~ /^(python[0-9.]*|trtexec)$/' | grep -E 'code/run serve|profile_run.py|evaluate.py' || true)"
[ -z "$busy" ] || { echo "the GPU is in use, results would be wrong:" >&2; echo "$busy" >&2; exit 1; }

PRECISIONS="${PRECISIONS:-fp32 bf16}"
declare -A ENG
for p in $PRECISIONS; do
  line="$("$PY" "$here/xoftr_trt.py" engine --onnx "$onnx" --precision "$p" --mode cache --cache-dir "$sub/trt_models" 2>&1 \
          | tee -a "$out/build.log" | grep '^ENGINE')"
  ENG[$p]="$(echo "$line" | awk '{print $3}')"
  echo "[$p] $line"
done
if [ -n "${WITH_STARTUP_BUILD:-}" ]; then
  echo "--- cold start-up build (mode=startup, /tmp), as inside the container:" | tee -a "$out/build.log"
  "$PY" "$here/xoftr_trt.py" engine --onnx "$onnx" --precision bf16 --mode startup 2>&1 | tee -a "$out/build.log" | grep '^ENGINE'
fi
engines=()
for p in $PRECISIONS; do
  /usr/src/tensorrt/bin/trtexec --loadEngine="${ENG[$p]}" --shapes=image0:1x1x448x464,image1:1x1x928x928 \
    --iterations=20 --warmUp=500 > "$out/trtexec_$p.log" 2>&1 || true
  echo "trtexec $p: $(grep -E 'GPU Compute Time: min' "$out/trtexec_$p.log" | sed 's/.*GPU Compute Time: //')" | tee -a "$out/build.log"
  engines+=(--engine "$p=${ENG[$p]}")
done
"$PY" "$here/4-2_table_6_backend_compare.py" "$data" --frames "$frames" --reps 3 --out "$out/bench_compare.csv" \
  "${engines[@]}" 2>&1 \
  | grep --line-buffered -vE "Warning|warn\(|meshgrid" | tee "$out/bench_compare.txt"
echo TRT_DONE
