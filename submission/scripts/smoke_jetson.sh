#!/usr/bin/env bash
# Smoke test on the Jetson before long runs (no sudo), in the mirror made by profiling/jetson_sync.sh push:
#   cd ~/socialdivine_manjot/submission/scripts && ./smoke_jetson.sh [IMAGES]
# For each configuration: the real per-image pipeline (profiling/profile_run.py, no pipemon) on a few frames,
# while /proc/meminfo is sampled every 0.5 s. FAIL on: NvMap allocation errors, CUDA out of memory, Python
# tracebacks, non-finite tokens, a requested backend that silently fell back, an image slower than the 24 s
# budget, or less than 1 GB of memory left at any moment. With WITH_DOCKER=1 also the in-container check
# (trt/trt_docker.sh: two engine builds inside the container, ~20 min). Log: submission/runs/smoke/.
set -uo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
sub="$(cd -- "$here/.." && pwd)"
export SD_CODE="$sub/code" SD_MAP="${SD_MAP:-$HOME/dataset/small_sat_area}" SD_MODELS="$sub/models" \
       SD_PREPROCESS="$sub/preprocess" PYTHONDONTWRITEBYTECODE=1 PIPEMON_DISABLE=1
PY="${PY:-$HOME/uav_env/bin/python}"
data="${DATA:-$HOME/sd_test/dev_sc}"
n="${1:-3}"
out="$sub/runs/smoke"
onnx="$sub/trt_models/xoftr_static.onnx"
mkdir -p "$out"
busy="$(ps -eo pid=,comm=,args= | awk '$2 ~ /^(python[0-9.]*|trtexec)$/' | grep -E 'code/run serve|profile_run.py|evaluate.py|xoftr_trt.py|bench_compare.py' || true)"
[ -z "$busy" ] || { echo "the GPU is in use, the smoke test would measure the other job too:" >&2; echo "$busy" >&2; exit 1; }
C="XOFTR_BACKEND=trt,TRT_ENGINE_MODE=cache,TRT_CACHE_DIR=$sub/trt_models,XOFTR_ONNX=$onnx"
CONFIGS="${CONFIGS:-torch_k8:TOP_K=8 bf16_k24:TOP_K=24,XOFTR_BACKEND=autocast_bf16 trt_k32:TOP_K=32,$C}"
[ -n "${WITH_STARTUP_BUILD:-}" ] && CONFIGS="$CONFIGS trt_startup_k8:TOP_K=8,XOFTR_BACKEND=trt,TRT_ENGINE_MODE=startup,XOFTR_ONNX=$onnx"
fails=0
printf "%-16s %-6s %-8s %-9s %-12s %-14s %s\n" config result backend max_s min_avail_MB cma_free_MB problems | tee "$out/summary.txt"
for c in $CONFIGS; do
  name="${c%%:*}"; args=()
  IFS=, read -ra kv <<< "${c#*:}"; for x in "${kv[@]}"; do args+=(--set "$x"); done
  mem="$out/$name.mem"; : > "$mem"
  ( while :; do awk '/MemAvailable/{a=$2} /CmaFree/{c=$2} END{print a, c}' /proc/meminfo >> "$mem"; sleep 0.5; done ) &
  sampler=$!
  "$PY" "$here/profiling/profile_run.py" --dataset "$data" --out "$out/$name" --variant "$name" --limit "$n" \
        --gpu-sampler off "${args[@]}" > "$out/$name.log" 2>&1
  rc=$?
  kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null
  problems=()
  [ "$rc" = 0 ] || problems+=("exit $rc")
  grep -q "NvMapMemAlloc" "$out/$name.log" && problems+=("NvMap alloc errors x$(grep -c NvMapMemAlloc "$out/$name.log")")
  grep -qiE "out of memory|CUDA error|cudaErrorMemoryAllocation" "$out/$name.log" && problems+=("CUDA OOM/error")
  grep -q "Traceback" "$out/$name.log" && problems+=("traceback")
  grep -q "non-finite" "$out/$name.log" && problems+=("non-finite tokens")
  backend="-"; maxs="-"
  if [ -f "$out/$name/run_info.json" ]; then
    read -r backend req <<< "$("$PY" -c "import json;b=json.load(open('$out/$name/run_info.json'))['xoftr_backend'];print(b['used'], b['requested'])")"
    [ "$backend" = "$req" ] || problems+=("asked $req, ran $backend (fallback)")
    maxs="$("$PY" -c "import csv;print(max(float(r['total_s']) for r in csv.DictReader(open('$out/$name/per_image.csv'))))")"
    "$PY" -c "import sys; sys.exit(0 if $maxs <= 24 else 1)" || problems+=("image over 24 s budget")
  fi
  read -r amin cmin <<< "$(awk 'NR==1{a=$1;c=$2} {if($1<a)a=$1; if($2<c)c=$2} END{printf "%d %d", a/1024, c/1024}' "$mem")"
  [ "${amin:-0}" -ge 1024 ] || problems+=("only ${amin} MB available at worst")
  res=PASS; [ ${#problems[@]} -eq 0 ] || { res=FAIL; fails=$((fails + 1)); }
  printf "%-16s %-6s %-8s %-9s %-12s %-14s %s\n" "$name" "$res" "$backend" "$maxs" "$amin" "$cmin" "${problems[*]:-}" | tee -a "$out/summary.txt"
done
if [ -n "${WITH_DOCKER:-}" ]; then
  echo "--- inside the container (trt/trt_docker.sh)" | tee -a "$out/summary.txt"
  if "$here/trt/trt_docker.sh" "${IMAGE:-team0000:dev}" > "$out/docker.log" 2>&1; then
    grep -E "backend used|pair [0-9]" "$out/docker.log" | tee -a "$out/summary.txt"
    grep -qE "backend used: trt" "$out/docker.log" || { echo "FAIL: TensorRT did not come up inside the container" | tee -a "$out/summary.txt"; fails=$((fails + 1)); }
    grep -q "NvMapMemAlloc\|out of memory" "$out/docker.log" && { echo "FAIL: memory errors inside the container" | tee -a "$out/summary.txt"; fails=$((fails + 1)); }
  else
    echo "FAIL: trt_docker.sh exited non-zero (see $out/docker.log)" | tee -a "$out/summary.txt"; fails=$((fails + 1))
  fi
fi
echo "SMOKE $( [ $fails = 0 ] && echo PASS || echo "FAIL ($fails)" ) -> $out/summary.txt"
exit $fails
