#!/usr/bin/env bash
# On the Jetson, in the mirror made by jetson_sync.sh push:
#   cd <mirror>/submission/scripts/jetson_ablations/jetson_ablations && sudo ./4-2_figure_2_k_sweep.sh [IMAGES_PER_VARIANT] [PRESET]
#   PRESET base (default): TOP_K 1..16 and three K=8 settings, plus a torch.profiler run -> submission/runs/profiling/
#   PRESET trt:            torch / autocast bf16 / TensorRT-bf16 XoFTR at growing TOP_K (engines from the
#                          cache that ../jetson_ablations/4-2_table_6_trt_build.sh builds)
#                          -> submission/runs/profiling_trt/
# Everything runs from this submission/ folder: code/ (the tracked solution), models/ and preprocess/ (links made
# by jetson_sync.sh), trt_models/ (ONNX + engine cache). Starts sweep.sh in the background (survives SSH drops).
# Root is needed: pipemon's runner checks/sets the 15 W mode and runs its daemon as root (nvmap, CUPTI).
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
sub="$(cd -- "$here/../.." && pwd)"
[ "$(id -u)" = 0 ] || { echo "run it with sudo: sudo ./4-2_figure_2_k_sweep.sh" >&2; exit 1; }
u="${SUDO_USER:-box}"
h="$(getent passwd "$u" | cut -d: -f6)"
export SD_CODE="$sub/code" SD_MAP="${SD_MAP:-$h/dataset/small_sat_area}" SD_MODELS="$sub/models" \
       SD_PREPROCESS="$sub/preprocess" PY="${PY:-$h/uav_env/bin/python}" HOME="$h"
data="${DATA:-$h/sd_test/dev_sc}"
n="${1:-20}"
preset="${2:-base}"
for p in "$SD_CODE/run" "$SD_CODE/XoFTR" "$SD_MODELS/xoftr" "$SD_PREPROCESS/index.json" "$PY"; do
  [ -e "$p" ] || { echo "ERROR: missing $p (run jetson_sync.sh push from the workstation)" >&2; exit 1; }
done
busy="$(ps -eo pid=,comm=,args= | awk '$2 ~ /^(python[0-9.]*|trtexec)$/' | grep -E 'code/run serve|profile_run.py|evaluate.py' || true)"
[ -z "$busy" ] || { echo "ERROR: the GPU is in use, timings would be wrong:" >&2; echo "$busy" >&2; exit 1; }
onnx="$sub/trt_models/xoftr_static.onnx"
case "$preset" in
  base) out="$sub/runs/profiling" ;;
  trt)
    [ -s "$onnx" ] || { echo "ERROR: $onnx missing (push first)" >&2; exit 1; }
    C="XOFTR_BACKEND=trt,TRT_ENGINE_MODE=cache,TRT_CACHE_DIR=$sub/trt_models,XOFTR_ONNX=$onnx"
    S="XOFTR_BACKEND=trt,TRT_ENGINE_MODE=startup,XOFTR_ONNX=$onnx"
    A="XOFTR_BACKEND=autocast_bf16"
    # each backend over TOP_K, so the report shows how many candidates fit in the 24 s budget per backend
    export VARIANTS="torch_k4:TOP_K=4 torch_k8:TOP_K=8 torch_k12:TOP_K=12 \
bf16_k4:TOP_K=4,$A bf16_k8:TOP_K=8,$A bf16_k12:TOP_K=12,$A bf16_k16:TOP_K=16,$A bf16_k24:TOP_K=24,$A \
trt_k4:TOP_K=4,$C trt_k8:TOP_K=8,$C trt_k12:TOP_K=12,$C trt_k16:TOP_K=16,$C trt_k24:TOP_K=24,$C trt_k32:TOP_K=32,$C" TORCH_PROFILE_IMAGES=0
    # start-up build cost (not needed while TensorRT is a measurement only): add  trt_k8_startupbuild:TOP_K=8,$S
    out="$sub/runs/profiling_trt" ;;
  *) echo "unknown preset $preset (base|trt)" >&2; exit 1 ;;
esac
mkdir -p "$sub/runs"
if [ -e "$out" ]; then
  mv "$out" "$out.old_$(date +%Y%m%d_%H%M%S)"
fi
log="$out.log"
echo "preset $preset | code $SD_CODE | map $SD_MAP | data $data | $n images per variant | log $log"
setsid nohup bash "$here/sweep.sh" "$data" "$out" "$n" > "$log" 2>&1 < /dev/null &
echo "started (pid $!). Follow: tail -f $log   (ends with SWEEP_DONE or SWEEP_FAILED)"
