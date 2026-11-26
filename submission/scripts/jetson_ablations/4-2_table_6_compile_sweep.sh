#!/usr/bin/env bash
# On the Jetson, NO sudo:   cd <mirror>/submission/scripts/jetson_ablations && ./4-2_table_6_compile_sweep.sh [IMAGES]
# Full pipeline under pipemon (unprivileged: GPU load, VDD_IN power, RAM, CPU; no nvmap) with torch.compile:
#   torch_k8      shipped PyTorch fp32 (baseline)
#   bf16_k8       XoFTR autocast bf16
#   compile_k8    XoFTR torch.compile (Inductor, dynamic shapes) fp32
#   cbf16_k*      XoFTR torch.compile + bf16, TOP_K 4 / 8 / 12 / 16 / 24
#   cbf16dino_k*  the same + DINOv3 torch.compile, TOP_K 8 / 16
# Triton is NOT in the team image: it must come from TRITON_DIR (test only; not packaged). Each run starts with an
# empty compile cache, like a container start, so its start-up includes the full compile.
# Results: submission/runs/profiling_compile/ (log: runs/profiling_compile.log). Then on the workstation:
#   jetson_sync.sh pull && 4-2_figure_1_timing_report.py refdata/profiling/jetson_compile
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
sub="$(cd -- "$here/../.." && pwd)"
export SD_CODE="$sub/code" SD_MAP="${SD_MAP:-$HOME/dataset/small_sat_area}" SD_MODELS="$sub/models" \
       SD_PREPROCESS="$sub/preprocess" PY="${PY:-$HOME/uav_env/bin/python}" PIPEMON_NOROOT=1 SD_FRESH_COMPILE_CACHE=1 \
       PYTHONPATH="${TRITON_DIR:-$sub/../pylib}${PYTHONPATH:+:$PYTHONPATH}"
data="${DATA:-$HOME/sd_test/dev_sc}"
n="${1:-20}"
"$PY" -c "import triton" 2>/dev/null || { printf '%b\n' "EXCLUDED: torch.compile (Inductor) needs triton 3.4.0 (matching torch 2.8), which is not packaged: PyPI has no aarch64 build and it is not in the team image or ~/uav_env. Set TRITON_DIR to a folder with it to run this test. The report\x27s Table 6 compile rows come from the 7 Nov Orin run."; exit 0; }
busy="$(ps -eo pid=,comm=,args= | awk '$2 ~ /^(python[0-9.]*|trtexec)$/' | grep -E 'code/run serve|profile_run.py|evaluate.py|4-2_table_6_backend_compare.py|xoftr_trt.py|trtexec|4-2_table_6_compile_shapes.py' || true)"
[ -z "$busy" ] || { echo "ERROR: the GPU is in use:" >&2; echo "$busy" >&2; exit 1; }
C="XOFTR_BACKEND=compile_bf16"
export VARIANTS="torch_k8:TOP_K=8 bf16_k8:TOP_K=8,XOFTR_BACKEND=autocast_bf16 compile_k8:TOP_K=8,XOFTR_BACKEND=compile \
cbf16_k4:TOP_K=4,$C cbf16_k8:TOP_K=8,$C cbf16_k12:TOP_K=12,$C cbf16_k16:TOP_K=16,$C cbf16_k24:TOP_K=24,$C \
cbf16dino_k8:TOP_K=8,$C,DINO_COMPILE=true cbf16dino_k16:TOP_K=16,$C,DINO_COMPILE=true" TORCH_PROFILE_IMAGES=0
out="$sub/runs/profiling_compile"
mkdir -p "$sub/runs"
[ -e "$out" ] && mv "$out" "$out.old_$(date +%Y%m%d_%H%M%S)"
log="$out.log"
echo "compile sweep | code $SD_CODE | data $data | $n images per variant | log $log"
setsid nohup bash "$here/sweep.sh" "$data" "$out" "$n" > "$log" 2>&1 < /dev/null &
echo "started (pid $!). Follow: tail -f $log   (ends with SWEEP_DONE or SWEEP_FAILED)"
