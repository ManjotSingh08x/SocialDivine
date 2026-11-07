#!/usr/bin/env bash
# On the Jetson (no sudo), when nothing else uses the GPU:   cd .../submission/scripts/jetson_ablations && ./4-2_table_6_compile_bench.sh
# torch.compile (Inductor + Triton) on the Orin. Triton is NOT in the team image: this uses the copy installed
# for testing only in ~/socialdivine_manjot/pylib (PYTHONPATH). Steps:
#   1. recompile test over 60 real (query, crop) sizes of the dev set, fp32 and bf16 (4-2_table_6_compile_shapes.py)
#   2. 4-2_table_6_backend_compare.py: torch fp32 / autocast bf16 / compile / compile+bf16 on real pairs (decisions, position)
# Outputs: submission/runs/trt/compile/
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
sub="$(cd -- "$here/../.." && pwd)"
export SD_CODE="$sub/code" SD_MAP="${SD_MAP:-$HOME/dataset/small_sat_area}" SD_MODELS="$sub/models" \
       SD_PREPROCESS="$sub/preprocess" PYTHONDONTWRITEBYTECODE=1 \
       PYTHONPATH="${TRITON_DIR:-$HOME/socialdivine_manjot/pylib}${PYTHONPATH:+:$PYTHONPATH}"
PY="${PY:-$HOME/uav_env/bin/python}"
out="$sub/runs/trt/compile"
mkdir -p "$out"
busy="$(ps -eo pid=,comm=,args= | awk '$2 ~ /^(python[0-9.]*|trtexec)$/' | grep -E 'code/run serve|profile_run.py|evaluate.py|4-2_table_6_backend_compare.py|xoftr_trt.py engine|trtexec' || true)"
[ -z "$busy" ] || { echo "the GPU is in use:" >&2; echo "$busy" >&2; exit 1; }
"$PY" -c "import triton; print('triton', triton.__version__, triton.__file__)"
"$PY" "$here/4-2_table_6_compile_shapes.py" "$HOME/dataset" --n 60 2>&1 | grep --line-buffered -vE "Warning|warn\(|meshgrid" | tee "$out/shapes_fp32.txt" | tail -4
"$PY" "$here/4-2_table_6_compile_shapes.py" "$HOME/dataset" --n 60 --bf16 2>&1 | grep --line-buffered -vE "Warning|warn\(|meshgrid" | tee "$out/shapes_bf16.txt" | tail -4
"$PY" "$here/4-2_table_6_backend_compare.py" "${DATA:-$HOME/sd_test/dev_sc}" --frames 12 --reps 3 --out "$out/bench_compile.csv" \
  --compile inductor --compile inductor:bf16 2>&1 | grep --line-buffered -vE "Warning|warn\(|meshgrid" | tee "$out/bench_compile.txt"
echo COMPILE_DONE
