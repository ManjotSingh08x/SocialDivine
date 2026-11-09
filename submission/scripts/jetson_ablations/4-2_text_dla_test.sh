#!/usr/bin/env bash
# On the Jetson (no sudo), when nothing else uses the GPU:   cd .../submission/scripts/jetson_ablations && ./4-2_text_dla_test.sh
# Can XoFTR's convolutions (the ResNet backbone, ~44 % of XoFTR) run on the DLA? Fixed size, since DLA needs static
# shapes: the backbone on a 928x928 crop (and on a 512x456 query), timed with trtexec as
#   GPU fp32 | GPU fp16 | DLA0 fp16 (+ GPU fallback for unsupported layers)
# and the layer placement (how many layers actually run on the DLA). In 15 W mode DLA0 is capped at 614 MHz and
# DLA1 at 115 MHz, so only DLA0 is used. Outputs: submission/runs/trt/dla/
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
sub="$(cd -- "$here/../.." && pwd)"
out="$sub/runs/trt/dla"
mkdir -p "$out"
busy="$(ps -eo pid=,comm=,args= | awk '$2 ~ /^(python[0-9.]*|trtexec)$/' | grep -E 'code/run serve|profile_run.py|evaluate.py|4-2_table_6_backend_compare.py|xoftr_trt.py engine' || true)"
[ -z "$busy" ] || { echo "the GPU is in use:" >&2; echo "$busy" >&2; exit 1; }
TRTEXEC=/usr/src/tensorrt/bin/trtexec
for shp in 928x928 512x456; do
  onnx="$sub/trt_models/xoftr_backbone_$shp.onnx"
  [ -s "$onnx" ] || { echo "missing $onnx (export on the workstation: xoftr_trt.py export-backbone, then push)" >&2; exit 1; }
  for mode in gpu_fp32 gpu_fp16 dla_fp16; do
    flags=(); case $mode in gpu_fp16) flags=(--fp16) ;; dla_fp16) flags=(--fp16 --useDLACore=0 --allowGPUFallback) ;; esac
    log="$out/${shp}_$mode.log"
    t=$(date +%s)
    $TRTEXEC --onnx="$onnx" "${flags[@]}" --iterations=30 --warmUp=500 --avgRuns=10 \
      --saveEngine="$out/${shp}_$mode.engine" --verbose > "$log" 2>&1 || echo "$mode $shp: trtexec failed (see $log)"
    b=$(( $(date +%s) - t ))
    lat="$(grep -E 'GPU Compute Time: min' "$log" | sed 's/.*GPU Compute Time: //' | head -1)"
    ondla="$(grep -ciE 'DLA.*(subgraph|layer)|\[DLA\]|on DLA' "$log" || true)"
    echo "$shp $mode | build+run ${b}s | $lat | DLA mentions $ondla" | tee -a "$out/summary.txt"
  done
done
grep -hiE "layers? (are|is) (running|placed) on|DLA Layers|Total number of layers|fall(ing)? back to GPU" "$out"/*dla_fp16.log | sort -u | head -20 | tee -a "$out/summary.txt"
echo DLA_DONE
