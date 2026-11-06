#!/usr/bin/env bash
# Benchmarks every encoder, one process per (model, dtype), and logs tegrastats.
# Usage: bash run_all.sh [DINOV2_REPO] [DINOV3_REPO]
#   repos default to local clones ./dinov2 and ./dinov3 if present, else GitHub.
set -u
cd "$(dirname "$0")"

DINOV2_REPO=${1:-$( [ -d dinov2 ] && echo dinov2 || echo facebookresearch/dinov2 )}
DINOV3_REPO=${2:-$( [ -d dinov3 ] && echo dinov3 || echo facebookresearch/dinov3 )}
MODELS="dinov2_s14_reg dinov2_b14_reg dinov2_l14_reg dinov3_s16 dinov3_splus16 dinov3_b16 convnext_t convnext_s convnext_b convnext_l"
DTYPES="fp32 fp16"
STAMP=$(date +%Y%m%d_%H%M%S)
CSV="results_${STAMP}.csv"

echo "== power mode =="
nvpmodel -q 2>/dev/null || echo "nvpmodel not found"
echo "Expecting the 15 W mode; IDs differ by JetPack, check /etc/nvpmodel.conf."

tegrastats --interval 500 --logfile "tegrastats_${STAMP}.log" &
TS_PID=$!
trap 'kill $TS_PID 2>/dev/null' EXIT

for m in $MODELS; do
  for d in $DTYPES; do
    echo "== $m $d =="
    python3 bench_encoders.py --model "$m" --dtype "$d" --csv "$CSV" \
      --dinov2-repo "$DINOV2_REPO" --dinov3-repo "$DINOV3_REPO" \
      || echo "FAILED: $m $d"
  done
done

echo
echo "== summary (median / p90 ms per forward pass) =="
python3 - "$CSV" <<'EOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
print(f"{'model':16} {'dtype':5} {'input':8} {'params_M':>8} {'median_ms':>10} {'p90_ms':>8} {'peak_MB':>8}")
for r in rows:
    print(f"{r['model']:16} {r['dtype']:5} {r['input_hw']:8} {r['params_M']:>8} {r['median_ms']:>10} {r['p90_ms']:>8} {r['peak_mem_MB']:>8}")
EOF
echo "Full results: $CSV   tegrastats log: tegrastats_${STAMP}.log"
