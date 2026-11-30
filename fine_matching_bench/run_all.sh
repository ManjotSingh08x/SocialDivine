#!/usr/bin/env bash
# Full comparison on kratos: map variants, then every method x variant (resumable), then the report.
#   ./run_all.sh DATASET_DIR PNEO_TIF RESULTS_DIR [extra bench.py args, e.g. --frames heldout440.txt]
set -euo pipefail
cd "$(dirname "$0")"
DATA=$1 TIF=$2 OUT=$3; shift 3
PY=${PY:-../../.venv/bin/python}
export WANDB_MODE=disabled
[ -f "$OUT/maps/pan.tif" ] || $PY make_maps.py "$TIF" "$OUT/maps"
for map in rgbmean pan nir; do
  for m in xoftr640 xoftr840 minima_xoftr minima_loftr minima_roma ma_eloftr ma_roma sthn uasthn; do
    echo "== $m / $map"
    $PY bench.py "$m" "$DATA" "$OUT/maps/$map.tif" "$OUT/${m}__${map}" --map-name "$map" "$@" 2>"$OUT/${m}__${map}.log" \
      || echo "FAILED $m / $map (see $OUT/${m}__${map}.log)"
  done
done
$PY report.py "$OUT"
