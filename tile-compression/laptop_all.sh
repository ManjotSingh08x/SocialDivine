#!/usr/bin/env bash
# Everything on the laptop, in order: clean old results, extract the input if missing, run the
# tests, compress the full scene (settings in config.env; lz4 only by default) and write the
# laptop-only report. Then ship the stores to the Jetson with ship_stores.sh.
#   bash laptop_all.sh
#   CODECS="lz4 blosc2" bash laptop_all.sh     other codecs (see config.env)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT="$HERE/.."
PY="$ROOT/.venv/bin/python"
TIF=${TIF:-"$ROOT/../jetorin/refdata/reference/dahiser/small_sat_area/PNEO3_acq20260114_dela3b31007.tif"}
[ -x "$PY" ] || { echo "ERROR: no repo venv at $PY (see docs/dev_setup.md)" >&2; exit 1; }

echo "== 1/5 clean"
bash "$HERE/clean.sh"

echo "== 2/5 input"
if [ -f "$HERE/data/pneo_6band.npy" ] && [ -f "$HERE/data/meta.json" ]; then
  echo "have $HERE/data/pneo_6band.npy"
else
  "$PY" -E -s "$HERE/bench/extract_bands.py" "$TIF" "$HERE/data"
fi

echo "== 3/5 tests"
"$PY" -m pytest -q "$HERE/tests"

echo "== 4/5 compress (full scene, SMOKE=0)"
SMOKE=0 bash "$HERE/run_laptop.sh"

echo "== 5/5 laptop report"
"$PY" "$HERE/analysis/analyze.py"
echo
echo "Next, ship the stores:   bash $HERE/ship_stores.sh"
