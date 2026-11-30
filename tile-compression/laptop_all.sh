#!/usr/bin/env bash
# Everything on the laptop, in order: extract the input if missing, run the tests, compress
# (codecs and sizes in config.env) and write the laptop-only report. Then ship the stores to the
# Jetson with ship_stores.sh.
#   bash laptop_all.sh            add to the latest run: only the (variant, size, codec) jobs from
#   bash laptop_all.sh --add      config.env that it doesn't have yet run, and are appended to the
#                                 same run (same folder, CSVs and manifest). New codecs are shipped on
#                                 the tiles already sampled. With no earlier run, a new full run.
#   bash laptop_all.sh --clear    delete old results, stores and smoke runs (clean.sh), then a new
#                                 full run of everything in config.env
#   CODECS="lz4 blosc2" bash laptop_all.sh     other codecs (see config.env)
# --add refuses to append if a setting that changes the results differs from the run's (skip
# rule, sample sizes, seed, crop, input); use --clear then.
set -euo pipefail
# The body is one { ...; exit; } block: bash parses it whole before running it, so editing
# this file (or a git pull) while a run is going can't break the run.
{
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT="$HERE/.."
PY="$ROOT/.venv/bin/python"
TIF=${TIF:-"$ROOT/../jetorin/refdata/reference/dahiser/small_sat_area/PNEO3_acq20260114_dela3b31007.tif"}
[ -x "$PY" ] || { echo "ERROR: no repo venv at $PY (see docs/dev_setup.md)" >&2; exit 1; }
case "${1:-}" in
  ""|--add) MODE=add ;;
  --clear) MODE=clear ;;
  *) echo "ERROR: unknown option $1 (use --add or --clear)" >&2; exit 1 ;;
esac

if [ "$MODE" = clear ]; then
  echo "== 1/5 clean (--clear)"
  bash "$HERE/clean.sh"
else
  echo "== 1/5 clean: skipped, adding to the latest run (--clear to start over)"
fi

echo "== 2/5 input"
if [ -f "$HERE/data/pneo_6band.npy" ] && [ -f "$HERE/data/meta.json" ]; then
  echo "have $HERE/data/pneo_6band.npy"
else
  "$PY" -E -s "$HERE/bench/extract_bands.py" "$TIF" "$HERE/data"
fi

echo "== 3/5 tests"
"$PY" -m pytest -q "$HERE/tests"

echo "== 4/5 compress (full scene, SMOKE=0)"
if [ "$MODE" = add ]; then
  SMOKE=0 bash "$HERE/run_laptop.sh" --add
else
  SMOKE=0 bash "$HERE/run_laptop.sh"
fi

echo "== 5/5 laptop report"
"$PY" "$HERE/analysis/analyze.py"
echo
echo "Next, ship the stores:   bash $HERE/ship_stores.sh   (sends only new or changed packs)"
exit
}
