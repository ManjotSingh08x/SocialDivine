#!/usr/bin/env bash
# Laptop entry point: compress the whole map at every tile size and write the sampled tile
# stores for the Jetson. Uses the repo's .venv (see docs/dev_setup.md).
#   bash run_laptop.sh            full run (settings in config.env)
#   SMOKE=1 bash run_laptop.sh    a 2000 x 2000 px window, a minute or two
# Results: results/<host>_<stamp>/ (compress_summary.csv, tiles_*.csv.gz, bench_meta.json, run.log).
# Then copy the stores to the Jetson with ship_stores.sh.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=config.env
source "$HERE/config.env"
PY="$HERE/../.venv/bin/python"
[ -x "$PY" ] || { echo "ERROR: no repo venv at $PY (see docs/dev_setup.md)" >&2; exit 1; }
[ -f "$HERE/$INPUT" ] || { echo "ERROR: no $HERE/$INPUT; run bench/extract_bands.py first (README.md)" >&2; exit 1; }

STAMP=$(date +%Y%m%d_%H%M%S)
RUN_DIR="$HERE/results/$(uname -n)_$STAMP"
mkdir -p "$RUN_DIR"
ln -sfn "$RUN_DIR" "$HERE/results/latest"
git_sha=$(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || echo unknown)
git -C "$HERE" diff --quiet HEAD -- . 2>/dev/null || git_sha="$git_sha-dirty"

crop_args=()
[ -n "$CROP" ] && read -ra c <<< "$CROP" && crop_args=(--crop "${c[@]}")
# shellcheck disable=SC2086  # word-split the lists on purpose
GIT_SHA="$git_sha" "$PY" -E -s "$HERE/bench/compress_bench.py" \
  --input "$HERE/$INPUT" --out "$RUN_DIR" --stores "$HERE/$STORES" \
  --variants $VARIANTS --tile-m $TILE_M --codecs $CODECS --skip-zero-frac "$SKIP_ZERO_FRAC" \
  --ship-max-tiles "$SHIP_MAX_TILES" --ship-max-raw-mb "$SHIP_MAX_RAW_MB" --ship-min-tiles "$SHIP_MIN_TILES" \
  --seed "$SEED" --warmup "$WARMUP" "${crop_args[@]}" 2>&1 | tee "$RUN_DIR/run.log"
echo "Results: $RUN_DIR"
echo "Stores:  $HERE/$STORES ($(du -sh "$HERE/$STORES" | cut -f1)); next: $( [ "$SMOKE" = 1 ] && echo "SMOKE=1 ")bash ship_stores.sh"
