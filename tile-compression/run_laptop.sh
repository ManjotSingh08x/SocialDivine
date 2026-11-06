#!/usr/bin/env bash
# Laptop entry point: compress the whole map at every tile size and write the sampled tile
# stores for the Jetson. Uses the repo's .venv (see docs/dev_setup.md).
#   bash run_laptop.sh            a new run (settings in config.env); replaces data/stores
#   bash run_laptop.sh --add      add to the newest run made for these stores: only the (variant,
#                                 size, codec) jobs it doesn't have yet run, and their results are
#                                 appended to that run's files and manifest (no new run folder).
#                                 Starts a new run if there is none to add to.
#   SMOKE=1 bash run_laptop.sh    a 2000 x 2000 px window, a minute or two
# Results: results/<host>_<stamp>/ (compress_summary.csv, tiles_*.csv.gz, bench_meta.json, run.log).
# Then copy the stores to the Jetson with ship_stores.sh.
set -euo pipefail
# The body is one { ...; exit; } block: bash parses it whole before running it, so editing
# this file (or a git pull) while a run is going can't break the run.
{
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=config.env
source "$HERE/config.env"
PY="$HERE/../.venv/bin/python"
[ -x "$PY" ] || { echo "ERROR: no repo venv at $PY (see docs/dev_setup.md)" >&2; exit 1; }
[ -f "$HERE/$INPUT" ] || { echo "ERROR: no $HERE/$INPUT; run bench/extract_bands.py first (README.md)" >&2; exit 1; }
case "${1:-}" in
  "") ADD=0 ;;
  --add) ADD=1 ;;
  *) echo "ERROR: unknown option $1 (use --add, or nothing)" >&2; exit 1 ;;
esac

# newest run in results/ made for these stores and this crop (full vs smoke), or nothing
find_run() {
  "$PY" -E -s - "$HERE/results" "$HERE/$STORES" "$CROP" <<'EOF'
import json, sys
from pathlib import Path
results, stores = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
crop = [int(c) for c in sys.argv[3].split()] or None
runs = []
for p in sorted(results.glob("*_*")):
    meta = p / "bench_meta.json"
    if p.is_symlink() or not meta.exists() or not (p / "compress_summary.csv").exists():
        continue
    args = json.loads(meta.read_text())["args"]
    if Path(args["stores"]).resolve() == stores and args.get("crop") == crop:
        runs.append(p)
print(runs[-1] if runs else "")
EOF
}

append_args=()
RUN_DIR=""
if [ "$ADD" = 1 ]; then
  RUN_DIR=$(find_run)
  if [ -n "$RUN_DIR" ]; then
    echo "Adding to run $(basename "$RUN_DIR") (only the jobs it doesn't have yet)"
    append_args=(--append)
  else
    echo "No earlier run for $STORES to add to; starting a new run"
  fi
fi
if [ -z "$RUN_DIR" ]; then
  RUN_DIR="$HERE/results/$(uname -n)_$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$RUN_DIR"
fi
ln -sfn "$RUN_DIR" "$HERE/results/latest"
git_sha=$(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || echo unknown)
git -C "$HERE" diff --quiet HEAD -- . 2>/dev/null || git_sha="$git_sha-dirty"

crop_args=()
[ -n "$CROP" ] && read -ra c <<< "$CROP" && crop_args=(--crop "${c[@]}")
# shellcheck disable=SC2086  # word-split the lists on purpose
GIT_SHA="$git_sha" "$PY" -E -s "$HERE/bench/compress_bench.py" \
  --input "$HERE/$INPUT" --out "$RUN_DIR" --stores "$HERE/$STORES" \
  --variants $VARIANTS --tile-m $TILE_M --codecs $CODECS --codecs-for "all6=${CODECS_ALL6// /,}" \
  --skip-zero-frac "$SKIP_ZERO_FRAC" \
  --ship-max-tiles "$SHIP_MAX_TILES" --ship-max-raw-mb "$SHIP_MAX_RAW_MB" --ship-min-tiles "$SHIP_MIN_TILES" \
  --seed "$SEED" --warmup "$WARMUP" "${crop_args[@]}" "${append_args[@]}" 2>&1 | tee -a "$RUN_DIR/run.log"
echo "Results: $RUN_DIR"
echo "Stores:  $HERE/$STORES ($(du -sh "$HERE/$STORES" | cut -f1)); next: $( [ "$SMOKE" = 1 ] && echo "SMOKE=1 ")bash ship_stores.sh"
exit
}
