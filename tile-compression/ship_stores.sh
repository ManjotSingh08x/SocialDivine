#!/usr/bin/env bash
# Copy the compressed tile stores from the laptop to the Jetson with scp (run on the laptop).
#   bash ship_stores.sh                 data/stores -> $JETSON:$JETSON_DIR/data/stores
#   SMOKE=1 bash ship_stores.sh         data/stores_smoke
#   JETSON=user@host bash ship_stores.sh
# The remote folder is replaced, so the Jetson never mixes packs from two compress runs.
# decode_bench.py checks every pack's size against manifest.json before it starts.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=config.env
source "$HERE/config.env"
SRC="$HERE/$STORES"
[ -f "$SRC/manifest.json" ] || { echo "ERROR: no $SRC/manifest.json; run run_laptop.sh first" >&2; exit 1; }
DEST="$JETSON_DIR/$STORES"
echo "Shipping $SRC ($(du -sh "$SRC" | cut -f1)) to $JETSON:$DEST"
# shellcheck disable=SC2029  # expand $DEST (with its ~) on the Jetson
ssh "$JETSON" "rm -rf $DEST && mkdir -p $DEST"
scp "$SRC"/manifest.json "$SRC"/*.pack "$JETSON:$DEST/"
# shellcheck disable=SC2029
ssh "$JETSON" "cd $DEST && ls | wc -l && du -sh ."
echo "Done. On the Jetson: cd $JETSON_DIR && $( [ "$SMOKE" = 1 ] && echo "SMOKE=1 ")bash run.sh"
