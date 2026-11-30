#!/usr/bin/env bash
# Copy the compressed tile stores from the laptop to the Jetson with scp (run on the laptop).
#   bash ship_stores.sh                 data/stores -> $JETSON:$JETSON_DIR/data/stores, only what changed
#   bash ship_stores.sh --full          replace the Jetson's copy completely
#   SMOKE=1 bash ship_stores.sh         data/stores_smoke
#   JETSON=user@host bash ship_stores.sh
# By default only packs that are missing on the Jetson or differ in size are sent (after a
# laptop_all.sh --add, just the new ones), packs the laptop no longer has are removed there, and
# manifest.json goes last. If the Jetson's copy belongs to another compress run, everything is
# replaced. decode_bench.py checks every pack's size against manifest.json before it starts.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=config.env
source "$HERE/config.env"
case "${1:-}" in
  "") FULL=0 ;;
  --full) FULL=1 ;;
  *) echo "ERROR: unknown option $1 (use --full, or nothing)" >&2; exit 1 ;;
esac
SRC="$HERE/$STORES"
[ -f "$SRC/manifest.json" ] || { echo "ERROR: no $SRC/manifest.json; run run_laptop.sh first" >&2; exit 1; }
DEST="$JETSON_DIR/$STORES"
run_of() { grep -o '"run": *"[^"]*"' | head -n1; }
LOCAL_RUN=$(run_of < "$SRC/manifest.json")

# One ssh call: "RUN:<the Jetson's manifest run>", then "name size" per file.
# shellcheck disable=SC2029  # expand $DEST (with its ~) on the Jetson
REMOTE=$(ssh "$JETSON" "mkdir -p $DEST && cd $DEST && echo \"RUN:\$(grep -o '\"run\": *\"[^\"]*\"' manifest.json 2>/dev/null | head -n1)\" && find . -maxdepth 1 -type f -printf '%f %s\n'")
REMOTE_RUN=$(head -n1 <<< "$REMOTE")
REMOTE_RUN=${REMOTE_RUN#RUN:}
if [ "$FULL" = 1 ] || [ "$REMOTE_RUN" != "$LOCAL_RUN" ]; then
  [ "$FULL" = 1 ] || echo "The Jetson has stores of another run (${REMOTE_RUN:-none}); replacing them all"
  echo "Shipping $SRC ($(du -sh "$SRC" | cut -f1)) to $JETSON:$DEST"
  # shellcheck disable=SC2029
  ssh "$JETSON" "rm -rf $DEST && mkdir -p $DEST"
  scp "$SRC"/*.pack "$JETSON:$DEST/"
else
  declare -A remote_size
  while read -r name size; do
    [ -n "$name" ] && remote_size[$name]=$size
  done < <(tail -n +2 <<< "$REMOTE")
  send=() bytes=0
  for f in "$SRC"/*.pack; do
    name=$(basename "$f") size=$(stat -c %s "$f")
    if [ "${remote_size[$name]:-}" != "$size" ]; then
      send+=("$f"); bytes=$((bytes + size))
    fi
    unset "remote_size[$name]"
  done
  stale=()
  for name in "${!remote_size[@]}"; do
    [ "$name" = manifest.json ] || stale+=("$name")
  done
  echo "Run ${LOCAL_RUN#*: }: ${#send[@]} new or changed packs ($((bytes / 1000000)) MB) to send, ${#stale[@]} stale to remove"
  if [ ${#stale[@]} -gt 0 ]; then
    # shellcheck disable=SC2029
    ssh "$JETSON" "cd $DEST && rm -f ${stale[*]}"
  fi
  if [ ${#send[@]} -gt 0 ]; then
    scp "${send[@]}" "$JETSON:$DEST/"
  fi
fi
scp "$SRC/manifest.json" "$JETSON:$DEST/"
# shellcheck disable=SC2029
ssh "$JETSON" "cd $DEST && ls | wc -l && du -sh ."
echo "Done. On the Jetson: cd $JETSON_DIR && $( [ "$SMOKE" = 1 ] && echo "SMOKE=1 ")bash run.sh"
