#!/usr/bin/env bash
# Test and unpack satellite-map zips from <repo>/data/ into data/satellite/cartosat3_pan/<zip name>/.
# Skips zips already unpacked (marker file). A browser duplicate "<name>(1).zip" unpacks under <name>.
# Download each scene ONCE: the Drive folder served byte-identical copies under different -00N suffixes
# (e.g. 2684532111-002 = 2684532111-006); unpacking both would tile the same scene twice.
set -uo pipefail
CRE=$(cd "$(dirname "$0")/../.." && pwd)
ROOT=$(dirname "$CRE")
src=${CRE_SAT_ARCHIVES:-"$ROOT/data"}
dst=${CRE_SAT:-"$ROOT/data/satellite/cartosat3_pan"}
mkdir -p "$dst"
for z in "$src"/*.zip; do
  [ -e "$z" ] || continue
  name=$(basename "$z" .zip); name=${name%"(1)"}
  out="$dst/$name"
  if [ -f "$out/.unpacked" ]; then echo "skip   $name (already unpacked)"; continue; fi
  if ! unzip -tq "$z" >/dev/null 2>&1; then echo "BAD    $z (unzip -t failed: incomplete or corrupt)"; continue; fi
  mkdir -p "$out" && unzip -oq "$z" -d "$out" && touch "$out/.unpacked" && echo "ok     $name ($(du -sh "$out" | cut -f1))"
done
echo "--- rasters with a CRS under $dst:"
"$ROOT/.venv/bin/python" - "$dst" <<"PY"
import sys, glob, os, rasterio
for p in sorted(glob.glob(os.path.join(sys.argv[1], "**", "*"), recursive=True)):
    if os.path.isfile(p) and p.lower().endswith((".tif", ".tiff", ".jp2", ".img", ".vrt")):
        try:
            with rasterio.open(p) as ds:
                print(f"{os.path.relpath(p, sys.argv[1])}  {ds.width}x{ds.height}  bands={ds.count}  {ds.dtypes[0]}  crs={ds.crs}  res={ds.res[0]:.3g}")
        except Exception as e:
            print(f"{p}  UNREADABLE: {e}")
PY
