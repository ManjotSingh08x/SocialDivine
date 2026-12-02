#!/usr/bin/env bash
# Write data/satellite/cartosat3_pan/scenes_index.csv (folder, product_id, date_of_pass, centre) from each scene's
# BAND_META.txt. build_tiles.py needs an acquisition date per map (newest scene wins where they overlap) and the
# Cartosat file names (BAND.tif) carry none.
set -euo pipefail
CRE=$(cd "$(dirname "$0")/../.." && pwd)
cd "${CRE_SAT:-"$(dirname "$CRE")/data/satellite/cartosat3_pan"}"
{
  echo "folder,product_id,date_of_pass,scene_center_lat,scene_center_lon"
  for m in */*/BAND_META.txt; do
    [ -e "$m" ] || continue
    top=${m%%/*}
    g() { grep -m1 "^$1=" "$m" | cut -d= -f2 | tr -d '\r'; }
    echo "$top,$(g ProductID),$(g DateOfPass),$(g SceneCenterLat),$(g SceneCenterLon)"
  done
} > scenes_index.csv
cat scenes_index.csv
