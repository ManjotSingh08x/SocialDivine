#!/usr/bin/env bash
# Freeze the submission (interface/SPEC.md v3 section 5): stage a clean team folder, then run the kit's freeze.py.
#   ./freeze.sh <kit_dir> <team_dir> <jetson_image> <x86_image>
# <team_dir> gets code/ and models/ (only the files the default pipeline loads), then <team_dir>/frozen/.
# freeze.py refuses an existing frozen/: move the old one aside first (for example to frozen_6dec/).
# Both images must be loaded here, each built FROM its published base (./build_image.sh jetson|x86).
set -euo pipefail
[ $# -eq 4 ] || { echo "usage: $0 <kit_dir> <team_dir> <jetson_image> <x86_image>" >&2; exit 2; }
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
kit="$(cd -- "$1" && pwd)"; out="$2"
# The default pipeline (settings.py: CAEVL, MATCHER2 "disk_lg", FINE_SCHEDULE "akul_final" with XoFTR and the DEM PnP)
# plus p100 for the optional "t8"/"t9"/"t10" schedules.
MODEL_FILES="caevl/caevl.pt xoftr/weights_xoftr_640.ckpt disklg/epipolar-save.pth disklg/lg_disk_epipolar_v1_p67.pt
  disklg/lg_disk_epipolar_v1_p100.pt dem/Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif"
[ -d "$here/code/XoFTR/src" ] || { echo "code/XoFTR missing: run ./setup_assets.sh" >&2; exit 1; }
for f in $MODEL_FILES; do [ -f "$here/models/$f" ] || { echo "missing models/$f (./fetch_models.sh)" >&2; exit 1; }; done
rm -rf "$out/code" "$out/models"; mkdir -p "$out/models"
rsync -aL --exclude __pycache__ --exclude '*.pyc' --exclude overrides.json "$here/code/" "$out/code/"
for f in $MODEL_FILES; do mkdir -p "$out/models/$(dirname "$f")"; cp -p "$here/models/$f" "$out/models/$f"; done
for l in "$here"/models/{xoftr,caevl,disklg,dem}/LICENSE*; do [ -f "$l" ] && cp -p "$l" "$out/models/$(basename "$(dirname "$l")")/"; done
python3 "$kit/tools/freeze.py" "$out" --image "$3" --image-x86 "$4" --team 4389 \
  --public-datasets "Copernicus DEM GLO-30 (tile N27 E071)"
