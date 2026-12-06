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
# The default T13 pipeline (settings.py FINE_SCHEDULE = "t13"): CAEVL + DISK "epipolar" + LightGlue p100. models/dem/ goes in whole: put the
# released region's DEM tiles there; code/preprocess indexes them (index.json["dem"]).
MODEL_FILES="caevl/caevl.pt disklg/epipolar-save.pth disklg/lg_disk_epipolar_v1_p100.pt"
for f in $MODEL_FILES; do [ -f "$here/models/$f" ] || { echo "missing models/$f (./fetch_models.sh)" >&2; exit 1; }; done
rm -rf "$out/code" "$out/models"; mkdir -p "$out/models"
rsync -aL --exclude __pycache__ --exclude '*.pyc' --exclude overrides.json --exclude XoFTR --exclude MINIMA \
  "$here/code/" "$out/code/"
for f in $MODEL_FILES; do mkdir -p "$out/models/$(dirname "$f")"; cp -p "$here/models/$f" "$out/models/$f"; done
for l in "$here"/models/{caevl,disklg}/LICENSE*; do [ -f "$l" ] && cp -p "$l" "$out/models/$(basename "$(dirname "$l")")/"; done
[ -d "$here/models/dem" ] && rsync -aL "$here/models/dem/" "$out/models/dem/"
# Hand-over files that sit next to frozen/ (SPEC v3 section 5, kit README): README.md, report/, presentation/.
# freeze.py packs only code/ and models/, so these do not change the freeze value.
cp -p "$here/README.md" "$here/DECLARATIONS.md" "$out/"
for d in report presentation; do if [ -d "$here/$d" ]; then rsync -a "$here/$d/" "$out/$d/"; fi; done
PUBLIC_DATASETS="${PUBLIC_DATASETS:-Copernicus DEM GLO-30}"
python3 "$kit/tools/freeze.py" "$out" --image "$3" --image-x86 "$4" --team 4389 \
  --public-datasets "$PUBLIC_DATASETS"
