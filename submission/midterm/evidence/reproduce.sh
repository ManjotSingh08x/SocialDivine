#!/usr/bin/env bash
# Reproduce the mid-term evidence of team 0000 on a Jetson Orin NX 16 GB in 15 W mode.
#
#   KIT=<team_kit> SUB=<team folder holding frozen/> MAP=<dev map dir> DEV=<dev set dir> ./reproduce.sh
#
# It checks the frozen files, prints the versions of what the team image adds to the base,
# runs `harness/evaluate.py --submission` on the development set, and copies results.csv,
# score.json, runtime_profile.csv and summary.json next to this script, unchanged.
#
# Seeds: the solution is deterministic. code/sd/settings.py fixes SEED = 0 (Python, NumPy, torch,
# OpenCV RANSAC: cv2.setRNGSeed before every homography), cuDNN benchmark is off, the tile grid and
# the map stretch sample are fixed, and the harness runs the images in metadata.csv order (no --shuffle).
# Add RUN_PREPROCESS=1 to regenerate preprocess/ from the frozen code/preprocess first (as organisers may).
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${KIT:?set KIT to the team kit folder}"
: "${SUB:?set SUB to the team folder that holds frozen/}"
: "${MAP:?set MAP to the development map folder}"
: "${DEV:?set DEV to the development set folder (images/ + metadata.csv)}"
OUT="${OUT:-$SUB/runs/midterm_$(date +%Y%m%d_%H%M%S)}"

mode="$(nvpmodel -q 2>/dev/null | tail -n1 || true)"
echo "nvpmodel mode: ${mode:-unknown} (evidence must be in mode 2 = 15 W)"
cat /etc/nv_tegra_release | head -n1

FREEZE_VALUE="${FREEZE_VALUE:-$(sha256sum "$SUB/frozen/freeze.json" | cut -d' ' -f1)}"
echo "freeze value: $FREEZE_VALUE"
python3 "$KIT/tools/freeze.py" "$SUB" --check "$FREEZE_VALUE"

# Versions added to the base image (base versions: $KIT/base/versions.env)
img="$(docker load -i "$SUB/frozen/image.tar" | sed -n 's/^Loaded image[^:]*: //p' | tail -n1)"
echo "team image: $img"
docker run --rm --network none --entrypoint python3 "$img" -c "
import importlib.metadata as m
for d in ('torch','torchvision','numpy','opencv-contrib-python-headless','transformers','safetensors',
          'rasterio','pyproj','einops','kornia','yacs','loguru'):
    print(f'{d}=={m.version(d)}')" | tee "$here/package_versions.txt"

extra=()
[ "${RUN_PREPROCESS:-0}" = 1 ] && extra+=(--run-preprocess)
python3 "$KIT/harness/evaluate.py" --submission "$SUB" --freeze-value "$FREEZE_VALUE" \
    --map "$MAP" --dataset "$DEV" --out "$OUT" "${extra[@]}"

for f in results.csv score.json runtime_profile.csv summary.json; do
  cp "$OUT/$f" "$here/$f"
done
echo "evidence copied from $OUT to $here"
