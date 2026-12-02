#!/usr/bin/env bash
# Assemble the end-term submission in the required layout (guidelines section 2):
#   container_jetson/  container_gpu/  preprocessing/  report/<team>_endterm_report.pdf
#   presentation/<team>_endterm_presentation.pdf
#
#   endterm/make_package.sh <out_dir> <models_dir> [report.pdf] [presentation.pdf]
#
# <models_dir> is the model store (submission/models after fetch_models.sh, or the Poseidon store); only the files
# the pipeline loads are copied. submission/code must hold the vendored XoFTR sources (run submission/setup_assets.sh
# once). Each of the three folders gets its own copy of code/ and models/, so each builds on its own.
set -euo pipefail
[ $# -ge 2 ] || { echo "usage: $0 <out_dir> <models_dir> [report.pdf] [presentation.pdf]" >&2; exit 2; }
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"; sub="$here/../submission"
out="$1"; models="$(cd -- "$2" && pwd)"; team="${TEAM_CODE:-team4389}"
# The default pipeline (settings.py: CAEVL, MATCHER2 "disk_lg", FINE_SCHEDULE "akul_final" with XoFTR stage 3 and the
# DEM PnP) plus p100 for the optional "t8"/"t9"/"t10" schedules. MINIMA / SuperPoint ("sp_lg") are not shipped
# (SuperPoint is non-commercial; see DECLARATIONS.md section 4).
MODEL_FILES="caevl/caevl.pt xoftr/weights_xoftr_640.ckpt disklg/epipolar-save.pth disklg/lg_disk_epipolar_v1_p67.pt
  disklg/lg_disk_epipolar_v1_p100.pt dem/Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif"
[ -f "$sub/code/XoFTR/src/xoftr/__init__.py" ] || [ -d "$sub/code/XoFTR/src" ] || { echo "submission/code/XoFTR missing: run submission/setup_assets.sh" >&2; exit 1; }
for f in $MODEL_FILES; do [ -f "$models/$f" ] || { echo "missing model $models/$f" >&2; exit 1; }; done
mkdir -p "$out"
for d in container_jetson container_gpu preprocessing; do
  t="$out/$d"; rm -rf "$t"; mkdir -p "$t/models"
  rsync -aL --exclude __pycache__ --exclude '*.pyc' --exclude overrides.json "$sub/code/" "$t/code/"   # -L: vendored dirs may be symlinks
  for f in $MODEL_FILES; do mkdir -p "$t/models/$(dirname "$f")"; cp -p "$models/$f" "$t/models/$f"; done
  for l in "$models"/{xoftr,caevl,disklg,dem}/LICENSE*; do [ -f "$l" ] && cp -p "$l" "$t/models/$(basename "$(dirname "$l")")/"; done
  cp -p "$sub/requirements.txt" "$t/"
  cp -p "$sub/DECLARATIONS.md" "$t/"
done
bad=$(find "$out" -type l | head -5); [ -z "$bad" ] || { echo "symlinks left in the package: $bad" >&2; exit 1; }
[ -d "$out/container_jetson/code/XoFTR/src" ] || { echo "XoFTR sources missing in the package" >&2; exit 1; }
cp -p "$here/container_jetson/Dockerfile" "$here/container_jetson/README.md" "$out/container_jetson/"
cp -p "$here/container_gpu/Dockerfile" "$here/container_gpu/README.md" "$out/container_gpu/"
cp -p "$here/container_gpu/Dockerfile" "$out/preprocessing/Dockerfile"
cp -p "$here/preprocessing/run_preprocessing.sh" "$here/preprocessing/README.md" "$out/preprocessing/"
mkdir -p "$out/report" "$out/presentation"
[ $# -ge 3 ] && cp -p "$3" "$out/report/${team}_endterm_report.pdf"
[ $# -ge 4 ] && cp -p "$4" "$out/presentation/${team}_endterm_presentation.pdf"
( cd "$out" && find container_jetson container_gpu preprocessing -name models -prune -o -type f -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256
  find . -path ./MANIFEST.sha256 -prune -o -path '*/models/*' -type f -print0 | sort -z | xargs -0 sha256sum >> MANIFEST.sha256 )
for p in "report/${team}_endterm_report.pdf" "presentation/${team}_endterm_presentation.pdf"; do
  [ -f "$out/$p" ] || echo "NOTE: $p not yet in the package (pass it as an argument)"; done
du -sh "$out"/* | sed 's/^/  /'
echo "package: $out"
