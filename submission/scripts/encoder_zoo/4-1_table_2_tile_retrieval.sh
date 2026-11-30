#!/usr/bin/env bash
# Tables 2 and 3 (Section 4.1): thermal-to-tile retrieval of the 12 encoders on map tiles at 0.3, 0.6, 1.2 and
# 1.5 m/px (colour tiles, the earlier four-scale tiling), 400 dev frames, raw and centred cosine. Table 2 is the
# "auto" rows (level chosen per frame), Table 3 the per-level rows of dinov3_l16.
# Tool: zero_shot_mean_ranking/tools/dinov3/ir_eo_tile_retrieval.py.
# Weights: submission/models/encoders/<key> (shipped; no download). Data: refdata/images (raw dev set) and the map.
# Output: runs/encoder_zoo/table2_tile_retrieval/{summary.csv, per_frame_<model>.csv}.
#   bash submission/scripts/encoder_zoo/4-1_table_2_tile_retrieval.sh [extra args, e.g. --models dinov3_l16]
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$here/../../.." && pwd)"
py="${PY:-$root/.venv/bin/python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
tif="$(ls "$root"/refdata/small_sat_area/*.tif | head -n1)"
out="${OUT:-$root/runs/encoder_zoo/table2_tile_retrieval}"
cd "$root/zero_shot_mean_ranking"
"$py" tools/dinov3/ir_eo_tile_retrieval.py --n 400 --gsd 0.3 0.6 1.2 1.5 \
  --weights-root "$root/submission/models/encoders" --images "$root/refdata/images" --tif "$tif" --output "$out" "$@"
