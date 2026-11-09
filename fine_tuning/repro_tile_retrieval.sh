#!/usr/bin/env bash
# Reproduce the fine-tuned vs base DINOv3 tile-retrieval table (refdata/"finetuneresults .csv", 64 rows) with
# zero_shot_mean_ranking/tools/dinov3/ir_eo_tile_retrieval.py. GPU workstation; tiles + previews take a while once.
#
#   bash fine_tuning/repro_tile_retrieval.sh [OUT_DIR]        (from anywhere; default OUT_DIR refdata/finetune_repro)
#
# Setup of that table (NOT the submission's accuracy protocol; see fine_tuning/finetune.md, "Our dev set"):
#   frames  the first 400 rows of the RAW dev set (lat_sc = truth), candidates within 5 km of lat_sc
#   tiles   colour (bands 1-3) pipeline tiles, sqrt(2) ladder anchored at the map's 0.3 m/px over the previews' range
#           (0.6 ... 3.39 m/px), no overlap; centring: tile mean per level, query mean 2-fold inside the 400 frames
#   models  dinov3_l16 (base, local submission/models/dinov3) and the shared-LoRA checkpoint, shipped as
#           submission/models/finetuned/dinov3_l16_lora_20261107-172737.safetensors (git-ignored, sha256 36da7ede...6132),
#           named dinov3_l16_ft-20261107-172737-best as in the table
# Env: PY (default <repo>/.venv/bin/python), IMAGES (default refdata/images), TIF, CKPT.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$here/.." && pwd)"
out="$(realpath -m "${1:-$root/refdata/finetune_repro}")"
PY="${PY:-$root/.venv/bin/python}"
IMAGES="${IMAGES:-$root/refdata/images}"
TIF="${TIF:-$root/refdata/small_sat_area/PNEO3_acq20260114_dela3b31007.tif}"
CKPT="${CKPT:-$root/submission/models/finetuned/dinov3_l16_lora_20261107-172737.safetensors}"
case "$(sha256sum "$CKPT" | cut -d' ' -f1)" in
  36da7ede9cee57aba0c7788f845dbfa43a76641cf87a1d9cbc2859b9e56b6132|55eb46dc700904101d55aef1c9598b78bbcfa251a17926f4e9c593191dab47f8) ;;
  *) echo "ERROR: $CKPT is not the 20261107-172737 best checkpoint" >&2; exit 1 ;;
esac
mkdir -p "$out/weights/20261107-172737"
ln -sfn "$(realpath "$CKPT")" "$out/weights/20261107-172737/best.pt"   # the run folder names the model
ln -sfn "$(realpath "$root/submission/models/dinov3")" "$out/weights/dinov3_l16"  # local base model, no download
cd "$root/zero_shot_mean_ranking"
"$PY" tools/dinov3/ir_eo_tile_retrieval.py --n 400 --ladder --models dinov3_l16 \
  --finetuned "$out/weights/20261107-172737/best.pt" --weights-root "$out/weights" \
  --images "$IMAGES" --tif "$TIF" --output "$out"
echo "done: $out"
