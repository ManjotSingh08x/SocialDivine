#!/usr/bin/env bash
# Table 1 (Section 4.1): cross-modal pair test of the 12 encoders. Each of 400 dev frames is ranked against
# satellite crops cut at the true positions of all frames (raw and centred cosine).
# Tool: tools/dinov3/run_ir_eo_models.py (runs tools/dinov3/ir_eo_similarity.py once per encoder).
# Weights: submission/models/encoders/<key> (shipped; no download). Data: refdata/images (raw dev set,
# images + metadata.csv) and the map. Output: runs/encoder_zoo/table1_pair_test/{<key>/summary.json, comparison.csv}.
#   bash submission/scripts/encoder_zoo/4-1_table_1_pair_test.sh [extra args for run_ir_eo_models.py]
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$here/../../.." && pwd)"
py="${PY:-$root/.venv/bin/python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
tif="$(ls "$root"/refdata/small_sat_area/*.tif | head -n1)"
out="${OUT:-$root/runs/encoder_zoo/table1_pair_test}"
"$py" "$root/tools/dinov3/run_ir_eo_models.py" --n 400 --weights-root "$root/submission/models/encoders" --output "$out" "$@" \
  -- --images "$root/refdata/images" --tif "$tif"
