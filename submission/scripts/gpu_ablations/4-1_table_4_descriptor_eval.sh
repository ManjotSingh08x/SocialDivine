#!/bin/bash
# Table 4 (Section 4.1): global descriptor choice (CLS / mean / GeM / CLS+GeM; stretched / cropped / augmented query;
# one or two levels) on the 440 held-out frames, with submission/tools/descriptor_eval.py. GPU workstation.
# Writes WORK/results/descriptor_eval.csv (tiles cached in WORK/work_desc, regenerated if missing).
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$here/../../.." && pwd)"
WORK="${FI_WORK:-$root/refdata/final_ironing}"  # data + results (git-ignored)
cd "$WORK"
export SD_MAP="$root/refdata/small_sat_area" SD_MODELS="$root/submission/models" SD_PREPROCESS="$root/submission/preprocess"
py="$root/.venv/bin/python"
$py "$root/submission/tools/descriptor_eval.py" "$SD_MAP" ds_heldout work_desc --n 440 --workers 4 \
    --query-modes stretch crop tta --out results/descriptor_eval.csv > results/descriptor_eval.log 2>&1 \
  && echo "[$(date +%H:%M)] descriptor study done" || echo "descriptor study FAILED (results/descriptor_eval.log)"
