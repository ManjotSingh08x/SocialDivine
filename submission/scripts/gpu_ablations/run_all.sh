#!/bin/bash
# Centring experiment, GPU workstation. Run from anywhere; outputs next to this script.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$here/../../.." && pwd)"
WORK="${FI_WORK:-$root/refdata/final_ironing}"  # data + results (git-ignored)
export SD_MAP="$root/refdata/small_sat_area" SD_MODELS="$root/submission/models" SD_PREPROCESS="$root/submission/preprocess"
py="$root/.venv/bin/python"
cd "$WORK"
step="${1:-retrieval}"
if [ "$step" = retrieval ]; then
  $py "$here/4-4_table_8_descriptor_centring.py" embed ds_tune emb_tune.npz
  $py "$here/4-4_table_8_descriptor_centring.py" embed ds_heldout emb_heldout.npz
  $py "$here/4-4_table_8_descriptor_centring.py" means emb_tune.npz means.npz
  $py "$here/4-4_table_8_descriptor_centring.py" retrieval emb_heldout.npz means.npz results
elif [ "$step" = fine ]; then
  $py "$here/4-4_table_8_descriptor_centring.py" fine ds_heldout results/fine_centred means.npz
elif [ "$step" = baseline_check ]; then
  # determinism check: the unchanged pipeline on the first N held-out frames vs refdata/diagnostics/heldout440
  $py "$root/submission/scripts/diagnose_stages.py" ds_heldout results/baseline_check --limit "${N:-15}" --viz 0
fi
if [ "$step" = bands ]; then
  $py "$here/3-2_text_tile_bands.py" work_bands
  $py "$here/3-2_text_bands_eval.py" work_bands emb_heldout.npz emb_tune.npz results
fi
