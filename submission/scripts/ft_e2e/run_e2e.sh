#!/usr/bin/env bash
# End-to-end test of the fine-tuned DINOv3 against the deployed one, on the Orin (15 W), paired, same frames.
#
#   W=<work dir> SUB=<this repo's submission/> BASE_MODELS=<models/ with dinov3 + xoftr> XOFTR_CODE=<code/XoFTR>
#   STOCK_PRE=<deployed preprocess/> KIT=<team_kit> MAP=<map dir> DEV=<dev set: images/ + metadata.csv>
#   TUNE=<the 60 tuning frames: images/ + metadata.csv> CKPT=<best.pt> IMAGE=team4389:mid1 [LIMIT=n]
#   ./run_e2e.sh
#
# Arm A: the branch's code with the stock DINOv3 and the deployed index.
# Arm B: the same code with the LoRA merged into DINOv3 (merge_lora.py), its own index (code/preprocess) and its
#        own thermal mean over the same 60 tuning frames (thermal_mean.py).
# Frames: the dev set minus the 60 tuning frames, search centre moved up to 5 km (perturb_sc.py --seed 1).
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
log() { echo "[$(date +%F_%T)] $*"; }
PY="${PY:-python3}"
mkdir -p "$W"/{runs,models_ft}

drop_caches() {  # NvMap: a big page cache starves GPU allocations on the Orin
  if [ -n "${SUDO_PASS:-}" ]; then echo "$SUDO_PASS" | sudo -S sh -c "sync; echo 3 > /proc/sys/vm/drop_caches" 2>/dev/null
  else sudo -n sh -c "sync; echo 3 > /proc/sys/vm/drop_caches" 2>/dev/null || log "warning: could not drop caches"; fi
}
log "nvpmodel: $(nvpmodel -q 2>/dev/null | tail -n1)"

# -- code for both arms -----------------------------------------------------------------------------------
for arm in A B; do
  rm -rf "$W/code_$arm"; cp -r "$SUB/code" "$W/code_$arm"; rm -rf "$W/code_$arm/XoFTR"
  cp -r "$XOFTR_CODE" "$W/code_$arm/XoFTR"; rm -f "$W/code_$arm/overrides.json"
done

# -- models -------------------------------------------------------------------------------------------------
rm -rf "$W/models_A"; cp -al "$BASE_MODELS" "$W/models_A"
if [ ! -f "$W/models_ft/dinov3/finetune.json" ]; then
  log "merging LoRA"; "$PY" "$here/merge_lora.py" "$BASE_MODELS/dinov3" "$CKPT" "$W/models_ft/dinov3"
fi
rm -rf "$W/models_ft/xoftr"; cp -al "$BASE_MODELS/xoftr" "$W/models_ft/xoftr"

# -- thermal means ------------------------------------------------------------------------------------------
drop_caches
log "thermal mean, stock (check: the 60 tuning frames give the committed constant)"
SD_MODELS="$W/models_A" "$PY" "$here/thermal_mean.py" "$TUNE" "$W/thermal_mean_stock_check.json" \
  --compare "$SUB/code/sd/thermal_mean.json"
log "thermal mean, fine-tuned"
SD_MODELS="$W/models_ft" "$PY" "$here/thermal_mean.py" "$TUNE" "$W/code_B/sd/thermal_mean.json"

# -- held-out frames ----------------------------------------------------------------------------------------
if [ ! -f "$W/heldout/metadata.csv" ]; then
  "$PY" "$SUB/tools/perturb_sc.py" "$DEV" "$W/heldout_all" --seed 1 --max-m 5000
  mkdir -p "$W/heldout/images"
  "$PY" - "$W/heldout_all/metadata.csv" "$TUNE/metadata.csv" "$W/heldout/metadata.csv" <<'EOF'
import csv, sys
src, tune, out = sys.argv[1:]
skip = {r["filename"] for r in csv.DictReader(open(tune))}
rows = list(csv.DictReader(open(src)))
keep = [r for r in rows if r["filename"] not in skip]
w = csv.DictWriter(open(out, "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(keep)
print(f"held-out: {len(keep)} of {len(rows)} frames ({len(rows) - len(keep)} tuning frames removed)")
EOF
  tail -n +2 "$W/heldout/metadata.csv" | cut -d, -f1 | while read -r f; do cp -l "$DEV/images/$f" "$W/heldout/images/$f"; done
fi

lim=(); [ -n "${LIMIT:-}" ] && lim=(--limit "$LIMIT")
run_arm() {  # arm models preprocess extra...
  local arm=$1 models=$2 pre=$3; shift 3
  drop_caches
  log "arm $arm: start"
  "$PY" "$KIT/harness/evaluate.py" --image "$IMAGE" --code "$W/code_$arm" --models "$models" --preprocess "$pre" \
    "$@" --map "$MAP" --dataset "$W/heldout" --out "$W/runs/$arm${LIMIT:+_lim$LIMIT}" "${lim[@]}"
  log "arm $arm: done"
}

# -- arm B (fine-tuned; builds its own index) then arm A (stock; the deployed index) ------------------------
mkdir -p "$W/pre_B"
if [ -f "$W/pre_B/tokens.npy" ]; then run_arm B "$W/models_ft" "$W/pre_B"
else run_arm B "$W/models_ft" "$W/pre_B" --run-preprocess; fi
rm -rf "$W/pre_A"; cp -a "$STOCK_PRE" "$W/pre_A"
run_arm A "$W/models_A" "$W/pre_A"
log "ALL_DONE"
