#!/usr/bin/env bash
# SCC-Loc coarse retrieval, before and after fine-tuning, on the Pokhran dev set. Needs the baseline chain done
# (tiles_u8.npy + queries/squash from run_gpu_chain.sh). Resumable: finished stores / pair files are skipped.
#
#   scripts/run_sccloc.sh                 # all steps
#   scripts/run_sccloc.sh base pairs train ft report
#
# THERMAL_UAV=<Data/ folder of Thermal-UAV>  (default ~/ext/data/Thermal-UAV/Data)
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY="$HERE/../.venv/bin/python"
TUAV=${THERMAL_UAV:-$HOME/ext/data/Thermal-UAV/Data}
cd "$HERE"
PD=processed_data
STEPS=${*:-base pairs train ft report}
for s in $STEPS; do
  echo "$(date '+%F %T') ===== sccloc $s"
  case $s in
    base)  # SCC-Loc as published
      "$PY" scripts/build_external_store.py --encoder sccloc --name sccloc --aspects squash
      for sp in tune test; do "$PY" scripts/evaluate.py configs/ext/x0_sccloc.json configs/ext/x0_sccloc_centred.json --split $sp; done ;;
    pairs)
      [ -f $PD/train_pairs/pokhran_tune.npz ] || "$PY" scripts/prep_pairs.py pokhran --split tune --dump
      if [ -d "$TUAV" ]; then
        [ -f $PD/train_pairs/thermal_uav_train.npz ] || "$PY" scripts/prep_pairs.py thermal_uav --root "$TUAV" --split train --dump
        [ -f $PD/train_pairs/thermal_uav_valid.npz ] || "$PY" scripts/prep_pairs.py thermal_uav --root "$TUAV" --split valid --limit 400
      else
        echo "no Thermal-UAV at $TUAV: training on the Pokhran tune pairs only"
      fi ;;
    train)
      P=(train_pairs/pokhran_tune.npz); V=()
      [ -f $PD/train_pairs/thermal_uav_train.npz ] && P+=(train_pairs/thermal_uav_train.npz)
      [ -f $PD/train_pairs/thermal_uav_valid.npz ] && V=(--val-pairs train_pairs/thermal_uav_valid.npz)
      "$PY" scripts/train_sccloc.py --pairs "${P[@]}" "${V[@]}" --out models/sccloc_ft.pt ;;
    ft)
      [ -f $PD/models/sccloc_ft.pt ] || { echo "no $PD/models/sccloc_ft.pt (training saved nothing)"; exit 1; }
      "$PY" scripts/build_external_store.py --encoder sccloc --name sccloc_ft --weights $PD/models/sccloc_ft.pt --aspects squash
      for sp in tune test; do "$PY" scripts/evaluate.py configs/ext/x1_sccloc_ft.json --split $sp; done ;;
    report)
      for sp in tune test; do
        "$PY" scripts/compare.py results/$sp/p0_cls results/$sp/p2_gem_L24 results/$sp/x0_sccloc \
          results/$sp/x0_sccloc_centred results/$sp/x1_sccloc_ft || true
      done ;;
    *) echo "unknown step $s" >&2; exit 2 ;;
  esac
done
echo "$(date '+%F %T') ===== sccloc DONE: $STEPS"
