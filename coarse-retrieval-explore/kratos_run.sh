#!/usr/bin/env bash
# CAEVL CNN weights + fused VLAD + DSMAC rerank on Pokhran, 180 tune / 320 test. Resumable: every step skips
# finished outputs, so rerunning after a failure continues where it stopped.
#
#   coarse-retrieval-explore/kratos_run.sh [step ...]        (from anywhere; run it inside tmux)
#
# Steps (default: all, in this order):
#   devset  CAEVL split + priors (make_devset.py --protocol caevl), md5-checked
#   tiles   map tiles + pyramids (CPU)
#   dino    DINOv3: fit PCA/VLAD -> tile stores -> query features (squash, pad, native, native@cover)
#   caevl   CAEVL global stores + CNN-VLAD fits and stores, for both checkpoints (all, heldout)
#   sweep   tune sweeps of the 10 families (configs/sweeps/caevl/, written by scripts/caevl_specs.py)
#   freeze  best tune variant per family -> configs/caevl/frozen/<family>.json
#   dsmac   DSMAC rerank / interleave variants chosen on tune for every frozen config and the baselines
#   test    every frozen config (and its DSMAC variant) scored once on test
#   report  RESULTS_caevl.md
#   materialise   copy the tune / test frames into processed_data/devset/{tune180,test320} (md5-checked)
#   fs_match_tune CFOG / RIFT matching of the c2 / c0 pools on tune (fusion_sweep/match.py; HC_WORKERS, default 20)
#   fs_select     variants scored on tune only, best per ablation row frozen (fusion_sweep/frozen/*.json)
#   fs_match_test the same matching on test (skipped when its match.done marker exists)
#   fs_test       frozen rows applied to test (fusion_sweep/results/test/*.csv)
#   fs_report     fusion_sweep/results/RESULTS_fusion_sweep.md
#
# Environment: CRE_PROCESSED, CRE_SAT, CRE_DRONE, CRE_REPORTS (see cre/config.py); CAEVL_DIR (default
# <repo>/weights/caevl); CRE_DINO_DIR (default submission/models/dinov3, else refdata/jetson_models/dinov3);
# PY (default <repo>/.venv/bin/python); TILE_WORKERS (default 6); DEVICE (default cuda).
set -euo pipefail
CRE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$CRE")
PY=${PY:-$ROOT/.venv/bin/python}
CAEVL_DIR=${CAEVL_DIR:-$ROOT/weights/caevl}
DEVICE=${DEVICE:-cuda}
# DINOv3 weights: submission/models/dinov3 is a local symlink, not in git; fall back to the refdata copy
if [ -z "${CRE_DINO_DIR:-}" ] && [ ! -f "$ROOT/submission/models/dinov3/model.safetensors" ]; then
  export CRE_DINO_DIR="$ROOT/refdata/jetson_models/dinov3"
fi
cd "$CRE"
PD=$("$PY" -c 'from cre import config; print(config.PROCESSED_DIR)')
RD=$("$PY" -c 'from cre import config; print(config.REPORTS_DIR)')
LOGS="$PD/logs"
mkdir -p "$LOGS"

FAMILIES=(c0_all c1_all c2_all c3_all c4_all c0_heldout c1_heldout c2_heldout c3_heldout c4_heldout)
BASELINES=(configs/frozen_v2/p0_cls_cover.json configs/frozen_v2/f3v2_fused_grid.json)

step() {  # step NAME CMD...  (log in $LOGS/NAME.log, tail on failure)
  local name=$1; shift
  echo "$(date '+%F %T') START $name"
  if "$@" < /dev/null > "$LOGS/$name.log" 2>&1; then
    echo "$(date '+%F %T') DONE  $name"
  else
    echo "$(date '+%F %T') FAIL  $name (see $LOGS/$name.log)"; tail -30 "$LOGS/$name.log"; exit 1
  fi
}

frozen_configs() { for f in "${FAMILIES[@]}"; do echo "configs/caevl/frozen/$f.json"; done; printf '%s\n' "${BASELINES[@]}"; }

for f in caevl_all_scenes_vicregl.pt caevl_heldout_vicregl.pt; do
  [ -f "$CAEVL_DIR/$f" ] || { echo "missing $CAEVL_DIR/$f (set CAEVL_DIR)" >&2; exit 1; }
done

STEPS=${*:-devset tiles dino caevl sweep freeze dsmac test report materialise fs_match_tune fs_select fs_match_test fs_test fs_report}
for s in $STEPS; do
  echo "$(date '+%F %T') ===== $s"
  case $s in
    devset)
      if [ -f "$PD/devset/manifest.json" ] && grep -q '"protocol": "caevl"' "$PD/devset/manifest.json"; then
        echo "devset (caevl protocol) exists"
      elif [ -f "$PD/devset/manifest.json" ]; then
        echo "$PD/devset holds another protocol: its tiles/stores do not match these priors." >&2
        echo "Use a fresh CRE_PROCESSED, or move $PD away." >&2; exit 1
      else
        step make_devset "$PY" scripts/make_devset.py --protocol caevl
      fi ;;
    tiles)
      [ -f "$PD/tiles_u8.npy" ] && echo "tiles exist" || step build_tiles env GDAL_CACHEMAX=512 "$PY" scripts/build_tiles.py --workers "${TILE_WORKERS:-6}" ;;
    dino)
      step fit_map_models "$PY" scripts/fit_map_models.py --device "$DEVICE"
      step build_features "$PY" scripts/build_features.py
      step build_query_features "$PY" scripts/build_query_features.py --split all --device "$DEVICE"
      step build_query_features_cover "$PY" scripts/build_query_features.py --aspects native --split all \
           --device "$DEVICE" --level-policy cover ;;
    caevl)
      "$PY" scripts/caevl_specs.py --print-stores | while read -r name enc wf layer clusters; do
        if [ "$enc" = caevl ]; then
          step "ext_$name" "$PY" scripts/build_external_store.py --encoder caevl --name "$name" \
               --weights "$CAEVL_DIR/$wf" --aspects squash,native@cover --device "$DEVICE" --batch 256
        else
          step "fit_$name" "$PY" scripts/fit_caevl_vlad.py --weights "$CAEVL_DIR/$wf" --layer "$layer" \
               --clusters "$clusters" --device "$DEVICE" --batch 256
          vdir=$(tail -1 "$LOGS/fit_$name.log")
          step "ext_$name" "$PY" scripts/build_external_store.py --encoder caevl_vlad --name "$name" \
               --weights "$CAEVL_DIR/$wf" --vlad-dir "$vdir" --aspects squash,native@cover --device "$DEVICE" --batch 256
        fi
      done ;;
    sweep)
      "$PY" scripts/caevl_specs.py
      # families are independent: SWEEP_JOBS (default 5) at a time; tune-split timings are not reported
      pids=()
      for f in "${FAMILIES[@]}"; do
        if [ -f "$RD/tune/sweeps/$f/results.csv" ]; then echo "sweep $f done"; continue; fi
        step "sweep_$f" "$PY" scripts/sweep.py "configs/sweeps/caevl/$f.json" --device "$DEVICE" &
        pids+=($!)
        while [ "$(jobs -rp | wc -l)" -ge "${SWEEP_JOBS:-5}" ]; do wait -n || true; done
      done
      wait
      for f in "${FAMILIES[@]}"; do
        [ -f "$RD/tune/sweeps/$f/results.csv" ] || { echo "sweep $f failed (see $LOGS/sweep_$f.log)" >&2; exit 1; }
      done ;;
    freeze)
      step freeze "$PY" scripts/freeze_sweep.py "${FAMILIES[@]}"
      cat "$LOGS/freeze.log" ;;
    dsmac)  # one call for all configs: the DSMAC disc correlation is computed once per frame
      step dsmac_tune "$PY" scripts/rerank_dsmac.py $(frozen_configs) --split tune --select --device "$DEVICE"
      grep "+dsmac \[tune\]" "$LOGS/dsmac_tune.log" ;;
    test)
      for c in $(frozen_configs); do   # one process per config: peak RSS / GPU memory per config
        id=$(basename "$c" .json)
        step "eval_test_$id" "$PY" scripts/evaluate.py "$c" --split test --device "$DEVICE"
        tail -1 "$LOGS/eval_test_$id.log"
      done
      step dsmac_test "$PY" scripts/rerank_dsmac.py $(frozen_configs) --split test --frozen --device "$DEVICE"
      grep "+dsmac \[test\]" "$LOGS/dsmac_test.log" ;;
    report)
      step report "$PY" scripts/caevl_report.py --caevl-dir "$CAEVL_DIR"
      cat RESULTS_caevl.md ;;
    materialise)
      step materialise "$PY" scripts/make_devset.py --materialise ;;
    fs_match_tune|fs_match_test)
      split=${s#fs_match_}
      if [ -f "fusion_sweep/results/$split/logs/match.done" ]; then
        echo "fusion_sweep match ($split) done"
      else
        step "fs_match_$split" "$PY" fusion_sweep/match.py --split "$split" --backend gpu --workers "${HC_WORKERS:-20}"
      fi ;;
    fs_select)
      step fs_select "$PY" fusion_sweep/ensemble.py --split tune --select
      tail -3 "$LOGS/fs_select.log" ;;
    fs_test)
      step fs_test "$PY" fusion_sweep/ensemble.py --split test --frozen
      tail -3 "$LOGS/fs_test.log" ;;
    fs_report)
      step fs_report "$PY" fusion_sweep/report.py
      cat fusion_sweep/results/RESULTS_fusion_sweep.md ;;
    *) echo "unknown step $s" >&2; exit 2 ;;
  esac
done
echo "$(date '+%F %T') ===== DONE: $STEPS"
