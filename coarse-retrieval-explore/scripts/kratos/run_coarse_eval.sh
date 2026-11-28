#!/usr/bin/env bash
# Whole coarse-retrieval evaluation on a GPU box, resumable (each step skips finished outputs):
#   ingest  unpack satellite zips (data -> data/satellite/cartosat3_pan) + scenes_index.csv
#   devset  100 tune / 400 test, priors offset up to 5 km
#   tiles   tiles + pyramids (CPU)
#   gpu     fit PCA/VLAD -> tile feature stores -> query features -> serve-equivalence preprocess -> P0
#   tune / test  evaluate every pipeline config, compare against p0_cls
# Usage (from the repo root): coarse-retrieval-explore/scripts/kratos/run_coarse_eval.sh [step ...]
# Set MIXVPR_WEIGHTS to an absolute checkpoint path to include MixVPR.
# Set CRE_CAEVL=1 for the fine-tuned CAEVL + DSMAC/CFOG/RIFT sweep.
# Expects the repo venv at <repo>/.venv. TILE_WORKERS (default 6): 16 workers with GDAL's default cache
# (5 % of RAM each) ran a 123 GB box out of memory on the 11 GB Cartosat GeoTIFFs.
set -euo pipefail
CRE=$(cd "$(dirname "$0")/../.." && pwd)
ROOT=$(dirname "$CRE")
PY="$ROOT/.venv/bin/python"
HERE="$CRE/scripts/kratos"
CONFIGS_REL=(configs/p0_cls.json configs/p0_cls_pad.json configs/p0_cls_native.json
             configs/p2_gem_L24.json configs/p2_vlad_L20.json
             configs/p1_cls_chamfer.json configs/p1_cls_mnn.json configs/p1_cls_grid_native.json
             "configs/frozen_v2/*.json")
if [ "${CRE_CAEVL:-0}" = 1 ]; then
  STEPS=${*:-ingest devset tiles caevl}
else
  STEPS=${*:-ingest devset tiles gpu tune test}
fi
cd "$CRE"
CONFIGS=(); for c in "${CONFIGS_REL[@]}"; do for f in $c; do CONFIGS+=("$f"); done; done   # glob after cd
if [ -n "${MIXVPR_WEIGHTS:-}" ]; then CONFIGS+=(configs/ext/x2_mixvpr.json); fi
if [ "${CRE_CAEVL:-0}" = 1 ]; then
  CAEVL_CONFIGS=(configs/ext/x*_caevl_*.json)
  WEIGHT_ROOT=${CRE_WEIGHT_ROOT:-"$ROOT/weights"}
  MIXVPR_DIR="$WEIGHT_ROOT/mixvpr-weights"
  DINO_LORA_DIR="$WEIGHT_ROOT/dinov3-weights"
  [ -d "$MIXVPR_DIR" ] || MIXVPR_DIR="$CRE/mixvpr-weights"
  [ -d "$DINO_LORA_DIR" ] || DINO_LORA_DIR="$CRE/dinov3-weights"
  if [ -z "${CRE_DINO_DIR:-}" ] && [ -f "$DINO_LORA_DIR/config.json" ]; then
    export CRE_DINO_DIR="$DINO_LORA_DIR"
  fi
  for dir in "$MIXVPR_DIR" "$DINO_LORA_DIR"; do
    [ -d "$dir" ] || { echo "Checkpoint directory missing: $dir" >&2; exit 1; }
  done
  backbone=${CRE_DINO_DIR:-"$ROOT/submission/models/dinov3"}
  [ -f "$backbone/config.json" ] || {
    echo "Set CRE_DINO_DIR to the frozen DINOv3 ViT-L/16 Hugging Face model directory. Checked $backbone." >&2
    exit 1
  }
fi
PROCESSED=${CRE_PROCESSED:-"$CRE/processed_data"}
REPORTS=${CRE_REPORTS:-"$CRE/results"}

build_caevl() {
  echo "===== CAEVL $1 $2"
  "$PY" -u -X faulthandler scripts/build_external_store.py --device cuda --batch "${CAEVL_BATCH:-8}" \
    --encoder "caevl_$1" --name "caevl_$1_$2" --weights "$3"
}

build_caevl_stores() {
  build_caevl mixvpr all "$MIXVPR_DIR/mixvpr_all_scenes_vicregl.pt"
  build_caevl mixvpr heldout "$MIXVPR_DIR/mixvpr_heldout_vicregl.pt"
  build_caevl dinov3 all "$DINO_LORA_DIR/dinov3_lora_all_scenes_vicregl.pt"
  build_caevl mixvpr all_stage1 "$MIXVPR_DIR/mixvpr_all_scenes_stage1_ae.pt"
  build_caevl mixvpr heldout_stage1 "$MIXVPR_DIR/mixvpr_heldout_stage1_ae.pt"
}

eval_caevl() {
  OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" scripts/evaluate_combinations.py "${CAEVL_CONFIGS[@]}" \
    --split "$1" --workers "${CAEVL_WORKERS:-6}" --pool-size "${CAEVL_POOL_SIZE:-128}"
}

for s in $STEPS; do
  echo "$(date "+%F %T") ===== $s"
  case $s in
    ingest) "$HERE/ingest_sat_zips.sh" && "$HERE/make_scenes_index.sh" ;;
    devset) [ -f "$PROCESSED/devset/manifest.json" ] && echo "devset exists" || "$PY" scripts/make_devset.py ;;
    tiles)  GDAL_CACHEMAX=512 "$PY" scripts/build_tiles.py --workers "${TILE_WORKERS:-6}" ;;
    caevl)  [ "${CRE_CAEVL:-0}" = 1 ] || { echo "Set CRE_CAEVL=1 to run the CAEVL sweep" >&2; exit 1; }
            "$PY" -c 'import scipy'
            build_caevl_stores
            eval_caevl all ;;
    gpu)    if [ "${CRE_CAEVL:-0}" = 1 ]; then
              build_caevl_stores
              continue
            fi
            bash scripts/run_gpu_chain.sh
            # frozen_v2 configs with level_policy "cover" + aspect "native" read queries/native@cover
            "$PY" scripts/build_query_features.py --aspects native --split all --device cuda --level-policy cover
            if [ -n "${MIXVPR_WEIGHTS:-}" ]; then
              "$PY" scripts/build_external_store.py --encoder mixvpr --weights "$MIXVPR_WEIGHTS" --device cuda --batch 16
            fi ;;
    tune|test)
            if [ "${CRE_CAEVL:-0}" = 1 ]; then
              eval_caevl "$s"
              continue
            fi
            "$PY" scripts/evaluate.py "${CONFIGS[@]}" --split "$s" --device cuda
            compare=()
            for c in "${CONFIGS[@]}"; do
              n=$(basename "$c" .json)
              if [ "$n" != p0_cls ]; then compare+=("$REPORTS/$s/$n"); fi
            done
            "$PY" scripts/compare.py "$REPORTS/$s/p0_cls" "${compare[@]}" || true
            "$PY" scripts/render_report.py --split "$s" || true ;;
    *) echo "unknown step $s" >&2; exit 2 ;;
  esac
done
echo "$(date "+%F %T") ===== DONE: $STEPS"
