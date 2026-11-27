#!/usr/bin/env bash
# Whole coarse-retrieval evaluation on a GPU box, resumable (each step skips finished outputs):
#   ingest  unpack satellite zips (refdata/incoming -> refdata/satellite/cartosat3_pan) + scenes_index.csv
#   devset  100 tune / 400 test, priors offset up to 5 km
#   tiles   tiles + pyramids (CPU)
#   gpu     fit PCA/VLAD -> tile feature stores -> query features -> serve-equivalence preprocess -> P0
#   tune / test  evaluate every pipeline config, compare against p0_cls
# Usage (from the repo root): coarse-retrieval-explore/scripts/kratos/run_coarse_eval.sh [step ...]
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
STEPS=${*:-ingest devset tiles gpu tune test}
cd "$CRE"
CONFIGS=(); for c in "${CONFIGS_REL[@]}"; do for f in $c; do CONFIGS+=("$f"); done; done   # glob after cd
for s in $STEPS; do
  echo "$(date "+%F %T") ===== $s"
  case $s in
    ingest) "$HERE/ingest_sat_zips.sh" && "$HERE/make_scenes_index.sh" ;;
    devset) [ -f processed_data/devset/frames.csv ] && echo "devset exists" || "$PY" scripts/make_devset.py ;;
    tiles)  GDAL_CACHEMAX=512 "$PY" scripts/build_tiles.py --workers "${TILE_WORKERS:-6}" ;;
    gpu)    bash scripts/run_gpu_chain.sh
            # frozen_v2 configs with level_policy "cover" + aspect "native" read queries/native@cover
            "$PY" scripts/build_query_features.py --aspects native --split all --device cuda --level-policy cover ;;
    tune|test)
            "$PY" scripts/evaluate.py "${CONFIGS[@]}" --split "$s" --device cuda
            "$PY" scripts/compare.py "results/$s/p0_cls" $(for c in "${CONFIGS[@]}"; do n=$(basename "$c" .json); [ "$n" = p0_cls ] || echo "results/$s/$n"; done) || true
            "$PY" scripts/render_report.py --split "$s" || true ;;
    *) echo "unknown step $s" >&2; exit 2 ;;
  esac
done
echo "$(date "+%F %T") ===== DONE: $STEPS"
