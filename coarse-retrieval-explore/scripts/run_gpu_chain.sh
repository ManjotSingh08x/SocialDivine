#!/usr/bin/env bash
# Run the GPU jobs one after another (the laptop GPU has 6 GB: never two at once). Each step is resumable or skips
# finished outputs, so the chain can be restarted after a crash. Logs: processed_data/logs/<step>.log
#
#   scripts/run_gpu_chain.sh            # everything after build_tiles
#   scripts/run_gpu_chain.sh fit feats  # only some steps: fit feats queries sdpre p0
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY="$HERE/../.venv/bin/python"
PROCESSED=${CRE_PROCESSED:-"$HERE/processed_data"}
cd "$HERE"
LOGS="$PROCESSED/logs"
mkdir -p "$LOGS"

[ -f "$PROCESSED/tiles.npy" ] || { echo "$PROCESSED/tiles.npy missing: run scripts/build_tiles.py first" >&2; exit 1; }

step() {  # step NAME CMD...
  local name=$1; shift
  echo "$(date '+%F %T') START $name: $*"
  if "$@" > "$LOGS/$name.log" 2>&1; then
    echo "$(date '+%F %T') DONE  $name"
  else
    echo "$(date '+%F %T') FAIL  $name (see $LOGS/$name.log)"; tail -20 "$LOGS/$name.log"; exit 1
  fi
}

STEPS=${*:-fit feats queries sdpre p0}
for s in $STEPS; do
  case $s in
    fit)     step fit_map_models "$PY" scripts/fit_map_models.py --device cuda ;;
    feats)   step build_features "$PY" scripts/build_features.py ;;
    queries) step build_query_features "$PY" scripts/build_query_features.py --split all --device cuda ;;
    sdpre)   step write_sd_preprocess "$PY" scripts/write_sd_preprocess.py ;;
    p0)      step eval_p0_tune "$PY" scripts/evaluate.py configs/p0_cls.json configs/p0_cls_pad.json \
               configs/p0_cls_native.json --split tune ;;
    *) echo "unknown step $s" >&2; exit 2 ;;
  esac
done
echo "$(date '+%F %T') CHAIN DONE: $STEPS"
