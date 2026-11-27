#!/usr/bin/env bash
# Run latency_breakdown.py on the Orin inside the submission image, with the harness's container flags and mounts.
#   run_lat.sh N_FRAMES OUT_NAME CODE_DIR DATASET_DIR [MAP_DIR MODELS_DIR PREPROCESS_DIR]
# Output: $OUT_DIR (default ~/xo/lat)/OUT_NAME (csv). Summarise with: python3 lat_table.py OUT.csv
set -euo pipefail
N=$1; OUT=$2; CODE=$3; DS=$4
MAP=${5:-$HOME/xo/carto_map}; MODELS=${6:-$HOME/xo/models}; PRE=${7:-$HOME/xo/pre_carto}
OUT_DIR=${OUT_DIR:-$HOME/xo/lat}; HERE=$(cd "$(dirname "$0")" && pwd)
IMAGE=${IMAGE:-team4389:mid2}
mkdir -p "$OUT_DIR"
sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true
docker run --rm --network none --read-only --tmpfs /tmp:size=8g,exec -e HOME=/tmp --shm-size=2g --runtime nvidia \
  -e LAT_RERANK_N="${LAT_RERANK_N:-128}" -e LAT_TOP_K="${LAT_TOP_K:-64}" \
  -v "$MAP":/data/map:ro -v "$CODE":/data/code:ro -v "$MODELS":/data/models:ro -v "$PRE":/data/preprocess:ro \
  -v "$DS":/data/dataset:ro -v "$HERE":/data/tools:ro -v "$OUT_DIR":/data/out \
  --entrypoint python3 "$IMAGE" /data/tools/latency_breakdown.py "$N" "/data/out/$OUT"
