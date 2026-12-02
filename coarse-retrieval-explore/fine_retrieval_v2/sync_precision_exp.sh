#!/usr/bin/env bash
# Laptop-side helper: sync ONLY the precision experiment files to Kratos without touching
# any running scripts or Drive overlay.tar, run unit tests + experiment on Kratos RTX 5070 Ti,
# and pull back compact JSON/Markdown summaries.
#
# Usage:
#   bash fine_retrieval_v2/sync_precision_exp.sh             # sync + test + run on Kratos
#   SYNC_ONLY=1 bash fine_retrieval_v2/sync_precision_exp.sh # sync files only

set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REMOTE_HOST="${REMOTE_HOST:-kratos}"
REMOTE_V2="${REMOTE_V2:-~/social/SocialDivine/coarse-retrieval-explore/fine_retrieval_v2}"
TAG="${TAG:-control_v1_p100}"
SYNC_ONLY="${SYNC_ONLY:-0}"

chmod +x "$HERE/precision_and_epipolar_exp.py" "$HERE/kratos_precision_exp.sh" "$HERE/sync_precision_exp.sh"

echo ">>> Syncing precision experiment files to ${REMOTE_HOST}:${REMOTE_V2} ..."
rsync -avz \
  "$HERE/precision_and_epipolar_exp.py" \
  "$HERE/kratos_precision_exp.sh" \
  "${REMOTE_HOST}:${REMOTE_V2}/"
rsync -avz \
  "$HERE/tests/test_precision_exp.py" \
  "${REMOTE_HOST}:${REMOTE_V2}/tests/"

if [[ "$SYNC_ONLY" == "1" ]]; then
  echo ">>> SYNC_ONLY=1 set; skipping remote run."
  exit 0
fi

echo ">>> Running pure-Python unit tests on Kratos ..."
ssh "$REMOTE_HOST" "cd ~/social/SocialDivine/coarse-retrieval-explore && ~/social/SocialDivine/.venv/bin/pytest fine_retrieval_v2/tests/test_v2_infra.py fine_retrieval_v2/tests/test_precision_exp.py -v"

echo ">>> Running precision_and_epipolar_exp on Kratos RTX 5070 Ti (tag=$TAG) ..."
ssh "$REMOTE_HOST" "cd ~/social/SocialDivine/coarse-retrieval-explore && MODE='${MODE:-all}' ARM='${ARM:-MS_lg_disk_pilot_p67_p100}' EXT='${EXT:-fine_retrieval_exp/runs/desc_disk_adapter/ckpt_p67.pt}' LG='${LG:-fine_retrieval_exp/runs/lg_disk_pilot_p67/ckpt_p100.pt}' THR='${THR:-120}' SUBPIXEL='${SUBPIXEL:-0}' TAG='${TAG}' bash fine_retrieval_v2/kratos_precision_exp.sh"

LOCAL_OUT="$HERE/results/precision_exp/$TAG"
mkdir -p "$LOCAL_OUT"
echo ">>> Pulling compact summaries back to $LOCAL_OUT ..."
rsync -avz --include='*.json' --include='*.md' --exclude='*' \
  "${REMOTE_HOST}:${REMOTE_V2}/results/precision_exp/${TAG}/" \
  "$LOCAL_OUT/"
