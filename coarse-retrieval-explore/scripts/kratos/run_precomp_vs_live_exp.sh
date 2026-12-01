#!/usr/bin/env bash
# Run the precomputed-tiles (evaluate_combinations.py) vs live-crop (fusion_sweep/match.py)
# comparison on MixVPR + CFOG + RIFT on the remote GPU PC.
#
# Usage (from repo root or coarse-retrieval-explore/):
#   bash coarse-retrieval-explore/scripts/kratos/run_precomp_vs_live_exp.sh [--limit 50] [--pool-size 128] [--backend gpu]
set -euo pipefail

CRE=$(cd "$(dirname "$0")/../.." && pwd)
ROOT=$(dirname "$CRE")
PY="${PY:-$ROOT/.venv/bin/python}"
[ -x "$PY" ] || PY="python3"

cd "$CRE"
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$PY" -u scripts/exp_precomputed_vs_live_crop.py \
  --config "${MIXVPR_CFG:-configs/ext/x3_caevl_mixvpr_all.json}" \
  --split "${SPLIT:-test}" \
  --pool-size "${POOL_SIZE:-128}" \
  --backend "${BACKEND:-gpu}" \
  --workers "${WORKERS:-6}" \
  "$@"
