#!/usr/bin/env bash
# Kratos (RTX 5070 Ti) runner for fine_retrieval_v2/precision_and_epipolar_exp.py (tune-only).
#
# Defaults target Control v1 @ 100% (MS_lg_disk_pilot_p67_p100). Reuse on LightGlue v2 @ 100% by
# overriding ARM, EXT, LG, THR, SUBPIXEL=1, TAG via environment variables.
#
# Example (Control v1 @ 100%):
#   bash fine_retrieval_v2/kratos_precision_exp.sh
# Example (LightGlue v2 @ 100% once Pragyan finishes):
#   ARM=MS_lg_disk_p67_v2_p100 LG=fine_retrieval_exp/runs/lg_disk_p67_v2/ckpt_p100.pt \
#   SUBPIXEL=1 THR=120 TAG=lg_v2_p67_p100 bash fine_retrieval_v2/kratos_precision_exp.sh

set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd -- "$HERE/.." && pwd)"
ROOT="$(cd -- "$REPO/.." && pwd)"

PY="${PY:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY="$(command -v python3)"
fi

export PATH="$HOME/bin:$HOME/.local/bin:$ROOT/.venv/bin:$PATH"
export PYTHONPATH="$REPO/fine_sweep:$REPO/fine-retrieval-ablation${PYTHONPATH:+:$PYTHONPATH}"
export CRE_SAT="${CRE_SAT:-$ROOT/refdata/satellite/cartosat3_pan}"
export CRE_DRONE="${CRE_DRONE:-$ROOT/refdata/drone/d1}"
export CRE_PROCESSED="${CRE_PROCESSED:-$REPO/processed_data}"
export TORCH_HOME="${TORCH_HOME:-$REPO/fine-retrieval-ablation/weights/torch}"

MODE="${MODE:-all}"
ARM="${ARM:-MS_lg_disk_pilot_p67_p100}"
EXT="${EXT:-fine_retrieval_exp/runs/desc_disk_adapter/ckpt_p67.pt}"
LG="${LG:-fine_retrieval_exp/runs/lg_disk_pilot_p67/ckpt_p100.pt}"
MARGIN="${MARGIN:-m0.10}"
REFINE_MARGIN="${REFINE_MARGIN:-m0.05}"
SETTING="${SETTING:-0}"
THR="${THR:-120}"
TAG="${TAG:-control_v1_p100}"
SUBPIXEL="${SUBPIXEL:-0}"
LIMIT="${LIMIT:-}"

OUT_DIR="$HERE/results/precision_exp/$TAG"
mkdir -p "$OUT_DIR"
LOG_FILE="$OUT_DIR/run.log"

say() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$LOG_FILE"
}

say "Starting precision_and_epipolar_exp.py (mode=$MODE, arm=$ARM, thr=$THR, tag=$TAG)"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_LINE="$(nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader | head -n 1)"
  say "GPU status: $GPU_LINE"
fi

ARGS=(
  "$HERE/precision_and_epipolar_exp.py"
  "$MODE"
  --split tune
  --arm "$ARM"
  --ext "$EXT"
  --lg "$LG"
  --margin "$MARGIN"
  --refine-margin "$REFINE_MARGIN"
  --setting "$SETTING"
  --thr "$THR"
  --tag "$TAG"
)
if [[ "$SUBPIXEL" == "1" ]]; then
  ARGS+=(--subpixel)
fi
if [[ -n "$LIMIT" ]]; then
  ARGS+=(--limit "$LIMIT")
fi

cd "$REPO"
"$PY" "${ARGS[@]}" 2>&1 | tee -a "$LOG_FILE"
say "Done. Outputs saved under $OUT_DIR"
