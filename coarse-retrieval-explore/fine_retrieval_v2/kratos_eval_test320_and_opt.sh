#!/usr/bin/env bash
# Kratos RTX 5070 Ti runner:
#   1) Pulls lg_disk_p67_v2 checkpoints (ckpt_p33, best, ckpt_p67, ckpt_p100) from Drive
#   2) Runs held-out test-320 benchmark (SP+LG, F_disk, LG v1 ckpts, LG v2 ckpts)
#   3) Runs strictly tune-only optimization discovery sweep on lg_disk_p67_v2
#
# Usage:
#   MODE=all bash fine_retrieval_v2/kratos_eval_test320_and_opt.sh
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd -- "$HERE/.." && pwd)"
ROOT="$(cd -- "$REPO/.." && pwd)"
FRE="$REPO/fine_retrieval_exp"

PY="${PY:-$ROOT/.venv/bin/python}"
[ -x "$PY" ] || PY="$(command -v python3)"

export PATH="$HOME/bin:$HOME/.local/bin:$ROOT/.venv/bin:$PATH"
export PYTHONPATH="$REPO/fine_sweep:$REPO/fine-retrieval-ablation${PYTHONPATH:+:$PYTHONPATH}"
export CRE_SAT="${CRE_SAT:-$ROOT/refdata/satellite/cartosat3_pan}"
export CRE_DRONE="${CRE_DRONE:-$ROOT/refdata/drone/d1}"
export CRE_PROCESSED="${CRE_PROCESSED:-$REPO/processed_data}"
export TORCH_HOME="${TORCH_HOME:-$REPO/fine-retrieval-ablation/weights/torch}"

MODE="${MODE:-all}"
OUT_DIR="$HERE/results/test320_and_opt"
mkdir -p "$OUT_DIR" "$FRE/runs/lg_disk_p67_v2"
LOG_FILE="$OUT_DIR/run_${MODE}.log"

say() { printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$LOG_FILE"; }

say "Syncing lg_disk_p67_v2 checkpoints from Drive to $FRE/runs/lg_disk_p67_v2 ..."
rclone copy "gdrive:socialdivine/fre/live/lg_disk_p67_v2" "$FRE/runs/lg_disk_p67_v2" \
  --include 'ckpt_p33.pt' --include 'ckpt_p67.pt' --include 'ckpt_p100.pt' --include 'best.pt' --update 2>&1 | tee -a "$LOG_FILE"
ls -lh "$FRE/runs/lg_disk_p67_v2/"*.pt 2>&1 | tee -a "$LOG_FILE"

if command -v nvidia-smi >/dev/null 2>&1; then
  say "GPU: $(nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader | head -n 1)"
fi

cd "$REPO"
say "Launching eval_test320_and_tune_opt.py $MODE ..."
"$PY" "$HERE/eval_test320_and_tune_opt.py" "$MODE" 2>&1 | tee -a "$LOG_FILE"
say "FINISHED ($MODE). Summaries at $OUT_DIR"
