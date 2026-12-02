#!/usr/bin/env bash
# Pragyan H100 NVL trainer/resumer for LightGlue v2 on Base DISK "epipolar" (`lg_disk_epipolar_v2`).
# IMPORTANT: Check `nvidia-smi` before running — only launch when Pragyan H100 is idle/free!
# Keeps --batch 16 (matched to peak real-drone precision) with ~30-45 GB fast micro-batching.
set -uo pipefail

export PATH="$HOME/flame/SocialDivine/.venv/bin:$HOME/flame/bin:$PATH"
REPO="$HOME/flame/fre_repo/coarse-retrieval-explore"
FRE="$REPO/fine_retrieval_exp"
PY="$HOME/flame/SocialDivine/.venv/bin/python"
RC="$HOME/flame/bin/rclone"
LOG_DIR="$HOME/flame/fre_drive/logs"
mkdir -p "$LOG_DIR"

source "$REPO/fine-retrieval-ablation/colab/env.sh"
export PYTHONPATH="$REPO/fine_sweep:$REPO/fine-retrieval-ablation${PYTHONPATH:+:$PYTHONPATH}"
export FRE_LOCAL_CACHE="/tmp/fre_ms_cache_flame_epipolar_v2"
mkdir -p "$FRE_LOCAL_CACHE"

NAME="lg_disk_epipolar_v2"
SAMPLES="${PILOT_SAMPLES:-300000}"
BATCH="${PILOT_BATCH:-16}"
CROP="${PILOT_CROP:-768}"
SHIFT_FRAC="${PILOT_SHIFT_FRAC:-0.40}"
MAX_KP="${PILOT_MAX_KP:-2048}"
P_NEG="${PILOT_P_NEG:-0.25}"
BANK="${LG_V2_BANK:-$HOME/flame/fre_drive/fre/bank}"
LOG_FILE="$LOG_DIR/pragyan_${NAME}.log"

say() { printf '%s [pragyan_epipolar_v2] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG_FILE"; }

cd "$FRE" || { say "ABORT: missing $FRE"; exit 1; }
mkdir -p "runs/$NAME"

timeout 120 "$RC" copy "gdrive:socialdivine/fre/live/$NAME" "runs/$NAME" \
  --include 'last.pt' --include 'best.pt' --include 'ckpt_p*.pt' \
  --include 'config.json' --include 'log.jsonl' --update 2>/dev/null || true
rm -f "runs/$NAME/OWNER"

export FRE_VRAM_FRAC="${FRE_VRAM_FRAC:-0.45}"
export FRE_LOADER_WORKERS="${FRE_LOADER_WORKERS:-12}"
export FRE_OWNER_STALE_MIN="${FRE_OWNER_STALE_MIN:-45}"
export FRE_SYNC_CMD="$RC copy {dir} gdrive:socialdivine/fre/live/{name} --exclude '*.tmp' --exclude '*.tmp.*' --exclude 'OWNER'"

sync_drive_bg() {
  [ -f "$FRE/runs/$NAME/log.jsonl" ] && timeout 45 "$RC" copyto "$FRE/runs/$NAME/log.jsonl" "gdrive:socialdivine/fre/runs/$NAME/log.jsonl" 2>/dev/null || true
  [ -f "$FRE/runs/$NAME/config.json" ] && timeout 45 "$RC" copyto "$FRE/runs/$NAME/config.json" "gdrive:socialdivine/fre/runs/$NAME/config.json" 2>/dev/null || true
  for dst in "gdrive:socialdivine/fre/results/milestones" "gdrive:socialdivine/fre/results_pilot/milestones"; do
    timeout 90 "$RC" copy "$FRE/results/milestones" "$dst" \
      --include "MS_${NAME}_*.json" \
      --include "gate_MS_${NAME}_*.csv" \
      --include "frames_MS_${NAME}_*.csv" \
      --exclude '*.tmp*' 2>/dev/null || true
  done
}

(
  while true; do
    sleep 120
    sync_drive_bg
  done
) &
SYNC_PID=$!

cleanup() {
  [ -n "${SYNC_PID:-}" ] && kill "$SYNC_PID" 2>/dev/null || true
  rm -rf "$FRE_LOCAL_CACHE" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

say "starting LightGlue v2 on DISK epipolar (Pragyan H100): name=$NAME batch=$BATCH samples=$SAMPLES"
"$PY" train.py lg \
  --feature disk \
  --extractor official \
  --disk-weights epipolar \
  --samples "$SAMPLES" \
  --batch "$BATCH" \
  --crop "$CROP" \
  --crop-shift-frac "$SHIFT_FRAC" \
  --max-kp-train "$MAX_KP" \
  --p-neg "$P_NEG" \
  --subpixel \
  --zero-pad \
  --thermal-aug-v2 \
  --bank "$BANK" \
  --out "runs/$NAME" >> "$LOG_FILE" 2>&1
rc=$?

while pgrep -f "[m]ilestone_eval.py.*${NAME}" >/dev/null 2>&1; do
  say "waiting for background milestone evaluations for $NAME"
  sleep 60
done

sync_drive_bg
timeout 180 "$RC" copy "$FRE/runs/$NAME" "gdrive:socialdivine/fre/live/$NAME" \
  --exclude '*.tmp' --exclude '*.tmp.*' --exclude 'OWNER' 2>/dev/null || true

if [ "$rc" -eq 0 ]; then
  date -u +%FT%TZ | timeout 30 "$RC" rcat "gdrive:socialdivine/fre/runs/PILOT_DONE_${NAME}" 2>/dev/null || true
  say "LightGlue v2 ($NAME) complete on Pragyan H100 (PILOT_DONE_${NAME} written to Drive)"
else
  say "ERROR: Pragyan training exited non-zero (exit $rc)"
  exit "$rc"
fi
