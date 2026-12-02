#!/usr/bin/env bash
# Pragyan shared H100 NVL (96 GB) runner for LightGlue v2 on 67%-Trained DISK (`lg_disk_p67_v2`).
# Resumes seamlessly from the newest Drive checkpoint (`last.pt`, >= 150k/300k pairs), uses the
# existing local 120-shard bank at ~/flame/fre_drive/fre/bank (zero extra bank disk), cleans
# /tmp/fre_ms_cache_flame after completion, and mirrors checkpoints, logs, milestones, and full
# 360-row per-query `frames_*.csv` directly to Google Drive.
set -uo pipefail

export PATH="$HOME/flame/SocialDivine/.venv/bin:$HOME/flame/bin:$PATH"
REPO="$HOME/flame/fre_repo/coarse-retrieval-explore"
FRE="$REPO/fine_retrieval_exp"
PY="$HOME/flame/SocialDivine/.venv/bin/python"
RC="$HOME/flame/bin/rclone"
BANK="$HOME/flame/fre_drive/fre/bank"
LOG_DIR="$HOME/flame/fre_drive/logs"
mkdir -p "$LOG_DIR"

source "$REPO/fine-retrieval-ablation/colab/env.sh"

NAME="lg_disk_p67_v2"
SAMPLES="${PILOT_SAMPLES:-300000}"
CROP="${PILOT_CROP:-768}"
SHIFT_FRAC="${PILOT_SHIFT_FRAC:-0.40}"
MAX_KP="${PILOT_MAX_KP:-2048}"
P_NEG="${PILOT_P_NEG:-0.25}"
LOG_FILE="$LOG_DIR/pragyan_${NAME}.log"

say() { printf '%s [pragyan_h100] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG_FILE"; }

cd "$FRE" || { say "ABORT: missing $FRE"; exit 1; }
mkdir -p "runs/$NAME" "runs/desc_disk_adapter" "results/milestones"

n=$(ls "$BANK"/shard_*.npz 2>/dev/null | wc -l)
say "bank: $n shards at $BANK"
[ "$n" -eq 120 ] || { say "ABORT: expected 120 bank shards, got $n"; exit 1; }

# Match Colab's exact --extractor path ("runs/pilot_src/ckpt_p67.pt") so save_cfg config.json matches 100%
mkdir -p "runs/pilot_src"
if [ ! -f "runs/desc_disk_adapter/ckpt_p67.pt" ]; then
  say "pulling runs/desc_disk_adapter/ckpt_p67.pt from Drive"
  "$RC" copyto "gdrive:socialdivine/fre/live/desc_disk_adapter/ckpt_p67.pt" "runs/desc_disk_adapter/ckpt_p67.pt" || { say "ABORT: missing desc ckpt_p67.pt"; exit 1; }
fi
ln -sf "../desc_disk_adapter/ckpt_p67.pt" "runs/pilot_src/ckpt_p67.pt"
EXT="runs/pilot_src/ckpt_p67.pt"

# Pull newest checkpoint/logs from Drive live/$NAME before resuming
say "pulling newest checkpoints/logs for $NAME from Drive..."
"$RC" copy "gdrive:socialdivine/fre/live/$NAME" "runs/$NAME" \
  --include 'last.pt' --include 'best.pt' --include 'ckpt_p*.pt' \
  --include 'config.json' --include 'log.jsonl' --update 2>/dev/null || true
"$RC" copy "gdrive:socialdivine/fre/runs/$NAME" "runs/$NAME" \
  --include 'log.jsonl' --include 'config.json' --update 2>/dev/null || true
rm -f "runs/$NAME/OWNER"

# Target 50-60 GB VRAM on Pragyan H100 NVL (micro-batch 24 -> ~50.5 GB active / ~55 GB reserved, effective batch ~46)
# and 12 DataLoader workers (192 CPUs / 251 GB RAM available) to keep the H100 well-fed.
export FRE_VRAM_FRAC="${FRE_VRAM_FRAC:-0.58}"
export FRE_LOADER_WORKERS="${FRE_LOADER_WORKERS:-12}"
export FRE_OWNER_STALE_MIN="${FRE_OWNER_STALE_MIN:-45}"
export WORKERS="${WORKERS:-4}"
export THREADS="${THREADS:-2}"
export FRE_LOCAL_CACHE="/tmp/fre_ms_cache_flame_${NAME}"
mkdir -p "$FRE_LOCAL_CACHE"
export FRE_SYNC_CMD="$RC copy {dir} gdrive:socialdivine/fre/live/{name} --exclude '*.tmp' --exclude '*.tmp.*' --exclude 'OWNER'"

sync_drive_bg() {
  [ -f "$FRE/runs/$NAME/log.jsonl" ] && timeout 45 "$RC" copyto "$FRE/runs/$NAME/log.jsonl" "gdrive:socialdivine/fre/runs/$NAME/log.jsonl" 2>/dev/null || true
  [ -f "$FRE/runs/$NAME/config.json" ] && timeout 45 "$RC" copyto "$FRE/runs/$NAME/config.json" "gdrive:socialdivine/fre/runs/$NAME/config.json" 2>/dev/null || true
  for dst in "gdrive:socialdivine/fre/results/milestones" "gdrive:socialdivine/fre/results_pilot/milestones"; do
    timeout 120 "$RC" copy "$FRE/results/milestones" "$dst" \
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
trap 'kill "$SYNC_PID" 2>/dev/null || true; rm -rf "$FRE_LOCAL_CACHE" 2>/dev/null || true' EXIT

say "starting LightGlue v2 on Pragyan H100 NVL: name=$NAME ext=$EXT samples=$SAMPLES crop=$CROP shift=$SHIFT_FRAC max_kp=$MAX_KP p_neg=$P_NEG"
if "$PY" train.py lg \
    --feature disk \
    --extractor "$EXT" \
    --samples "$SAMPLES" \
    --crop "$CROP" \
    --crop-shift-frac "$SHIFT_FRAC" \
    --max-kp-train "$MAX_KP" \
    --p-neg "$P_NEG" \
    --subpixel \
    --zero-pad \
    --thermal-aug-v2 \
    --bank "$BANK" \
    --out "runs/$NAME" >> "$LOG_FILE" 2>&1; then
  rc=0
else
  rc=$?
  say "training exited non-zero (exit $rc)"
fi

while pgrep -f "[m]ilestone_eval.py.*${NAME}" >/dev/null 2>&1; do
  say "waiting for background milestone evaluations for $NAME"
  sleep 60
done

sync_drive_bg
timeout 180 "$RC" copy "$FRE/runs/$NAME" "gdrive:socialdivine/fre/live/$NAME" \
  --exclude '*.tmp' --exclude '*.tmp.*' --exclude 'OWNER' 2>/dev/null || true
rm -rf "$FRE_LOCAL_CACHE" 2>/dev/null || true

if [ "$rc" -eq 0 ]; then
  date -u +%FT%TZ | timeout 30 "$RC" rcat "gdrive:socialdivine/fre/runs/PILOT_DONE_${NAME}" 2>/dev/null || true
  say "LightGlue v2 ($NAME) complete on Pragyan H100 (PILOT_DONE_${NAME} written to Drive)"
else
  say "ERROR: Pragyan training exited non-zero (exit $rc); NOT writing PILOT_DONE_${NAME}"
  exit "$rc"
fi
