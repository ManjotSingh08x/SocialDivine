#!/usr/bin/env bash
# Kratos RTX 5070 Ti interim trainer for LightGlue v2 on Base Official DISK (`lg_disk_official_v2`).
# Uses the EXACT same LightGlue v2 recipe as Colab (`colab_lg_v2.sh`) so checkpoints (`last.pt`)
# hand off seamlessly to Colab the moment `kratos_keeper_v2.sh` acquires a Colab GPU (H100/A100/G4).
# If no Colab GPU becomes available, this script trains cleanly through 300k pairs + 33/67/100% evals
# directly on Kratos and writes `PILOT_DONE_lg_disk_official_v2` to Google Drive.
set -uo pipefail

export PATH="$HOME/bin:$HOME/.local/bin:$HOME/social/SocialDivine/.venv/bin:$PATH"
REPO="$HOME/social/SocialDivine/coarse-retrieval-explore"
FRE="$REPO/fine_retrieval_exp"
PY="$HOME/social/SocialDivine/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"
PACK="$HOME/.cache/socialdivine_colab_pack"
mkdir -p "$PACK" "$FRE/results/logs"

export PYTHONPATH="$REPO/fine_sweep:$REPO/fine-retrieval-ablation${PYTHONPATH:+:$PYTHONPATH}"
export CRE_SAT="$HOME/social/SocialDivine/refdata/satellite/cartosat3_pan"
export CRE_DRONE="$HOME/social/SocialDivine/refdata/drone/d1"
export CRE_PROCESSED="$REPO/processed_data"
export TORCH_HOME="$REPO/fine-retrieval-ablation/weights/torch"

NAME="lg_disk_official_v2"
SAMPLES="${PILOT_SAMPLES:-300000}"
CROP="${PILOT_CROP:-768}"
SHIFT_FRAC="${PILOT_SHIFT_FRAC:-0.40}"
MAX_KP="${PILOT_MAX_KP:-2048}"
P_NEG="${PILOT_P_NEG:-0.25}"
BANK="${LG_V2_BANK:-$HOME/social/fre_drive/fre/bank}"
LOG_FILE="$PACK/kratos_train_${NAME}.log"
HANDOFF_FLAG="$PACK/handed_off_${NAME}"

say() { printf '%s [kratos_lg_v2] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG_FILE"; }

if [ -f "$HANDOFF_FLAG" ]; then
  say "handoff flag present ($HANDOFF_FLAG) — run owned by Colab; exiting cleanly."
  exit 0
fi

cd "$FRE" || { say "ABORT: missing $FRE"; exit 1; }
mkdir -p "runs/$NAME"

n=$(ls "$BANK"/shard_*.npz 2>/dev/null | wc -l)
say "bank: $n shards at $BANK"
[ "$n" -eq 120 ] || { say "ABORT: expected 120 bank shards, got $n"; exit 1; }

# Pull any newer checkpoint from Drive before resuming (in case Colab ran earlier and dropped)
timeout 120 rclone copy "gdrive:socialdivine/fre/live/$NAME" "runs/$NAME" \
  --include 'last.pt' --include 'best.pt' --include 'ckpt_p*.pt' \
  --include 'config.json' --include 'log.jsonl' --update 2>/dev/null || true
rm -f "runs/$NAME/OWNER"

export FRE_VRAM_FRAC="${FRE_VRAM_FRAC:-0.72}"
export FRE_LOADER_WORKERS="${FRE_LOADER_WORKERS:-6}"
export FRE_OWNER_STALE_MIN="${FRE_OWNER_STALE_MIN:-45}"
export WORKERS="${WORKERS:-2}"
export THREADS="${THREADS:-2}"
export FRE_SYNC_CMD="rclone copy {dir} gdrive:socialdivine/fre/live/{name} --exclude '*.tmp' --exclude '*.tmp.*' --exclude 'OWNER'"

sync_drive_bg() {
  [ -f "$FRE/runs/$NAME/log.jsonl" ] && timeout 45 rclone copyto "$FRE/runs/$NAME/log.jsonl" "gdrive:socialdivine/fre/runs/$NAME/log.jsonl" 2>/dev/null || true
  [ -f "$FRE/runs/$NAME/config.json" ] && timeout 45 rclone copyto "$FRE/runs/$NAME/config.json" "gdrive:socialdivine/fre/runs/$NAME/config.json" 2>/dev/null || true
  for dst in "gdrive:socialdivine/fre/results/milestones" "gdrive:socialdivine/fre/results_pilot/milestones"; do
    timeout 90 rclone copy "$FRE/results/milestones" "$dst" \
      --include "MS_${NAME}_*.json" \
      --include "gate_MS_${NAME}_*.csv" \
      --include "frames_MS_${NAME}_*.csv" \
      --exclude '*.tmp*' 2>/dev/null || true
  done
}

(
  while true; do
    sleep 120
    [ -f "$HANDOFF_FLAG" ] && break
    sync_drive_bg
  done
) &
SYNC_PID=$!

TRAIN_PID=""
cleanup() {
  [ -n "${SYNC_PID:-}" ] && kill "$SYNC_PID" 2>/dev/null || true
  if [ -n "${TRAIN_PID:-}" ] && kill -0 "$TRAIN_PID" 2>/dev/null; then
    kill -TERM "$TRAIN_PID" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      kill -0 "$TRAIN_PID" 2>/dev/null || break
      sleep 1
    done
  fi
}
trap cleanup EXIT INT TERM

say "starting LightGlue v2 on Kratos RTX 5070 Ti: name=$NAME ext=official samples=$SAMPLES crop=$CROP shift=$SHIFT_FRAC max_kp=$MAX_KP p_neg=$P_NEG"
"$PY" train.py lg \
  --feature disk \
  --extractor official \
  --samples "$SAMPLES" \
  --crop "$CROP" \
  --crop-shift-frac "$SHIFT_FRAC" \
  --max-kp-train "$MAX_KP" \
  --p-neg "$P_NEG" \
  --subpixel \
  --zero-pad \
  --thermal-aug-v2 \
  --bank "$BANK" \
  --out "runs/$NAME" >> "$LOG_FILE" 2>&1 &
TRAIN_PID=$!
wait "$TRAIN_PID"
rc=$?
TRAIN_PID=""

[ -n "${SYNC_PID:-}" ] && kill "$SYNC_PID" 2>/dev/null || true
SYNC_PID=""

if [ -f "$HANDOFF_FLAG" ]; then
  say "stopped cleanly for Colab handoff (exit $rc); keeper will flush checkpoints to Drive."
  exit 0
fi

while pgrep -f "[m]ilestone_eval.py.*${NAME}" >/dev/null 2>&1; do
  say "waiting for background milestone evaluations for $NAME"
  sleep 60
done

sync_drive_bg
timeout 180 rclone copy "$FRE/runs/$NAME" "gdrive:socialdivine/fre/live/$NAME" \
  --exclude '*.tmp' --exclude '*.tmp.*' --exclude 'OWNER' 2>/dev/null || true

if [ "$rc" -eq 0 ]; then
  date -u +%FT%TZ | timeout 30 rclone rcat "gdrive:socialdivine/fre/runs/PILOT_DONE_${NAME}" 2>/dev/null || true
  say "LightGlue v2 ($NAME) complete on Kratos (PILOT_DONE_${NAME} written to Drive)"
else
  say "ERROR: Kratos training exited non-zero (exit $rc); NOT writing PILOT_DONE_${NAME}"
  exit "$rc"
fi
