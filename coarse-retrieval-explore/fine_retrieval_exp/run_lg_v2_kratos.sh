#!/usr/bin/env bash
# Kratos RTX 5070 Ti launcher for High-ROI LightGlue v2 on frozen official DISK (fine_matcher_research.md Tier 1 #1):
#   - Zero-shot official DISK (0 extra extractor FLOPs on Jetson)
#   - 25% hard-negative wrong-tile pairs (--p-neg 0.25) -> calibrates matchability & guards against -20 wrong answers
#   - Larger crops (--crop 768) + realistic coarse-candidate shift (--crop-shift-frac 0.40) -> removes 512 center bias
#   - Full inference keypoint count (--max-kp-train 2048)
#   - Resumable 5% checkpoints + milestone JSONs synced to Drive; 300k pairs (apples-to-apples vs p67/p33)
#
# Launch on kratos:
#   tmux new -d -s lg_v2 'bash ~/social/SocialDivine/coarse-retrieval-explore/fine_retrieval_exp/run_lg_v2_kratos.sh'
set -uo pipefail
export PATH="$HOME/bin:$HOME/social/SocialDivine/.venv/bin:$PATH"
REPO="$HOME/social/SocialDivine/coarse-retrieval-explore"
FRE="$REPO/fine_retrieval_exp"
export PYTHONPATH="$REPO/fine_sweep:$REPO/fine-retrieval-ablation${PYTHONPATH:+:$PYTHONPATH}"
export CRE_SAT="$HOME/social/SocialDivine/refdata/satellite/cartosat3_pan"
export CRE_DRONE="$HOME/social/SocialDivine/refdata/drone/d1"
export CRE_PROCESSED="$REPO/processed_data"
export TORCH_HOME="$HOME/social/SocialDivine/coarse-retrieval-explore/fine-retrieval-ablation/weights/torch"

NAME="${LG_V2_NAME:-lg_disk_official_v2}"
SAMPLES="${LG_V2_SAMPLES:-300000}"
CROP="${LG_V2_CROP:-768}"
SHIFT_FRAC="${LG_V2_SHIFT_FRAC:-0.40}"
MAX_KP="${LG_V2_MAX_KP:-2048}"
P_NEG="${LG_V2_P_NEG:-0.25}"
BANK="${LG_V2_BANK:-$HOME/social/fre_drive/fre/bank}"
LOG_DIR="$FRE/results/logs"
mkdir -p "$LOG_DIR" "$FRE/runs/$NAME"

say() { echo "$(date '+%F %T') [lg_v2] $*" | tee -a "$LOG_DIR/${NAME}.log"; }

cd "$FRE"
n=$(ls "$BANK"/shard_*.npz 2>/dev/null | wc -l)
say "bank: $n shards at $BANK"
[ "$n" -eq 120 ] || { say "ABORT: expected 120 bank shards, found $n"; exit 1; }

export FRE_VRAM_FRAC="${FRE_VRAM_FRAC:-0.75}"
export FRE_LOADER_WORKERS="${FRE_LOADER_WORKERS:-6}"
export FRE_OWNER_STALE_MIN="${FRE_OWNER_STALE_MIN:-45}"
export FRE_SYNC_CMD="rclone copy {dir} gdrive:socialdivine/fre/live/{name} --exclude '*.tmp' --exclude '*.tmp.*'"

# Background Drive mirror for live log.jsonl and any landed milestone JSONs (every 120s)
(
  while true; do
    [ -f "$FRE/runs/$NAME/log.jsonl" ] && rclone copyto "$FRE/runs/$NAME/log.jsonl" "gdrive:socialdivine/fre/runs/$NAME/log.jsonl" 2>/dev/null || true
    rclone copy "$FRE/results/milestones" "gdrive:socialdivine/fre/results/milestones" --include "MS_${NAME}_*.json" --include "gate_MS_${NAME}_*.csv" 2>/dev/null || true
    sleep 120
  done
) &
SYNC_PID=$!
trap 'kill "$SYNC_PID" 2>/dev/null || true' EXIT

say "starting train.py lg: name=$NAME samples=$SAMPLES crop=$CROP shift_frac=$SHIFT_FRAC max_kp=$MAX_KP p_neg=$P_NEG"
if python3 train.py lg \
    --feature disk \
    --extractor official \
    --samples "$SAMPLES" \
    --crop "$CROP" \
    --crop-shift-frac "$SHIFT_FRAC" \
    --max-kp-train "$MAX_KP" \
    --p-neg "$P_NEG" \
    --bank "$BANK" \
    --out "runs/$NAME" >> "$LOG_DIR/${NAME}.log" 2>&1; then
  rc=0
else
  rc=$?
  say "training exited non-zero (exit $rc)"
fi

while pgrep -f "[m]ilestone_eval.py.*${NAME}" >/dev/null; do
  say "waiting for milestone evaluations for $NAME"
  sleep 60
done

# Final sync to Drive
[ -f "$FRE/runs/$NAME/log.jsonl" ] && rclone copyto "$FRE/runs/$NAME/log.jsonl" "gdrive:socialdivine/fre/runs/$NAME/log.jsonl" 2>/dev/null || true
rclone copy "$FRE/runs/$NAME" "gdrive:socialdivine/fre/live/$NAME" --exclude '*.tmp' --exclude '*.tmp.*' 2>/dev/null || true
rclone copy "$FRE/results/milestones" "gdrive:socialdivine/fre/results/milestones" --include "MS_${NAME}_*.json" --include "gate_MS_${NAME}_*.csv" 2>/dev/null || true

if [ "$rc" -eq 0 ]; then
  date -u +%FT%TZ | rclone rcat "gdrive:socialdivine/fre/runs/PILOT_DONE_${NAME}" 2>/dev/null || true
  date -u +%FT%TZ > "$FRE/runs/PILOT_DONE_${NAME}"
  say "High-ROI LightGlue v2 ($NAME) complete"
else
  say "training failed (exit $rc); NOT writing PILOT_DONE_${NAME}"
  exit "$rc"
fi
