#!/usr/bin/env bash
# Colab kernel driver for LightGlue v2 (launched FROM THE KERNEL by selfstop_install.sh).
#
# Recipe (LightGlue v2):
#   --p-neg 0.25 --crop 768 --crop-shift-frac 0.40 --max-kp-train 2048
#   --subpixel --zero-pad --thermal-aug-v2
#   FRE_LOCAL_CACHE=/tmp/fre_ms_cache (local-disk milestone staging, crash-free on Colab)
#
# Env:
#   PILOT_NAME       (default: lg_disk_p67_v2)
#   PILOT_CKPT       (default: desc_disk_adapter/ckpt_p67.pt; or "official")
#   PILOT_SAMPLES    (default: 300000)
#   PILOT_CROP       (default: 768)
#   PILOT_SHIFT_FRAC (default: 0.40)
#   PILOT_MAX_KP     (default: 2048)
#   PILOT_P_NEG      (default: 0.25)
#   PILOT_FAST       (default: 1)
#   PILOT_DONE_MARK  (default: PILOT_DONE_$PILOT_NAME)
set -uo pipefail

DRIVE=/content/drive/MyDrive/socialdivine
NAME="${PILOT_NAME:-lg_disk_p67_v2}"
CKPT_REL="${PILOT_CKPT:-desc_disk_adapter/ckpt_p67.pt}"
SAMPLES="${PILOT_SAMPLES:-300000}"
CROP="${PILOT_CROP:-768}"
SHIFT_FRAC="${PILOT_SHIFT_FRAC:-0.40}"
MAX_KP="${PILOT_MAX_KP:-2048}"
P_NEG="${PILOT_P_NEG:-0.25}"
FAST="${PILOT_FAST:-1}"
DONE_MARK="${PILOT_DONE_MARK:-PILOT_DONE_$NAME}"

LOGS="$DRIVE/logs/colab/$NAME"
mkdir -p "$LOGS"
say() { echo "$(date -u '+%F %T') [lg_v2] $*" | tee -a "$LOGS/pilot.log"; }

# Keep the self-stop watcher from counting setup gaps as idle (process pattern matches run_gpu.sh)
( exec -a "run_gpu.sh pilot-keepalive" bash -c 'while true; do sleep 60; done' ) &
KA=$!
RS=""
cleanup() {
  [ -n "${RS:-}" ] && kill "$RS" 2>/dev/null || true
  [ -n "${KA:-}" ] && kill "$KA" 2>/dev/null || true
}
trap cleanup EXIT

R=/content/SocialDivine
if [ "$FAST" = "1" ] && [ -d "$R/.git" ] && \
   [ "$(ls /content/fre_bank/shard_*.npz 2>/dev/null | wc -l)" -eq 120 ] && \
   [ "$(git -C "$R" rev-parse HEAD 2>/dev/null)" = "$(cat "$DRIVE/code/HEAD" 2>/dev/null)" ]; then
  tar -C "$R" -xf "$DRIVE/code/overlay.tar" && say "fast restart: code overlay applied, bootstrap skipped"
else
  say "bootstrap"
  bash "$DRIVE/code/bootstrap.sh" > "$LOGS/pilot_bootstrap.log" 2>&1 || { say "bootstrap failed"; exit 1; }
fi

source /content/SocialDivine/coarse-retrieval-explore/fine-retrieval-ablation/colab/env.sh
F=/content/SocialDivine/coarse-retrieval-explore/fine_retrieval_exp
cd "$F" || { say "missing $F"; exit 1; }

say "bank from Drive"
for _ in 1 2 3; do
  rclone copy gdrive:socialdivine/fre/bank /content/fre_bank --transfers 16 --include 'shard_*.npz' && break
  sleep 10
done
n=$(ls /content/fre_bank/shard_*.npz 2>/dev/null | wc -l)
say "bank: $n shards"
[ "$n" -eq 120 ] || { say "ABORT: expected 120 shards, got $n"; exit 1; }

mkdir -p runs/pilot_src
if [ "$CKPT_REL" = "official" ]; then
  EXT=official
else
  CKPT_BASE="$(basename "$CKPT_REL")"
  rclone copyto "gdrive:socialdivine/fre/live/$CKPT_REL" "runs/pilot_src/$CKPT_BASE" \
    || { say "missing $CKPT_REL on Drive"; exit 1; }
  EXT="runs/pilot_src/$CKPT_BASE"
fi

# Cap DataLoader workers <= 6 to avoid RAM/SHM exhaustion on Colab
W=$(( $(nproc) - 2 ))
[ "$W" -lt 2 ] && W=2
[ "$W" -gt 6 ] && W=6

export FRE_VRAM_FRAC="${FRE_VRAM_FRAC:-0.85}"
export FRE_LOADER_WORKERS="$W"
export WORKERS="${WORKERS:-4}"
export THREADS="${THREADS:-2}"
export FRE_LOCAL_CACHE="${FRE_LOCAL_CACHE:-/tmp/fre_ms_cache}"
mkdir -p "$FRE_LOCAL_CACHE"
export FRE_SYNC_CMD="rclone copy {dir} gdrive:socialdivine/fre/live/{name} --exclude '*.tmp' --exclude '*.tmp.*'"

sync_milestones() {
  rclone copy "$F/results/milestones" "gdrive:socialdivine/fre/results_pilot/milestones" \
    --include 'MS_*.json' \
    --include 'gate_*.csv' \
    --include 'frames_*.csv' \
    --include 'protocol_F_disk.json' \
    --exclude '*.tmp*' 2>/dev/null || true
}

( while true; do sync_milestones; sleep 300; done ) &
RS=$!

mkdir -p "runs/$NAME"
say "starting LightGlue v2: name=$NAME ext=$CKPT_REL samples=$SAMPLES crop=$CROP shift=$SHIFT_FRAC max_kp=$MAX_KP p_neg=$P_NEG workers=$W cache=$FRE_LOCAL_CACHE"
if python3 train.py lg \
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
    --bank /content/fre_bank \
    --out "runs/$NAME" >> "$LOGS/pilot_train.log" 2>&1; then
  rc=0
else
  rc=$?
  say "training exited non-zero (exit $rc)"
fi

while pgrep -f "[m]ilestone_eval.py" >/dev/null 2>&1; do
  say "waiting for background milestone evaluations"
  sleep 60
done

python3 analyze_milestones.py >> "$LOGS/pilot_train.log" 2>&1 || true
[ -n "${RS:-}" ] && kill "$RS" 2>/dev/null || true
RS=""
sync_milestones

if [ "$rc" -eq 0 ]; then
  mkdir -p "$DRIVE/fre/runs"
  date -u +%FT%TZ > "$DRIVE/fre/runs/$DONE_MARK"
  say "LightGlue v2 complete ($DONE_MARK written)"
else
  say "ERROR: training failed (exit $rc); NOT writing $DONE_MARK"
  exit "$rc"
fi
