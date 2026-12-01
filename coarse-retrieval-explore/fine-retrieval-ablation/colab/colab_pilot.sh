#!/usr/bin/env bash
# Colab side (launched FROM THE KERNEL by selfstop_install.sh). LightGlue pilot on a stage-1 milestone descriptor:
# does retraining LightGlue on our (partly trained) DISK descriptor beat zero-shot DISK + official LightGlue?
#   bootstrap -> bank from Drive -> descriptor checkpoint from Drive -> train.py lg (milestones 33/66/100 % evaluated
#   here against F_disk on the 180 tune frames) -> results + run folder synced to Drive -> fre/runs/PILOT_DONE.
# Env: PILOT_CKPT (default desc_disk_adapter/ckpt_p67.pt under gdrive:socialdivine/fre/live), PILOT_SAMPLES (300000),
#      PILOT_CROP (512), PILOT_NAME (lg_disk_pilot_p67).
set -uo pipefail
DRIVE=/content/drive/MyDrive/socialdivine
CKPT_REL="${PILOT_CKPT:-desc_disk_adapter/ckpt_p67.pt}"
SAMPLES="${PILOT_SAMPLES:-300000}"; CROP="${PILOT_CROP:-512}"; NAME="${PILOT_NAME:-lg_disk_pilot_p67}"
DONE_MARK="${PILOT_DONE_MARK:-PILOT_DONE_$NAME}"          # per pilot: one VM finishing must not stop the others
LOGS=$DRIVE/logs/colab/$NAME; mkdir -p $LOGS                # per pilot: several VMs write logs at once
say() { echo "$(date -u '+%F %T') [pilot] $*" | tee -a $LOGS/pilot.log; }
# keep the self-stop watcher from counting setup gaps as idle (its process patterns include run_gpu.sh)
( exec -a "run_gpu.sh pilot-keepalive" bash -c 'while true; do sleep 60; done' ) & KA=$!
trap 'kill $KA 2>/dev/null' EXIT
R=/content/SocialDivine
if [ "${PILOT_FAST:-1}" = 1 ] && [ -d $R/.git ] && [ "$(ls /content/fre_bank/shard_*.npz 2>/dev/null | wc -l)" -eq 120 ] && \
   [ "$(git -C $R rev-parse HEAD 2>/dev/null)" = "$(cat $DRIVE/code/HEAD 2>/dev/null)" ]; then
  # relaunch on a VM that already ran bootstrap at the same commit: only the uncommitted code changes (~1 s instead
  # of ~35 min of bootstrap through the Drive mount)
  tar -C $R -xf $DRIVE/code/overlay.tar && say "fast restart: code overlay applied, bootstrap skipped"
else
  say "bootstrap"
  bash $DRIVE/code/bootstrap.sh > $LOGS/pilot_bootstrap.log 2>&1 || { say "bootstrap failed"; exit 1; }
fi
source /content/SocialDivine/coarse-retrieval-explore/fine-retrieval-ablation/colab/env.sh
F=/content/SocialDivine/coarse-retrieval-explore/fine_retrieval_exp
cd $F
say "bank from Drive"
for i in 1 2 3; do rclone copy gdrive:socialdivine/fre/bank /content/fre_bank --transfers 16 --include 'shard_*.npz' && break; done
n=$(ls /content/fre_bank/shard_*.npz | wc -l); say "bank: $n shards"; [ "$n" -eq 120 ] || exit 1
mkdir -p runs/pilot_src
if [ "$CKPT_REL" = official ]; then EXT=official                # official DISK descriptor (stage-2b control)
else
  rclone copyto "gdrive:socialdivine/fre/live/$CKPT_REL" runs/pilot_src/$(basename $CKPT_REL) || { say "no $CKPT_REL on Drive"; exit 1; }
  EXT=runs/pilot_src/$(basename $CKPT_REL)
fi
say "descriptor: $CKPT_REL; training LightGlue $NAME ($SAMPLES pairs, crop $CROP)"
W=$(( $(nproc) - 2 )); [ "$W" -lt 2 ] && W=2; [ "$W" -gt 6 ] && W=6
export FRE_VRAM_FRAC=0.85 FRE_LOADER_WORKERS=$W WORKERS=4 THREADS=2
export FRE_SYNC_CMD="rclone copy {dir} gdrive:socialdivine/fre/live/{name} --exclude '*.tmp' --exclude '*.tmp.*'"
( while true; do rclone copy $F/results/milestones gdrive:socialdivine/fre/results_pilot/milestones --exclude '*.tmp*' --exclude 'REPORT.md' --exclude 'milestones.csv' 2>/dev/null; sleep 300; done ) & RS=$!
if python3 train.py lg --feature disk --extractor $EXT --samples $SAMPLES --crop $CROP \
  --bank /content/fre_bank --out runs/$NAME >> $LOGS/pilot_train.log 2>&1; then
  rc=0
else
  rc=$?
  say "training exited non-zero (exit $rc)"
fi
while pgrep -f "[m]ilestone_eval.py" >/dev/null; do say "waiting for milestone evaluations"; sleep 60; done
python3 analyze_milestones.py >> $LOGS/pilot_train.log 2>&1 || true
kill $RS 2>/dev/null
rclone copy $F/results/milestones gdrive:socialdivine/fre/results_pilot/milestones --exclude '*.tmp*'
if [ "$rc" -eq 0 ]; then
  mkdir -p $DRIVE/fre/runs && date -u +%FT%TZ > $DRIVE/fre/runs/$DONE_MARK
  say "pilot complete"
else
  say "training failed (exit $rc); NOT writing $DONE_MARK"
  exit "$rc"
fi
