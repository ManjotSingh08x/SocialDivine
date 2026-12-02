#!/usr/bin/env bash
# Colab side. Started FROM THE KERNEL by selfstop_install.sh (colab_takeover.sh does that). Idempotent:
# bootstrap -> pair bank from Drive to local disk -> fine_retrieval_exp/train_chain.sh (resumes from live/ on Drive).
set -uo pipefail
DRIVE="${DRIVE_ROOT:-/content/drive/MyDrive/socialdivine}"
REPO="${REPO_DIR:-/content/SocialDivine}"
CRE="$REPO/coarse-retrieval-explore"
BANK=/content/fre_bank
LOGS="$DRIVE/logs/colab"
LIVE=gdrive:socialdivine/fre/live
mkdir -p "$LOGS" "$BANK"
say() { echo "$(date -u '+%F %T') [colab_train $(hostname)] $*" | tee -a "$LOGS/colab_train_$(hostname).log"; }
# selfstop only counts train.py/exp.py/bootstrap.sh/... processes as "work"; this stand-in keeps the VM alive during
# gaps (bank copy, between stages) for as long as this script runs. The trailing comment is what selfstop matches.
bash -c 'while kill -0 '"$$"' 2>/dev/null; do sleep 20; done # run_gpu.sh keepalive' &
export LD_LIBRARY_PATH="/usr/lib64-nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

say "bootstrap"
bash "$DRIVE/code/bootstrap.sh" > "$LOGS/bootstrap_$(date -u +%Y%m%dT%H%M%S).log" 2>&1 \
  || { say "bootstrap FAILED (see $LOGS)"; exit 1; }       # its pytest step is already non-fatal

for try in 1 2 3; do
  n=$(ls "$BANK"/shard_*.npz 2>/dev/null | wc -l); [ "$n" -eq 120 ] && break
  say "bank: $n/120 shards, copying from Drive (try $try)"
  rclone copy gdrive:socialdivine/fre/bank "$BANK" --transfers 16 --include 'shard_*.npz' --stats 120s --stats-one-line 2>&1 | grep -v NOTICE | tail -2
done
n=$(ls "$BANK"/shard_*.npz 2>/dev/null | wc -l); say "bank: $n shards"
[ "$n" -eq 120 ] || { say "bank incomplete, aborting"; exit 1; }

cpus=$(nproc)
export BANK_DIR="$BANK" LOG_DIR="$LOGS" RUNS=runs FRE_VRAM_FRAC=0.85
export FRE_LOADER_WORKERS=$(( cpus > 4 ? cpus - 2 : 2 ))
export WORKERS=$(( cpus / 2 > 8 ? 8 : (cpus / 2 < 2 ? 2 : cpus / 2) )) THREADS=2
export FRE_SYNC_CMD="rclone copy {dir} $LIVE/{name} --exclude '*.tmp' --exclude '*.tmp.*'"
say "train_chain: loader workers $FRE_LOADER_WORKERS, workers $WORKERS, vram frac $FRE_VRAM_FRAC"
bash "$CRE/fine_retrieval_exp/train_chain.sh"
rc=$?
say "train_chain exited rc=$rc"
# selfstop's marker is MyDrive/socialdivine/fre/runs/<marker>: touch it only if the chain really finished (not when it
# stepped aside for another host)
if rclone lsf "$LIVE/CHAIN_DONE" >/dev/null 2>&1; then
  mkdir -p "$DRIVE/fre/runs"; touch "$DRIVE/fre/runs/CHAIN_DONE"; say "CHAIN_DONE marker touched"
fi
exit $rc
