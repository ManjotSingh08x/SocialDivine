#!/usr/bin/env bash
# Machine-independent training chain (port of ~/flame/fre_h100_chain.sh on the H100):
#   bank -> stage 1 (desc) -> gate 1a -> stage 2 (lg x2) -> gate 1b -> 9.1 sweeps -> CHAIN_DONE.
# Every stage first pulls gdrive:socialdivine/fre/live/<run> (rclone copy --update) so it resumes from the newest
# checkpoint wherever it was written, and checks live/TAKEOVER: if it names another host, this machine must not train
# (the chain exits 0), so two machines never train the same run.
#
# Env (all optional):
#   PY_BIN_DIR   dir prepended to PATH (venv bin etc.)       PY          python executable (default python3)
#   BANK_DIR     local pair bank (120 shard_*.npz)           (default $HOME/fre_bank)
#   LOG_DIR      logs                                        (default $HOME/fre_logs)
#   RUNS         run folders, relative to this dir           (default runs)
#   FRE_SYNC_CMD per-run sync, {dir}/{name} placeholders     (default: rclone copy to live/{name})
#   FRE_VRAM_FRAC FRE_LOADER_WORKERS WORKERS THREADS         (defaults 0.7 / 16 / 8 / 2, as on the H100)
#   MIN_FREE_GB  free space required on the bank disk before copying the bank (default 80)
#   CHAIN_HOST   host name used for the TAKEOVER comparison  (default `hostname`)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -n "${PY_BIN_DIR:-}" ] && export PATH="$PY_BIN_DIR:$PATH"
PY="${PY:-python3}"
cd "$HERE"
[ -f ../fine-retrieval-ablation/colab/env.sh ] && source ../fine-retrieval-ablation/colab/env.sh
export FRE_LOADER_WORKERS="${FRE_LOADER_WORKERS:-16}" WORKERS="${WORKERS:-8}" THREADS="${THREADS:-2}" FRE_VRAM_FRAC="${FRE_VRAM_FRAC:-0.7}"
export FRE_SYNC_CMD="${FRE_SYNC_CMD:-rclone copy {dir} gdrive:socialdivine/fre/live/{name} --exclude '*.tmp' --exclude '*.tmp.*'}"
B="${BANK_DIR:-$HOME/fre_bank}"; L="${LOG_DIR:-$HOME/fre_logs}"; R="${RUNS:-runs}"
THIS_HOST="${CHAIN_HOST:-$(hostname)}"
LIVE=gdrive:socialdivine/fre/live
mkdir -p "$L" "$B" "$R"
say() { echo "$(date '+%F %T') [$THIS_HOST] $*" | tee -a "$L/fre_chain.log"; }

takeover_guard() {   # exit 0 (not an error) when another host has taken the training over
  local t h
  t="$(rclone cat "$LIVE/TAKEOVER" 2>/dev/null)" || return 0
  h="$(printf '%s\n' "$t" | awk 'NR==1{print $1}')"
  if [ -n "$h" ] && [ "$h" != "$THIS_HOST" ]; then
    say "TAKEOVER names $h (this host is $THIS_HOST): not starting training, exiting"; exit 0
  fi
}

if [ "$(ls "$B"/shard_*.npz 2>/dev/null | wc -l)" -ne 120 ]; then
  free=$(df -BG --output=avail "$B" | tail -1 | tr -dc 0-9); have=$(du -sBG "$B" | cut -f1 | tr -dc 0-9)
  [ $((free - (53 - have))) -ge "${MIN_FREE_GB:-80}" ] || { say "ABORT: bank would leave <${MIN_FREE_GB:-80} GB free (free ${free} GB)"; exit 1; }
  say "bank: copying from Drive"
  rclone copy gdrive:socialdivine/fre/bank "$B" --transfers 16 --include 'shard_*.npz' --stats 120s --stats-one-line 2>&1 | grep -v NOTICE | tail -2
fi
n=$(ls "$B"/shard_*.npz | wc -l); say "bank: $n shards"; [ "$n" -eq 120 ] || exit 1

pull() {  # resume from the latest checkpoint on Drive if this machine has none / an older one
  local name=$1; rclone copy "$LIVE/$name" "$R/$name" --update 2>/dev/null; }
train() {  # $1 done-marker (= run name), $2.. train.py args
  local m=$1; shift
  [ -f "$R/$m.done" ] && return 0
  takeover_guard
  pull "$m"; say "train $m"
  "$PY" train.py "$@" --bank "$B" >> "$L/fre_$m.log" 2>&1 && touch "$R/$m.done" || { say "$m failed"; return 1; }
}

train desc_disk_adapter desc --feature disk --mode adapter --samples 600000 --crop 320 || exit 1
[ -f $R/gate1a_adapter.pass ] || [ -f $R/gate1a_adapter.fail ] || {
  "$PY" exp.py gate --arms F_disk,S1_disk --margin m0.10 >> $L/fre_gate1a.log 2>&1 && "$PY" gates.py 1a S1_disk $R/gate1a_adapter >> $L/fre_gate1a.log 2>&1 || { say "gate 1a error"; exit 1; }; }
arms="F_disk"
if [ -f $R/gate1a_adapter.pass ]; then
  say "gate 1a PASS: $(cat $R/gate1a_adapter.pass)"
  train lg_disk_desc_disk_adapter lg --feature disk --extractor $R/desc_disk_adapter/best.pt --samples 800000 --crop 512 && arms="$arms,M_disk"
else say "gate 1a FAIL: $(cat $R/gate1a_adapter.fail)"; fi
train lg_disk_official lg --feature disk --extractor official --samples 800000 --crop 512 && arms="$arms,M_disk_lg"
"$PY" exp.py gate --arms "$arms" --margin m0.10 >> $L/fre_gate1b.log 2>&1 && "$PY" gates.py 1b >> $L/fre_gate1b.log 2>&1 || { say "gate 1b error"; exit 1; }
for a in $(cat $R/gate1b_pass.txt); do say "sweep $a"; "$PY" sweep.py all --arm $a >> $L/fre_sweep_$a.log 2>&1 && say "sweep $a done"; done
say "chain complete"
touch "$R/CHAIN_DONE"
rclone copyto "$R/CHAIN_DONE" "$LIVE/CHAIN_DONE" && say "CHAIN_DONE synced to $LIVE/CHAIN_DONE" || say "WARNING: CHAIN_DONE sync failed"
