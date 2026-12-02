#!/usr/bin/env bash
# Laptop/kratos side. Restart a running pilot on its OWN VM (no new session, no SSH needed) right after its next 5 %
# checkpoint reaches Drive, so a code change takes effect while losing at most a few minutes of training:
#   wait for a checkpoint event beyond the current one in fre/live/<run>/log.jsonl -> copy colab_pilot.sh to Drive
#   (code/colab_pilot_<run>.sh) -> selfstop_install.sh with FORCE_RESTART (kernel restart; the new watcher kills the old
#   pipeline by name and launches the new one from the kernel; colab_pilot.sh takes its fast path, no bootstrap).
#   restart_at_ckpt.sh <session> <run> <ckpt|official> <samples>
set -uo pipefail
S="$1"; NAME="$2"; CK="$3"; N="$4"
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
say() { echo "$(date '+%F %T') restart_at_ckpt[$NAME]: $*"; }
LOG="gdrive:socialdivine/fre/runs/$NAME/log.jsonl"     # the VM's run folder is linked to Drive: written per line
last_ck() { rclone cat "$LOG" 2>/dev/null | grep '"event": "checkpoint"' | tail -1 | \
  python3 -c 'import sys,json; l=sys.stdin.read().strip(); print(json.loads(l)["seen"] if l else -1)'; }
evals_pending() {   # milestone evaluations started but without their result file yet (a restart would kill them)
  local p n=0
  for p in $(rclone cat "$LOG" 2>/dev/null | grep '"event": "milestone_eval_started"' | sed -E 's/.*"pct": ([0-9]+).*/\1/'); do
    rclone lsf "gdrive:socialdivine/fre/results/milestones/MS_${NAME}_p$p.json" 2>/dev/null | grep -q . || n=$((n + 1))
  done
  echo $n; }
c0=${AFTER:-$(last_ck)}; say "current checkpoint at seen=$c0; waiting for the next one"   # AFTER=<seen>: restart at the first checkpoint beyond it
while true; do
  c=$(last_ck)
  if [ "$c" -gt "$c0" ]; then
    pend=$(evals_pending)
    [ "$pend" -eq 0 ] && break
    say "checkpoint at seen=$c but $pend milestone evaluation(s) still running: waiting for the next checkpoint"; c0=$c
  fi
  sleep 30
done
say "checkpoint at seen=$c on Drive -> restarting on $S"
ok=""; for i in 1 2 3 4 5; do   # the CLI can fail transiently (several callers at once): retry before giving up
  colab sessions </dev/null 2>/dev/null | grep -q "^\[$S\]" && { ok=1; break; }; sleep $((RANDOM % 20 + 10)); done
[ -n "$ok" ] || { say "no session $S after 5 tries; not restarting"; exit 1; }
V=$(date +%Y%m%d%H%M%S)      # a new name: never rewrite the script the running driver is executing
SCRIPT=/content/drive/MyDrive/socialdivine/code/colab_pilot_${NAME}_$V.sh
rclone copyto "$here/colab_pilot.sh" "gdrive:socialdivine/code/colab_pilot_${NAME}_$V.sh" || { say "script upload failed"; exit 1; }
sleep 45                     # the VM's rclone mount lists Drive every 30 s
FORCE_RESTART=1 bash "$here/selfstop_install.sh" "$S" "PILOT_DONE_$NAME" 30 24 \
  "FRE_OWNER_STALE_MIN=45 PILOT_FAST=1 PILOT_CKPT=$CK PILOT_NAME=$NAME PILOT_SAMPLES=$N PILOT_DONE_MARK=PILOT_DONE_$NAME bash $SCRIPT"
say "selfstop_install exit $?"
