#!/usr/bin/env bash
# autostop.sh - laptop-side watcher that stops a billable Colab session once its
# work is finished (done marker present) or after it has sat idle following a
# failure, so no compute credits are wasted.
#
# Usage:
#   autostop.sh <session> <done-marker-name> [--idle-min N] [--poll-s S] [--max-hours H]
#
#   <session>           colab CLI session name (e.g. fre-gpu)
#   <done-marker-name>  file under /content/drive/MyDrive/socialdivine/fre/runs/
#                       on the VM (e.g. GPU_DONE or CPU_DONE)
#   --idle-min N        stop if no pipeline process ran for N consecutive minutes
#                       and the marker is absent (default 30)
#   --poll-s S          poll interval in seconds (default 300)
#   --max-hours H       safety cap: stop after H hours regardless (default 0 = off)
#
# Launch detached, e.g.:
#   setsid nohup bash colab/autostop.sh fre-gpu GPU_DONE --idle-min 30 \
#     > ~/.cache/socialdivine_colab_pack/autostop_fre-gpu.log 2>&1 &
#
# Env: AUTOSTOP_DRY_RUN=1 replaces `colab stop` with an echo (for testing).
#
# Constraints:
#  * The Colab runtime accepts only ONE SSH connection at a time, so all ssh
#    calls here use ControlMaster multiplexing (ssh config below). Do not run
#    other ssh sessions to the same VM without going through the same config.
#  * The laptop must stay awake (no suspend) for this watcher to work.

set -uo pipefail

usage() {
  echo "usage: $0 <session> <done-marker-name> [--idle-min N] [--poll-s S] [--max-hours H]" >&2
  exit 2
}

[ $# -ge 2 ] || usage
S="$1"; MARKER="$2"; shift 2
IDLE_MIN=30; POLL_S=300; MAX_HOURS=0
while [ $# -gt 0 ]; do
  case "$1" in
    --idle-min)  [ $# -ge 2 ] || usage; IDLE_MIN="$2"; shift 2 ;;
    --poll-s)    [ $# -ge 2 ] || usage; POLL_S="$2"; shift 2 ;;
    --max-hours) [ $# -ge 2 ] || usage; MAX_HOURS="$2"; shift 2 ;;
    *) usage ;;
  esac
done

PACK="$HOME/.cache/socialdivine_colab_pack"
CFG="$PACK/ssh_config_$S"
RUNS=/content/drive/MyDrive/socialdivine/fre/runs
LOGDIR=/content/drive/MyDrive/socialdivine/logs
case "$MARKER" in
  CPU*) VMLOG="$LOGDIR/fre_cpu.log" ;;
  *)    VMLOG="$LOGDIR/fre_gpu.log" ;;
esac
# bracketed first letters stop pgrep -f from matching its own remote shell
PROCS='[r]un_colab.sh|[t]rain.py|[e]xp.py|[s]weep.py|[r]efine.py|[f]allback.py|[b]ootstrap.sh|[r]esume.sh'

mkdir -p "$PACK"
if [ ! -f "$CFG" ]; then
  printf 'Host colab-%s\n  User root\n  ProxyCommand colab ssh --proxy-mode -s %s\n  StrictHostKeyChecking no\n  UserKnownHostsFile /dev/null\n  ControlMaster auto\n  ControlPath ~/.cache/socialdivine_colab_pack/cm-%%h\n  ControlPersist 30m\n  ServerAliveInterval 30\n' "$S" "$S" > "$CFG"
fi

ts() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(ts)] autostop[$S]: $*"; }

# NOTE: `colab ssh` AUTO-CREATES a billable session if the name does not exist,
# so every ssh is guarded by a check that the session is listed.
session_listed() {
  local l
  l=$(colab sessions </dev/null 2>&1) || return 2
  printf '%s\n' "$l" | grep -q -- "^\[$S\]"
}

vm() {
  session_listed; case $? in 1) return 99 ;; esac
  ssh -F "$CFG" -o BatchMode=yes -o ConnectTimeout=90 -o LogLevel=ERROR "colab-$S" "$1" </dev/null
}

do_stop() {
  local reason="$1"
  log "stopping session: $reason"
  if out=$(vm "tail -n 5 $VMLOG 2>&1"); then
    log "last 5 lines of $VMLOG:"
    printf '%s\n' "$out" | sed 's/^/    | /'
  else
    log "could not fetch $VMLOG (VM unreachable?)"
  fi
  ssh -F "$CFG" -O exit "colab-$S" 2>/dev/null || true
  if [ "${AUTOSTOP_DRY_RUN:-0}" = "1" ]; then
    echo "DRY RUN: colab stop -s $S"
  else
    colab stop -s "$S" </dev/null
  fi
  log "FINAL: stopped because $reason"
  exit 0
}

START=$(date +%s)
IDLE_S=0          # accumulated idle seconds
FAILS=0           # consecutive ssh failures
log "start: marker=$RUNS/$MARKER idle-min=$IDLE_MIN poll-s=$POLL_S max-hours=$MAX_HOURS dry-run=${AUTOSTOP_DRY_RUN:-0}"

while true; do
  # Safety cap
  if awk -v h="$MAX_HOURS" -v e="$(( $(date +%s) - START ))" 'BEGIN{exit !(h>0 && e>=h*3600)}'; then
    do_stop "max-hours cap ($MAX_HOURS h) reached"
  fi

  out=$(vm "if [ -e $RUNS/$MARKER ]; then m=1; else m=0; fi; n=\$(pgrep -fc '$PROCS' 2>/dev/null || true); echo \"MARKER=\$m NPROC=\${n:-0}\"")
  rc=$?
  if [ $rc -eq 99 ]; then
    log "FINAL: session not listed by 'colab sessions'; already gone, exiting"
    exit 0
  fi
  if [ $rc -ne 0 ] || ! printf '%s' "$out" | grep -q '^MARKER='; then
    FAILS=$((FAILS + 1))
    if [ $FAILS -gt 2 ]; then IDLE_S=$((IDLE_S + POLL_S)); fi
    log "ssh failed (consecutive=$FAILS, rc=$rc) marker=? procs=? idle=$((IDLE_S / 60))min"
    if [ $FAILS -ge 3 ]; then
      if sessions=$(colab sessions </dev/null 2>&1); then
        if ! printf '%s\n' "$sessions" | grep -qw -- "$S"; then
          log "FINAL: session no longer listed by 'colab sessions'; already gone, exiting"
          exit 0
        fi
        log "session still listed; treating as transient"
      else
        log "'colab sessions' failed; treating as transient"
      fi
    fi
  else
    FAILS=0
    marker=$(printf '%s' "$out" | sed -n 's/.*MARKER=\([0-9]*\).*/\1/p')
    nproc=$(printf '%s' "$out" | sed -n 's/.*NPROC=\([0-9]*\).*/\1/p')
    nproc=${nproc:-0}
    if [ "$marker" = "1" ]; then
      log "marker present, procs=$nproc"
      do_stop "done marker $MARKER present"
    fi
    if [ "$nproc" -gt 0 ]; then IDLE_S=0; else IDLE_S=$((IDLE_S + POLL_S)); fi
    log "marker=absent procs=$nproc idle=$((IDLE_S / 60))min"
  fi

  if [ $((IDLE_S)) -ge $((IDLE_MIN * 60)) ]; then
    do_stop "idle for $((IDLE_S / 60)) min with no pipeline process and no done marker (crashed/failed)"
  fi
  sleep "$POLL_S"
done
