#!/usr/bin/env bash
# Laptop side. Poll for a Colab GPU; when granted, take the training over from the H100 and launch it from the kernel.
#   setsid nohup bash colab_takeover.sh > /dev/null 2>&1 &         (log: ~/.cache/socialdivine_colab_pack/colab_takeover.log)
#   TAKEOVER_DRY_RUN=1 bash colab_takeover.sh                      (prints the commands, one pass, never `colab new`)
# Env: SESSION (fre-colab-gpu), POLL_MIN (15), FORCE_USE_EXISTING=1 (skip `colab new`, use the already-existing
#      session; for a session granted earlier by a run that died before launching).
set -uo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SESSION="${SESSION:-fre-colab-gpu}"
POLL_S=$(( ${POLL_MIN:-15} * 60 ))
DRY="${TAKEOVER_DRY_RUN:-}"
PACK="$HOME/.cache/socialdivine_colab_pack"; mkdir -p "$PACK"
LOG="$PACK/colab_takeover.log"
LIVE=gdrive:socialdivine/fre/live
LIB="$here/takeover_lib.py"
SSHCFG="$PACK/ssh_config_$SESSION"
SSH=(ssh -F "$SSHCFG" -o BatchMode=yes -o ConnectTimeout=90 -o LogLevel=ERROR "colab-$SESSION")
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
run() { if [ -n "$DRY" ]; then say "DRY-RUN would run: $*"; return 0; else "$@"; fi; }   # side-effecting commands
has_session() { colab sessions </dev/null 2>/dev/null | grep -q "^\[$SESSION\]"; }

try_new() {   # $@ = colab new flags; 0 if a session was granted
  local out rc
  say "trying: colab new -s $SESSION $*"
  if [ -n "$DRY" ]; then say "DRY-RUN would run: colab new -s $SESSION $* </dev/null"; return 1; fi
  out="$(colab new -s "$SESSION" "$@" </dev/null 2>&1)"; rc=$?
  say "colab new rc=$rc: $(echo "$out" | tail -2 | tr '\n' ' ')"
  if [ $rc -eq 0 ] && ! echo "$out" | grep -qiE 'Service Unavailable|rejected' && has_session; then return 0; fi
  return 1
}

acquire() {
  try_new --gpu H100 --high-mem && { GPU="H100 high-mem"; return 0; }
  try_new --gpu H100 && { GPU="H100"; return 0; }
  try_new --gpu A100 --high-mem && { GPU="A100 high-mem"; return 0; }
  try_new --gpu A100 && { GPU="A100"; return 0; }
  try_new --gpu G4 && { GPU="G4"; return 0; }                 # priority H100 > A100 > G4
  return 1
}

# ---- step b/c helpers -------------------------------------------------------------------------------------------
report_checkpoints() {   # log the max checkpoint fraction per run folder on Drive
  local runs r f
  if [ -n "$DRY" ]; then say "DRY-RUN would run: rclone lsf $LIVE --dirs-only; per run: rclone cat $LIVE/<run>/log.jsonl | python3 takeover_lib.py fraction -"; return; fi
  runs="$(rclone lsf "$LIVE" --dirs-only 2>/dev/null | tr -d /)"
  [ -n "$runs" ] || say "no run folders on Drive: stage 1 restarts from its start"
  for r in $runs; do
    f="$(rclone cat "$LIVE/$r/log.jsonl" 2>/dev/null | python3 "$LIB" fraction - 2>/dev/null || echo 0)"
    if awk -v f="${f:-0}" 'BEGIN{exit !(f >= 0.05)}'; then say "RESUME $r from checkpoint fraction $f"
    else say "RESTART $r (checkpoint fraction ${f:-0} < 0.05: from its start)"; fi
  done
}
lsjson_live() { rclone lsjson -R --files-only "$LIVE" > "$1" 2>/dev/null; }

wait_release() {   # returns when the H100 acked or has evidently stopped writing
  local start now js="$PACK/live_lsjson.$$"
  start=$(date +%s)
  while true; do
    if lsjson_live "$js"; then
      if python3 "$LIB" released "$js"; then say "RELEASED received (RELEASED_* newer than TAKEOVER)"; rm -f "$js"; return 0; fi
      now=$(date +%s)
      if [ $((now - start)) -ge 900 ]; then
        if python3 "$LIB" quiet "$js" 600; then
          say "no RELEASED ack after 15 min, but no checkpoint on Drive changed in the last 10 min: proceeding"; rm -f "$js"; return 0
        fi
        say "no RELEASED ack and Drive checkpoints still changing (old trainer alive?): still waiting"
      else
        say "waiting for RELEASED_* ($(( (now - start) / 60 )) min so far)"
      fi
    else say "could not list $LIVE; retrying"; fi
    sleep 30
  done
}

takeover() {
  local host
  say "GRANTED $GPU as session $SESSION"
  run bash "$here/drive_mount.sh" "$SESSION" || { say "drive_mount failed"; return 1; }
  COLAB_SESSION="$SESSION" run bash "$here/upload.sh" code || { say "upload.sh code failed"; return 1; }
  # colab_train.sh is not part of upload.sh's Drive set: put it next to bootstrap.sh
  if [ -n "$DRY" ]; then
    say "DRY-RUN would run: ssh colab-$SESSION 'cat > /content/drive/MyDrive/socialdivine/code/colab_train.sh' < colab_train.sh"
  else
    "${SSH[@]}" 'mkdir -p /content/drive/MyDrive/socialdivine/code /content/drive/MyDrive/socialdivine/logs/colab && cat > /content/drive/MyDrive/socialdivine/code/colab_train.sh' \
      < "$here/colab_train.sh" </dev/null 2>>"$LOG" || true
  fi
  report_checkpoints
  if [ -n "$DRY" ]; then host="<colab-vm-hostname>"; say "DRY-RUN would run: ssh colab-$SESSION hostname"
  else host="$("${SSH[@]}" hostname </dev/null 2>>"$LOG" | tr -d '\r\n')"; fi
  [ -n "$host" ] || { say "could not get the VM hostname"; return 1; }
  if [ -n "$DRY" ]; then
    say "DRY-RUN would run: printf '$host\\n$(date -u +%FT%TZ)\\n' | rclone rcat $LIVE/TAKEOVER"
    say "DRY-RUN would wait (<=15 min, then quiet-check) for $LIVE/RELEASED_* newer than TAKEOVER"
  else
    printf '%s\n%s\n' "$host" "$(date -u +%FT%TZ)" | rclone rcat "$LIVE/TAKEOVER" || { say "TAKEOVER write failed"; return 1; }
    say "TAKEOVER written: $host"
    wait_release
  fi
  local cmd='bash /content/drive/MyDrive/socialdivine/code/colab_train.sh >> /content/drive/MyDrive/socialdivine/logs/colab/launch_$(hostname).log 2>&1'
  run bash "$here/selfstop_install.sh" "$SESSION" CHAIN_DONE 30 36 "$cmd" || { say "selfstop_install failed (watch/kernel state: colab status -s $SESSION)"; return 1; }
  say "LAUNCHED on $host ($GPU): $cmd"
  return 0
}

say "start: session $SESSION, poll ${POLL_S}s${DRY:+ (DRY RUN)}"
while true; do
  if [ -z "$DRY" ] && rclone lsf "$LIVE/CHAIN_DONE" >/dev/null 2>&1; then say "CHAIN_DONE already on Drive: nothing to do"; exit 0; fi
  if [ -n "$DRY" ]; then
    say "DRY-RUN would check: colab sessions | grep ^\\[$SESSION\\]"
    acquire; GPU="<granted GPU>"; takeover; say "dry run finished"; exit 0
  elif has_session && [ -z "${FORCE_USE_EXISTING:-}" ]; then
    say "session $SESSION already exists: not creating (FORCE_USE_EXISTING=1 to take it over)"
  elif [ -n "${FORCE_USE_EXISTING:-}" ] && has_session; then
    GPU="existing session"; takeover && exit 0
  elif acquire; then
    takeover && exit 0
    say "takeover failed after a grant; session $SESSION left as is (inspect, then rerun with FORCE_USE_EXISTING=1)"; exit 1
  else
    say "no GPU available this round"
  fi
  sleep "$POLL_S"
done
