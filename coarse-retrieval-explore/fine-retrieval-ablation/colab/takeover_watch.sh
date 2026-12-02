#!/usr/bin/env bash
# Runs on the CURRENT trainer (the H100) in a tmux window, e.g.  tmux new-window -t fre -n watch 'bash takeover_watch.sh'
# Every 2 min: if gdrive:socialdivine/fre/live/TAKEOVER exists and names another host, stop the chain + training here,
# sync the run folders once more to Drive, `rclone touch live/RELEASED_<thishost>` (the ack), and exit.
# Env: RUNS (default ~/flame/fre_repo/coarse-retrieval-explore/fine_retrieval_exp/runs), RCLONE (default rclone),
#      LOG (default ~/flame/fre_drive/logs/takeover_watch.log), POLL_S (120), ACTIVE_H (a run folder counts as "being
#      trained" if its last.pt/log.jsonl changed within this many hours; default 12).
set -uo pipefail
export PATH="$HOME/flame/bin:$PATH"
RCLONE="${RCLONE:-rclone}"
RUNS="${RUNS:-$HOME/flame/fre_repo/coarse-retrieval-explore/fine_retrieval_exp/runs}"
LOG="${LOG:-$HOME/flame/fre_drive/logs/takeover_watch.log}"
POLL_S="${POLL_S:-120}"; ACTIVE_H="${ACTIVE_H:-12}"
ME="$(hostname)"; LIVE=gdrive:socialdivine/fre/live
mkdir -p "$(dirname "$LOG")"
say() { echo "$(date '+%F %T') [watch $ME] $*" | tee -a "$LOG"; }
say "watching $LIVE/TAKEOVER (runs: $RUNS)"
while true; do
  t="$($RCLONE cat "$LIVE/TAKEOVER" 2>/dev/null)" && h="$(printf '%s\n' "$t" | awk 'NR==1{print $1}')" || h=""
  if [ -n "$h" ] && [ "$h" != "$ME" ]; then
    say "TAKEOVER by $h: stopping chain and training"
    # brackets keep these patterns from matching this script's own command line; only my own processes
    pkill -u "$(id -u)" -f "[t]rain_chain" ; pkill -u "$(id -u)" -f "[f]re_h100_chain"
    pkill -u "$(id -u)" -f "[m]ilestone_eval.py"
    pkill -u "$(id -u)" -f "[t]rain.py (desc|lg) "
    for _ in $(seq 30); do pgrep -u "$(id -u)" -f "[t]rain.py (desc|lg) " >/dev/null || break; sleep 2; done
    pkill -9 -u "$(id -u)" -f "[t]rain.py (desc|lg) " 2>/dev/null
    sleep 10   # let in-flight background syncs finish; the final one below overtakes them anyway
    for d in "$RUNS"/*/; do
      n="$(basename "$d")"
      if [ -n "$(find "$d" -maxdepth 1 \( -name last.pt -o -name log.jsonl \) -mmin -$((ACTIVE_H * 60)) 2>/dev/null)" ]; then
        say "final sync of $n"
        $RCLONE copy "$RUNS/$n" "$LIVE/$n" --exclude '*.tmp*' >> "$LOG" 2>&1 || say "WARNING: sync of $n failed"
      fi
    done
    $RCLONE touch "$LIVE/RELEASED_$ME" 2>/dev/null || { echo -n | $RCLONE rcat "$LIVE/RELEASED_$ME"; }
    say "RELEASED_$ME written; exiting (delete live/TAKEOVER before restarting the chain here)"
    exit 0
  fi
  sleep "$POLL_S"
done
