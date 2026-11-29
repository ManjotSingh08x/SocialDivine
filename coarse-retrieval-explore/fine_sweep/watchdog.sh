#!/usr/bin/env bash
# Keeps the fine-sweep jobs alive on a shared box whose systemd-oomd may kill a whole tmux session (= one scope).
# Each job runs in its OWN tmux session, so a kill takes out at most one job; this watchdog runs in a third, tiny
# session and relaunches any job whose session disappeared before it wrote its .done marker. Jobs resume per
# frame, so a relaunch only redoes the frames that were in flight.
#
#   tmux new-session -d -s fine_watch 'bash coarse-retrieval-explore/fine_sweep/watchdog.sh'
#
# Every PERIOD seconds (default 300) it appends one status line per job to fine_sweep/results/watchdog.log:
# session alive?, frames done per matcher, our user-slice memory, the box's memory pressure (PSI some avg10), and every
# relaunch with the job's last log line. A job that exited with an error (its session stays open) is reported as
# FAILED and not relaunched. A job is "alive" only if its job.sh process runs (an open tmux session with an idle
# shell is not enough). Below MIN_FREE_GB free disk nothing is relaunched; the watchdog waits and keeps logging,
# mirrored to /tmp/fine_watchdog_<user>.log (tmpfs) so a full data disk cannot silence it. A job that died
# because the disk was full (it could not even write its exit line) is relaunched once space is back.
# When every job is done it runs `kratos_run.sh fine_score` once (fine_results.csv), logs ALL DONE and exits.
# MAX_RESTARTS per job (default 6).
set -uo pipefail
CRE=$(cd "$(dirname "$0")/.." && pwd)
ROOT=$(dirname "$CRE")
LOG="$CRE/fine_sweep/results/watchdog.log"
JOBS="$CRE/fine_sweep/results/jobs"
PERIOD=${PERIOD:-300}
MAX_RESTARTS=${MAX_RESTARTS:-6}
MIN_FREE_GB=${MIN_FREE_GB:-5}                       # never (re)launch into a nearly full disk
MIRROR="/tmp/fine_watchdog_$(id -un).log"           # tmpfs copy: still written when the data disk is full
declare -A SESSION=([lg]=fine_lg [mlg]=fine_mlg [harden]=fine_harden)
declare -A RESTARTS=([lg]=0 [mlg]=0 [harden]=0)
JOB_NAMES="lg mlg harden"
mkdir -p "$JOBS" "$(dirname "$LOG")"

log() {
  local line="$(date '+%F %T') $*"
  echo "$line" >> "$LOG" 2>/dev/null
  echo "$line" >> "$MIRROR" 2>/dev/null
  true
}

free_gb() { df -P -BG "$CRE" | awk 'NR==2 {gsub("G", "", $4); print $4}'; }

job_alive() { pgrep -f "fine_sweep/job.sh $1\$" >/dev/null || pgrep -f "fine_sweep/job.sh $1 " >/dev/null; }

progress() {  # "matcher=done/total ..." from the cache folders
  local out="" m n
  for m in splg2048 splg4096 minimalg2048 minimalg4096 xoftr; do
    n=$(ls "$CRE/fine_sweep/results/test/cache/$m" 2>/dev/null | grep -c '\.npz$')
    out+="$m=$n "
  done
  for m in minimalg2048 splg2048; do   # hardening job: tune single crops, tune / test clustered crops
    n=$(ls "$CRE/fine_sweep/results/tune/cache/$m" 2>/dev/null | grep -c '\.npz$')
    out+="tune/$m=$n "
    for sp in tune test; do
      n=$(ls "$CRE/fine_sweep/results/$sp/cache/${m}_cl" 2>/dev/null | grep -c '\.npz$')
      out+="$sp/${m}_cl=$n "
    done
  done
  echo "$out"
}

memory() {
  local cur psi
  cur=$(cat "/sys/fs/cgroup/user.slice/user-$(id -u).slice/memory.current" 2>/dev/null || echo 0)
  psi=$(awk '/^some/ {print $2}' /proc/pressure/memory 2>/dev/null)
  echo "user_mem=$((cur / 1000000000))GB mem_pressure_${psi:-na}"
}

launch() {
  local job=$1
  tmux kill-session -t "${SESSION[$job]}" 2>/dev/null   # a leftover idle shell from a dead job
  tmux new-session -d -s "${SESSION[$job]}" "bash -lc 'cd $ROOT && bash $CRE/fine_sweep/job.sh $job; exec bash'"
}

log "watchdog start (period ${PERIOD}s, max restarts $MAX_RESTARTS)"
while :; do
  all_done=1
  for job in $JOB_NAMES; do
    s=${SESSION[$job]}
    if [ -f "$JOBS/$job.done" ]; then
      log "job $job: DONE"
      continue
    fi
    all_done=0
    last=$(tail -1 "$JOBS/$job.log" 2>/dev/null)
    free=$(free_gb)
    if job_alive "$job"; then
      log "job $job: running in $s | $(progress) | $(memory) | disk_free=${free}GB"
    elif [[ "$last" =~ \ exit\ [1-9] ]] && [ "${free:-0}" -ge "$MIN_FREE_GB" ]; then
      log "job $job: FAILED ($last) with ${free}GB free — not relaunched, inspect tmux session $s | $(progress)"
    elif [ "${free:-0}" -lt "$MIN_FREE_GB" ]; then
      log "job $job: not running and disk_free=${free}GB < ${MIN_FREE_GB}GB — waiting for space | $(progress)"
    elif [ "${RESTARTS[$job]}" -lt "$MAX_RESTARTS" ]; then
      RESTARTS[$job]=$((RESTARTS[$job] + 1))
      log "job $job: process gone before done (restart ${RESTARTS[$job]}/$MAX_RESTARTS) | last: $last | $(memory) | disk_free=${free}GB"
      launch "$job"
    else
      log "job $job: session $s gone, restart limit reached; not relaunching"
    fi
  done
  if [ "$all_done" = 1 ]; then
    if [ ! -f "$JOBS/score.done" ]; then  # final scoring, once: fine_results.csv (+ timing-run render latency)
      log "all jobs done; scoring (kratos_run.sh fine_score)"
      if (cd "$ROOT" && "$CRE/kratos_run.sh" fine_score >> "$JOBS/score.log" 2>&1); then
        touch "$JOBS/score.done"
        log "ALL DONE: $CRE/fine_sweep/results/fine_results.csv written; watchdog exits"
      else
        log "scoring FAILED (see $JOBS/score.log); watchdog exits without retry"
      fi
    else
      log "ALL DONE (already scored); watchdog exits"
    fi
    exit 0
  fi
  sleep "$PERIOD"
done
