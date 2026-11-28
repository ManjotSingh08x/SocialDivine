#!/usr/bin/env bash
# Clean (re)launch of the fine sweep: stop every fine-sweep tmux session and process, archive the job logs (so the
# watchdog does not treat old "exit 1" lines as failures), then start the watchdog, which launches the jobs. Every
# job resumes from its per-frame cache, so a relaunch only redoes frames that were in flight.
#
#   bash coarse-retrieval-explore/fine_sweep/relaunch.sh          (from anywhere; PERIOD / MIN_FREE_GB passed on)
#
# Process patterns use the [x]yz form so they can never match the shell that runs this script.
set -uo pipefail
CRE=$(cd "$(dirname "$0")/.." && pwd)
ROOT=$(dirname "$CRE")
R="$CRE/fine_sweep/results"

# single source of truth: the SESSION map in watchdog.sh
JOB_SESSIONS=$(grep -m1 '^declare -A SESSION=' "$CRE/fine_sweep/watchdog.sh" | grep -o 'fine_[a-z_]*' | tr '\n' ' ')
for s in fine_watch $JOB_SESSIONS; do
  tmux kill-session -t "$s" 2>/dev/null && echo "stopped session $s"
done
sleep 2
pkill -f "fine_sweep/[w]atchdog.sh" 2>/dev/null
pkill -f "fine_sweep/[j]ob.sh" 2>/dev/null
pkill -f "fine_sweep/[r]un.py" 2>/dev/null
sleep 3
left=$(pgrep -fc "fine_sweep/([r]un.py|[j]ob.sh|[w]atchdog.sh)")
echo "fine-sweep processes left: ${left:-0}"

A="$R/jobs/archive_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$A"
mv "$R"/jobs/*.log "$A"/ 2>/dev/null
mv "$R/watchdog.log" "$A"/ 2>/dev/null
mv "/tmp/fine_watchdog_$(id -un).log" "$A/watchdog_tmp.log" 2>/dev/null
find "$R" \( -name "*.npz.tmp" -o -name "*.tmp.npz" \) -delete 2>/dev/null  # half-written files of killed frames
echo "archived old logs to $A"

tmux new-session -d -s fine_watch \
  "bash -lc 'cd $ROOT && PERIOD=${PERIOD:-300} MIN_FREE_GB=${MIN_FREE_GB:-2} bash $CRE/fine_sweep/watchdog.sh; exec bash'"
echo "watchdog started $(date '+%F %T'); it launches the jobs (sessions $JOB_SESSIONS)"
