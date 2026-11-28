#!/usr/bin/env bash
# One fine-sweep job = kratos_run.sh steps for a fixed matcher group, run inside its own tmux session.
#
#   fine_sweep/job.sh NAME              (normally started by fine_sweep/watchdog.sh, not by hand)
#
# Jobs (edit here, nowhere else):
#   sthn   session fine     STHN on test
#   ua     session fine_ua  UASTHN on test, then UASTHN on tune + threshold selection
#   lg     session fine_lg  SP+LG 2048/4096, XoFTR on test, then the clean timing run (all matchers, 20 frames)
#   mlg    session fine_mlg MINIMA-LG 2048/4096 on test
# Every step resumes per frame (cached npz), so rerunning a job after a kill only redoes unfinished frames.
# On success the job writes fine_sweep/results/jobs/<NAME>.done; the watchdog never relaunches a done job.
set -uo pipefail
CRE=$(cd "$(dirname "$0")/.." && pwd)
NAME=${1:?job name}
case $NAME in
  sthn) MATCHERS="sthn"; STEPS="fine_test" ;;
  ua)   MATCHERS="uasthn"; STEPS="fine_test fine_tune" ;;
  lg)   MATCHERS="splg2048 splg4096 xoftr"; STEPS="fine_test fine_timing" ;;
  mlg)  MATCHERS="minimalg2048 minimalg4096"; STEPS="fine_test" ;;
  *) echo "unknown job $NAME" >&2; exit 2 ;;
esac
JOBS="$CRE/fine_sweep/results/jobs"
mkdir -p "$JOBS"
echo "$(date '+%F %T') job $NAME start: matchers=[$MATCHERS] steps=[$STEPS]" | tee -a "$JOBS/$NAME.log"
FINE_MATCHERS="$MATCHERS" RENDER_IMPL=${RENDER_IMPL:-s4_512} "$CRE/kratos_run.sh" $STEPS 2>&1 | tee -a "$CRE/kratos_run.log"
rc=${PIPESTATUS[0]}
echo "$(date '+%F %T') job $NAME exit $rc" | tee -a "$JOBS/$NAME.log"
[ "$rc" -eq 0 ] && touch "$JOBS/$NAME.done"
exit "$rc"
