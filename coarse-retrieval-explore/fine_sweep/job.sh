#!/usr/bin/env bash
# One fine-sweep job = kratos_run.sh steps for a fixed matcher group, run inside its own tmux session.
#
#   fine_sweep/job.sh NAME              (normally started by fine_sweep/watchdog.sh, not by hand)
#
# Jobs (edit here, nowhere else):
#   lg     session fine_lg  SP+LG 2048/4096, XoFTR on test, then the clean timing run (all matchers, 20 frames)
#   mlg    session fine_mlg MINIMA-LG 2048/4096 on test
#   harden session fine_harden  hardening runs (keypoint matchers minimalg2048, splg2048): tune single crops, then tune AND
#          test with clustered crops (--crops cluster, cache tag <m>_cl), then harden.py select on
#          tune / frozen on test (once) and a rescore of fine_results.csv; steps fine_tune_kp fine_cluster fine_harden fine_score
# (STHN/UASTHN dropped; still runnable explicitly via kratos_run.sh with FINE_MATCHERS.)
# Every step resumes per frame (cached npz), so rerunning a job after a kill only redoes unfinished frames.
# On success the job writes fine_sweep/results/jobs/<NAME>.done; the watchdog never relaunches a done job.
set -uo pipefail
CRE=$(cd "$(dirname "$0")/.." && pwd)
NAME=${1:?job name}
case $NAME in
  lg)   MATCHERS="splg2048 splg4096 xoftr"; STEPS="fine_test fine_timing" ;;
  mlg)  MATCHERS="minimalg2048 minimalg4096"; STEPS="fine_test" ;;
  harden) MATCHERS="minimalg2048 splg2048"; STEPS="fine_tune_kp fine_cluster fine_harden fine_score" ;;
  *) echo "unknown job $NAME" >&2; exit 2 ;;
esac
JOBS="$CRE/fine_sweep/results/jobs"
mkdir -p "$JOBS"
echo "$(date '+%F %T') job $NAME start: matchers=[$MATCHERS] steps=[$STEPS]" | tee -a "$JOBS/$NAME.log"
FINE_MATCHERS="$MATCHERS" FINE_KP_MATCHERS="$MATCHERS" RENDER_IMPL=${RENDER_IMPL:-s4_512} "$CRE/kratos_run.sh" $STEPS 2>&1 | tee -a "$CRE/kratos_run.log"
rc=${PIPESTATUS[0]}
echo "$(date '+%F %T') job $NAME exit $rc" | tee -a "$JOBS/$NAME.log"
[ "$rc" -eq 0 ] && touch "$JOBS/$NAME.done"
exit "$rc"
