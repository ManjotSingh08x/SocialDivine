#!/usr/bin/env bash
# Colab side. One command to pick up where the ablation left off on a fresh (or the same) runtime:
#   setup (bootstrap.sh) -> colab/run_parallel.sh (phase 1 + 2 as a parallel job pool), skipping finished work.
# Safe to run twice: refuses if a phase is already running on this VM, and holds a lock while it runs.
#
# From a notebook cell, after drive.mount (no ssh needed):
#   !nohup bash /content/drive/MyDrive/socialdivine/code/resume.sh > /content/drive/MyDrive/socialdivine/logs/resume.log 2>&1 &
# Progress: bash /content/drive/MyDrive/socialdivine/code/status.sh   (or read logs/phase{1,2}.log on Drive)
# Target (first argument): ablation (default: the matcher ablation) | fre-cpu | fre-gpu (fine_retrieval_exp/run_colab.sh)
set -uo pipefail
DRIVE="${DRIVE_ROOT:-/content/drive/MyDrive/socialdivine}"
ABL=/content/SocialDivine/coarse-retrieval-explore/fine-retrieval-ablation
LOGS="$DRIVE/logs"
mkdir -p "$LOGS"
TARGET="${1:-ablation}"
exec 9>"/tmp/socialdivine_resume_$TARGET.lock"
flock -n 9 || { echo "resume.sh is already running on this VM"; exit 0; }
if [ "$TARGET" = ablation ] && pgrep -f "bash colab/run_(phase[12]|parallel).sh" >/dev/null; then echo "a run is already going on this VM"; exit 0; fi
echo "=== $(date -u +%FT%TZ) resume on $(hostname)"
bash "$DRIVE/code/bootstrap.sh" > "$LOGS/bootstrap_$(date -u +%Y%m%dT%H%M%S).log" 2>&1 || { echo "bootstrap failed, see $LOGS"; exit 1; }
case "$TARGET" in
  ablation) cd "$ABL" && bash colab/run_parallel.sh >> "$LOGS/parallel.log" 2>&1 ;;   # phase 1 + 2 job pool
  fre-cpu) bash "$ABL/../fine_retrieval_exp/run_colab.sh" cpu ;;
  fre-gpu) bash "$ABL/../fine_retrieval_exp/run_colab.sh" gpu ;;
  *) echo "unknown target $TARGET"; exit 2 ;;
esac
echo "=== $(date -u +%FT%TZ) all phases done"
