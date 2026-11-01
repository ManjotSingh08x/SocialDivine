#!/usr/bin/env bash
# Copy benchmark runs from the Jetson into analysis/data/ over SSH (run on the laptop).
# Usage: bash pull_results.sh <user@host> [remote_results_dir]
#   user@host           anything ssh accepts, e.g. box@white (Tailscale) or box@192.168.1.50
#   remote_results_dir  default: ~/SocialDivine/random-input-profile/results
# Finished runs already in analysis/data/ are skipped (FORCE=1 re-copies them); runs still
# in progress on the Jetson are skipped with a note.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
HOST=${1:?usage: bash pull_results.sh <user@host> [remote_results_dir]}
REMOTE_DIR=${2:-"~/SocialDivine/random-input-profile/results"}
DATA="$HERE/data"
mkdir -p "$DATA"

# One ssh call: resolve the absolute results path and list run folders with their state.
# Remote dir is expanded by the remote shell, so ~ means the Jetson user's home.
# shellcheck disable=SC2029
LISTING=$(ssh "$HOST" "cd $REMOTE_DIR 2>/dev/null || { echo 'NO_DIR'; exit 0; }
  pwd
  for d in *_*/; do
    d=\${d%/}
    [ -d \"\$d\" ] && [ ! -L \"\$d\" ] || continue
    [ -f \"\$d/exit_code\" ] && echo \"\$d done\" || echo \"\$d running\"
  done")
[ "$LISTING" != "NO_DIR" ] || { echo "No results directory at $HOST:$REMOTE_DIR" >&2; exit 1; }
ABS_DIR=$(head -n1 <<< "$LISTING")

copied=0 skipped=0 running=0
while read -r run state; do
  [ -n "$run" ] || continue
  if [ "$state" = "running" ]; then
    echo "skip  $run (still running on the Jetson)"; running=$((running + 1)); continue
  fi
  if [ -f "$DATA/$run/exit_code" ] && [ "${FORCE:-0}" != "1" ]; then
    skipped=$((skipped + 1)); continue
  fi
  echo "copy  $run"
  rm -rf "${DATA:?}/$run"
  scp -rq "$HOST:$ABS_DIR/$run" "$DATA/"
  copied=$((copied + 1))
done < <(tail -n +2 <<< "$LISTING")

echo "Copied $copied, already present $skipped, still running $running. Runs in $DATA:"
ls "$DATA"
