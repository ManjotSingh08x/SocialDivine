#!/usr/bin/env bash
# Copy benchmark runs from the Jetson into analysis/data/ over SSH (run on the laptop).
# Usage:
#   bash pull_results.sh user@host                  every finished run
#   bash pull_results.sh user@host latest           only the newest run
#   bash pull_results.sh user@host <path>           a results folder, or one run folder
# user@host is anything ssh accepts (e.g. box@white.goose-salary.ts.net over Tailscale).
# The default results folder is ~/SocialDivine/pipemon/results on the Jetson.
# Finished runs already in analysis/data/ are skipped (FORCE=1 re-copies them); runs still
# in progress on the Jetson are skipped with a note.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
USAGE="usage: bash pull_results.sh user@host [latest | remote_path]   (no square brackets)"
HOST=${1:?$USAGE}
# shellcheck disable=SC2088  # literal ~ on purpose: expanded on the Jetson, not here
DEFAULT_DIR="~/SocialDivine/pipemon/results"
case "${2:-}" in
  "") REMOTE_DIR=$DEFAULT_DIR ;;
  latest) REMOTE_DIR="$DEFAULT_DIR/latest" ;;
  *) REMOTE_DIR=$2 ;;
esac
DATA="$HERE/data"
mkdir -p "$DATA"

# One ssh call. The path is expanded by the remote shell (~ = the Jetson user's home) and
# symlinks are resolved (cd -P), so 'latest' maps to its real <host>_<stamp> folder.
# Prints the absolute results folder, then one "<run> done|running" line per run.
# shellcheck disable=SC2029
LISTING=$(ssh "$HOST" "cd -P $REMOTE_DIR 2>/dev/null || { echo 'NO_DIR'; exit 0; }
  state() { [ -f \"\$1/exit_code\" ] && echo \"\$1 done\" || echo \"\$1 running\"; }
  if [ -f exit_code ] || [ -f events.csv ] || [ -f worker.pid ]; then
    run=\$(basename \"\$PWD\"); cd ..; pwd; state \"\$run\"
  else
    pwd
    for d in *_*/; do
      d=\${d%/}
      [ -d \"\$d\" ] && [ ! -L \"\$d\" ] || continue
      state \"\$d\"
    done
  fi")
if [ "$LISTING" = "NO_DIR" ]; then
  echo "No such folder on the Jetson: $HOST:$REMOTE_DIR" >&2
  [[ $REMOTE_DIR == *[\[\]]* ]] && echo "Drop the square brackets; they only mark the argument as optional." >&2
  exit 1
fi
ABS_DIR=$(head -n1 <<< "$LISTING")

copied=0 skipped=0 running=0
while read -r run state; do
  [ -n "$run" ] || continue
  if [ "$state" = "running" ]; then
    echo "skip  $run (still running on the Jetson)"; running=$((running + 1)); continue
  fi
  if [ -f "$DATA/$run/exit_code" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "have  $run (already copied; FORCE=1 to re-copy)"; skipped=$((skipped + 1)); continue
  fi
  echo "copy  $run"
  rm -rf "${DATA:?}/$run"
  scp -rq "$HOST:$ABS_DIR/$run" "$DATA/"
  copied=$((copied + 1))
done < <(tail -n +2 <<< "$LISTING")

# analysis/data/latest -> newest copied run (by the <stamp> in <host>_<YYYYmmdd_HHMMSS>), so the
# analysis can always default to it.
newest=$(find "$DATA" -mindepth 1 -maxdepth 1 -type d -name '*_*' -printf '%f\n' \
  | sed -E 's/^(.*)_([0-9]{8}_[0-9]{6})$/\2 \1_\2/' | sort | tail -n1 | cut -d' ' -f2)
[ -n "$newest" ] && ln -sfn "$newest" "$DATA/latest"

echo "Copied $copied, already present $skipped, still running $running. Runs in $DATA:"
ls "$DATA"
[ -n "$newest" ] && echo "latest -> $newest"
