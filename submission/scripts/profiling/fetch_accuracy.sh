#!/usr/bin/env bash
# Laptop: wait for the Jetson accuracy queue to finish, then pull runs/accuracy_results.tgz and unpack it into
# refdata/profiling/jetson_accuracy/ (analysis/*.png + summary.md, report/*.png, per-run csv/jsonl).
#   ./fetch_accuracy.sh [HOST]        (REMOTE_DIR defaults to socialdivine_manjot2; POLL_S defaults to 300)
set -uo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$here/../../.." && pwd)"
host="${1:-box@white.goose-salary.ts.net}"; remote="${REMOTE_DIR:-socialdivine_manjot2}"
dst="$repo/refdata/profiling/jetson_accuracy"
until ssh -o BatchMode=yes "$host" "grep -q ACCURACY_DONE ~/$remote/submission/runs/queue/queue.log"; do sleep "${POLL_S:-300}"; done
mkdir -p "$dst"
ssh -o BatchMode=yes "$host" "cat ~/$remote/submission/runs/accuracy_results.tgz" | tar -C "$dst" -xzf - \
  && echo "unpacked -> $dst" && ls "$dst/analysis" && cat "$dst/analysis/summary.md"
