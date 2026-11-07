#!/usr/bin/env bash
# Laptop: once fetch_accuracy.sh has unpacked the Jetson results, run both analyses locally.
#   refdata/profiling/jetson_accuracy/analysis/{summary.md, extra.md, *.png}
set -uo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$here/../../.." && pwd)"
d="$repo/refdata/profiling/jetson_accuracy"
py="$repo/.venv/bin/python"
until [ -f "$d/analysis/summary.md" ] && [ -d "$d/runs" ]; do sleep "${POLL_S:-120}"; done
sleep 30
"$py" "$here/accuracy_calib.py" "$d" > "$d/analysis_calib.txt" 2>&1 || echo "accuracy_calib failed: $d/analysis_calib.txt"
"$py" "$here/accuracy_extra.py" "$d" --metadata "$repo/submission/runs/devset_heldout/metadata.csv" \
  --score-py "$repo/refdata/team_kit/harness/score.py" > "$d/analysis_extra.txt" 2>&1 || echo "accuracy_extra failed: $d/analysis_extra.txt"
ls "$d/analysis"/*.png
