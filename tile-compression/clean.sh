#!/usr/bin/env bash
# Delete old runs, tile stores and smoke results on the laptop (run on the laptop).
#   bash clean.sh          keeps data/pneo_6band.npy + meta.json (the extracted input, ~2 min to redo)
#   bash clean.sh --all    deletes those too
# Removes: results/, data/stores/, data/stores_smoke/, scratch/, analysis/out/, analysis/data/.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
targets=("$HERE/results" "$HERE/data/stores" "$HERE/data/stores_smoke" "$HERE/scratch" "$HERE/analysis/out" "$HERE/analysis/data")
[ "${1:-}" = "--all" ] && targets+=("$HERE/data/pneo_6band.npy" "$HERE/data/meta.json")
for t in "${targets[@]}"; do
  if [ -e "$t" ]; then
    echo "remove $t ($(du -sh "$t" | cut -f1))"
    rm -rf "$t"
  fi
done
echo "Clean."
