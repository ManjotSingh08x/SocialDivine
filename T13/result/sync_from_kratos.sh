#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
echo "Pulling full T13_result_bundle (GPU Dahisar+Pokhran Full + Jetson 15W + logs + HTML) from kratos..."
rsync -avz --progress flame@10.25.1.1:~/dahisar_watcher/T13_result_bundle/ "$DIR/"
echo ""
cat "$DIR/STATUS.md" || true
