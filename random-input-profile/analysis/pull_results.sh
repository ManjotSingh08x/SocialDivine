#!/usr/bin/env bash
# Download all uploaded benchmark runs from Google Drive into analysis/data/ (laptop).
# Needs rclone with the same remote configured (see README). Usage: bash pull_results.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=../config.env
source "$HERE/../config.env"
rclone copy "$RCLONE_REMOTE:$DRIVE_DIR" "$HERE/data" --stats-one-line --stats 5s
echo "Runs in $HERE/data:"; ls "$HERE/data"
