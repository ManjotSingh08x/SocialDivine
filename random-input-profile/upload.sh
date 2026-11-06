#!/usr/bin/env bash
# Upload one results directory to Google Drive with rclone (run in its container,
# so nothing is installed on the host). Usage: bash upload.sh results/<host>_<stamp>
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=config.env
source "$HERE/config.env"

RUN_DIR=$(cd "${1:?usage: upload.sh <results_dir>}" && pwd)
[ -f "$RCLONE_CONFIG_DIR/rclone.conf" ] || {
  echo "No rclone config at $RCLONE_CONFIG_DIR/rclone.conf; see README 'Google Drive setup'" >&2; exit 1; }
DEST="$RCLONE_REMOTE:$DRIVE_DIR/$(basename "$RUN_DIR")"

# Config is mounted read-write because rclone refreshes the OAuth token in it.
$DOCKER run --rm --user "$(id -u):$(id -g)" \
  -v "$RCLONE_CONFIG_DIR:/config/rclone" -v "$RUN_DIR:/data:ro" \
  "$RCLONE_IMAGE" copy /data "$DEST" --stats-one-line --stats 5s
echo "Uploaded to $DEST"
