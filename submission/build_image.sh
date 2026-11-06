#!/usr/bin/env bash
# Build and check the team image on the Jetson (run from this folder).
#   ./build_image.sh [TAG]          default tag: team0000:dev
# Needs uav-geoloc-base:jp6-arm64 loaded (docker load -i uav-geoloc-base_jp6-arm64.tar.gz).
# Image names carry only the team code (mid-term rule: no institute name anywhere, labels included).
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
tag="${1:-team0000:dev}"
docker image inspect uav-geoloc-base:jp6-arm64 >/dev/null || { echo "load the base image first" >&2; exit 1; }
docker build -t "$tag" "$here"
docker run --rm --runtime nvidia --network none --entrypoint python3 "$tag" /opt/base/first_boot_check.py
docker run --rm --runtime nvidia --network none --entrypoint python3 "$tag" /opt/starter/gpu_check.py
# the solution's own imports, against the mounted code (as the harness mounts it)
docker run --rm --runtime nvidia --network none --read-only --tmpfs /tmp:size=1g,exec -e HOME=/tmp \
  -v "$here/code:/data/code:ro" -v "$here/models:/data/models:ro" --entrypoint python3 "$tag" -c "
import sys; sys.path.insert(0, '/data/code')
import rasterio, pyproj, transformers, kornia, einops, yacs, loguru, torch
from sd.models import DinoEncoder, XoFTRMatcher
e = DinoEncoder(); m = XoFTRMatcher()
print('solution imports + model load OK on', e.device, '| rasterio', rasterio.__version__, '| transformers', transformers.__version__)"
echo "--- labels / history (check for names before freezing) ---"
docker image inspect --format '{{json .Config.Labels}}' "$tag"
docker history --no-trunc --format '{{.CreatedBy}}' "$tag" | grep -iE 'iit|institute' && { echo "NAME FOUND IN HISTORY" >&2; exit 1; } || true
echo "built $tag"
