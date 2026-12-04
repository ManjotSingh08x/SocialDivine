#!/usr/bin/env bash
# Build and check a team image (interface/SPEC.md v3: two images, environment only; code/ and models/ are mounted).
#   ./build_image.sh [jetson|x86] [TAG]     default: jetson, tag team4389:dev (jetson) / team4389:x86 (x86)
# jetson: on the Orin, FROM uav-geoloc-base:jp6-arm64.  x86: on an x86_64 host with an NVIDIA GPU, FROM
# uav-geoloc-base:x86-twin (CUDA 12.8, the Blackwell GPU server). Load the published base tar first (docker load).
# Image names carry only the team code (mid-term rule: no institute name anywhere, labels included).
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-jetson}" in
  jetson) base=uav-geoloc-base:jp6-arm64; plat=linux/arm64; gpu=(--runtime nvidia); tag="${2:-team4389:dev}"; scan= ;;
  x86)    base=uav-geoloc-base:x86-twin;  plat=linux/amd64; gpu=(--gpus all);      tag="${2:-team4389:x86}"; scan=--scan ;;
  *) echo "usage: $0 [jetson|x86] [TAG]" >&2; exit 2 ;;
esac
docker image inspect "$base" >/dev/null || { echo "load the base image $base first" >&2; exit 1; }
docker buildx build --builder default --platform "$plat" --build-arg "BASE_IMAGE=$base" -t "$tag" --load "$here"
docker run --rm "${gpu[@]}" --network none --entrypoint python3 "$tag" /opt/base/first_boot_check.py
docker run --rm "${gpu[@]}" --network none --entrypoint python3 "$tag" /opt/starter/gpu_check.py $scan
# the solution's own imports, against the mounted code (as the harness mounts it)
docker run --rm "${gpu[@]}" --network none --read-only --tmpfs /tmp:size=8g,exec -e HOME=/tmp --shm-size=2g \
  -v "$here/code:/data/code:ro" -v "$here/models:/data/models:ro" --entrypoint python3 "$tag" -c "
import sys; sys.path.insert(0, '/data/code')
import rasterio, pyproj, transformers, kornia, einops, yacs, loguru, torch
from sd import settings
from sd.models import MinimaMatcher, XoFTRMatcher, make_encoder
from sd.rerank import make_reranker
from sd.dsmac import make_dsmac
e = make_encoder()
m = XoFTRMatcher() if settings.MATCHER in ('xoftr', 'minima_xoftr') else MinimaMatcher(settings.MATCHER, e.device)
m2 = MinimaMatcher(settings.MATCHER2, e.device) if settings.MATCHER2 else None
make_reranker(None)
make_dsmac(None)
print('solution imports + model load OK on', e.device, '| encoder', settings.RETRIEVAL_ENCODER, '| matcher',
      settings.MATCHER, '+', settings.MATCHER2 or '-', '| rerank', settings.RERANK, '| dsmac il', settings.DSMAC_INTERLEAVE,
      '| rasterio', rasterio.__version__, '| transformers', transformers.__version__)"
echo "--- labels / history (check for names before freezing) ---"
docker image inspect --format '{{json .Config.Labels}}' "$tag"
docker history --no-trunc --format '{{.CreatedBy}}' "$tag" | grep -iE 'iit|institute' && { echo "NAME FOUND IN HISTORY" >&2; exit 1; } || true
echo "built $tag"
