#!/usr/bin/env bash
# Build and check the team image on the Jetson (run from this folder).
#   ./build_image.sh [TAG]          default tag: team4389:dev
# Needs uav-geoloc-base:jp6-arm64 loaded (docker load -i uav-geoloc-base_jp6-arm64.tar.gz).
# Image names carry only the team code (mid-term rule: no institute name anywhere, labels included).
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
tag="${1:-team4389:dev}"
docker image inspect uav-geoloc-base:jp6-arm64 >/dev/null || { echo "load the base image first" >&2; exit 1; }
docker build -t "$tag" "$here"
docker run --rm --runtime nvidia --network none --entrypoint python3 "$tag" /opt/base/first_boot_check.py
docker run --rm --runtime nvidia --network none --entrypoint python3 "$tag" /opt/starter/gpu_check.py
# the solution's own imports, against the mounted code (as the harness mounts it)
docker run --rm --runtime nvidia --network none --read-only --tmpfs /tmp:size=1g,exec -e HOME=/tmp \
  -v "$here/code:/data/code:ro" -v "$here/models:/data/models:ro" --entrypoint python3 "$tag" -c "
import os, sys; sys.path.insert(0, '/data/code')
import rasterio, pyproj, transformers, kornia, einops, yacs, loguru, scipy, torch
from sd import settings, ttiers, render_compare_pnp
from sd.models import make_encoder
from sd.disklg import DiskLG
from sd.rerank import make_reranker
from sd.dsmac import make_dsmac
e = make_encoder()
if settings.FINE_SCHEDULE in settings.T_TIERS:
    ckpt = os.path.join(settings.MODELS_DIR, 'disklg', settings.T_TIER_CKPT[settings.FINE_SCHEDULE])
    m = DiskLG(settings.DISK_LG_WEIGHTS, ckpt, device=str(e.device), max_kp=settings.DISK_LG_MAX_KP,
               impl=settings.DISK_LG_IMPL, fp16=settings.DISK_LG_FP16, load_adaptive=False)
    fine_desc = f'{settings.FINE_SCHEDULE} ({os.path.basename(ckpt)})'
else:
    from sd.models import MinimaMatcher, XoFTRMatcher
    m = XoFTRMatcher() if settings.MATCHER in ('xoftr', 'minima_xoftr') else MinimaMatcher(settings.MATCHER, e.device)
    fine_desc = f'{settings.FINE_SCHEDULE} ({settings.MATCHER} + {settings.MATCHER2 or \"-\"})'
make_reranker(None)
make_dsmac(None)
print('solution imports + model load OK on', e.device, '| encoder', settings.RETRIEVAL_ENCODER, '| fine',
      fine_desc, '| rerank', settings.RERANK, '| dsmac il', settings.DSMAC_INTERLEAVE,
      '| rasterio', rasterio.__version__, '| scipy', scipy.__version__)"
echo "--- labels / history (check for names before freezing) ---"
docker image inspect --format '{{json .Config.Labels}}' "$tag"
docker history --no-trunc --format '{{.CreatedBy}}' "$tag" | grep -iE 'iit|institute' && { echo "NAME FOUND IN HISTORY" >&2; exit 1; } || true
echo "built $tag"
