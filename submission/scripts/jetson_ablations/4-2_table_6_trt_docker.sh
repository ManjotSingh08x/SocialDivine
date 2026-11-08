#!/usr/bin/env bash
# On the Jetson, in the mirror made by jetson_sync.sh push, when nothing else uses the GPU:
#   cd <mirror>/submission/scripts/jetson_ablations/jetson_ablations && ./4-2_table_6_trt_docker.sh [IMAGE]
# The INSIDE-the-container case, with the evaluation's flags (SPEC section 2):
#   --network none --read-only --tmpfs /tmp:size=8g,exec -e HOME=/tmp --shm-size=2g --runtime nvidia
# Mounts this submission's code/ and models/ exactly as the harness does, and trt_models/ (ONNX) at /data/trt.
# Test A: XOFTR_BACKEND=trt, TRT_ENGINE_MODE=startup -> engine built in /tmp inside the container (timed), 4 matches.
# Test B: TRT_ENGINE_MODE=cache with the read-only /data/trt as cache -> must fall back to building into /tmp.
# Prints the backend actually used (a failure falls back to PyTorch and says why). Log: submission/runs/trt/docker.log
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
sub="$(cd -- "$here/../.." && pwd)"
image="${1:-team4389:dev}"
docker image inspect "$image" >/dev/null
busy="$(ps -eo pid=,comm=,args= | awk '$2 ~ /^(python[0-9.]*|trtexec)$/' | grep -E 'code/run serve|profile_run.py|evaluate.py' || true)"
[ -z "$busy" ] || { echo "the GPU is in use, timings would be wrong:" >&2; echo "$busy" >&2; exit 1; }
out="$sub/runs/trt"
mkdir -p "$out"
models="$(readlink -f "$sub/models")"   # a symlinked models/ is resolved, as a docker -v source must be
for mode in startup cache; do
  ov="$out/docker_overrides_$mode.json"
  echo "{\"XOFTR_BACKEND\": \"trt\", \"TRT_ENGINE_MODE\": \"$mode\", \"TRT_CACHE_DIR\": \"/data/trt\", \"XOFTR_ONNX\": \"/data/trt/xoftr_static.onnx\"}" > "$ov"
  echo "=== inside $image, TRT_ENGINE_MODE=$mode" | tee -a "$out/docker.log"
  docker run --rm --runtime nvidia --network none --read-only --tmpfs /tmp:size=8g,exec -e HOME=/tmp --shm-size=2g \
    -v "$sub/code:/data/code:ro" -v "$models:/data/models:ro" -v "$sub/trt_models:/data/trt:ro" -v "$ov:/data/overrides.json:ro" \
    -e SD_OVERRIDES=/data/overrides.json -e PYTHONDONTWRITEBYTECODE=1 --entrypoint python3 "$image" -c "
import sys, time
sys.path.insert(0, '/data/code')
t = time.time()
import numpy as np, torch
from sd import settings
from sd.models import XoFTRMatcher
m = XoFTRMatcher()
print('backend used:', m.backend, '| info:', m.backend_info, '| matcher init incl. engine: %.1f s' % (time.time() - t), flush=True)
rng = np.random.default_rng(0)
a = rng.random((448, 464), dtype=np.float32); b = rng.random((928, 928), dtype=np.float32)
for i in range(4):
    t = time.time(); p0, p1, c = m(a, np.ones(a.shape, bool), b, np.ones(b.shape, bool)); torch.cuda.synchronize()
    print('pair %d: %.2f s, %d matches' % (i, time.time() - t, len(p0)), flush=True)
" 2>&1 | grep --line-buffered -vE "Warning|warn\(|meshgrid" | tee -a "$out/docker.log"
done
echo DOCKER_DONE
