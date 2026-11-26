#!/usr/bin/env bash
# Downloads the SuperPoint + LightGlue weights once (needs network; run on the laptop, then sync to the Jetson).
#   ./setup_weights.sh [--minima]
# -> ../processed_data/models/splg/ (git-ignored). bench.py reads them from there, never from the network.
# superpoint_v1.pth: MagicLeap weights, non-commercial research licence. LightGlue weights: cvg, Apache-2.0.
# --minima: MINIMA's thermal-trained LightGlue (same architecture, same latency); the URL is MINIMA's release asset.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
dst="$here/../processed_data/models/splg"
mkdir -p "$dst"
get() {  # url file
  if [ -s "$dst/$2" ]; then echo "have $2"; return; fi
  curl -fL --retry 3 -o "$dst/$2.part" "$1" && mv "$dst/$2.part" "$dst/$2" && echo "got $2"
}
get https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_v1.pth superpoint_v1.pth
get https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_lightglue.pth superpoint_lightglue_v0-1_arxiv.pth
if [ "${1:-}" = "--minima" ]; then
  get "${MINIMA_URL:-https://github.com/LSXI7/storage/releases/download/MINIMA/minima_lightglue.pth}" minima_lightglue.pth
fi
( cd "$dst" && sha256sum *.pth )
