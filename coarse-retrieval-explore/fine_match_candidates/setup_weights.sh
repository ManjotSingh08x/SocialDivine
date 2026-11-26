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
# expected hashes (downloaded 26 Nov 2026); a mismatch means different weights than the reported runs
( cd "$dst" && sha256sum -c --ignore-missing - <<'SUMS'
52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e  superpoint_v1.pth
6ff7040d0a497fc6639337946d7538dae07428c18f77a067a0b5a960e7cc551a  superpoint_lightglue_v0-1_arxiv.pth
bd981be2f5e8cdab120bb0380d132bf7d2ec20cd61499f92f283660bf2f5b126  minima_lightglue.pth
SUMS
)
