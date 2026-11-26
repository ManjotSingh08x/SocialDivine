#!/usr/bin/env bash
# Fill submission/models/ from the team's model store (Poseidon, 4 TB Ironwolf) and check it against MANIFEST.sha256.
#   ./fetch_models.sh [SRC]      SRC default: poseidon:/mnt/ironwolf4tb/socialdivine/models
# What is where: descriptions.md at the repo root. code/XoFTR still comes from setup_assets.sh.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
src="${1:-poseidon:/mnt/ironwolf4tb/socialdivine/models}"
mkdir -p "$here/models"
rsync -a --info=progress2 "$src/" "$here/models/"
(cd "$here/models" && sha256sum --quiet -c MANIFEST.sha256) && echo "models OK: $(du -sh "$here/models" | cut -f1)"
