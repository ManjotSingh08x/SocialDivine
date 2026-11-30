#!/usr/bin/env bash
# Fill code/XoFTR and models/ from an existing SocialDivine checkout that has the weights
# (default: the one on the Jetson, /home/box/SocialDivine). Idempotent.
#   ./setup_assets.sh [SOURCE_REPO]
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
src="${1:-/home/box/SocialDivine}"
fm="$src/pipeline/fine_matching"
cr="$src/pipeline/coarse_retrievel"

# XoFTR inference code only (src/config + src/xoftr); training, datasets and Lightning are not needed.
x="$here/code/XoFTR"
rm -rf "$x" && mkdir -p "$x/src"
cp "$fm/XoFTR/LICENSE" "$x/"
cp "$fm/XoFTR/src/__init__.py" "$x/src/"
cp -r "$fm/XoFTR/src/config" "$fm/XoFTR/src/xoftr" "$x/src/"
# The source checkout must carry pipeline/fine_matching/compatibility.patch: get_cfg_defaults
# must not mutate the global config, and inference must not fabricate a fine match.
grep -q "config = _CN.clone()" "$x/src/config/default.py" &&
grep -q "mask.sum() == 0 and not self.inference" "$x/src/xoftr/xoftr_module/fine_matching.py" ||
  { echo "XoFTR in $fm is not patched: apply compatibility.patch there first" >&2; exit 1; }
find "$x" -name __pycache__ -prune -exec rm -rf {} +

# DINOv3 ViT-L (HF format)
mkdir -p "$here/models/dinov3" "$here/models/xoftr"
for f in config.json preprocessor_config.json model.safetensors LICENSE.md; do
  cp -u "$cr/$f" "$here/models/dinov3/"
done
cp -u "$fm/weights/weights_xoftr_640.ckpt" "$here/models/xoftr/"
echo "6e7f24e553f76746ef49061bf44c7d11252e56057470d1421bcd4e6506af3a67  $here/models/xoftr/weights_xoftr_640.ckpt" | sha256sum -c -
du -sh "$here/code/XoFTR" "$here/models"/*
