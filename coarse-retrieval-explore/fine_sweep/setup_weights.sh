#!/usr/bin/env bash
# Idempotent. Fetches everything run.py needs beyond the repo (needs network):
#   - STHN-two-stages weights (Hugging Face xjh19972/STHN-two-stages) -> $REFDATA/models/sthn/STHN-two-stages, with SHA256SUMS
#   - STHN code (arplaboratory/STHN, MIT) at a pinned commit -> $REFDATA/third_party/STHN
#   - SP + LightGlue + MINIMA-LightGlue weights via fine_match_candidates/setup_weights.sh --minima
#     -> coarse-retrieval-explore/processed_data/models/splg
#   - verifies the XoFTR checkpoint sha256 (expected value from submission/setup_assets.sh)
# REFDATA defaults to <repo>/refdata.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cre="$(dirname "$here")"
repo="$(dirname "$cre")"
REFDATA="${REFDATA:-$repo/refdata}"
STHN_COMMIT=0b44a8430273bf9c888cd61715d8c1fb68fc7f57   # arplaboratory/STHN main, 16 May 2026
XOFTR_SHA=6e7f24e553f76746ef49061bf44c7d11252e56057470d1421bcd4e6506af3a67
XOFTR_CKPT="${SD_XOFTR_CKPT:-$REFDATA/jetson_models/xoftr/weights_xoftr_640.ckpt}"

w="$REFDATA/models/sthn/STHN-two-stages"
mkdir -p "$w"
for f in config.json model.safetensors; do
  if [ -s "$w/$f" ]; then echo "have $f"; else
    curl -fL --retry 3 -o "$w/$f.part" "https://huggingface.co/xjh19972/STHN-two-stages/resolve/main/$f" && mv "$w/$f.part" "$w/$f" && echo "got $f"
  fi
done
( cd "$w" && sha256sum config.json model.safetensors | tee SHA256SUMS )

t="$REFDATA/third_party/STHN"
if [ ! -d "$t/.git" ]; then
  mkdir -p "$(dirname "$t")"
  git init -q "$t"
  git -C "$t" remote add origin https://github.com/arplaboratory/STHN
  git -C "$t" fetch -q --depth 1 origin "$STHN_COMMIT"
  git -C "$t" checkout -q FETCH_HEAD
fi
got="$(git -C "$t" rev-parse HEAD)"
[ "$got" = "$STHN_COMMIT" ] || { echo "STHN is at $got, expected $STHN_COMMIT" >&2; exit 1; }
echo "STHN code at $got"

# UASTHN (uncertainty-aware STHN, MIT): weights + code at a pinned commit
UASTHN_COMMIT=80ab6b5cac2f073ea1db77b520708d10425584af   # arplaboratory/UASTHN, 27 Feb 2026
uw="$REFDATA/models/sthn/UASTHN"
mkdir -p "$uw"
for f in config.json model.safetensors; do
  if [ -s "$uw/$f" ]; then echo "have UASTHN/$f"; else
    curl -fL --retry 3 -o "$uw/$f.part" "https://huggingface.co/xjh19972/UASTHN/resolve/main/$f" && mv "$uw/$f.part" "$uw/$f" && echo "got UASTHN/$f"
  fi
done
( cd "$uw" && sha256sum config.json model.safetensors | tee SHA256SUMS )
ut="$REFDATA/third_party/UASTHN"
if [ ! -d "$ut/.git" ]; then
  git init -q "$ut"
  git -C "$ut" remote add origin https://github.com/arplaboratory/UASTHN
  git -C "$ut" fetch -q --depth 1 origin "$UASTHN_COMMIT"
  git -C "$ut" checkout -q FETCH_HEAD
fi
got="$(git -C "$ut" rev-parse HEAD)"
[ "$got" = "$UASTHN_COMMIT" ] || { echo "UASTHN is at $got, expected $UASTHN_COMMIT" >&2; exit 1; }
echo "UASTHN code at $got"

"$cre/fine_match_candidates/setup_weights.sh" --minima

if [ -s "$XOFTR_CKPT" ]; then
  echo "$XOFTR_SHA  $XOFTR_CKPT" | sha256sum -c -
else
  echo "XoFTR checkpoint missing: $XOFTR_CKPT (submission/setup_assets.sh or refdata/jetson_models)" >&2
  exit 1
fi
