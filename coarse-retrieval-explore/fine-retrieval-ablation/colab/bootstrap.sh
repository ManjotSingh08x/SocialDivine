#!/usr/bin/env bash
# Colab side. Rebuilds a working runtime from Google Drive after any restart. Idempotent.
#   bash /content/drive/MyDrive/socialdivine/code/bootstrap.sh
# or, once the repo exists:
#   bash /content/SocialDivine/coarse-retrieval-explore/fine-retrieval-ablation/colab/bootstrap.sh
#
# Everything generated on Colab lives on Drive, so a dead runtime loses nothing:
#   results/ablation/  ablation caches, CSVs, logs, easy-pair results        (linked: written there directly)
#   frozen/            tune-frozen choices (frozen/*.json; bring back to git) (linked: written there directly)
#   weights/           extra matcher code + weights (SuperGlue, ...)          (linked: written there directly)
#   derived/           rebuilt pyramid, downloaded SP/LG weights, unpacked drone frames: restored from Drive on a new
#                      runtime, sha256-checked against the laptop, rebuilt only if missing or different, saved back
# Only the extracted GeoTIFFs (44 GB) are not cached: restoring them from the 17 GB zips in maps/ reads less from Drive.
#
# Steps: code -> Drive links -> pip -> originals from the team's shared Drive folder -> local disk -> laptop-only
# coarse.tar -> derived (restore, verify / rebuild, save back) -> env -> pytest. First run ~20-30 min, later ~10 min
# (tif extraction), with the GPU idle: a CPU runtime is fine for the first run.
set -euo pipefail
DRIVE="${DRIVE_ROOT:-/content/drive/MyDrive/socialdivine}"
REPO="${REPO_DIR:-/content/SocialDivine}"
BRANCH="${BRANCH:-coarse-retreival-explore}"
CRE="$REPO/coarse-retrieval-explore"
ABL="$CRE/fine-retrieval-ablation"
SAT="$REPO/refdata/satellite/cartosat3_pan"
PROC="$CRE/processed_data"
DRONE="$REPO/refdata/drone/d1"
DER="$DRIVE/derived"

[ -d "$DRIVE/code" ] || { echo "no $DRIVE/code: mount Drive in the notebook first, then run colab/upload.sh on the laptop" >&2; exit 1; }
export LD_LIBRARY_PATH="/usr/lib64-nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"   # ssh shells don't inherit Colab's
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "no GPU (CPU runtime): fine for set-up, not for runs"

# 1. code: bundle (exact branch commit) + overlay (uncommitted laptop work). Re-applied every run (laptop is the source).
if [ ! -d "$REPO/.git" ]; then git clone -q -b "$BRANCH" "$DRIVE/code/SocialDivine.bundle" "$REPO"; fi
git -C "$REPO" fetch -q "$DRIVE/code/SocialDivine.bundle" "$BRANCH" && git -C "$REPO" checkout -q -f -B "$BRANCH" FETCH_HEAD
tar -C "$REPO" -xf "$DRIVE/code/overlay.tar"
echo "code at $(git -C "$REPO" rev-parse --short HEAD) + overlay ($(tar -tf "$DRIVE/code/overlay.tar" | wc -l) files)"

# 2. outputs written on Colab go straight to Drive. A real folder from the repo (e.g. frozen/ with laptop files) is
#    merged into Drive first without overwriting what Colab already wrote there, then replaced by the link.
link_to_drive() {   # <repo dir> <drive dir>
  mkdir -p "$2"
  if [ -d "$1" ] && [ ! -L "$1" ]; then cp -rn "$1"/. "$2"/ 2>/dev/null || true; rm -rf "$1"; fi
  [ -L "$1" ] || ln -s "$2" "$1"
}
link_to_drive "$ABL/results" "$DRIVE/results/ablation"
link_to_drive "$ABL/frozen" "$DRIVE/frozen"
link_to_drive "$ABL/weights" "$DRIVE/weights"
FRE="$CRE/fine_retrieval_exp"                     # DISK training + 9.1 sweep (fine_retrieval_exp/README.md)
link_to_drive "$FRE/runs" "$DRIVE/fre/runs"       # sites.json, val pairs, desc_* / lg_* checkpoints + log.jsonl
link_to_drive "$FRE/results" "$DRIVE/fre/results" # per-frame caches, gates, reports, charts
link_to_drive "$FRE/frozen" "$DRIVE/fre/frozen"   # tune-frozen choices (bring back to git)
mkdir -p "$DRIVE/fre/bank" "$DRIVE/logs"          # pair bank mirror (the working copy is on local disk: /content/fre_bank)

# 3. python deps (keep Colab's CUDA torch; gdown for the shared folder, rasterio for the pyramid)
pip install -q -r "$ABL/colab/requirements-colab.txt"

# 4. originals: team's shared Drive folder -> MyDrive/socialdivine (Google to Google, CRC-verified) -> local disk
python3 "$ABL/colab/fetch_gdrive.py" --drive "$DRIVE"
mkdir -p "$DER/pyramid" "$DER/models/splg" "$DER/drone"
# many small files: through the FUSE mount one by one takes ~45 min; rclone in parallel (when the VM has the gdrive
# remote, i.e. Drive was mounted by drive_mount.sh) takes ~1 min
RREM="gdrive:${DRIVE#/content/drive/MyDrive/}"
fast_copy() {   # <drive dir> <local dir>
  if command -v rclone >/dev/null && rclone listremotes 2>/dev/null | grep -q '^gdrive:$'; then
    rclone copy "$RREM/${1#$DRIVE/}" "$2" --transfers 32 --checkers 32 && return 0
  fi
  cp -r "$1"/. "$2"/
}
[ -d "$DRONE/frames" ] || { [ -d "$DER/drone/d1/frames" ] && mkdir -p "$DRONE.part" && fast_copy "$DER/drone/d1" "$DRONE.part" && mv "$DRONE.part" "$DRONE"; } || true
python3 "$ABL/colab/unpack_inputs.py" --drive "$DRIVE" --repo "$REPO"

# 5. laptop-only derived files (coarse-retrieval output, standard lists, map_index.json): `colab/upload.sh derived`
[ -f "$DRIVE/data/coarse.tar" ] || { echo "no $DRIVE/data/coarse.tar: run colab/upload.sh derived on the laptop" >&2; exit 1; }
[ -f "$CRE/.coarse_unpacked" ] || { tar -C "$CRE" -xf "$DRIVE/data/coarse.tar"; touch "$CRE/.coarse_unpacked"; }
if [ -f "$DRIVE/data/xoftr.tar" ]; then           # T8: XoFTR code + checkpoint (same sha256 as fine_sweep/setup_weights.sh)
  tar -C "$REPO" -xf "$DRIVE/data/xoftr.tar"
  echo "6e7f24e553f76746ef49061bf44c7d11252e56057470d1421bcd4e6506af3a67  $REPO/refdata/jetson_models/xoftr/weights_xoftr_640.ckpt" | sha256sum -c -
fi

# 6. derived: restore from Drive, verify against the laptop's sha256, rebuild / download what is missing, save back
mkdir -p "$PROC/pyramid" "$PROC/models/splg"
[ -n "$(ls -A "$PROC/pyramid" 2>/dev/null)" ] || fast_copy "$DER/pyramid" "$PROC/pyramid" 2>/dev/null || true
cp -rn "$DER/pyramid"/. "$PROC/pyramid"/ 2>/dev/null || true
cp -rn "$DER/models/splg"/. "$PROC/models/splg"/ 2>/dev/null || true
bash "$CRE/fine_match_candidates/setup_weights.sh" --minima          # skips files already present
CRE_SAT="$SAT" CRE_PROCESSED="$PROC" python3 "$ABL/colab/rebuild_derived.py"   # exits non-zero on any mismatch
save_back() {      # <local dir> <drive dir>: copy files Drive lacks or holds at a different size
  for f in "$1"/*; do
    [ -f "$f" ] || continue
    d="$2/$(basename "$f")"
    if [ ! -f "$d" ] || [ "$(stat -c %s "$f")" != "$(stat -c %s "$d")" ]; then cp "$f" "$d.part" && mv "$d.part" "$d" && echo "saved to Drive: $d"; fi
  done
}
save_back "$PROC/pyramid" "$DER/pyramid"
save_back "$PROC/models/splg" "$DER/models/splg"
[ -d "$DER/drone/d1/frames" ] || { rm -rf "$DER/drone/d1.part"; cp -r "$DRONE" "$DER/drone/d1.part" && mv "$DER/drone/d1.part" "$DER/drone/d1" && echo "saved to Drive: $DER/drone/d1"; }
date -u +"%Y-%m-%dT%H:%M:%SZ verified against colab/manifest.json" > "$DER/VERIFIED"

# 7. env + tests
{
  echo "export LD_LIBRARY_PATH=\"/usr/lib64-nvidia\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}\""
  echo "export CRE_SAT=\"$SAT\" CRE_DRONE=\"$DRONE\" CRE_PROCESSED=\"$PROC\""
  echo "export PYTHONPATH=\"$CRE/fine_sweep:$ABL\${PYTHONPATH:+:\$PYTHONPATH}\""
  echo "export TORCH_HOME=\"$ABL/weights/torch\"      # lightglue (T7) weights cached on Drive"
} > "$ABL/colab/env.sh"
source "$ABL/colab/env.sh"
# tests are a report, not a gate: one numerically flaky test must not stop a runtime's work (seen 2026-11-30)
cd "$CRE" && { python3 -m pytest -q fine_sweep/tests fine-retrieval-ablation/tests fine_retrieval_exp/tests 2>&1 | tail -3 || echo "WARNING: some tests failed (see above); continuing"; }
echo "ready: source $ABL/colab/env.sh"
