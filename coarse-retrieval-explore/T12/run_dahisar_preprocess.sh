#!/usr/bin/env bash
# Fresh latest-code Dahisar reference preprocessing (Stages 0..4, copy_map=True) for:
#   1. Fine-tuned store (STORE_FT): stages caevl.pt, disk.pt, lg_disk.pt into STORE_FT/models/,
#      runs submission/code/preprocess, computes tune100 query_mean.json, saves synthetic
#      query_mean_synth.json if present, and runs automated Python integrity checks.
#   2. Optional Zero-Shot Pokhran store (STORE_ZEROSHOT): symlinks map/, pyramid/, and dem/
#      from STORE_FT (avoiding ~10 GiB duplicate satellite copies), runs Stage 3 embedding
#      with baseline Pokhran caevl.pt, stages baseline caevl_query_mean.json, and verifies.
set -euo pipefail

# Single-thread CPU library caps (prevent BLAS/OMP/GDAL oversubscription in parallel workers)
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export GDAL_NUM_THREADS="${GDAL_NUM_THREADS:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export GDAL_CACHEMAX="${GDAL_CACHEMAX:-256}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Defaults (all overridable via environment variables or CLI flags)
CODE_DIR="${CODE_DIR:-$REPO_ROOT/submission/code}"
TOOLS_DIR="${TOOLS_DIR:-$REPO_ROOT/submission/tools}"
RAW_MAP_DIR="${RAW_MAP_DIR:-$REPO_ROOT/data/dahisar/sat_imagery}"
CLEAN_DEM_DIR="${CLEAN_DEM_DIR:-$REPO_ROOT/data/dahisar/dem_clean}"
MODELS_DIR="${MODELS_DIR:-$REPO_ROOT/submission/models}"
FT_EXPORTS_DIR="${FT_EXPORTS_DIR:-$REPO_ROOT/data/dahisar/ft_exports}"
TUNE100_DIR="${TUNE100_DIR:-$REPO_ROOT/data/dahisar/splits/tune100}"
STORE_FT="${STORE_FT:-$REPO_ROOT/data/dahisar/stores/store_ft}"
STORE_ZEROSHOT="${STORE_ZEROSHOT:-}"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
EXPECTED_MAP_FILES="${EXPECTED_MAP_FILES:-268234921/BAND.tif,268234931/BAND.tif}"
EXPECTED_DEM_FILE="${EXPECTED_DEM_FILE:-dahiser_copernicus_glo30_merged.tif}"
EXPECTED_TUNE_FRAMES="${EXPECTED_TUNE_FRAMES:-100}"
DRY_RUN=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Builds latest-code Dahisar reference store (STORE_FT) and optional Zero-Shot store (STORE_ZEROSHOT).
Every option can also be supplied via the matching environment variable.

Options:
  --code-dir PATH             submission/code directory (default: $CODE_DIR)
  --tools-dir PATH            submission/tools directory (default: $TOOLS_DIR)
  --raw-map-dir PATH          Raw Dahisar satellite GeoTIFF root (default: $RAW_MAP_DIR)
  --clean-dem-dir PATH        Single-file merged DEM directory (default: $CLEAN_DEM_DIR)
  --models-dir PATH           Baseline Pokhran models directory (default: $MODELS_DIR)
  --ft-exports-dir PATH       Directory with fine-tuned caevl.pt, disk.pt, lg_disk.pt (default: $FT_EXPORTS_DIR)
  --tune100-dir PATH          Dahisar tune100 split dir (metadata.csv, images/, tune100.txt) (default: $TUNE100_DIR)
  --store-ft PATH             Output fine-tuned artefacts store (default: $STORE_FT)
  --store-zeroshot PATH       Optional Zero-Shot store sharing map/, pyramid/, dem/ via symlinks
  --python-bin PATH           Python interpreter (default: $PYTHON_BIN)
  --cuda-visible-devices STR  CUDA_VISIBLE_DEVICES value (default: inherit environment)
  --dry-run                   Validate syntax, wiring, tool paths, and sd imports without running preprocess
  -h, --help                  Show this help text
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --code-dir)              CODE_DIR="$2"; shift 2 ;;
    --tools-dir)             TOOLS_DIR="$2"; shift 2 ;;
    --raw-map-dir)           RAW_MAP_DIR="$2"; shift 2 ;;
    --clean-dem-dir)         CLEAN_DEM_DIR="$2"; shift 2 ;;
    --models-dir)            MODELS_DIR="$2"; shift 2 ;;
    --ft-exports-dir)        FT_EXPORTS_DIR="$2"; shift 2 ;;
    --tune100-dir)           TUNE100_DIR="$2"; shift 2 ;;
    --store-ft)              STORE_FT="$2"; shift 2 ;;
    --store-zeroshot)        STORE_ZEROSHOT="$2"; shift 2 ;;
    --python-bin)            PYTHON_BIN="$2"; shift 2 ;;
    --cuda-visible-devices)  CUDA_VISIBLE_DEVICES="$2"; shift 2 ;;
    --dry-run)               DRY_RUN=1; shift ;;
    -h|--help)               usage; exit 0 ;;
    *)                       echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# Export CUDA_VISIBLE_DEVICES only when explicitly non-empty (empty string hides all GPUs in CUDA)
if [[ -n "$CUDA_VISIBLE_DEVICES" ]]; then
  export CUDA_VISIBLE_DEVICES
fi
export SD_MODELS="$MODELS_DIR"
export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"

log() {
  printf '[dahisar-preprocess] %s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

die() {
  printf '[dahisar-preprocess] ERROR: %s\n' "$*" >&2
  exit 1
}

atomic_copy() {
  local src="$1" dst="$2"
  [[ -f "$src" ]] || die "missing source file: $src"
  mkdir -p "$(dirname "$dst")"
  local tmp="${dst}.part.$$"
  cp -f "$src" "$tmp"
  mv -f "$tmp" "$dst"
}

safe_symlink_dir() {
  local target_abs="$1" link_path="$2"
  [[ -d "$target_abs" ]] || die "symlink target directory missing: $target_abs"
  if [[ -e "$link_path" && ! -L "$link_path" ]]; then
    die "refusing to overwrite non-symlink path: $link_path"
  fi
  mkdir -p "$(dirname "$link_path")"
  ln -sfn "$target_abs" "$link_path"
}

sha256_of() {
  sha256sum "$1" | awk '{print $1}'
}

log "Resolved configuration:"
log "  CODE_DIR            = $CODE_DIR"
log "  TOOLS_DIR           = $TOOLS_DIR"
log "  RAW_MAP_DIR         = $RAW_MAP_DIR"
log "  CLEAN_DEM_DIR       = $CLEAN_DEM_DIR"
log "  MODELS_DIR          = $MODELS_DIR"
log "  FT_EXPORTS_DIR      = $FT_EXPORTS_DIR"
log "  TUNE100_DIR         = $TUNE100_DIR"
log "  STORE_FT            = $STORE_FT"
log "  STORE_ZEROSHOT      = ${STORE_ZEROSHOT:-<disabled>}"
log "  PYTHON_BIN          = $PYTHON_BIN"
log "  CUDA_VISIBLE_DEVICES= ${CUDA_VISIBLE_DEVICES:-<inherit>}"
log "  DRY_RUN             = $DRY_RUN"

# Validate core tooling in both dry-run and live modes
command -v "$PYTHON_BIN" >/dev/null 2>&1 || [[ -x "$PYTHON_BIN" ]] || die "PYTHON_BIN not executable: $PYTHON_BIN"
[[ -f "$CODE_DIR/preprocess" ]] || die "missing preprocess entrypoint: $CODE_DIR/preprocess"
[[ -f "$TOOLS_DIR/query_mean.py" ]] || die "missing query_mean tool: $TOOLS_DIR/query_mean.py"

if [[ "$DRY_RUN" -eq 1 ]]; then
  log "DRY-RUN: verifying Python imports (sd.build, sd.centring, sd.map_proc.embed, sd.map_proc.verify)..."
  "$PYTHON_BIN" - "$CODE_DIR" <<'PY'
import sys
code_dir = sys.argv[1]
if code_dir not in sys.path:
    sys.path.insert(0, code_dir)
from sd import build, centring, settings  # noqa: F401
from sd.map_proc import embed, verify  # noqa: F401
print(f"[dry-run] imports OK: RETRIEVAL_ENCODER={settings.RETRIEVAL_ENCODER}, "
      f"levels={len(settings.TILE_GSD_LEVELS)}, PREPROCESS_PRE_CENTRE={settings.PREPROCESS_PRE_CENTRE}, "
      f"PREPROCESS_VERIFY={settings.PREPROCESS_VERIFY}")
PY
  log "DRY-RUN planned steps:"
  log "  (a) Stage caevl.pt, disk.pt, lg_disk.pt from $FT_EXPORTS_DIR -> $STORE_FT/models/ (atomic copy + SHA-256)"
  log "  (b) $PYTHON_BIN $CODE_DIR/preprocess \"$RAW_MAP_DIR\" \"$STORE_FT\" --dem-dir \"$CLEAN_DEM_DIR\""
  log "  (c) $PYTHON_BIN $TOOLS_DIR/query_mean.py \"$TUNE100_DIR\" \"$STORE_FT/query_mean.json\" --frames \"$TUNE100_DIR/tune100.txt\" --encoder caevl --weights \"$STORE_FT/models/caevl.pt\""
  log "  (d) If $FT_EXPORTS_DIR/caevl_query_mean.json exists -> atomic copy to $STORE_FT/query_mean_synth.json"
  log "  (e) Integrity check: tokens_centred=True, 2 distinct maps ($EXPECTED_MAP_FILES), 1 DEM ($EXPECTED_DEM_FILE), weights_sha256 match, frames==$EXPECTED_TUNE_FRAMES, load_thermal_mean(require_sha_match=True)"
  if [[ -n "$STORE_ZEROSHOT" ]]; then
    log "  (f) Build Zero-Shot store $STORE_ZEROSHOT: symlink map/, pyramid/, dem/ from $STORE_FT, Stage 3 embed with $MODELS_DIR/caevl/caevl.pt, stage $CODE_DIR/sd/caevl_query_mean.json, verify"
  else
    log "  (f) STORE_ZEROSHOT not set (skipped)"
  fi
  log "DRY-RUN passed cleanly."
  exit 0
fi

# Live input validation
[[ -d "$RAW_MAP_DIR" ]] || die "RAW_MAP_DIR not found: $RAW_MAP_DIR"
[[ -d "$CLEAN_DEM_DIR" ]] || die "CLEAN_DEM_DIR not found: $CLEAN_DEM_DIR"
[[ -d "$MODELS_DIR" ]] || die "MODELS_DIR not found: $MODELS_DIR"
[[ -d "$FT_EXPORTS_DIR" ]] || die "FT_EXPORTS_DIR not found: $FT_EXPORTS_DIR"
[[ -f "$TUNE100_DIR/metadata.csv" ]] || die "missing $TUNE100_DIR/metadata.csv"
[[ -d "$TUNE100_DIR/images" ]] || die "missing $TUNE100_DIR/images"
[[ -f "$TUNE100_DIR/tune100.txt" ]] || die "missing $TUNE100_DIR/tune100.txt"

# ---------------------------------------------------------------------------
# (a) Stage fine-tuned caevl.pt, disk.pt, lg_disk.pt into $STORE_FT/models/
# ---------------------------------------------------------------------------
log "Step (a): staging fine-tuned weights into $STORE_FT/models/"
mkdir -p "$STORE_FT/models"
for wf in caevl.pt disk.pt lg_disk.pt; do
  src="$FT_EXPORTS_DIR/$wf"
  dst="$STORE_FT/models/$wf"
  atomic_copy "$src" "$dst"
  log "  staged $wf sha256=$(sha256_of "$dst") ($(stat -c%s "$dst") bytes)"
done

# ---------------------------------------------------------------------------
# (b) Run fresh latest-code submission/code/preprocess (copy_map=True, Stages 0..4)
# ---------------------------------------------------------------------------
log "Step (b): running submission/code/preprocess -> $STORE_FT"
# Note: sd/build.py writes all timestamped log lines natively to $STORE_FT/preprocess.log and prints to stdout.
"$PYTHON_BIN" "$CODE_DIR/preprocess" "$RAW_MAP_DIR" "$STORE_FT" --dem-dir "$CLEAN_DEM_DIR" 2>&1 \
  | tee "$STORE_FT/run_preprocess.console.log"

[[ -f "$STORE_FT/preprocess.log" ]] || die "expected $STORE_FT/preprocess.log after preprocess"
log "Step (b) summary (last 5 lines of $STORE_FT/preprocess.log):"
tail -n 5 "$STORE_FT/preprocess.log" | sed 's/^/  | /'

# ---------------------------------------------------------------------------
# (c) Compute $STORE_FT/query_mean.json strictly on tune100
# ---------------------------------------------------------------------------
log "Step (c): computing $STORE_FT/query_mean.json strictly on tune100 ($TUNE100_DIR/tune100.txt)"
QM_TMP="$STORE_FT/query_mean.json.part.$$"
"$PYTHON_BIN" "$TOOLS_DIR/query_mean.py" \
  "$TUNE100_DIR" "$QM_TMP" \
  --frames "$TUNE100_DIR/tune100.txt" \
  --encoder caevl \
  --weights "$STORE_FT/models/caevl.pt"
mv -f "$QM_TMP" "$STORE_FT/query_mean.json"
log "  wrote $STORE_FT/query_mean.json sha256=$(sha256_of "$STORE_FT/query_mean.json")"

# ---------------------------------------------------------------------------
# (d) Save synthetic validation query mean if exported alongside FT weights
# ---------------------------------------------------------------------------
SYNTH_QM="$FT_EXPORTS_DIR/caevl_query_mean.json"
if [[ -f "$SYNTH_QM" ]]; then
  log "Step (d): saving synthetic query mean -> $STORE_FT/query_mean_synth.json"
  atomic_copy "$SYNTH_QM" "$STORE_FT/query_mean_synth.json"
  log "  saved query_mean_synth.json sha256=$(sha256_of "$STORE_FT/query_mean_synth.json")"
else
  log "Step (d): $SYNTH_QM not present (skipping query_mean_synth.json)"
fi

# ---------------------------------------------------------------------------
# (e) Automated Python integrity check on STORE_FT
# ---------------------------------------------------------------------------
log "Step (e): running automated integrity check on $STORE_FT"
"$PYTHON_BIN" - "$CODE_DIR" "$STORE_FT" "$EXPECTED_MAP_FILES" "$EXPECTED_DEM_FILE" "$EXPECTED_TUNE_FRAMES" <<'PY'
import json
import os
import sys
import numpy as np

code_dir, store_ft, exp_maps_csv, exp_dem, exp_frames_s = sys.argv[1:6]
exp_maps = [m.strip() for m in exp_maps_csv.split(",") if m.strip()]
exp_frames = int(exp_frames_s)

if code_dir not in sys.path:
    sys.path.insert(0, code_dir)
from sd import centring

idx_path = os.path.join(store_ft, "index.json")
assert os.path.isfile(idx_path), f"missing {idx_path}"
with open(idx_path, "r", encoding="utf-8") as f:
    index = json.load(f)

# 1. Pre-centred tokens flag
assert index.get("tokens_centred") is True, f"expected tokens_centred=True, got {index.get('tokens_centred')!r}"

# 2. Exactly 2 distinct satellite maps matching expected relative paths
maps = index.get("maps") or []
map_files = [m["file"].replace("\\", "/") for m in maps]
assert len(maps) == len(exp_maps) and len(set(map_files)) == len(exp_maps), (
    f"expected {len(exp_maps)} distinct maps, got {map_files}"
)
assert set(map_files) == set(exp_maps), f"expected map files {exp_maps}, got {map_files}"
for mf in map_files:
    mp = os.path.join(store_ft, "map", mf)
    assert os.path.isfile(mp), f"missing copied satellite raster {mp}"

# 3. Exactly 1 merged DEM tile matching expected filename
dems = index.get("dem") or []
assert len(dems) == 1, f"expected len(dem)==1, got {len(dems)}: {dems}"
dem_rel = dems[0]["file"].replace("\\", "/")
assert os.path.basename(dem_rel) == exp_dem, f"expected DEM {exp_dem!r}, got {dem_rel!r}"
assert os.path.isfile(os.path.join(store_ft, dem_rel)), f"missing DEM file {os.path.join(store_ft, dem_rel)}"

# 4. Staged model weights & builder weights_sha256 equality
caevl_pt = os.path.join(store_ft, "models", "caevl.pt")
for wf in ("caevl.pt", "disk.pt", "lg_disk.pt"):
    assert os.path.isfile(os.path.join(store_ft, "models", wf)), f"missing staged model {wf}"
caevl_sha = centring.file_sha256(caevl_pt)
builder = index.get("builder") or {}
built_sha = builder.get("weights_sha256")
assert built_sha == caevl_sha, (
    f"index.json builder.weights_sha256 ({built_sha}) != sha256(models/caevl.pt) ({caevl_sha})"
)

# 5. tune100 query_mean.json weights_sha256, frames count, and strict load_thermal_mean check
qm_path = os.path.join(store_ft, "query_mean.json")
assert os.path.isfile(qm_path), f"missing {qm_path}"
with open(qm_path, "r", encoding="utf-8") as f:
    qm = json.load(f)
assert qm.get("weights_sha256") == caevl_sha, (
    f"query_mean.json weights_sha256 ({qm.get('weights_sha256')}) != caevl.pt ({caevl_sha})"
)
assert int(qm.get("frames", -1)) == exp_frames, (
    f"query_mean.json frames ({qm.get('frames')}) != {exp_frames}"
)

tokens = np.load(os.path.join(store_ft, "tokens.npy"), mmap_mode="r")
tiles = np.load(os.path.join(store_ft, "tiles.npy"), mmap_mode="r")
assert len(tokens) == len(tiles) and len(tokens) > 0, f"tiles/tokens mismatch: {tiles.shape} vs {tokens.shape}"
mu = centring.load_thermal_mean(
    qm_path, int(tokens.shape[1]), "caevl",
    weights_path=caevl_pt, require_sha_match=True,
)
assert mu.shape == (int(tokens.shape[1]),) and np.isfinite(mu).all()

print(
    f"[verify:store_ft] OK: tiles={len(tiles):,}, dim={tokens.shape[1]}, maps={map_files}, "
    f"dem={dem_rel}, caevl_sha={caevl_sha[:12]}, qm_frames={qm['frames']}, |mu|={float(np.linalg.norm(mu)):.4f}"
)
PY

# ---------------------------------------------------------------------------
# (f) Optional Zero-Shot Pokhran store sharing map/, pyramid/, dem/ via symlinks
# ---------------------------------------------------------------------------
if [[ -n "$STORE_ZEROSHOT" ]]; then
  BASE_CAEVL="$MODELS_DIR/caevl/caevl.pt"
  BASE_QM_SRC="$CODE_DIR/sd/caevl_query_mean.json"
  [[ -f "$BASE_CAEVL" ]] || die "missing baseline Pokhran CAEVL checkpoint: $BASE_CAEVL"
  [[ -f "$BASE_QM_SRC" ]] || die "missing baseline CAEVL query mean: $BASE_QM_SRC"

  STORE_FT_ABS="$(realpath "$STORE_FT")"
  mkdir -p "$STORE_ZEROSHOT"
  STORE_ZS_ABS="$(realpath "$STORE_ZEROSHOT")"
  [[ "$STORE_ZS_ABS" != "$STORE_FT_ABS" ]] || die "STORE_ZEROSHOT must differ from STORE_FT"

  log "Step (f): building Zero-Shot store $STORE_ZS_ABS (symlinking map/, pyramid/, dem/ from $STORE_FT_ABS)"
  safe_symlink_dir "$STORE_FT_ABS/map" "$STORE_ZS_ABS/map"
  safe_symlink_dir "$STORE_FT_ABS/pyramid" "$STORE_ZS_ABS/pyramid"
  safe_symlink_dir "$STORE_FT_ABS/dem" "$STORE_ZS_ABS/dem"

  # Ensure no fine-tuned models/ leak into STORE_ZEROSHOT (Localiser uses baseline MODELS_DIR weights)
  if [[ -d "$STORE_ZS_ABS/models" ]]; then
    die "STORE_ZEROSHOT must not contain a models/ override directory: $STORE_ZS_ABS/models"
  fi

  log "  embedding Stage 3 tiles with baseline $BASE_CAEVL (sha256=$(sha256_of "$BASE_CAEVL"))"
  ZS_DRIVER="$STORE_ZS_ABS/_zs_embed_driver.py"
  cat > "$ZS_DRIVER" <<'PY'
import json
import os
import sys
import time
import cv2
import numpy as np
import torch


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)

    code_dir, raw_dir, store_ft, store_zs, base_caevl, base_qm_src, exp_maps_csv, exp_dem = sys.argv[1:9]
    exp_maps = [m.strip() for m in exp_maps_csv.split(",") if m.strip()]

    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)

    from sd import build, centring, settings
    from sd.map_proc import embed as mp_embed
    from sd.map_proc import verify as mp_verify
    from sd.models import seed_all

    build._ensure_spawn_pythonpath()
    seed_all(settings.SEED)

    with open(os.path.join(store_ft, "index.json"), "r", encoding="utf-8") as f:
        ft_index = json.load(f)

    # Prefer uncompressed RAW_MAP_DIR for fastest Stage 3 reading; fall back to symlinked store_zs/map
    raw_entries = []
    all_raw_ok = True
    for m in ft_index["maps"]:
        stem = os.path.splitext(m["file"])[0]
        found = None
        for ext in (".tif", ".tiff", ".TIF", ".TIFF", ".jp2", ".vrt"):
            cand = stem + ext
            if os.path.isfile(os.path.join(raw_dir, cand)):
                found = cand
                break
        if found is None:
            all_raw_ok = False
            break
        raw_entries.append({"file": found, "stretch": m["stretch"], "pyramid": m["pyramid"]})

    if all_raw_ok:
        embed_src_dir = raw_dir
        raw_index = {"maps": raw_entries}
    else:
        embed_src_dir = os.path.join(store_zs, "map")
        raw_index = {
            "maps": [{"file": m["file"], "stretch": m["stretch"], "pyramid": m["pyramid"]} for m in ft_index["maps"]]
        }

    log = build.Log(os.path.join(store_zs, "preprocess.log"))
    t0 = time.time()
    try:
        base_sha = centring.file_sha256(base_caevl)
        cpu = os.cpu_count() or 8
        workers = settings.PREPROCESS_WORKERS or min(16, cpu)
        pre_centre = bool(settings.PREPROCESS_PRE_CENTRE and settings.CENTRE_DESCRIPTORS)
        log(f"zeroshot embed (sd/map_proc): src={embed_src_dir} -> {store_zs} weights={base_caevl} sha={base_sha[:12]}")

        embed_info = mp_embed.embed_all_levels(
            raw_index=raw_index,
            raw_dir=embed_src_dir,
            out_dir=store_zs,
            encoder="caevl",
            weights=base_caevl,
            dinov3_dir=settings.DINOV3_DIR,
            devices="auto",
            workers=workers,
            batch_size=settings.PREPROCESS_BATCH_SIZE,
            levels=settings.TILE_GSD_LEVELS,
            block_m=settings.PREPROCESS_BLOCK_M,
            bbox=settings.TILE_BBOX,
            pre_centre=pre_centre,
            canny_thr=settings.CAEVL_CANNY_TILE,
            tile_px=settings.TILE_PX,
            min_valid=settings.TILE_MIN_VALID,
            stride_fraction=settings.TILE_STRIDE_FRACTION,
            log=log,
        )

        zs_index = {
            "version": ft_index.get("version", 1),
            "settings": ft_index["settings"],
            "maps": ft_index["maps"],
            "dem": ft_index.get("dem", []),
            "levels": list(settings.TILE_GSD_LEVELS),
            "tile_px": int(settings.TILE_PX),
            "stride_fraction": float(settings.TILE_STRIDE_FRACTION),
            "tokens_centred": bool(embed_info["tokens_centred"]),
            "spatial_block_m": float(embed_info["spatial_block_m"]),
            "level_slices": embed_info["level_slices"],
            "builder": {
                "tool": "run_dahisar_preprocess.sh (sd/map_proc Stage 3 symlinked)",
                "encoder": embed_info["encoder"],
                "encoder_arch": embed_info["encoder_arch"],
                "weights": os.path.basename(base_caevl),
                "weights_sha256": base_sha,
                "copy_map": False,
                "shared_from": store_ft,
                "total_tiles": int(embed_info["total_tiles"]),
                "dim": int(embed_info["dim"]),
            },
        }
        idx_dst = os.path.join(store_zs, "index.json")
        with open(idx_dst + ".part", "w", encoding="utf-8") as f:
            json.dump(zs_index, f, indent=1)
        os.replace(idx_dst + ".part", idx_dst)

        # Copy baseline Pokhran query mean into STORE_ZEROSHOT/query_mean.json (stamping weights_sha256 if absent)
        with open(base_qm_src, "r", encoding="utf-8") as f:
            qm_doc = json.load(f)
        if not qm_doc.get("weights_sha256"):
            qm_doc["weights_sha256"] = base_sha
        qm_dst = os.path.join(store_zs, "query_mean.json")
        with open(qm_dst + ".part", "w", encoding="utf-8") as f:
            json.dump(qm_doc, f)
        os.replace(qm_dst + ".part", qm_dst)

        if settings.PREPROCESS_VERIFY:
            log("stage 4 (verify): checking symlinked pyramids, DEMs, and baseline tokens")
            mp_verify.verify_artefacts(None, store_zs, log=log)

        # Integrity checks matching STORE_FT discipline
        assert zs_index.get("tokens_centred") is True
        map_files = [m["file"].replace("\\", "/") for m in zs_index["maps"]]
        assert len(map_files) == len(exp_maps) and set(map_files) == set(exp_maps)
        assert len(zs_index["dem"]) == 1 and os.path.basename(zs_index["dem"][0]["file"]) == exp_dem
        assert zs_index["builder"]["weights_sha256"] == base_sha
        for sub in ("map", "pyramid", "dem"):
            lp = os.path.join(store_zs, sub)
            assert os.path.islink(lp) and os.path.realpath(lp) == os.path.realpath(os.path.join(store_ft, sub))

        mu = centring.load_thermal_mean(
            qm_dst, int(embed_info["dim"]), "caevl",
            weights_path=base_caevl, require_sha_match=True,
        )
        assert mu.shape == (int(embed_info["dim"]),) and np.isfinite(mu).all()
        log(
            f"[verify:store_zeroshot] OK in {time.time() - t0:.0f} s: "
            f"tiles={embed_info['total_tiles']:,}, dim={embed_info['dim']}, "
            f"base_caevl_sha={base_sha[:12]}, |mu|={float(np.linalg.norm(mu)):.4f}"
        )
    finally:
        log.close()


if __name__ == "__main__":
    main()
PY
  "$PYTHON_BIN" "$ZS_DRIVER" "$CODE_DIR" "$RAW_MAP_DIR" "$STORE_FT_ABS" "$STORE_ZS_ABS" "$BASE_CAEVL" "$BASE_QM_SRC" \
    "$EXPECTED_MAP_FILES" "$EXPECTED_DEM_FILE"
  rm -f "$ZS_DRIVER"
fi

log "All Dahisar preprocessing and integrity checks completed cleanly."
