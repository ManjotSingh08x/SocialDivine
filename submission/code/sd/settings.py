"""All tunables of the submission in one place.

Paths can be overridden with environment variables so the same code runs
outside the evaluation container (tests, laptop runs). Inside the
container the defaults are the paths of interface/SPEC.md.
"""
import os

MAP_DIR = os.environ.get("SD_MAP", "/data/map")
MODELS_DIR = os.environ.get("SD_MODELS", "/data/models")
PREPROCESS_DIR = os.environ.get("SD_PREPROCESS", "/data/preprocess")
IMAGES_DIR = os.environ.get("SD_IMAGES", "/data/dataset/images")
CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DINOV3_DIR = os.path.join(MODELS_DIR, "dinov3")
XOFTR_CKPT = os.path.join(MODELS_DIR, "xoftr", "weights_xoftr_640.ckpt")
XOFTR_REPO = os.environ.get("SD_XOFTR_REPO", os.path.join(CODE_DIR, "XoFTR"))

# ---- map handling -------------------------------------------------------
STRETCH_PERCENTILES = (2.0, 98.0)    # global map stretch, computed once in preprocess
PYRAMID_FACTORS = (4, 8, 16, 32, 64)  # decimated uint8 copies of the map kept in preprocess/
MAX_NATIVE_DECIMATION = 3            # coarser than this -> read the pyramid instead of the GeoTIFF

# ---- coarse retrieval (DINOv3 CLS on 256 x 256 tiles) -------------------
TILE_PX = 256
TILE_STRIDE_FRACTION = 0.5           # stride = 0.5 * tile ground size (50 % overlap)
# Tile GSD levels in m/px, sqrt(2) apart. Query previews are ~1.4-1.6x the camera GSD (AGL / fx):
# dev altitudes 100-350 m (fx 200) give 0.7-2.6 m/px; the coarse levels cover high-altitude frames.
TILE_GSD_LEVELS = (0.57, 0.8, 1.13, 1.6, 2.26, 3.2, 4.5, 6.4, 9.0, 12.8, 18.0)
TILE_MIN_VALID = 0.6                 # drop tiles with less valid map than this
EMBED_BATCH = 32
SEARCH_RADIUS_M = 5000.0             # SPEC: the true position is within 5 km of (lat_sc, lon_sc)
SEARCH_MARGIN_M = 500.0
TOP_K = 8                            # candidates passed to fine matching (budget permitting)
MATCH_BATCH = 1                      # candidates per XoFTR pass (one query vs N same-size crops)
XOFTR_BF16 = False                   # bf16 autocast for XoFTR (validate on the Orin before enabling)
NMS_RADIUS_TILES = 0.5               # suppress candidates closer than this many tile sizes

# ---- query ---------------------------------------------------------------
QUERY_PERCENTILES = (2.0, 98.0)
QUERY_MAX_PX = 1500

# ---- fine matching (XoFTR) -------------------------------------------------
MATCH_UPSAMPLE = 1.5                 # match at camera GSD / 1.5 (oracle sweep: 11/20 vs 6/20 accepted, 0 wrong)
MATCH_LONG_SIDE = 960                # cap on the long side of the satellite crop given to XoFTR
CROP_MARGIN_TILES = 0.5              # satellite crop = query extent + this many tile sizes per side
XOFTR_COARSE_THR = 0.3
XOFTR_FINE_THR = 0.1
RANSAC_PX = 3.0
VALID_MARGIN_PX = 3

# ---- acceptance (a wrong answer costs -20, no_match costs 0) ------------
MIN_INLIERS = 40                     # 60-frame ablation (prior moved <= 5 km): best score, no wrong answers
MIN_INLIER_RATIO = 0.0               # off: with 1.5x upsampling correct fits have low ratios (ablation: 0.25 dropped 9 good answers)
SCALE_RANGE = (0.7, 1.4)             # same GSD on both sides -> homography scale ~ 1
MAX_ROTATION_DEG = 30.0              # yaw from metadata -> both images north-up
STRONG_INLIERS = 120                 # stop trying candidates after a match this good

# ---- time budget -----------------------------------------------------------
DEADLINE_S = 24.0                    # SPEC limit is 30 s from the row; keep headroom

# ---- reproducibility and ablations ----------------------------------------
SEED = 0                             # torch / numpy / OpenCV RANSAC; the pipeline has no other randomness
FINE_MATCHING = True                 # False: answer with the top retrieval tile (ablation)
REJECT = True                        # False: answer 'match' with the best candidate whatever its checks (ablation)


def _apply_overrides():
    """Optional overrides: code/overrides.json (frozen with the code) or SD_OVERRIDES (a JSON path).

    Used only to run ablation variants through the unchanged harness; the submission has no overrides file.
    """
    import json

    g = globals()
    for path in (os.path.join(CODE_DIR, "overrides.json"), os.environ.get("SD_OVERRIDES", "")):
        if path and os.path.isfile(path):
            with open(path) as f:
                for k, v in json.load(f).items():
                    if k not in g or k.startswith("_"):
                        raise KeyError(f"unknown setting {k} in {path}")
                    g[k] = tuple(v) if isinstance(g[k], tuple) else v


_apply_overrides()


def snapshot():
    return {k: v for k, v in globals().items() if k.isupper()}
