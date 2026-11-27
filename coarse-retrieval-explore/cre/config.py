"""All constants and paths of coarse-retrieval-explore in one place.

The tile grid, stretch, search and NMS values are copied from submission/code/sd/settings.py (commit e104fb3), so P0
reproduces serve. Paths can be overridden with environment variables.
"""
import math
import os

CRE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # coarse-retrieval-explore/
REPO = os.path.dirname(CRE_ROOT)

PROCESSED_DIR = os.environ.get("CRE_PROCESSED", os.path.join(CRE_ROOT, "processed_data"))
REPORTS_DIR = os.environ.get("CRE_REPORTS", os.path.join(CRE_ROOT, "results"))  # git-ignored repo-wide (results/)
DATA_DIR = os.path.join(REPO, "data")
SAT_DIR = os.environ.get("CRE_SAT", os.path.join(DATA_DIR, "satellite", "cartosat3_pan"))
DRONE_DIR = os.environ.get("CRE_DRONE", os.path.join(DATA_DIR, "d1"))
DINO_DIR = os.environ.get("CRE_DINO_DIR", os.path.join(REPO, "submission", "models", "dinov3"))

# ---- sub-folders of PROCESSED_DIR (see CONTRACTS.md) ----------------------
DEVSET_SUBDIR = "devset"
STORES_SUBDIR = "stores"
MODELS_SUBDIR = "models"
QUERIES_SUBDIR = "queries"
PYRAMID_SUBDIR = "pyramid"
SD_PREPROCESS_SUBDIR = "sd_preprocess"  # submission-format preprocess, for the serve-equivalence check only

# ---- map / tiles (= submission settings) ----------------------------------
STRETCH_PERCENTILES = (2.0, 98.0)
PYRAMID_FACTORS = (4, 8, 16, 32, 64)
MAX_NATIVE_DECIMATION = 3
TILE_PX = 256
TILE_STRIDE_FRACTION = 0.5
TILE_GSD_LEVELS = (0.57, 0.8, 1.13, 1.6, 2.26, 3.2, 4.5, 6.4, 9.0, 12.8, 18.0)
TILE_MIN_VALID = 0.6
SCENE_ORDER = "newest"                # newest acquisition date first where scenes overlap

# ---- search (= submission settings) ---------------------------------------
SEARCH_RADIUS_M = 5000.0
SEARCH_MARGIN_M = 500.0
NMS_RADIUS_TILES = 0.5
TOP_K = 16
EVAL_MAX_K = 200                      # evaluation keeps NMS-ed candidates up to this rank for hit@K curves

# ---- query (= submission settings) ----------------------------------------
QUERY_PERCENTILES = (2.0, 98.0)
QUERY_MAX_PX = 1500
PREVIEW_PX = 256
ASPECTS = ("squash", "pad", "native")

# ---- encoder ---------------------------------------------------------------
DINO_DTYPE = os.environ.get("CRE_DINO_DTYPE", "bf16")  # bf16 validated; fp16 overflows on the Orin
DINO_NUM_LAYERS = 24
DINO_PATCH = 16
DINO_NUM_REGISTERS = 4
DINO_DIM = 1024
CACHE_LAYERS = (12, 16, 20, 24)       # layers whose tokens are cached for queries / turned into tile stores
EMBED_BATCH = 32
SEED = 0

# ---- dev set ----------------------------------------------------------------
N_TUNE = 100
SPLIT_SEED = 0
PRIOR_SEED = 0
PRIOR_MAX_M = 5000.0
DEBUG_PER_BAND_PER_SPLIT = 2
# (lo, hi, label): lo <= alt < hi
ALT_BANDS = (
    (0.0, 150.0, "lt150"),
    (150.0, 300.0, "150-300"),
    (300.0, 500.0, "300-500"),
    (500.0, 800.0, "500-800"),
    (800.0, 1200.0, "800-1200"),
    (1200.0, math.inf, "ge1200"),
)


def band_of(alt):
    for lo, hi, label in ALT_BANDS:
        if lo <= alt < hi:
            return label
    raise ValueError(f"altitude {alt} outside every band")


def processed(*parts):
    return os.path.join(PROCESSED_DIR, *parts)
