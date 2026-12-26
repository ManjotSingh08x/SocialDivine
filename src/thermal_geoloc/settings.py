"""Central configuration for the Thermal-GeoLoc localization pipeline.

All paths can be overridden via environment variables (GEOLOC_MAP, GEOLOC_MODELS,
GEOLOC_PREPROCESS, GEOLOC_IMAGES, GEOLOC_DEM, GEOLOC_MINIMA, GEOLOC_OVERRIDES).
Any setting or nested dictionary key (e.g. ``CASCADE_CONFIG.s1_k`` or ``KERNELS.render``)
can also be overridden via a JSON file pointed to by ``GEOLOC_OVERRIDES``.
"""
import os

# ---- filesystem paths ---------------------------------------------------
PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(PACKAGE_DIR)

MAP_DIR = os.environ.get("GEOLOC_MAP", "/data/map")
MODELS_DIR = os.environ.get("GEOLOC_MODELS", "/data/models")
PREPROCESS_DIR = os.environ.get("GEOLOC_PREPROCESS", "/data/preprocess")
IMAGES_DIR = os.environ.get("GEOLOC_IMAGES", "/data/dataset/images")

MINIMA_REPO = os.environ.get("GEOLOC_MINIMA", os.path.join(PACKAGE_DIR, "minima"))
MINIMA_WEIGHTS = os.path.join(MODELS_DIR, "minima")
DINOV3_DIR = os.path.join(MODELS_DIR, "dinov3")
XOFTR_CKPT = os.path.join(MODELS_DIR, "xoftr", "weights_xoftr_640.ckpt")
XOFTR_REPO = os.environ.get("GEOLOC_XOFTR_REPO", os.path.join(MINIMA_REPO, "third_party", "XoFTR"))

# ---- fine matching & cascade configuration ------------------------------
# Default schedule is "cascade" (multi-stage DISK+LightGlue + 3D Satellite-on-DEM
# stratified Huber MAP-PnP verification). Optional alternative schedules:
# "two_pass" (MATCHER2 pass followed by MATCHER fallback) and "interleave".
FINE_SCHEDULE = "cascade"            # "cascade" | "two_pass" | "interleave"

# Optional alternative matchers used when FINE_SCHEDULE is "two_pass" or "interleave":
#   MATCHER  : "xoftr" | "minima_xoftr" | "loftr" | "roma" | "sp_lg"
#   MATCHER2 : "disk_lg" | "sp_lg" | "" (disabled)
MATCHER = os.environ.get("GEOLOC_MATCHER", "xoftr")
MATCHER2 = os.environ.get("GEOLOC_MATCHER2", "disk_lg")
SP_LG_FAST = True                    # sp_lg: in-memory query feature caching
MIN_INLIERS2 = 30                    # inlier threshold for non-DISK MATCHER2

# DISK + LightGlue fine matcher weights and runtime options
DISK_LG_WEIGHTS = os.path.join(MODELS_DIR, "disklg", "epipolar-save.pth")
DISK_LG_CKPT = os.path.join(MODELS_DIR, "disklg", "lg_disk_epipolar_v1_p100.pt")
DISK_LG_MAX_KP = 2048
DISK_LG_IMPL = "ref"                 # "ref" | "exact" | "graph" | "fp16" | "lg16"
DISK_LG_FP16 = False                 # fp16 U-Net for non-cascade DISK_LG_IMPL
MIN_INLIERS_DISK = 80                # inlier threshold when MATCHER2 == "disk_lg"

# Fallback parameters for FINE_SCHEDULE == "two_pass"
FALLBACK_TOPK = 4
FALLBACK_RESERVE_S = 5.5
FALLBACK_MIN_INLIERS = 25
FALLBACK_MIN_RATIO = 1.4

# DEM configuration for 3D perspective verification and PnP refinement.
# When preprocessed index.json lists DEM tiles under index["dem"], those are
# loaded automatically; PNP_DEM is used as a fallback file or directory.
PNP_DEM = os.environ.get("GEOLOC_DEM", os.path.join(MODELS_DIR, "dem"))
PNP_DEM_BBOX = None                  # optional (lon_min, lat_min, lon_max, lat_max) crop
CASCADE_DEM_BBOX = None              # None = full DEM tile(s)

# Primary cascade configuration (FINE_SCHEDULE == "cascade").
# Override individual keys via GEOLOC_OVERRIDES dotted syntax, e.g.:
#   {"CASCADE_CONFIG.s1_k": 16, "CASCADE_CONFIG.dem_patch_polish": true}
CASCADE_CONFIG = {
    "name": "cascade",
    "crop_margin": 0.1,
    "match_long_side": 1440,
    # Stage 1: 1.0x raw north-up DISK+LightGlue + 3D sanity veto
    "s1_k": 24,
    "s1_thr": 80,
    "s1_b_inside_thr": 80,
    "s1_b_inside_min_ratio": 1.5,
    # Optional fast non-shifted 1.5x fallback (0 = disabled)
    "s2_up15_k": 0,
    "s2_up15_mode": "ff_clahe",
    "s2_up15_scale": 1.5,
    "s2_up15_thr": 60,
    "s2_up15_ft": 0.05,
    # Stage 2a: 0.65x zoom-out fallback reusing Stage-1 satellite crops
    "s2a_enabled": True,
    "s2a_k_ff": 10,
    "s2a_k_raw": 4,
    "s2a_scale": 0.65,
    "s2a_thr": 55,
    # Stage 2b: deeper coarse-rank tail search
    "s2b_enabled": True,
    "s2b_k_tail_max": 28,
    "s2b_thr": 55,
    # Stage 2c & 2d: 4-corner shifted quad crops gated by ground footprint width
    "s2c_enabled": True,
    "s2c_k": 6,
    "s2c_shift_frac": 0.25,
    "s2c_thr": 65,
    "s2d_enabled": True,
    "s2d_k": 7,
    "s2d_scale": 1.5,
    "s2d_shift_frac": 0.25,
    "s2d_thr": 55,
    "s2cd_min_alt_m": 0.0,
    "s2cd_min_footprint_m": 1250.0,
    "s2c_render_at_own_scale": True,
    "quad_bigpatch_batch": True,
    "ops_budget_enabled": False,
    # 3D Satellite-on-DEM render-and-compare + stratified Huber MAP-PnP
    "rc_enabled": True,
    "rc_up": 1.5,
    "rc_polish_up": 2.0,
    "rc_inv_st": 600.0,
    "rc_loss_f_scale": 1.0,
    "rc_strat_grid": 12,
    "rc_strat_cap": 12,
    "rc_max_alt_rel": 0.35,
    "rc_max_reproj_px": 1.9,
    "rc_min_inliers_refine": 40,
    # Stage-1 3D sanity veto gates
    "s1_veto_min_pnp_inliers": 80,
    "s1_veto_max_reproj_px": 2.0,
    "s1_veto_alt_abs_tol_m": 40.0,
    "s1_veto_alt_rel_tol": 0.2,
    "s1_veto_min_grid_occ": 0.25,
    "s1_veto_use_p1_rot": True,
    # Fallback 3D double-lock verification gates
    "verify_min_pnp_inliers": 170,
    "verify_max_reproj_px": 1.52,
    "verify_max_pol_px": 1.65,
    "verify_min_grid_occ": 0.375,
    "verify_alt_abs_tol_m": 35.0,
    "verify_alt_rel_tol": 0.15,
    "verify_max_rot_deg": 7.0,
    "verify_max_yaw_deg": 25.0,
    "pnp_max_shift_rel_alt": 0.25,
    "s2cd_verify_min_pnp_inliers": 170,
    "s2cd_verify_min_grid_occ": 0.375,
    # Camera mount calibration (neutral zero-calibration defaults)
    "boresight_pitch_deg": 0.0,
    "boresight_roll_deg": 0.0,
    "focal_scale": 1.0,
    "takeoff_dem_m": None,
    "p1_inv_st": 600.0,
    # Flyable-ground median-DEM AGL datum correction
    "dem_agl_correction": True,
    "dem_agl_deadband_m": 40.0,
    "dem_min_clearance_m": 20.0,
    "dem_min_flyable_frac": 0.25,
    # Single-pass Huber flat-field sharing & DSMAC template sweep
    "coarse_flatfield": True,
    "dsmac_border_erode": True,
    "dsmac_sweep_k": 9,                  # 1 | 3 | 5 | 6 | 9 | 15
    "dsmac_max_disc_px": None,           # optional FFT side cap; None = uncapped
    # Stage 2e: gradient-orientation alignment -> 3D double-lock rescue
    "orient_rescue_enabled": True,
    "orient_rescue_local_k": 12,
    "orient_rescue_max_try": 6,
    "orient_rescue_local_sweep_k": 1,
    "orient_rescue_min_inl": 170,
    "orient_rescue_max_reproj": 1.52,
    "orient_rescue_global_min_inl": 200,
    "orient_rescue_global_min_occ": 0.4375,
    "orient_rescue_max_global_peaks": 2,
    # Optional rollback-guarded 3D-DEM dense sub-patch pose polish
    "dem_patch_polish": False,
    "dem_patch_up": 1.5,
    "dem_patch_grid_n": 4,
    "dem_patch_frac": 0.22,
    "dem_patch_search_px": 14.0,
    "dem_patch_min_score": 0.25,
    "dem_patch_min_valid": 12,
    "dem_patch_min_inl_frac": 0.50,
    "dem_patch_max_reproj": 1.8,
    "dem_patch_min_occ": 0.50,
    # Polish view carryover & per-frame feature caching
    "polish_view_carryover": True,
    "opt_shared_flatfield_cache": True,
    "opt_rc_qfeat_cache": True,
    "opt_share_dem_patch_render": False,
    # Low-altitude coarse search adaptation (active when metadata alt < low_alt_max_agl_m)
    "low_alt_max_agl_m": 200.0,
    "low_alt_dsmac_gsd": 1.6,
    "low_alt_dsmac_peaks": 32,
    "low_alt_rerank_n": None,
    "low_alt_post_rerank_il": 0,
    "low_alt_dsmac_only": "pool",        # "pool" | "direct" | None
    "low_alt_rerank_weights": (0.0, 1.0, 1.0),
    "low_alt_skip_stages": ("s2a", "s2b", "orient_rescue"),
    "low_alt_dsmac_max_disc_px": 7200,
    "low_alt_dsmac_erode_ks": 3,
}

CASCADE_DISK_AMP = True                  # CUDA fp16 autocast for DISK U-Net & LightGlue in cascade mode
CASCADE_OPS_BUDGET = True                # op-count latency model guard when cfg.ops_budget_enabled is True
CASCADE_PASS2_MAX_RENDER_PX = 960        # cap Pass-2 Sat-on-DEM render long side
CASCADE_PASS2_MAX_POLISH_PX = 1152       # cap Pass-2 2.0x polish long side
CASCADE_COST_PRIOR_S = {
    "match065": 0.45,
    "match10": 0.55,
    "match15": 0.60,
    "match_quad": 1.60,
    "rc": 1.05,
    "rc20": 1.20,
    "render_quad": 2.00,
    "orient_rc": 1.20,
    "dem_patch": 0.60,
}


def resolve_cascade_config(overrides=None):
    """Return a resolved copy of CASCADE_CONFIG with optional per-call overrides applied."""
    merged = dict(CASCADE_CONFIG)
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                merged[k] = v
    yaw_lim = merged.get("verify_max_yaw_deg")
    if isinstance(yaw_lim, (int, float)) and yaw_lim < 0:
        merged["verify_max_yaw_deg"] = None
    return merged


# ---- map handling -------------------------------------------------------
STRETCH_PERCENTILES = (2.0, 98.0)    # global map stretch, computed once in preprocessing
PYRAMID_FACTORS = (4, 8, 16, 32, 64, 128, 256)  # 2-step hierarchical uint8 overview pyramids
MAX_NATIVE_DECIMATION = 3            # coarser than this -> read the overview pyramid

# ---- coarse retrieval ---------------------------------------------------
# Supported encoders: "caevl" (default) | "mixvpr" | "dinov3" | "dinov3_canny"
RETRIEVAL_ENCODER = "caevl"
CAEVL_WEIGHTS = os.path.join(MODELS_DIR, "caevl", "caevl.pt")
MIXVPR_WEIGHTS = os.path.join(MODELS_DIR, "mixvpr", "mixvpr_all_scenes_vicregl.pt")
CAEVL_CANNY_TILE = (70, 200)         # satellite tile Canny thresholds (uint8)
CAEVL_CANNY_QUERY = (30, 90)         # LWIR query Canny thresholds (uint8)
CAEVL_QUERY_BLUR = 1.0               # Gaussian blur sigma (px) before query Canny (0 = off)

TILE_PX = 256
TILE_STRIDE_FRACTION = 0.5           # 50% tile overlap
TILE_GSD_LEVELS = (0.57, 0.8, 1.13, 1.6, 2.26, 3.2, 4.5, 6.4, 9.0, 12.8, 18.0, 25.6, 36.0)
TILE_MIN_VALID = 0.6                 # minimum valid pixel fraction to keep a tile
TILE_BBOX = None                     # optional (west, south, east, north) WGS84 restriction
EMBED_BATCH = 32                     # serial fallback batch size

# Parallel map preprocessing options
PREPROCESS_PRE_CENTRE = True         # pre-centre tokens.npy in-place + record level_slices for 0-RAM mmap
PREPROCESS_BLOCK_M = 2500.0          # 2D spatial block size (m) for sequential SSD reads
PREPROCESS_WORKERS = None            # CPU workers for tile render + Canny (None = min(16, cpu_count))
PREPROCESS_COPY_WORKERS = None       # CPU workers for lossless DEFLATE map copy (None = min(8, cpu_count))
PREPROCESS_PYR_WORKERS = None        # CPU workers for 2-step pyramid build (None = min(8, cpu_count))
PREPROCESS_BATCH_SIZE = None         # GPU batch size (None = 256 CAEVL/MixVPR, 128 DINOv3)
PREPROCESS_VERIFY = True             # verify map copy, pyramids, DEMs, and tokens after build

# Search region & candidate pool
SEARCH_RADIUS_M = 5000.0             # search disc radius around prior (lat_sc, lon_sc)
SEARCH_MARGIN_M = 500.0
TOP_K = 24                           # coarse candidates passed to fine matching
CENTRE_DESCRIPTORS = True
THERMAL_MEAN = os.path.join(PACKAGE_DIR, "data", "thermal_mean.json")
CAEVL_QUERY_MEAN = os.path.join(PACKAGE_DIR, "data", "caevl_query_mean.json")
MIXVPR_QUERY_MEAN = os.path.join(PACKAGE_DIR, "data", "mixvpr_query_mean.json")
NMS_RADIUS_TILES = 0.5               # suppress candidates closer than this many tile widths
TOKENS_DTYPE = "float16"             # in-memory tile descriptor dtype

# DSMAC & handcrafted CFOG/RIFT reranking
RERANK = "handcrafted"               # "none" | "handcrafted"
RERANK_N = 128
RERANK_SIGNALS = ("cos", "cfog", "rift")
RERANK_WEIGHTS = (1.0, 1.0, 1.0)
DSMAC_INTERLEAVE = 16                # DSMAC peaks interleaved with retrieval list before rerank (0 = off)
DSMAC_MIN_GSD = 3.2                  # minimum correlation GSD (m/px) at normal altitudes

RERANK_PROCS = 0                     # > 0: run RIFT + CPU CFOG in spawned worker processes via shared memory
RERANK_WORKERS = 6                   # CPU worker threads for CFOG features and RIFT
RERANK_BATCH = 16                    # tiles per batched CFOG NCC call
RERANK_BUDGET_S = 6.0                # per-frame rerank time budget (s)
RERANK_CFOG_GPU = True               # compute CFOG tile features on GPU when CUDA is available
RERANK_CFOG_GPU_SHARE = 0.75         # fraction of each batch computed on GPU vs CPU threads
RERANK_CFOG_DTYPE = "float64"        # "float64" (exact) | "float32"
RERANK_CFOG_PIPELINE = True          # overlap CPU CFOG feature extraction with GPU NCC
RERANK_PC_FAST = True                # cached log-Gabor filters & batched float32-sort noise median
RERANK_GPU_CHUNK_MB = 128            # max single GPU tensor chunk size in rerank (MiB)
RERANK_RENDER_THREADS = 4            # concurrent map-render threads (0 = single-threaded)
BLAS_THREADS = 1                     # cap OpenBLAS threads to avoid lock contention across render threads

# ---- query preprocessing ------------------------------------------------
QUERY_PERCENTILES = (2.0, 98.0)
QUERY_MAX_PX = 1500

# ---- alternative fine matcher (XoFTR / MINIMA) settings -----------------
MATCH_UPSAMPLE = 1.5
MATCH_LONG_SIDE = 1280
MATCH_LONG_SIDE_LOW = (500.0, 960)   # (altitude m, crop cap) below this AGL (0 = off)
CROP_MARGIN_TILES = 0.5
XOFTR_COARSE_THR = 0.3
XOFTR_FINE_THR = 0.1
XOFTR_BACKEND = "autocast_fp16"      # "torch" | "autocast_fp16" | "autocast_bf16" | "compile" | "compile_bf16" | "trt"
COMPILE_BACKEND = "inductor"
COMPILE_MODE = "default"
DINO_COMPILE = False
DINO_DTYPE = os.environ.get("GEOLOC_DINO_DTYPE", "bf16")
XOFTR_BATCH = 1
XOFTR_BATCH_SHARE_QUERY = True
XOFTR_ONNX = os.path.join(MODELS_DIR, "xoftr", "xoftr_static.onnx")
TRT_PRECISION = "bf16"
TRT_ENGINE_MODE = "startup"          # "startup" | "cache"
TRT_CACHE_DIR = os.environ.get("GEOLOC_TRT_CACHE", "/tmp/thermal_geoloc_trt")
TRT_WORKSPACE_GB = 3.0
TRT_OPT_LEVEL = 3
TRT_TIMING_CACHE = os.path.join(MODELS_DIR, "xoftr", "xoftr_trt.timing_cache")
RANSAC_PX = 3.0
VALID_MARGIN_PX = 3

# ---- geometric acceptance gates -----------------------------------------
MIN_INLIERS = 30
MIN_INLIER_RATIO = 0.0
SCALE_RANGE = (0.7, 1.4)
MAX_ROTATION_DEG = 30.0
STRONG_INLIERS = 120

# ---- per-frame latency budget -------------------------------------------
DEADLINE_S = 29.0                    # soft wall-clock admission budget per frame (s)
HARD_DEADLINE_S = 29.5               # hard per-frame timeout enforced by serve worker (s)

# ---- edge host-memory management ----------------------------------------
MAP_PAGECACHE_DROP = True            # drop map GeoTIFF page cache after each frame
MMAP_PAGECACHE_DROP_AVAIL_MB = 5120  # evict mmap pyramid/token cache when MemAvailable < this MiB
MAP_MAX_OPEN_FILES = 32              # per-MapSet rasterio LRU handle cap
NUMPY_HUGEPAGE = False               # disable numpy MADV_HUGEPAGE to avoid compaction stalls
PYRAMID_IN_RAM = False               # keep pyramids memory-mapped by default for large regions
PYRAMID_IN_RAM_MAX_MB = 4096         # auto-fallback to mmap above this total pyramid size (MiB)
CUFFT_PLAN_CACHE_MAX = 32            # bound torch cuFFT plan cache size
CUDA_EMPTY_CACHE_MB = 2048           # release cached CUDA blocks after a frame above this MiB

# ---- runtime diagnostics (logging only) ---------------------------------
DIAG = True
DIAG_SLOW_READ_S = 0.5
DIAG_WATCH_READ_S = 2.0
DIAG_WATCH_AGAIN_S = 5.0
DIAG_WATCH_FRAME_S = 8.0
DIAG_STDERR_TEE = False

# ---- optional custom CUDA / C++ kernels ---------------------------------
# Each flag enables an optional compiled extension kernel (thermal_geoloc/kernels/build.py).
# When no compiled library is present for the active GPU / PyTorch version, all call sites
# fall back seamlessly to the equivalent PyTorch / NumPy implementation.
KERNELS = {
    "retrieval": True,
    "dsmac_peaks": True,
    "dsmac_grad": True,
    "render": True,
    "phasecong": True,
    "rerank_render": False,
}

# ---- reproducibility & ablations ----------------------------------------
SEED = 0
FINE_MATCHING = True                 # False: return top coarse retrieval position directly
REJECT = True                        # False: return best candidate even if acceptance gates fail


def _apply_overrides():
    """Apply optional JSON overrides from GEOLOC_OVERRIDES (supports dotted keys like CASCADE_CONFIG.s1_k)."""
    import json

    g = globals()
    for path in (os.path.join(CODE_DIR, "overrides.json"), os.environ.get("GEOLOC_OVERRIDES", "")):
        if path and os.path.isfile(path):
            with open(path) as f:
                for k, v in json.load(f).items():
                    name, *sub = k.split(".")
                    if name not in g or name.startswith("_"):
                        raise KeyError(f"unknown setting {k} in {path}")
                    if not sub:
                        g[k] = tuple(v) if isinstance(g[k], tuple) else v
                        continue
                    d = g[name]
                    for s in sub[:-1]:
                        if not isinstance(d, dict) or s not in d:
                            raise KeyError(f"unknown setting {k} in {path}")
                        d = d[s]
                    if not isinstance(d, dict) or sub[-1] not in d:
                        raise KeyError(f"unknown setting {k} in {path}")
                    d[sub[-1]] = tuple(v) if isinstance(d[sub[-1]], tuple) else v


_apply_overrides()


def snapshot():
    """Return a dict of all uppercase configuration constants."""
    return {k: v for k, v in globals().items() if k.isupper()}
