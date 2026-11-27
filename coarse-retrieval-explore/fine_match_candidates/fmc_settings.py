"""Fine-matching constants, copied from submission/code/sd/settings.py at commit 3ef7cf0 (frozen 7 Nov build).

Only what the latency experiment needs: crop geometry, XoFTR set-up, MAGSAC, the serve's candidate budget.
Keep the values identical to the serve so the timings are the serve's.
"""
TILE_PX = 256

# ---- crop geometry (localise()) ----------------------------------------------
MATCH_UPSAMPLE = 1.5                 # match at camera GSD / 1.5
MATCH_LONG_SIDE = 960                # cap on the long side of the satellite crop
CROP_MARGIN_TILES = 0.5              # satellite crop = query extent + this many tile sizes per side
MIN_CROP_VALID = 0.2                 # serve skips a candidate whose crop has less valid map than this

# ---- XoFTR -------------------------------------------------------------------
XOFTR_COARSE_THR = 0.3
XOFTR_FINE_THR = 0.1
XOFTR_BACKEND = "autocast_fp16"      # shipped; "torch" = fp32

# ---- homography (localise.homography / valid_points) ---------------------------
RANSAC_PX = 3.0
RANSAC_MAX_ITERS = 10000
RANSAC_CONFIDENCE = 0.9999
VALID_MARGIN_PX = 3

# ---- budget --------------------------------------------------------------------
TOP_K = 16                           # serve's candidate count with XoFTR (the baseline)
DEADLINE_S = 24.0                    # serve stops trying candidates after this (SPEC limit 30 s)
P0_CLS_COARSE_MS = 6.5               # p0_cls coarse stage per frame on the Orin NX 15 W (RESULTS_pokhran.md)
SEED = 0
