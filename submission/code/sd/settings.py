"""All tunables of the submission in one place.

Paths can be overridden with environment variables so the same code runs
outside the evaluation container (tests, workstation runs). Inside the
container the defaults are the paths of interface/SPEC.md.
"""
import os

MAP_DIR = os.environ.get("SD_MAP", "/data/map")
MODELS_DIR = os.environ.get("SD_MODELS", "/data/models")
PREPROCESS_DIR = os.environ.get("SD_PREPROCESS", "/data/preprocess")
IMAGES_DIR = os.environ.get("SD_IMAGES", "/data/dataset/images")
CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Fine matcher. xoftr: sd/models.XoFTRMatcher (mid-term). Else MINIMA (CVPR 2025, Apache-2.0, code/MINIMA/):
# minima_xoftr | loftr | roma | sp_lg, weights in models/minima/ (roma also needs DINOv2 ViT-L/14 there, sp_lg SuperPoint).
MATCHER = os.environ.get("SD_MATCHER", "xoftr")
# Optional second matcher run per candidate before MATCHER ("" = off). sp_lg finds a different set of frames than the
# fine-tuned XoFTR (440 held-out frames: 50 frames XoFTR misses), so each candidate goes through MATCHER2 first (fast),
# and through MATCHER only when MATCHER2 did not accept it. MIN_INLIERS2: its own threshold (different inlier scale).
MATCHER2 = os.environ.get("SD_MATCHER2", "disk_lg")  # Default FINE_SCHEDULE "t11" loads DISK + LightGlue p100 via T_TIER_CKPT;
                                     # MATCHER / MATCHER2 / DISK_LG_CKPT (p67) apply only to legacy schedules ("legacy_final" / "two_pass").
SP_LG_FAST = True                    # sp_lg: in-memory, query features cached (False: MINIMA's from_paths, same maths)
MIN_INLIERS2 = 30                    # its accepted answers there all had >= 34 inliers (25..33: none)
# MATCHER2 = "disk_lg": DISK + LightGlue retrained on synthetic thermal <-> Cartosat pairs (fine_retrieval_exp,
# run lg_disk_epipolar_v1 at 67 %: official DISK "epipolar" weights + retrained LightGlue; 180 tune frames 6.43 points at
# 30 inliers vs 5.11 for official DISK-LG, safe threshold 80 = 6.55). Vendored in sd/disklg (no kornia / lightglue needed).
DISK_LG_WEIGHTS = os.path.join(MODELS_DIR, "disklg", "epipolar-save.pth")
DISK_LG_CKPT = os.path.join(MODELS_DIR, "disklg", "lg_disk_epipolar_v1_p67.pt")
DISK_LG_MAX_KP = 2048
DISK_LG_IMPL = "ref"                 # "ref" = kornia 0.9.2 / lightglue maths verbatim (bit-identical to team FreLG, 22/22 real pairs) | "fast" (1-ulp descriptor diffs: NOT identical)
DISK_LG_FP16 = False                 # fp16 U-Net (only with "fast"); not the validated maths
MIN_INLIERS_DISK = 80                # MIN_INLIERS2 when MATCHER2 is disk_lg: the run's safe threshold (tune, wrong <= 0.5 %)
# Fine-stage schedule with MATCHER2 set. "two_pass" (default): pass 1 runs MATCHER2 (DISK+LG) on every candidate in
# coarse order, the first accept answers; only if pass 1 accepted nothing, pass 2 runs MATCHER (XoFTR) on the first
# FALLBACK_TOPK candidates (coarse order), reusing pass 1's crops. Pass 1 stops starting candidates at
# DEADLINE_S - FALLBACK_RESERVE_S so pass 2 has time. "interleave": the mid-term cascade (MATCHER2 then MATCHER on each
# candidate before the next one), kept for comparison only.
FINE_SCHEDULE = "t11"          # | "t8" | "t9" | "t10" | "t11" | "t12" (T_TIERS + T_BLOCK_OVERRIDES below; DISK+LG only) | "two_pass" | "interleave"
FALLBACK_TOPK = 4
FALLBACK_RESERVE_S = 5.5             # 4 XoFTR on the Orin: 1.14-1.27 s each (disk2_smoke5 timeline) + margin
# Pass 2 decision = the team's fine_retrieval_exp/cascade.py select_stage2_xoftr: XoFTR on all FALLBACK_TOPK crops, answer
# the candidate with the most inliers among those passing every non-inlier check with >= FALLBACK_MIN_INLIERS, and only
# if top-1 / max(1, top-2) inliers over the evaluated crops >= FALLBACK_MIN_RATIO (rejects tied distractors: his stress
# test 0/38 false positives with no right tile in the top 4).
FALLBACK_MIN_INLIERS = 25
FALLBACK_MIN_RATIO = 1.4
# Stage-3 PnP veto (fix-orin-issues): a fallback pick is answered only if PnP on its inliers passes the T6 gates
# (sd/pnp.py: altitude within 25 % of the metadata, attitude within 15 deg of the IMU, median reprojection <= 2.5 px,
# shift <= 200 m, >= 15 PnP inliers) - the gates PnP already uses, no new threshold. Chosen on tune100 only
# (FALLBACK_STUDY, every window of 4 coarse candidates): 3 of 4 wrong gated picks refused, 0 of 52 right ones; the two
# Orin wrong answers (269b691d alt_rel 0.33, syn_000600 alt_rel 0.41) both fail it. The PnP result is used only to
# refuse here; the answer's position is still refined by PnP only below PNP_MAX_ALT_M.
FALLBACK_PNP_VETO = True
FALLBACK_PNP_VETO_MAX_ALT_M = 1e9    # the veto applies below this AGL (tune100: right picks pass PnP up to 1943 m)
FALLBACK_STUDY = False               # offline tuning only (sd/localise._fallback_study): stage 3 on every window of 4
FALLBACK_STUDY_K = 16                # coarse candidates (first FALLBACK_STUDY_K), logged as info["s3_study"]

# ---- Legacy FINE_SCHEDULE "legacy_final" (superseded by default "t11" below): kept for comparison only.
# Geometry dicts: crop margin (tiles per side), match upsample (g_m >= query GSD / upsample), long-side cap of the
# satellite crop, and gsd_margin (g_m computed as if the margin were this; fine_sweep/live.gsd_margin_geometry).
LEGACY_S1_K = 16                                                           # stage 1: DISK+LG first accept over the top 16
LEGACY_S1_GEOM = {"margin": 0.10, "upsample": 1.0, "long_side": 960}      # arm TEST320_p67 "m0.10" s0
LEGACY_TIER2_THR = 40                     # 0-ms tier 2 after a stage with no accept (cascade.select_stage1_tier2)
LEGACY_TIER2_MIN_RATIO = 2.0
LEGACY_S2 = True                          # stage 2 "up15_subpx": same weights, sub-pixel keypoints, 9 LG layers
LEGACY_S2_K = 4                           # coarse top 4, first accept at MIN_INLIERS_DISK, then tier 2 on those 4
LEGACY_S2_GEOM = {"margin": 0.10, "upsample": 1.5, "long_side": 960}      # crop re-rendered at gq / 1.5
LEGACY_S3_K = 4                           # stage 3: XoFTR on the coarse top 4, fallback_pick(FALLBACK_MIN_*)
LEGACY_S3_GEOM = {"margin": 0.05, "gsd_margin": 0.5, "upsample": 1.5, "long_side": 960}  # ablation T8_xoftr m0.05_g0.50
LEGACY_RESERVE_S = 6.5                    # stage 1 starts no candidate after DEADLINE_S - this (room for stages 2-3)
LEGACY_S3_RESERVE_S = 4.0                 # stage 2 starts no candidate after DEADLINE_S - this (room for stage 3)
REFIT = True                            # T2: after any answer, one tight crop centred on the estimate
REFIT_GEOM = {"margin": 0.05, "upsample": 1.0, "long_side": 960}        # stage-1 matcher, "m0.05", upsample 1.0
REFIT_MIN_INLIERS = 60                  # replaces the estimate when every check passes with >= this many inliers
PNP = True                              # T6: 6-DoF PnP on the final crop's inliers (sd/pnp.py)
PNP_DEM = os.path.join(MODELS_DIR, "dem", "Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif")  # flat ground if missing
PNP_DEM_BBOX = (71.38, 27.00, 71.56, 27.22)     # lon_min, lat_min, lon_max, lat_max (= his DemSampler window)
PNP_MAX_ALT_M = 1200.0                  # PnP only below this AGL (his test320 bands: +1.0 to +1.1 below, -0.34 above)

# ---- FINE_SCHEDULE "t8" | "t9" | "t10": the team's cascade_v2 tiers (fine_ret_cascade_integration/cascade_v2_engine.py,
# 0f1532d; port in sd/ttiers.py) on OUR live coarse candidates. Stage 1 DISK+LG 1.0x raw over the top s1_k, each accept
# vetoed by a satellite-on-DEM projection + 2-step stratified MAP-PnP ("3D sanity veto"), B_INSIDE post-check, then the
# tier's fallbacks (T8: 1.5x flat-field/CLAHE on the top 4; T9/T10: 0.65x zoom-out (ff_clahe top 10, raw top 4) + tail
# candidates #17-20; T10 also 4-corner shifted crops at 0.65x / 1.5x), each fallback accept verified by the
# projection + PnP bounds (verify_*), the answer = the PnP camera position (1.5x, T9/T10 also polished at 2.0x).
# One dict per tier, values copied exactly from frozen/t8_t9_t10_test320_manifest.json "frozen_configs" (keys = his
# CascadeV2Config fields; tests/test_ttiers.py asserts equality). Change one key with overrides.json / SD_OVERRIDES,
# e.g. {"T_TIERS.t9.verify_min_pnp_inliers": 150} (dotted key = one entry of a dict setting).
# MATCHER2 / MIN_INLIERS_DISK / REFIT / PNP / LEGACY_* / XoFTR do not apply to these schedules; DEADLINE_S does.
T_TIERS = {
    "t8": {"name": "T8", "crop_margin": 0.1, "match_long_side": 1440,
           "s1_k": 16, "s1_thr": 80, "s1_b_inside_thr": 80, "s1_b_inside_min_ratio": 0.0,
           "s2_up15_k": 4, "s2_up15_mode": "ff_clahe", "s2_up15_scale": 1.5, "s2_up15_thr": 60, "s2_up15_ft": 0.05,
           "s2a_enabled": False, "s2a_k_ff": 10, "s2a_k_raw": 4, "s2a_scale": 0.65, "s2a_thr": 55,
           "s2b_enabled": False, "s2b_k_tail_max": 16, "s2b_thr": 55,
           "s2c_enabled": False, "s2c_k": 6, "s2c_shift_frac": 0.25, "s2c_thr": 65,
           "s2d_enabled": False, "s2d_k": 7, "s2d_scale": 1.5, "s2d_shift_frac": 0.25, "s2d_thr": 55,
           "rc_enabled": True, "rc_up": 1.5, "rc_polish_up": 0.0, "rc_inv_st": 600.0, "rc_loss_f_scale": 1.0,
           "rc_strat_grid": 12, "rc_strat_cap": 12, "rc_max_alt_rel": 0.35, "rc_max_reproj_px": 2.2,
           "rc_min_inliers_refine": 40,
           "s1_veto_min_pnp_inliers": 80, "s1_veto_max_reproj_px": 2.0, "s1_veto_alt_abs_tol_m": 40.0,
           "s1_veto_alt_rel_tol": 0.2,
           "verify_min_pnp_inliers": 100, "verify_max_reproj_px": 2.0, "verify_max_pol_px": 2.2,
           "verify_min_grid_occ": 0.3125, "verify_alt_abs_tol_m": 50.0, "verify_alt_rel_tol": 0.25,
           "verify_max_rot_deg": 10.0,
           "boresight_pitch_deg": 0.0, "boresight_roll_deg": 0.0, "focal_scale": 1.0, "takeoff_dem_m": None,
           "p1_inv_st": 600.0},
    "t9": {"name": "T9", "crop_margin": 0.1, "match_long_side": 1440,
           "s1_k": 16, "s1_thr": 80, "s1_b_inside_thr": 80, "s1_b_inside_min_ratio": 0.0,
           "s2_up15_k": 0, "s2_up15_mode": "ff_clahe", "s2_up15_scale": 1.5, "s2_up15_thr": 60, "s2_up15_ft": 0.05,
           "s2a_enabled": True, "s2a_k_ff": 10, "s2a_k_raw": 4, "s2a_scale": 0.65, "s2a_thr": 55,
           "s2b_enabled": True, "s2b_k_tail_max": 20, "s2b_thr": 55,
           "s2c_enabled": False, "s2c_k": 6, "s2c_shift_frac": 0.25, "s2c_thr": 65,
           "s2d_enabled": False, "s2d_k": 7, "s2d_scale": 1.5, "s2d_shift_frac": 0.25, "s2d_thr": 55,
           "rc_enabled": True, "rc_up": 1.5, "rc_polish_up": 2.0, "rc_inv_st": 600.0, "rc_loss_f_scale": 1.0,
           "rc_strat_grid": 12, "rc_strat_cap": 12, "rc_max_alt_rel": 0.35, "rc_max_reproj_px": 1.9,
           "rc_min_inliers_refine": 40,
           "s1_veto_min_pnp_inliers": 80, "s1_veto_max_reproj_px": 2.0, "s1_veto_alt_abs_tol_m": 40.0,
           "s1_veto_alt_rel_tol": 0.2,
           "verify_min_pnp_inliers": 170, "verify_max_reproj_px": 1.52, "verify_max_pol_px": 1.65,
           "verify_min_grid_occ": 0.375, "verify_alt_abs_tol_m": 35.0, "verify_alt_rel_tol": 0.15,
           "verify_max_rot_deg": 7.0,
           "boresight_pitch_deg": 0.0, "boresight_roll_deg": 0.0, "focal_scale": 1.0, "takeoff_dem_m": None,
           "p1_inv_st": 600.0},
    "t10": {"name": "T10", "crop_margin": 0.1, "match_long_side": 1440,
            "s1_k": 16, "s1_thr": 80, "s1_b_inside_thr": 80, "s1_b_inside_min_ratio": 2.0,
            "s2_up15_k": 0, "s2_up15_mode": "ff_clahe", "s2_up15_scale": 1.5, "s2_up15_thr": 60, "s2_up15_ft": 0.05,
            "s2a_enabled": True, "s2a_k_ff": 10, "s2a_k_raw": 4, "s2a_scale": 0.65, "s2a_thr": 55,
            "s2b_enabled": True, "s2b_k_tail_max": 20, "s2b_thr": 55,
            "s2c_enabled": True, "s2c_k": 6, "s2c_shift_frac": 0.25, "s2c_thr": 65,
            "s2d_enabled": True, "s2d_k": 7, "s2d_scale": 1.5, "s2d_shift_frac": 0.25, "s2d_thr": 55,
            "rc_enabled": True, "rc_up": 1.5, "rc_polish_up": 2.0, "rc_inv_st": 2000.0, "rc_loss_f_scale": 1.0,
            "rc_strat_grid": 12, "rc_strat_cap": 12, "rc_max_alt_rel": 0.35, "rc_max_reproj_px": 1.8,
            "rc_min_inliers_refine": 40,
            "s1_veto_min_pnp_inliers": 120, "s1_veto_max_reproj_px": 1.65, "s1_veto_alt_abs_tol_m": 25.0,
            "s1_veto_alt_rel_tol": 0.1,
            "verify_min_pnp_inliers": 200, "verify_max_reproj_px": 1.48, "verify_max_pol_px": 1.6,
            "verify_min_grid_occ": 0.4375, "verify_alt_abs_tol_m": 25.0, "verify_alt_rel_tol": 0.1,
            "verify_max_rot_deg": 4.5,
            # Pokhran self-supervised calibration (manifest t10_pokhran_calibration, full tune, zero GT): drone-specific
            "boresight_pitch_deg": 0.525, "boresight_roll_deg": -0.212, "focal_scale": 0.9758, "takeoff_dem_m": None,
            "p1_inv_st": 1500.0},
    # T11: zero-hardcode T9 base + Rung 4 (stage2c_quad_ff065) & Rung 5 (stage2d_quad_raw15) gated by camera-invariant
    # ground footprint width (W_fp >= 1250 m, matching ~800 m AGL on Pokhran), pre-freeze unseen-drone/map hardening
    # (A1-A6c), and Config I logical speedups (int_gather + single-pass Big-Patch 1x DISK + batched B=4 standard LG)
    # enabling Stage-1 K=24 / Stage-2a=10 / Stage-2b=28 well inside the 30 s Orin NX 15W wall-clock budget.
    "t11": {"name": "T11", "crop_margin": 0.1, "match_long_side": 1440,
            "s1_k": 24, "s1_thr": 80, "s1_b_inside_thr": 80, "s1_b_inside_min_ratio": 1.5,
            "s2_up15_k": 0, "s2_up15_mode": "ff_clahe", "s2_up15_scale": 1.5, "s2_up15_thr": 60, "s2_up15_ft": 0.05,
            "s2a_enabled": True, "s2a_k_ff": 10, "s2a_k_raw": 4, "s2a_scale": 0.65, "s2a_thr": 55,
            "s2b_enabled": True, "s2b_k_tail_max": 28, "s2b_thr": 55,
            "s2c_enabled": True, "s2c_k": 6, "s2c_shift_frac": 0.25, "s2c_thr": 65,
            "s2d_enabled": True, "s2d_k": 7, "s2d_scale": 1.5, "s2d_shift_frac": 0.25, "s2d_thr": 55,
            "s2cd_min_alt_m": 0.0, "s2cd_min_footprint_m": 1250.0, "s2c_render_at_own_scale": True,
            "quad_bigpatch_batch": True, "ops_budget_enabled": False,
            "rc_enabled": True, "rc_up": 1.5, "rc_polish_up": 2.0, "rc_inv_st": 600.0, "rc_loss_f_scale": 1.0,
            "rc_strat_grid": 12, "rc_strat_cap": 12, "rc_max_alt_rel": 0.35, "rc_max_reproj_px": 1.9,
            "rc_min_inliers_refine": 40,
            "s1_veto_min_pnp_inliers": 80, "s1_veto_max_reproj_px": 2.0, "s1_veto_alt_abs_tol_m": 40.0,
            "s1_veto_alt_rel_tol": 0.2, "s1_veto_min_grid_occ": 0.25, "s1_veto_use_p1_rot": True,
            "verify_min_pnp_inliers": 170, "verify_max_reproj_px": 1.52, "verify_max_pol_px": 1.65,
            "verify_min_grid_occ": 0.375, "verify_alt_abs_tol_m": 35.0, "verify_alt_rel_tol": 0.15,
            "verify_max_rot_deg": 7.0, "verify_max_yaw_deg": 25.0, "pnp_max_shift_rel_alt": 0.25,
            "s2cd_verify_min_pnp_inliers": 170, "s2cd_verify_min_grid_occ": 0.375,
            "boresight_pitch_deg": 0.0, "boresight_roll_deg": 0.0, "focal_scale": 1.0, "takeoff_dem_m": None,
            "p1_inv_st": 600.0},
    # Fast-fallback counterpart of T11: skips 4-corner quads (Rung 4/5) and trims S1/S2b to 16/20 under tight
    # wall-clock budgets while keeping every A1-A6c unseen-drone/compass/distractor safety guard intact.
    "t11_fast": {"name": "T11_FAST", "crop_margin": 0.1, "match_long_side": 1440,
                 "s1_k": 16, "s1_thr": 80, "s1_b_inside_thr": 80, "s1_b_inside_min_ratio": 1.5,
                 "s2_up15_k": 0, "s2_up15_mode": "ff_clahe", "s2_up15_scale": 1.5, "s2_up15_thr": 60, "s2_up15_ft": 0.05,
                 "s2a_enabled": True, "s2a_k_ff": 10, "s2a_k_raw": 4, "s2a_scale": 0.65, "s2a_thr": 55,
                 "s2b_enabled": True, "s2b_k_tail_max": 20, "s2b_thr": 55,
                 "s2c_enabled": False, "s2c_k": 6, "s2c_shift_frac": 0.25, "s2c_thr": 65,
                 "s2d_enabled": False, "s2d_k": 7, "s2d_scale": 1.5, "s2d_shift_frac": 0.25, "s2d_thr": 55,
                 "s2cd_min_alt_m": 0.0, "s2cd_min_footprint_m": 1250.0, "s2c_render_at_own_scale": True,
                 "quad_bigpatch_batch": True, "ops_budget_enabled": False,
                 "rc_enabled": True, "rc_up": 1.5, "rc_polish_up": 2.0, "rc_inv_st": 600.0, "rc_loss_f_scale": 1.0,
                 "rc_strat_grid": 12, "rc_strat_cap": 12, "rc_max_alt_rel": 0.35, "rc_max_reproj_px": 1.9,
                 "rc_min_inliers_refine": 40,
                 "s1_veto_min_pnp_inliers": 80, "s1_veto_max_reproj_px": 2.0, "s1_veto_alt_abs_tol_m": 40.0,
                 "s1_veto_alt_rel_tol": 0.2, "s1_veto_min_grid_occ": 0.25, "s1_veto_use_p1_rot": True,
                 "verify_min_pnp_inliers": 170, "verify_max_reproj_px": 1.52, "verify_max_pol_px": 1.65,
                 "verify_min_grid_occ": 0.375, "verify_alt_abs_tol_m": 35.0, "verify_alt_rel_tol": 0.15,
                 "verify_max_rot_deg": 7.0, "verify_max_yaw_deg": 25.0, "pnp_max_shift_rel_alt": 0.25,
                 "s2cd_verify_min_pnp_inliers": 170, "s2cd_verify_min_grid_occ": 0.375,
                 "boresight_pitch_deg": 0.0, "boresight_roll_deg": 0.0, "focal_scale": 1.0, "takeoff_dem_m": None,
                 "p1_inv_st": 600.0},
    # T12: T11 unified single-engine cascade + modular T12 blocks in T_PIPELINE_BLOCKS["t12"] (B1 border erosion,
    # B2 k=9 symmetric DSMAC sweep, B3 shared Huber flat-field, B4 40 m flyable-ground DEM AGL, B6 Stage 2e
    # gradient-orientation alignment -> hardened 3D Double-Lock, B11c 2.0x polish view carry-over, OPT-2/3/4/5).
    "t12": {"name": "T12", "crop_margin": 0.1, "match_long_side": 1440,
            "s1_k": 24, "s1_thr": 80, "s1_b_inside_thr": 80, "s1_b_inside_min_ratio": 1.5,
            "s2_up15_k": 0, "s2_up15_mode": "ff_clahe", "s2_up15_scale": 1.5, "s2_up15_thr": 60, "s2_up15_ft": 0.05,
            "s2a_enabled": True, "s2a_k_ff": 10, "s2a_k_raw": 4, "s2a_scale": 0.65, "s2a_thr": 55,
            "s2b_enabled": True, "s2b_k_tail_max": 28, "s2b_thr": 55,
            "s2c_enabled": True, "s2c_k": 6, "s2c_shift_frac": 0.25, "s2c_thr": 65,
            "s2d_enabled": True, "s2d_k": 7, "s2d_scale": 1.5, "s2d_shift_frac": 0.25, "s2d_thr": 55,
            "s2cd_min_alt_m": 0.0, "s2cd_min_footprint_m": 1250.0, "s2c_render_at_own_scale": True,
            "quad_bigpatch_batch": True, "ops_budget_enabled": False,
            "rc_enabled": True, "rc_up": 1.5, "rc_polish_up": 2.0, "rc_inv_st": 600.0, "rc_loss_f_scale": 1.0,
            "rc_strat_grid": 12, "rc_strat_cap": 12, "rc_max_alt_rel": 0.35, "rc_max_reproj_px": 1.9,
            "rc_min_inliers_refine": 40,
            "s1_veto_min_pnp_inliers": 80, "s1_veto_max_reproj_px": 2.0, "s1_veto_alt_abs_tol_m": 40.0,
            "s1_veto_alt_rel_tol": 0.2, "s1_veto_min_grid_occ": 0.25, "s1_veto_use_p1_rot": True,
            "verify_min_pnp_inliers": 170, "verify_max_reproj_px": 1.52, "verify_max_pol_px": 1.65,
            "verify_min_grid_occ": 0.375, "verify_alt_abs_tol_m": 35.0, "verify_alt_rel_tol": 0.15,
            "verify_max_rot_deg": 7.0, "verify_max_yaw_deg": 25.0, "pnp_max_shift_rel_alt": 0.25,
            "s2cd_verify_min_pnp_inliers": 170, "s2cd_verify_min_grid_occ": 0.375,
            "boresight_pitch_deg": 0.0, "boresight_roll_deg": 0.0, "focal_scale": 1.0, "takeoff_dem_m": None,
            "p1_inv_st": 600.0},
    # Fast-fallback counterpart of T12: drops 4-corner quads, trims S1/S2b to 16/20, trims B2 sweep to 5 & B6 max_try to 2.
    "t12_fast": {"name": "T12_FAST", "crop_margin": 0.1, "match_long_side": 1440,
                 "s1_k": 16, "s1_thr": 80, "s1_b_inside_thr": 80, "s1_b_inside_min_ratio": 1.5,
                 "s2_up15_k": 0, "s2_up15_mode": "ff_clahe", "s2_up15_scale": 1.5, "s2_up15_thr": 60, "s2_up15_ft": 0.05,
                 "s2a_enabled": True, "s2a_k_ff": 10, "s2a_k_raw": 4, "s2a_scale": 0.65, "s2a_thr": 55,
                 "s2b_enabled": True, "s2b_k_tail_max": 20, "s2b_thr": 55,
                 "s2c_enabled": False, "s2c_k": 6, "s2c_shift_frac": 0.25, "s2c_thr": 65,
                 "s2d_enabled": False, "s2d_k": 7, "s2d_scale": 1.5, "s2d_shift_frac": 0.25, "s2d_thr": 55,
                 "s2cd_min_alt_m": 0.0, "s2cd_min_footprint_m": 1250.0, "s2c_render_at_own_scale": True,
                 "quad_bigpatch_batch": True, "ops_budget_enabled": False,
                 "rc_enabled": True, "rc_up": 1.5, "rc_polish_up": 2.0, "rc_inv_st": 600.0, "rc_loss_f_scale": 1.0,
                 "rc_strat_grid": 12, "rc_strat_cap": 12, "rc_max_alt_rel": 0.35, "rc_max_reproj_px": 1.9,
                 "rc_min_inliers_refine": 40,
                 "s1_veto_min_pnp_inliers": 80, "s1_veto_max_reproj_px": 2.0, "s1_veto_alt_abs_tol_m": 40.0,
                 "s1_veto_alt_rel_tol": 0.2, "s1_veto_min_grid_occ": 0.25, "s1_veto_use_p1_rot": True,
                 "verify_min_pnp_inliers": 170, "verify_max_reproj_px": 1.52, "verify_max_pol_px": 1.65,
                 "verify_min_grid_occ": 0.375, "verify_alt_abs_tol_m": 35.0, "verify_alt_rel_tol": 0.15,
                 "verify_max_rot_deg": 7.0, "verify_max_yaw_deg": 25.0, "pnp_max_shift_rel_alt": 0.25,
                 "s2cd_verify_min_pnp_inliers": 170, "s2cd_verify_min_grid_occ": 0.375,
                 "boresight_pitch_deg": 0.0, "boresight_roll_deg": 0.0, "focal_scale": 1.0, "takeoff_dem_m": None,
                 "p1_inv_st": 600.0},
}

# ---- Modular T8..T12 Pipeline Block Presets & Individual Per-Block Toggles ------------------------
# Keeps T_TIERS["t8".."t10"] strictly equal to frozen/t8_t9_t10_test320_manifest.json while allowing
# ANY block across T8..T12 to be toggled independently via T_BLOCK_OVERRIDES or SD_OVERRIDES dotted keys
# (e.g. {"FINE_SCHEDULE": "t9", "T_BLOCK_OVERRIDES.b1_dsmac_border_erode": true, "T_BLOCK_OVERRIDES.b6_stage2e_orient_rc": true}).
_T_BASE_BLOCKS_OFF = {
    "b4_flyable_dem_agl": False,
    "b4_deadband_m": 40.0,
    "b4_min_flyable_clearance_m": 20.0,
    "b4_min_flyable_frac": 0.25,
    "b3_coarse_flatfield": False,
    "b1_dsmac_border_erode": False,
    "b2_dsmac_sweep_k": 1,               # 1 | 3 | 5 | 6 | 9 | 15
    "b2_dsmac_max_disc_px": None,        # optional Orin FFT cap (e.g. 2048); None = uncapped
    "b6_stage2e_orient_rc": False,
    "b6_local_k": 12,
    "b6_max_try": 6,
    "b6_local_sweep_k": 1,
    "b6_min_inl": 170,
    "b6_max_reproj": 1.52,
    "b6_global_min_inl": 200,
    "b6_global_min_occ": 0.4375,
    "b6_max_global_peaks": 2,
    "b7_dem_patch_polish": False,
    "b7_up": 1.5,
    "b7_grid_n": 4,
    "b7_patch_frac": 0.22,
    "b7_search_px": 14.0,
    "b7_min_score": 0.25,
    "b7_min_valid": 12,
    "b7_min_inl_frac": 0.50,
    "b7_max_reproj": 1.8,
    "b7_min_occ": 0.50,
    "b11_polish_view_carryover": False,
    "opt_shared_flatfield_cache": False,
    "opt_rc_qfeat_cache": False,
    "opt_share_b7_render": False,
}

T_PIPELINE_BLOCKS = {
    "t8":       dict(_T_BASE_BLOCKS_OFF),
    "t9":       dict(_T_BASE_BLOCKS_OFF),
    "t10":      dict(_T_BASE_BLOCKS_OFF),
    "t11":      dict(_T_BASE_BLOCKS_OFF),
    "t11_fast": dict(_T_BASE_BLOCKS_OFF),
    "t12":      dict(_T_BASE_BLOCKS_OFF,
                     b4_flyable_dem_agl=True, b4_deadband_m=40.0,
                     b3_coarse_flatfield=True,
                     b1_dsmac_border_erode=True, b2_dsmac_sweep_k=9,
                     b6_stage2e_orient_rc=True, b6_max_try=6, b6_min_inl=170, b6_max_reproj=1.52,
                     b6_global_min_inl=200, b6_global_min_occ=0.4375, b6_max_global_peaks=2,
                     b7_dem_patch_polish=False,
                     b11_polish_view_carryover=True,
                     opt_shared_flatfield_cache=True, opt_rc_qfeat_cache=True, opt_share_b7_render=False),
    "t12_fast": dict(_T_BASE_BLOCKS_OFF,
                     b4_flyable_dem_agl=True, b4_deadband_m=40.0,
                     b3_coarse_flatfield=True,
                     b1_dsmac_border_erode=True, b2_dsmac_sweep_k=5,
                     b6_stage2e_orient_rc=True, b6_max_try=2, b6_min_inl=170, b6_max_reproj=1.52,
                     b6_global_min_inl=200, b6_global_min_occ=0.4375, b6_max_global_peaks=2,
                     b7_dem_patch_polish=False,
                     b11_polish_view_carryover=True,
                     opt_shared_flatfield_cache=True, opt_rc_qfeat_cache=True, opt_share_b7_render=False),
}

# Set any entry from None -> bool/int/float to override that block on ANY tier ("t8".."t12_fast").
T_BLOCK_OVERRIDES = {
    # Coarse & Query-Prep (T12)
    "b4_flyable_dem_agl": None,
    "b4_deadband_m": None,
    "b4_min_flyable_clearance_m": None,
    "b4_min_flyable_frac": None,
    "b3_coarse_flatfield": None,
    "b1_dsmac_border_erode": None,
    "b2_dsmac_sweep_k": None,
    "b2_dsmac_max_disc_px": None,
    # Fine Cascade Stages (T8 -> T11)
    "s1_k": None,
    "s1_thr": None,
    "s1_b_inside_thr": None,
    "s1_b_inside_min_ratio": None,
    "s2_up15_k": None,                   # T8 1.5x ff_clahe fallback (0 = off, 4 = T8)
    "s2a_enabled": None,                 # T9+ 0.65x zoom-out
    "s2a_k_ff": None,
    "s2a_k_raw": None,
    "s2b_enabled": None,                 # T9+ tail ranks
    "s2b_k_tail_max": None,
    "s2c_enabled": None,                 # T10+ 4-corner 0.65x quads
    "s2d_enabled": None,                 # T10+ 4-corner 1.5x quads
    "s2cd_min_footprint_m": None,        # T11+ footprint gate (0.0 = T10 ungated, 1250.0 = T11+)
    "quad_bigpatch_batch": None,         # T11 Config I Big-Patch 1x DISK + batched B=4 LG
    "rc_polish_up": None,                # 0.0 = T8 off, 2.0 = T9+ 2.0x polish
    # Fine T12 Blocks & Optimizations
    "b6_stage2e_orient_rc": None,
    "b6_local_k": None,
    "b6_max_try": None,
    "b6_local_sweep_k": None,
    "b6_min_inl": None,
    "b6_max_reproj": None,
    "b6_global_min_inl": None,
    "b6_global_min_occ": None,
    "b6_max_global_peaks": None,
    "b7_dem_patch_polish": None,
    "b7_up": None,
    "b7_grid_n": None,
    "b7_patch_frac": None,
    "b7_search_px": None,
    "b7_min_score": None,
    "b7_min_valid": None,
    "b7_min_inl_frac": None,
    "b7_max_reproj": None,
    "b7_min_occ": None,
    "b11_polish_view_carryover": None,
    "opt_shared_flatfield_cache": None,
    "opt_rc_qfeat_cache": None,
    "opt_share_b7_render": None,
    # T11 Safety Hardening & T10 Calibration
    "s1_veto_min_grid_occ": None,        # 0.0 = T8..10, 0.25 = T11+
    "s1_veto_use_p1_rot": None,          # False = T8..10, True = T11+
    "verify_max_yaw_deg": None,          # None = keep tier default; negative (e.g. -1) = disable; 25.0 = T11+
    "pnp_max_shift_rel_alt": None,       # 0.0 = T8..10, 0.25 = T11+
    "boresight_pitch_deg": None,         # 0.525 = T10, 0.0 = zero-hardcode
    "boresight_roll_deg": None,          # -0.212 = T10, 0.0 = zero-hardcode
    "focal_scale": None,                 # 0.9758 = T10, 1.0 = zero-hardcode
}

# Model per tier: DISK "epipolar" (DISK_LG_WEIGHTS) + this LightGlue checkpoint (models/disklg/), all 9 layers, run as
# his harness ran it (fre FreLG fp16=True: DISK U-Net and LightGlue under CUDA fp16 autocast, keypoints / descriptor
# sampling in fp32; T_DISK_AMP False = fp32). p100 = fine_retrieval_exp/runs/lg_disk_epipolar_v1/ckpt_p100.pt,
# sha256 0cb435ea... (manifest model_spec). "legacy_final" keeps DISK_LG_CKPT (p67).
T_TIER_CKPT = {"t8": "lg_disk_epipolar_v1_p100.pt", "t9": "lg_disk_epipolar_v1_p100.pt",
               "t10": "lg_disk_epipolar_v1_p100.pt", "t11": "lg_disk_epipolar_v1_p100.pt",
               "t11_fast": "lg_disk_epipolar_v1_p100.pt", "t12": "lg_disk_epipolar_v1_p100.pt",
               "t12_fast": "lg_disk_epipolar_v1_p100.pt"}
T_DISK_AMP = True
T_DEM_BBOX = None                    # his DemSampler(dem, bbox=None): the whole Copernicus tile (PNP_DEM file)
# His Orin NX 15 W op-count latency model (calibrated_orin_nx_15w_s) and its fixed limits (23.1 / 22.4 / 23.0 / 22.9 s
# of modelled fine time) gate the verification / polish passes and the 4-corner loops, as frozen. True = keep them
# (needed for decision-equality with his harness); they model the fine stage only, so the wall clock below applies too.
T_OPS_BUDGET = True
# Wall clock (DEADLINE_S): a candidate starts only if elapsed + its match + one projection pass fit by DEADLINE_S; a
# mandatory veto / verification pass that does not fit rejects the candidate; an optional polish pass that does not
# fit is skipped. Costs = the slowest measured so far in this frame, these priors (s) before the first measurement
# (his Orin model: render 145 ms + DISK 65/131/161 + LG 70/93/93; projection pass 700 ms, at 2.0x 800 ms; x1.5).
T_PASS2_MAX_RENDER_PX = 960          # cap Pass-2 Sat-on-DEM render long side (identity on 320x256, prevents HD OOM)
T_PASS2_MAX_POLISH_PX = 1152         # cap Pass-2 2.0x polish long side (identity on 320x256, safe on 640x512/1280x1024)
T_COST_PRIOR_S = {"match065": 0.45, "match10": 0.55, "match15": 0.6, "match_quad": 1.6, "rc": 1.05, "rc20": 1.2,
                  "render_quad": 2.0, "orient_rc": 1.2, "b7": 0.6}
# Fast fallback: run T_FAST_TIER ("t11_fast" for t11; auto-paired "t12_fast" when FINE_SCHEDULE == "t12") under tight budget.
T_FAST_TIER = "t11_fast"             # fallback tier when time left < T_FAST_MIN_LEFT_S / T_FAST_MIN_LEFT_S2_S (None = off)
T_FAST_TIER_MAP = {
    "t8": None, "t9": None, "t10": None,
    "t11": "t11_fast", "t11_fast": "t11_fast",
    "t12": "t12_fast", "t12_fast": "t12_fast",
}
T_FAST_MIN_LEFT_S = 14.0
T_FAST_MIN_LEFT_S2_S = 10.0


def resolve_fast_tier(tier_name=None):
    """Return effective fast-fallback tier (auto-pairs t11/t12 unless T_FAST_TIER was explicitly customized)."""
    name = tier_name or FINE_SCHEDULE
    if not T_FAST_TIER:
        return None
    if T_FAST_TIER == "t11_fast" and name in T_FAST_TIER_MAP:
        return T_FAST_TIER_MAP[name]
    return T_FAST_TIER


def resolve_tier_config(tier_name=None):
    """Merge T_TIERS[name] + T_PIPELINE_BLOCKS[name] + any non-None T_BLOCK_OVERRIDES into one resolved dict."""
    name = tier_name or FINE_SCHEDULE
    merged = dict(T_TIERS[name])
    merged.update(T_PIPELINE_BLOCKS.get(name, _T_BASE_BLOCKS_OFF))
    for k, v in T_BLOCK_OVERRIDES.items():
        if v is not None:
            if k == "verify_max_yaw_deg" and isinstance(v, (int, float)) and v < 0:
                merged[k] = None
            else:
                merged[k] = v
    return merged
MINIMA_REPO = os.environ.get("SD_MINIMA", os.path.join(CODE_DIR, "MINIMA"))
MINIMA_WEIGHTS = os.path.join(MODELS_DIR, "minima")

DINOV3_DIR = os.path.join(MODELS_DIR, "dinov3")
XOFTR_CKPT = os.path.join(MODELS_DIR, "xoftr", "weights_xoftr_640.ckpt")
XOFTR_REPO = os.environ.get("SD_XOFTR_REPO", os.path.join(CODE_DIR, "XoFTR"))

# ---- map handling -------------------------------------------------------
STRETCH_PERCENTILES = (2.0, 98.0)    # global map stretch, computed once in preprocess
PYRAMID_FACTORS = (4, 8, 16, 32, 64, 128, 256)  # 2-step hierarchical uint8 overview pyramids (up to 3,000 m AGL)
MAX_NATIVE_DECIMATION = 3            # coarser than this -> read the pyramid instead of the GeoTIFF

# ---- coarse retrieval (DINOv3 CLS on 256 x 256 tiles) -------------------
# Tile/query descriptor: "dinov3" (validated) | "caevl" (sd/caevl.py, Canny edges -> CNN, trained on the map's
# tiles only: fine_tuning/caevl/) | "dinov3_canny" (DINOv3 on the same edge maps; ablation). preprocess/tokens.npy
# must come from the same encoder: Localiser checks index.json.
RETRIEVAL_ENCODER = "caevl"               # default; needs models/caevl/caevl.pt + sd/caevl_query_mean.json. "mixvpr": needs
                                          # models/mixvpr/mixvpr_all_scenes_vicregl.pt + sd/mixvpr_query_mean.json (re-run preprocess)
CAEVL_WEIGHTS = os.path.join(MODELS_DIR, "caevl", "caevl.pt")
MIXVPR_WEIGHTS = os.path.join(MODELS_DIR, "mixvpr", "mixvpr_all_scenes_vicregl.pt")
CAEVL_CANNY_TILE = (70, 200)         # paper's thresholds (uint8); the encoder is trained on these tile edges
# query side, picked on the pokhran tuning split (180 frames) from a 14-point grid; LWIR edges are weaker and noisier:
# test split R@16 0.397 vs 0.331 for (70, 200) without blur, sign test p = 0.0016
CAEVL_CANNY_QUERY = (30, 90)
CAEVL_QUERY_BLUR = 1.0               # Gaussian sigma (px) before the query's Canny; 0 = off
TILE_PX = 256
TILE_STRIDE_FRACTION = 0.5           # stride = 0.5 * tile ground size (50 % overlap)
# Tile GSD levels in m/px, sqrt(2) apart (13 levels covering 100 m up to 3,000 m AGL including oblique tilt).
TILE_GSD_LEVELS = (0.57, 0.8, 1.13, 1.6, 2.26, 3.2, 4.5, 6.4, 9.0, 12.8, 18.0, 25.6, 36.0)
TILE_MIN_VALID = 0.6                 # drop tiles with less valid map than this
TILE_BBOX = None                     # (west, south, east, north) WGS84: tile only inside it. Dev runs only (None = whole map)
EMBED_BATCH = 32                     # legacy serial embed_tiles batch size (h_heldout / tests)
PREPROCESS_PRE_CENTRE = True         # pre-centre tokens.npy in-place + record level_slices for 0-RAM mmap on Jetson
PREPROCESS_BLOCK_M = 2500.0          # 2D spatial block size (m) for sequential SSD mmap reads
PREPROCESS_WORKERS = None            # CPU workers for parallel tile render + Canny (None = min(16, cpu_count))
PREPROCESS_COPY_WORKERS = None       # CPU workers for lossless DEFLATE map copy (None = min(8, cpu_count))
PREPROCESS_PYR_WORKERS = None        # CPU workers for 2-step pyramid build (None = min(8, cpu_count))
PREPROCESS_BATCH_SIZE = None         # GPU batch size (None = 256 CAEVL/MixVPR, 128 DINOv3)
PREPROCESS_VERIFY = True             # Stage 4 lossless copy, pyramid & token verification after build
SEARCH_RADIUS_M = 5000.0             # SPEC: the true position is within 5 km of (lat_sc, lon_sc)
SEARCH_MARGIN_M = 500.0
# Candidates passed to fine matching (budget permitting). 16 (mid-term: 8): 440 held-out frames, fp16, Orin:
# 868 -> 1020 points from K = 8 to 16, 0 wrong; worst image 23.6 s. Fits the 24 s deadline only with fp16 XoFTR.
TOP_K = 24                           # candidates offered to fine matching (T11 + Config I runs K=24 / S2a=10 / S2b=28 under ~19.2 s worst-case on Orin 15W)
                                     # Orin, 400 real frames, TOP_K 16: unanswered frames tried all 16 and stopped at
                                     # a median 19.6 s of the 30 s. DSMAC pool R@16 0.915 -> R@32 0.955 (test400).
                                     # final-improve: 16 -> 32 with 27 s took the 440 held-out 1722 -> 1902, 0 wrong.
# Centred descriptors (sd/centring.py): query - thermal mean of the 60 tuning frames, tile - its level's mean,
# then L2-normalise. 440 held-out frames: right tile in the top 8 27.3 % -> 33.6 %, +220 points, no extra time.
CENTRE_DESCRIPTORS = True
THERMAL_MEAN = os.path.join(CODE_DIR, "sd", "thermal_mean.json")
# CAEVL is centred the same way (fine_tuning/caevl sweep r2: test funnel R@16 0.625 -> 0.734) with its own query
# mean; both encoders give 1024-d descriptors, so each mean file names its encoder and centring.load_thermal_mean
# refuses a mismatch. Written by tools/query_mean.py from the tuning frames only.
CAEVL_QUERY_MEAN = os.path.join(CODE_DIR, "sd", "caevl_query_mean.json")
MIXVPR_QUERY_MEAN = os.path.join(CODE_DIR, "sd", "mixvpr_query_mean.json")
NMS_RADIUS_TILES = 0.5               # suppress candidates closer than this many tile sizes
# Handcrafted rerank of the coarse pool (sd/rerank.py): retrieval keeps its top RERANK_N after NMS, CFOG + RIFT
# reorder them by z(cosine, CFOG peak, RIFT inliers), the first TOP_K go to fine matching. fine_tuning/caevl README,
# CAEVL + centring, top 128, 320 test frames: funnel R@16 0.734 -> 0.888 (numpy on CPU; not yet timed on the Orin).
TOKENS_DTYPE = "float16"             # tile descriptors in memory after centring (float32 doubles 1.4 GB on the full map)

RERANK = "handcrafted"               # "none" | "handcrafted"
RERANK_N = 128
# Signals: pipe = -log(rank in the pool), cos = retrieval cosine (a DSMAC peak takes its nearest tile's), cfog = CFOG
# peak, rift = RIFT inliers; weighted sum of per-frame z-scores. cos/cfog/rift 1/1/1 on the DSMAC pool, tune100: R@1
# 0.76, R@16 0.93 (the best of a 0.1-grid over all four was 0.78 / 0.93, within 2 frames: not worth fitting). Row I's
# pipe/cfog/rift 0.1/0.8/0.1 (the team's split) gave R@1 0.63 here and 0.647 on test400 (vs 0.750 for 1/1/1 without DSMAC).
RERANK_SIGNALS = ("cos", "cfog", "rift")
RERANK_WEIGHTS = (1.0, 1.0, 1.0)
# DSMAC (sd/dsmac.py): gradient-orientation correlation over the whole search disc; its first DSMAC_INTERLEAVE peaks
# are interleaved with the retrieval list before the rerank (0 = off; 16 = the team's il_16). ON: on the Orin the rerank
# scores only the first ~53 of its pool within RERANK_BUDGET_S, and DSMAC puts the right tile among them. Same 236
# real test frames, equal-weight rerank, Orin 15 W: DSMAC on (TOP_K 16) 1098 points vs off (TOP_K 32) 1047, 0 wrong
# either way; 13 frames lost without it, all matched on the first candidate with it. (Offline, with every pool entry
# scored, the two pools tied: R@32 0.92 vs 0.91.) Costs 1.1 s median / 7.4 s p90 per frame on the Orin. sd/dsmac.py
# gives the same peaks as cre/dsmac.py on 16 real frames (100-2000 m), scores within 1e-6.
DSMAC_INTERLEAVE = 16
DSMAC_MIN_GSD = 3.2                  # correlate at max(level, this) m/px. Chosen on tune100 (36 frames below 4.5 m/px): R@1/4/16/32
                                     # 0.667/0.806/0.889/0.917 vs 0.639/0.778/0.889/0.917 at 1.6, DSMAC 3.7 vs 8.1 s median (kratos);
                                     # test400 (145 frames): 0.683/0.821/0.890/0.910 vs 0.676/0.800/0.883/0.910, 3.5 vs 8.4 s
# ---- coarse mode ---------------------------------------------------------
# "default": the stage above (RETRIEVAL_ENCODER tokens.npy -> centred cosine -> NMS -> DSMAC il_16 -> sd/rerank.py).
# "h_heldout": the team's H_heldout as run by coarse-retrieval-explore fusion_sweep/online_bench.py, pool
# c2:dsmac, input mode B (sd/hh/, ported function by function): CAEVL + CNN-VLAD on the native-aspect preview at the
# cover level, z-fused 0.75/0.25 centred cosines -> NMS -> 200 -> DSMAC (preview template, >= 3.2 m/px) il_8 -> 128
# -> CFOG + phase congruency (GPU) + RIFT (CPU processes) -> zw(-log rank, CFOG peak, RIFT inliers). Reference test320
# (kratos, their run): R@1 0.762, R@16 0.925 with the @B-fitted weights. Needs preprocess/tokens_hh_<variant>_*.npy
# (code/preprocess --hh). The DINOv3/CAEVL tokens.npy, RERANK* and DSMAC_* settings are not used in this mode.
COARSE = "default"
HH_VARIANT = "heldout"               # CAEVL weights: "heldout" (trained without tiles of the dev search discs) | "all"
HH_CAEVL_WEIGHTS = {"heldout": os.path.join(MODELS_DIR, "caevl", "caevl_heldout_vicregl.pt"),
                    "all": os.path.join(MODELS_DIR, "caevl", "caevl_all_scenes_vicregl.pt")}   # all = caevl.pt
HH_VLAD_DIR = {"heldout": os.path.join(MODELS_DIR, "caevl", "caevl_heldout_vicregl_conv3_c64"),
               "all": os.path.join(MODELS_DIR, "caevl", "caevl_all_scenes_vicregl_conv3_c64")}
HH_QUERY_MEANS = os.path.join(CODE_DIR, "sd", "hh", "query_means.json")   # tune-180 native@cover means, per variant
HH_PART_WEIGHTS = (0.75, 0.25)       # CAEVL, CNN-VLAD (configs/caevl/frozen/c2_heldout.json)
HH_LIST = 200                        # retrieval list after NMS (EVAL_MAX_K) and the interleave's NMS limit
HH_POOL = 128                        # candidates reranked
HH_DSMAC = True
HH_IL = 8                            # il_8: DSMAC peaks interleaved with the retrieval list
HH_DSMAC_MIN_GSD = 3.2               # Orin: 1.6 m/px needs ~6 GB below 300 m (OOM), 3.2: <= 1.8 GB, R@16 0.931 -> 0.925
HH_RERANK = True
HH_FUSION_WEIGHTS = (0.4, 0.3, 0.3)  # pipe / CFOG / RIFT, fitted on tune180 for c2:dsmac@B (frozen/online_weights.json);
                                     # frozen H_heldout (fusion_sweep, cached pools): (0.4, 0.4, 0.2)
HH_BATCH = 16                        # candidates per GPU CFOG / phase-congruency chunk
HH_RENDER_WORKERS = 3                # processes rendering the candidates (0 = in-process)
HH_RIFT_WORKERS = 3                  # processes for RIFT keypoints / descriptors / matching (0 = in-process)
HH_MMAP = True                       # stores memory-mapped (False: loaded into RAM, 2 x 1.46 GB on the full map)
HH_CHECK_WEIGHTS = True              # refuse a store built with another checkpoint (sha256 in hh_manifest.json)

RERANK_PROCS = 0                     # > 0: RIFT and the CPU CFOG share in this many worker processes (sd/rerank_procs.py,
                                     # shared memory) instead of the RERANK_WORKERS threads, which held the GIL
RERANK_WORKERS = 6                   # threads for the CFOG features and RIFT (Orin NX: 8 cores)
RERANK_BATCH = 16                    # tiles per batched CFOG NCC (torch, GPU when available)
RERANK_BUDGET_S = 6.0                # candidates not reached by then keep only their cosine
# Rerank speed-ups that do not change the order (scripts/rerank_equiv.py on test400, every candidate scored, against
# the rerank before them: 400/400 frames the identical full order, all 36615 CFOG peaks and RIFT counts bit-identical,
# for each of: GPU float64 CFOG, CPU CFOG pipelined, GPU share 0.5, all with RERANK_PC_FAST; tests/test_rerank_gpu.py).
RERANK_CFOG_GPU = True               # tiles' CFOG features batched in torch on the GPU (sd/rerank.cfog_features_torch);
                                     # False: in the RERANK_WORKERS CPU threads (numpy / OpenCV, the reference)
RERANK_CFOG_GPU_SHARE = 0.75         # Orin A/B (40 real400 frames, identical order for every option): 0.75 fastest exact,
                                     # rerank 3.07 s mean / 4.69 s max. with RERANK_CFOG_GPU: fraction of each batch whose features run on the GPU, the
                                     # rest in the CPU threads; one NCC per batch either way. The Orin's GPU has almost
                                     # no float64: 1.0 left it GPU-bound (rr_smoke5: pc 2.3 s + cfog 2.4 s per 128
                                     # tiles); 0.5 is the estimated balance (A/B 0.25 / 0.5 / 0.75 / 1.0 / CPU there)
RERANK_CFOG_DTYPE = "float64"        # GPU features: "float64" = bit-identical; "float32" is NOT: test400 368/400 full
                                     # order, 399/400 top-16 order, 400/400 top-16 set, R@k equal, peak |diff| <= 2e-5
RERANK_CFOG_PIPELINE = True          # CPU features as their own thread tasks right after the render and the NCC of a
                                     # batch while the threads do the next (False: inside the RIFT task, NCC at the end)
RERANK_PC_FAST = True                # phase congruency: cached filters, the noise medians from one float32 sort (exactly
                                     # torch.quantile's float64 result), argmax map on the GPU: 24.6 -> 12.9 ms / batch
RERANK_GPU_CHUNK_MB = 128            # largest single GPU tensor in the rerank's batched calls (sd/rerank._chunk); the
                                     # Orin's NvMap fails big allocations (f1c6f38, real400: NVML assert, worker lost)
RERANK_RENDER_THREADS = 4            # tiles rendered in this many threads, one batch ahead, each with its own map
                                     # handles (MapSet.clone); 0 = on serve's thread, as before
BLAS_THREADS = 1                     # OpenBLAS threads (sd/blas.py, set in Localiser.__init__; 0 = library default,
                                     # all cores). Its one locked pool made the render's 17x17 grid product 2.5x slower
                                     # when called from several threads (kratos: 16.6 -> 6.6 ms per tile render).

# ---- query ---------------------------------------------------------------
QUERY_PERCENTILES = (2.0, 98.0)
QUERY_MAX_PX = 1500

# ---- fine matching (XoFTR) -------------------------------------------------
MATCH_UPSAMPLE = 1.5                 # match at camera GSD / 1.5 (oracle sweep: 11/20 vs 6/20 accepted, 0 wrong)
MATCH_LONG_SIDE = 1280               # cap on the long side of the satellite crop given to the matchers. 960 -> 1280, chosen on tune100
                                     # >= 1000 m (39 frames): 82 -> 131 points, 0 wrong; test400 >= 1000 m (152): 361 -> 479, 0 wrong;
                                     # tune100 < 1000 m (61): 358 -> 381, 0 wrong (kratos, diagnose_stages final stage)
MATCH_LONG_SIDE_LOW = (500.0, 960)   # (altitude m, cap): frames below that altitude use this cap instead (0 = off). Chosen on
                                     # tune100 on the Orin (15 W), 0 wrong in all: < 500 m (36 frames) off 203 points, 300 m 211,
                                     # 500 m 227. A 1000 m cut-off (tune 500-1000 m: 152 -> 160, 25 frames, within run-to-run noise)
                                     # scored 1936 vs 1974 on test400, so it stays at 500 m. Noise: identical settings differed by
                                     # 10 points in the 0-300 m band between two test400 runs.
CROP_MARGIN_TILES = 0.5              # satellite crop = query extent + this many tile sizes per side
XOFTR_COARSE_THR = 0.3
XOFTR_FINE_THR = 0.1
# XoFTR backend. "torch" (default, as validated) | "autocast_bf16" | "trt". With "trt", the static part
# (normalise + backbone + coarse transformer) runs as a TensorRT engine and the matching stays in PyTorch
# (sd/trt_xoftr.py). Any TensorRT failure falls back to "torch" and is logged.
# "autocast_fp16" (frozen 7 Nov; mid-term: "torch" fp32): 440 held-out frames on the Orin, K = 8: 868 points vs 732
# in fp32, 0.95 vs 1.91 s per candidate, no non-finite matches. bf16: 698 points and the only wrong answer at T = 40.
XOFTR_BACKEND = "autocast_fp16"      # | "torch" (fp32) | "autocast_bf16" | "compile" | "compile_bf16" (needs triton) | "trt"
COMPILE_BACKEND = "inductor"         # torch.compile backend for "compile*" (inductor needs triton; or "cudagraphs")
COMPILE_MODE = "default"             # inductor mode: "default" | "reduce-overhead" | "max-autotune-no-cudagraphs"
DINO_COMPILE = False                 # torch.compile DINOv3 too (fixed 256x256 input; compiles in the warm-up)
# DINOv3 precision on the GPU: "bf16" (validated) | "fp32" | "fp16" (overflows to NaN on the Orin). The preprocess
# tokens and the queries must use the same one. SD_DINO_DTYPE overrides it (ablations only).
DINO_DTYPE = os.environ.get("SD_DINO_DTYPE", "bf16")
# Candidates per XoFTR call. 1 = one at a time (validated). > 1: the crops of one image share their size, so up to
# this many go through XoFTR together; the time budget is checked per chunk. GPU memory bounds it.
XOFTR_BATCH = 1
XOFTR_BATCH_SHARE_QUERY = True       # batched: the query's backbone runs once and is shared (same maths)
XOFTR_ONNX = os.path.join(MODELS_DIR, "xoftr", "xoftr_static.onnx")  # scripts/jetson_ablations/xoftr_trt.py export
TRT_PRECISION = "bf16"               # bf16: fp16 overflows in DINOv3, and XoFTR's code guards fp16 overflow too
# "startup": build the engine at every start-up into /tmp (what the evaluation container must do: an engine
#            only loads on the GPU + TensorRT version it was built with; SPEC section 3, untimed, < 10 min)
# "cache":   reuse TRT_CACHE_DIR/<key>.engine if present, else build it there (benchmarks outside Docker;
#            a read-only cache dir falls back to building into /tmp)
TRT_ENGINE_MODE = "startup"
TRT_CACHE_DIR = os.environ.get("SD_TRT_CACHE", "/tmp/sd_trt")
TRT_WORKSPACE_GB = 3.0
# Build time (it runs before READY at every container start): builder optimisation level 0-5 (TensorRT default 3;
# lower builds faster, possibly a slower engine), and a timing cache (kernel timings of an earlier build on the
# same GPU + TensorRT; a mismatched cache is ignored by TensorRT, it only speeds up the build, the engine is
# still built fresh). Saved next to the engine when that folder is writable.
TRT_OPT_LEVEL = 3
TRT_TIMING_CACHE = os.path.join(MODELS_DIR, "xoftr", "xoftr_trt.timing_cache")
RANSAC_PX = 3.0
VALID_MARGIN_PX = 3

# ---- acceptance (a wrong answer costs -20, no_match costs 0) ------------
MIN_INLIERS = 30                     # 440 held-out frames on the Orin (prior moved <= 5 km, 4-4_table_9 replay):
                                     # T 40 -> 30: 1200 -> 1354 points, 0 wrong; the first wrong answer is at T 24,
                                     # (the 60-frame ablation had one near 26), so 30 keeps a margin
MIN_INLIER_RATIO = 0.0               # off: with 1.5x upsampling correct fits have low ratios (ablation: 0.25 dropped 9 good answers)
SCALE_RANGE = (0.7, 1.4)             # same GSD on both sides -> homography scale ~ 1
MAX_ROTATION_DEG = 30.0              # yaw from metadata -> both images north-up
STRONG_INLIERS = 120                 # stop trying candidates after a match this good

# ---- time budget -----------------------------------------------------------
DEADLINE_S = 29.0                    # start a candidate only if elapsed + the slowest so far fits by this: use the whole 30 s
                                     # (24 -> 27 s with TOP_K 32 took final-improve's 440 held-out frames 1722 -> 1902)
HARD_DEADLINE_S = 29.5               # code/run answers by this (no_match if nothing accepted) whatever localise is
                                     # doing. SPEC limit 30 s; harness vs serve clock on the Orin: max 7 ms over 840
                                     # frames. Orin syn400 had 4 late answers (33-38 s) without it

# ---- host memory on the Orin (sd/hostmem.py; no setting here changes a computed value) ----------------------------
MAP_PAGECACHE_DROP = True            # after each frame drop the map GeoTIFFs' cached pages (NvMap ENOMEM, stalls)
MMAP_PAGECACHE_DROP_AVAIL_MB = 5120  # also evict mmap pyramid/*.npy & tokens.npy page cache when MemAvailable < this MiB
MAP_MAX_OPEN_FILES = 32              # per-MapSet (per-thread) rasterio LRU handle cap (avoids EMFILE on >=85-scene maps)
NUMPY_HUGEPAGE = False               # numpy's MADV_HUGEPAGE on big arrays: direct compaction stalls of 10-20 s
PYRAMID_IN_RAM = False               # 10,000 km2-safe default: keep pyramids memory-mapped (16.3 GiB at 10k km2
                                     # would OOM a 16 GB Orin NX if read into RAM; set True only on small dev maps)
PYRAMID_IN_RAM_MAX_MB = 4096         # safety cap if PYRAMID_IN_RAM=True: auto-fallback to mmap_mode="r" above cap; None = no cap
CUFFT_PLAN_CACHE_MAX = 32            # torch cuFFT plan cache (default 4096: grew with every frame's new sizes); None = keep
CUDA_EMPTY_CACHE_MB = 2048           # after a frame, torch.cuda.empty_cache() when the caching allocator holds more than
                                     # this (Orin: reserved 1.7 -> 3.3 GB over 100 frames, the cached blocks of the
                                     # largest crops); None = never

# ---- diagnostics (sd/diag.py; logging only, answers do not depend on these) --------------------------------------
DIAG = True                          # per-frame info["diag"]: memory / allocator / map-read timing / kernel counters
DIAG_SLOW_READ_S = 0.5               # a map read slower than this is listed in info["diag"]["slow_reads"]
DIAG_WATCH_READ_S = 2.0              # a map read running this long: one "[diag] stall" snapshot (stacks, tasks, vmstat)
DIAG_WATCH_AGAIN_S = 5.0             # ... and a second one this much later if still running
DIAG_WATCH_FRAME_S = 8.0             # no stage of the frame ended for this long: snapshot
DIAG_STDERR_TEE = False              # fd 2 through a pipe: native messages (NvMap ...) timed into info["diag"]["stderr"]

# ---- custom kernels (sd/kernels: prebuilt torch extension, lib/_sdk_sm<arch>.so) ----------------------------
# Each entry switches one call site from the Python reference to its kernel. A kernel is turned on only after its
# equivalence test on real dumped inputs (tests/test_kernels_*.py) and the candidate-list check
# (scripts/kernels/equiv_candidates.py) pass on the Orin. If the library is missing or does not match this torch,
# sd.kernels.load() returns None and every call site keeps the Python path. Override: {"KERNELS.<name>": true}.
# On (Orin, sm_87 .so shipped): 30/30 held-out rand42_test400 frames give identical rerank pools, DSMAC peaks and
# candidates with these on vs off (scripts/kernels/equiv_candidates.py); coarse stage 48.8 -> 38.2 s over the 30.
#   retrieval    CAEVL search: fused gather + fp16->fp32, C++ greedy NMS (bit-identical scores / picks, 8.2x)
#   dsmac_peaks  DSMAC local-max NMS: van Herk window max on the GPU (bit-identical peaks, 18.9x)
#   dsmac_grad   DSMAC orientation field: 7x7 blur + Sobel + polar fused (bit-identical to cuDNN under the production
#                flags, peak GPU memory <= reference, 1.7x); with all three on, 10/10 real400 frames (centred_map)
#                give identical candidates, coarse 22.6 -> 13.0 s
#   render       DSMAC's map render on the GPU (OpenCV 4.10 remap reproduced bit for bit, 10.4x); with all four on,
#                inside team4389:mid2-scipy: 10/10 real400 + 30/30 rand42_test400 frames give identical candidates;
#                real400 10 frames: DSMAC 15.1 -> 3.1 s, candidates 15.5 -> 3.3 s
#   phasecong    rerank phase congruency after the inverse FFTs, fused (bit-identical M / m / A on 2759 real tiles, 2.0x);
#                30/30 real400 frames give the identical rerank (order, CFOG peaks, RIFT inliers, cosine), rerank
#                time -9 % (the CPU threads' CFOG / RIFT now bound it; RERANK_CFOG_GPU_SHARE 0.5-0.75 equal, 1.0 worse)
#   rerank_render GPU tile render inside rerank._tile (bit-identical 30/30 real400 frames on Orin, but ~20% slower
#                because per-tile GPU->CPU syncs contend with main-thread GPU PC/CFOG; kept False by default, toggleable)
# Other GPUs (x86 twin: no sm build shipped) load nothing and keep the Python path.
KERNELS = {"retrieval": True, "dsmac_peaks": True, "dsmac_grad": True, "render": True, "phasecong": True,
           "rerank_render": False}

# ---- reproducibility and ablations ----------------------------------------
SEED = 0                            # torch / numpy / OpenCV RANSAC; the pipeline has no other randomness
FINE_MATCHING = True                 # False: answer with the top retrieval tile (ablation)
REJECT = True                        # False: answer 'match' with the best candidate whatever its checks (ablation)


def _apply_overrides():
    """Optional overrides: code/overrides.json (frozen with the code) or SD_OVERRIDES (a JSON path).

    Used only to run ablation variants through the unchanged harness; the submission has no overrides file.
    A dotted key ("T_TIERS.t9.verify_min_pnp_inliers") sets one entry of a dict setting; the entry must exist.
    """
    import json

    g = globals()
    for path in (os.path.join(CODE_DIR, "overrides.json"), os.environ.get("SD_OVERRIDES", "")):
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
    return {k: v for k, v in globals().items() if k.isupper()}
