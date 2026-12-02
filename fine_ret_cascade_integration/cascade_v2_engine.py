#!/usr/bin/env python3
"""Unified T8 / T9 / T10 Fine Localization & Satellite-on-DEM Projection Engine.

Uses ONE single 49 MB Epipolar DISK + LightGlue (fp16) model instance in VRAM (0 MB extra weights),
real DISK feature caching (query 1x/stage, Stage-2a 0.65x crops, Pass-2 I_r across dual views),
datum-free WGS84 6-DoF Free-Z MAP-PnP, and zero altitude-conditioned thresholds.

Tier summary (all built on untouched OrigCoarse H_heldout + I_heldout):
  - T8  (Conservative / Unseen-Drone Safe / Fast):
      Soft IMU tilt guide (600), zero boresight/focal hardcodes, 1x 1.5x ff_clahe fallback (k=4),
      1.5x satellite-on-DEM projection + 12x12 spatial stratification, loose Stage-1 veto & very
      loose fallback verification bounds, no 0.65x/tail/4-quad/2.0x polish.
  - T9  (Balanced Generalizable High-Accuracy / Unseen-Drone Safe):
      Soft IMU tilt guide (600), zero boresight/focal hardcodes, 0.65x zoom-out + #17-20 tail,
      1.5x satellite-on-DEM projection + 2.0x polish on accepted locks, 12x12 stratification,
      loose Stage-1 veto & moderate fallback verification bounds, no 4-quad shifts.
  - T10 (Full Lab-V9 Max Accuracy w/ Pokhran Calibration & 4-Corner Shifted Search):
      Full frozen Lab-V9 specification (Pokhran self-supervised focal_scale=0.9758 & boresight
      (+0.525, -0.212), stiff tilt guide 1500/2000, 0.65x + tail + 4-corner 0.65x/1.5x,
      1.5x -> 2.0x satellite-on-DEM projection, tight Pokhran-calibrated verification gates).
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from pnp_pose import (
    DemSampler,
    PnPResult,
    R_BODY_FROM_CAM,
    body_to_ned,
    crop_px_to_local_ned,
    northup_match_to_undistorted_uv,
)
from render_compare_pnp import (
    bilinear_sample_3d,
    render_dem_perspective,
    solve_dem_map_pnp,
    wgs84_latlon_to_local,
    wgs84_local_to_latlon,
)
from thermal_preproc import restore_thermal_frame

EXPECTED_CKPT_REL = "coarse-retrieval-explore/fine_retrieval_exp/runs/lg_disk_epipolar_v1/ckpt_p100.pt"
EXPECTED_CKPT_SHA256 = "0cb435eac63a57427c7f31832bc067fe5573b8ace5058872bbad645a825f5d8d"


def resolve_verified_ckpt(repo_root: Path) -> Tuple[Path, str]:
    ckpt_p = repo_root / EXPECTED_CKPT_REL
    assert ckpt_p.exists(), f"Missing checkpoint: {ckpt_p}"
    h = hashlib.sha256()
    with ckpt_p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    sha = h.hexdigest()
    assert sha == EXPECTED_CKPT_SHA256, f"Checkpoint SHA-256 mismatch: {sha} != {EXPECTED_CKPT_SHA256}"
    return ckpt_p, sha


def geodesic_m(la1: float, lo1: float, la2: float, lo2: float) -> float:
    R = 6371008.8
    p1, p2 = math.radians(la1), math.radians(la2)
    dp, dl = math.radians(la2 - la1), math.radians(lo2 - lo1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * R * math.asin(min(1.0, math.sqrt(a)))


@dataclass(frozen=True)
class CascadeV2Config:
    name: str = "T8"

    # Unified crop geometry
    crop_margin: float = 0.10
    match_long_side: int = 1440

    # Stage 1 (primary fast path)
    s1_k: int = 16
    s1_thr: int = 80
    s1_b_inside_thr: int = 80
    s1_b_inside_min_ratio: float = 0.0  # 0.0 = Block B removed (rely on Block 8 veto); 2.0 = T10

    # Block C: Fast non-shifted 1.5x glow-removed fallback (T8 only)
    s2_up15_k: int = 0
    s2_up15_mode: str = "ff_clahe"
    s2_up15_scale: float = 1.5
    s2_up15_thr: int = 60
    s2_up15_ft: float = 0.05

    # Block 2: Stage 2a 0.65x zoom-out fallback reusing Stage-1 crops + cached crop DISK (T9, T10)
    s2a_enabled: bool = False
    s2a_k_ff: int = 10
    s2a_k_raw: int = 4
    s2a_scale: float = 0.65
    s2a_thr: int = 55

    # Block 3: Stage 2b deeper coarse ranks #17..#20 (T9, T10)
    s2b_enabled: bool = False
    s2b_k_tail_max: int = 16
    s2b_thr: int = 55

    # Block 4: Stage 2c & 2d 4-corner shifted crops (+-25% tile) (T10 only)
    s2c_enabled: bool = False
    s2c_k: int = 6
    s2c_shift_frac: float = 0.25
    s2c_thr: int = 65
    s2d_enabled: bool = False
    s2d_k: int = 7
    s2d_scale: float = 1.5
    s2d_shift_frac: float = 0.25
    s2d_thr: int = 55

    # Blocks 5, 6, 7: Satellite-on-DEM perspective projection + 2-step stratified Free-Z MAP-PnP
    rc_enabled: bool = True
    rc_up: float = 1.5
    rc_polish_up: float = 0.0  # 0.0 = Block 6 OFF (T8); 2.0 = Block 6 ON (T9, T10)
    rc_inv_st: float = 600.0
    rc_loss_f_scale: float = 1.0
    rc_strat_grid: int = 12
    rc_strat_cap: int = 12
    rc_max_alt_rel: float = 0.35
    rc_max_reproj_px: float = 2.0
    rc_min_inliers_refine: int = 40

    # Block 8: Stage-1 3D sanity veto (reuses 1.5x satellite-on-DEM projection at 0 ms extra)
    s1_veto_min_pnp_inliers: int = 80
    s1_veto_max_reproj_px: float = 2.0
    s1_veto_alt_abs_tol_m: float = 40.0
    s1_veto_alt_rel_tol: float = 0.20

    # Block 9: Fallback 3D verification gate
    verify_min_pnp_inliers: int = 100
    verify_max_reproj_px: float = 2.0
    verify_max_pol_px: float = 2.2
    verify_min_grid_occ: float = 0.3125
    verify_alt_abs_tol_m: float = 50.0
    verify_alt_rel_tol: float = 0.25
    verify_max_rot_deg: float = 10.0

    # Blocks A, 10, 11: Tilt prior & optional drone-specific calibration
    boresight_pitch_deg: float = 0.0
    boresight_roll_deg: float = 0.0
    focal_scale: float = 1.0
    takeoff_dem_m: Optional[float] = None
    p1_inv_st: float = 600.0


def config_t8() -> CascadeV2Config:
    """T8: Conservative, zero-drone-assumption, fast fine localization (fine worst-case <= 9.5 s)."""
    return CascadeV2Config(
        name="T8",
        s1_b_inside_min_ratio=0.0,
        s2_up15_k=4,
        s2_up15_mode="ff_clahe",
        s2_up15_scale=1.5,
        s2_up15_thr=60,
        s2_up15_ft=0.05,
        s2a_enabled=False,
        s2b_enabled=False,
        s2b_k_tail_max=16,
        s2c_enabled=False,
        s2d_enabled=False,
        rc_enabled=True,
        rc_up=1.5,
        rc_polish_up=0.0,
        rc_inv_st=600.0,
        p1_inv_st=600.0,
        rc_strat_grid=12,
        rc_strat_cap=12,
        rc_max_reproj_px=2.2,
        s1_veto_min_pnp_inliers=80,
        s1_veto_max_reproj_px=2.0,
        s1_veto_alt_abs_tol_m=40.0,
        s1_veto_alt_rel_tol=0.20,
        verify_min_pnp_inliers=100,
        verify_max_reproj_px=2.0,
        verify_max_pol_px=2.2,
        verify_min_grid_occ=0.3125,  # 5/16
        verify_alt_abs_tol_m=50.0,
        verify_alt_rel_tol=0.25,
        verify_max_rot_deg=10.0,
        boresight_pitch_deg=0.0,
        boresight_roll_deg=0.0,
        focal_scale=1.0,
        takeoff_dem_m=None,
    )


def config_t9() -> CascadeV2Config:
    """T9: Balanced generalizable high-accuracy tier (zero drone mount/zoom hardcodes, <= 11.5 s)."""
    return CascadeV2Config(
        name="T9",
        s1_b_inside_min_ratio=0.0,
        s2_up15_k=0,
        s2a_enabled=True,
        s2a_k_ff=10,
        s2a_k_raw=4,
        s2a_scale=0.65,
        s2a_thr=55,
        s2b_enabled=True,
        s2b_k_tail_max=20,
        s2b_thr=55,
        s2c_enabled=False,
        s2d_enabled=False,
        rc_enabled=True,
        rc_up=1.5,
        rc_polish_up=2.0,
        rc_inv_st=600.0,
        p1_inv_st=600.0,
        rc_strat_grid=12,
        rc_strat_cap=12,
        rc_max_reproj_px=1.9,
        s1_veto_min_pnp_inliers=80,
        s1_veto_max_reproj_px=2.0,
        s1_veto_alt_abs_tol_m=40.0,
        s1_veto_alt_rel_tol=0.20,
        verify_min_pnp_inliers=170,
        verify_max_reproj_px=1.52,
        verify_max_pol_px=1.65,
        verify_min_grid_occ=0.375,  # 6/16
        verify_alt_abs_tol_m=35.0,
        verify_alt_rel_tol=0.15,
        verify_max_rot_deg=7.0,
        boresight_pitch_deg=0.0,
        boresight_roll_deg=0.0,
        focal_scale=1.0,
        takeoff_dem_m=None,
    )


def config_t10(
    boresight_pitch_deg: float = 0.525,
    boresight_roll_deg: float = -0.212,
    focal_scale: float = 0.9758,
) -> CascadeV2Config:
    """T10: Exact full Lab-V9 max-accuracy configuration (incl. Pokhran calib & 4-corner shifted search)."""
    return CascadeV2Config(
        name="T10",
        s1_b_inside_min_ratio=2.0,
        s2_up15_k=0,
        s2a_enabled=True,
        s2a_k_ff=10,
        s2a_k_raw=4,
        s2a_scale=0.65,
        s2a_thr=55,
        s2b_enabled=True,
        s2b_k_tail_max=20,
        s2b_thr=55,
        s2c_enabled=True,
        s2c_k=6,
        s2c_shift_frac=0.25,
        s2c_thr=65,
        s2d_enabled=True,
        s2d_k=7,
        s2d_scale=1.5,
        s2d_shift_frac=0.25,
        s2d_thr=55,
        rc_enabled=True,
        rc_up=1.5,
        rc_polish_up=2.0,
        rc_inv_st=2000.0,
        p1_inv_st=1500.0,
        rc_strat_grid=12,
        rc_strat_cap=12,
        rc_max_reproj_px=1.8,
        s1_veto_min_pnp_inliers=120,
        s1_veto_max_reproj_px=1.65,
        s1_veto_alt_abs_tol_m=25.0,
        s1_veto_alt_rel_tol=0.10,
        verify_min_pnp_inliers=200,
        verify_max_reproj_px=1.48,
        verify_max_pol_px=1.60,
        verify_min_grid_occ=0.4375,  # 7/16
        verify_alt_abs_tol_m=25.0,
        verify_alt_rel_tol=0.10,
        verify_max_rot_deg=4.5,
        boresight_pitch_deg=boresight_pitch_deg,
        boresight_roll_deg=boresight_roll_deg,
        focal_scale=focal_scale,
        takeoff_dem_m=None,
    )


def extract_disk_features(
    matcher: Any, img: np.ndarray, mask: np.ndarray, subpixel: bool = False
) -> Optional[Dict[str, Any]]:
    """Extract DISK keypoints/descriptors using ONE single 49 MB model instance, toggling subpixel cleanly."""
    ext = matcher.inner.ext
    old_sp = bool(ext.subpixel)
    ext.subpixel = bool(subpixel)
    try:
        return ext.extract(img, mask)
    except ValueError:
        return None
    finally:
        ext.subpixel = old_sp


def match_preextracted_disk(
    matcher: Any, q_feat: Dict[str, Any], s_feat: Dict[str, Any], filter_threshold: float = 0.10
) -> Dict[str, Any]:
    """Run LightGlue directly on pre-extracted DISK feature dicts (zero redundant CNN extraction)."""
    inner = matcher.inner
    torch = inner._torch
    old_ft = float(inner.lg.conf.filter_threshold)
    inner.lg.conf.filter_threshold = float(filter_threshold)
    try:
        with torch.inference_mode(), inner._amp():
            r = inner.lg({"image0": q_feat, "image1": s_feat})
        mt = r["matches"][0]
        p0 = q_feat["keypoints"][0][mt[:, 0]].cpu().numpy().astype(np.float64)
        p1 = s_feat["keypoints"][0][mt[:, 1]].cpu().numpy().astype(np.float64)
        scores = r["scores"][0].cpu().numpy().astype(np.float32)
        return {"p0": p0, "p1": p1, "scores": scores}
    finally:
        inner.lg.conf.filter_threshold = old_ft


def prepare_undistorted_modes(
    vquery: Any, meta: Dict[str, Any], image_path: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Load raw 16-bit thermal once, undistort once, and return altitude-agnostic restoration views."""
    raw = vquery.read_frame(image_path)
    h, w = raw.shape
    K = np.array([
        [vquery.fnum(meta, "cam_fx"), 0.0, vquery.fnum(meta, "cam_cx")],
        [0.0, vquery.fnum(meta, "cam_fy"), vquery.fnum(meta, "cam_cy")],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    dist = np.array([vquery.fnum(meta, k) for k in ("cam_k1", "cam_k2", "cam_p1", "cam_p2", "cam_k3")], dtype=np.float64)
    mx, my, valid = vquery._undistort_maps(tuple(K.ravel()), tuple(dist), w, h)
    und = cv2.remap(raw, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    if not np.any(valid):
        z = np.zeros_like(und, dtype=np.float32)
        return K, valid, und, {"raw": z, "ff_clahe": z.copy(), "ff_dde": z.copy()}

    return K, valid, und, {
        "raw": restore_thermal_frame(und, valid, mode="raw"),
        "ff_clahe": restore_thermal_frame(und, valid, mode="flatfield_clahe"),
        "ff_dde": restore_thermal_frame(und, valid, mode="flatfield_dde"),
    }


def _grid_occupancy_4x4(uv: np.ndarray, w: int, h: int) -> float:
    if len(uv) == 0:
        return 0.0
    gx = np.clip((uv[:, 0] / max(1.0, float(w)) * 4.0).astype(np.int32), 0, 3)
    gy = np.clip((uv[:, 1] / max(1.0, float(h)) * 4.0).astype(np.int32), 0, 3)
    return float(len(np.unique(gy * 4 + gx))) / 16.0


def run_pass2_dual_render_compare(
    matcher_obj: Any,
    maps: Any,
    dem: DemSampler,
    q_views: Sequence[np.ndarray],
    q_valid: np.ndarray,
    K: np.ndarray,
    yaw_i: float,
    pitch_i: float,
    roll_i: float,
    alt_i: float,
    init_lat: float,
    init_lon: float,
    init_R_cam2ned: np.ndarray,
    init_z_cam_asl: float,
    cfg: CascadeV2Config,
    up_override: Optional[float] = None,
    return_both_unstrat_and_strat: bool = False,
    filter_threshold: float = 0.10,
) -> Tuple[Optional[PnPResult], Optional[PnPResult], float, float]:
    """Satellite-on-DEM perspective projection + dual-view cached DISK matching + stratified MAP-PnP."""
    h_s, w_s = q_valid.shape
    K_cal = np.array(K, dtype=np.float64).copy()
    K_cal[0, 0] *= float(cfg.focal_scale)
    K_cal[1, 1] *= float(cfg.focal_scale)

    z_cam_ground = float(dem.sample(init_lat, init_lon))
    agl_est = max(40.0, float(init_z_cam_asl) - z_cam_ground) if math.isfinite(init_z_cam_asl) else max(40.0, float(alt_i))
    z_cam_asl_use = z_cam_ground + agl_est

    d_ax = init_R_cam2ned[:, 2]
    lam_ax = agl_est / max(float(d_ax[2]), 0.3)
    lat_fp, lon_fp = wgs84_local_to_latlon(float(lam_ax * d_ax[1]), float(lam_ax * d_ax[0]), init_lat, init_lon)
    z_fp = float(dem.sample(lat_fp, lon_fp))
    agl_expected_m = (
        max(20.0, float(alt_i) + float(cfg.takeoff_dem_m) - z_fp)
        if cfg.takeoff_dem_m is not None
        else max(20.0, float(alt_i))
    )
    e_c, n_c = wgs84_latlon_to_local(init_lat, init_lon, lat_fp, lon_fp)
    C_fp = np.array([n_c, e_c, -(z_cam_asl_use - z_fp)], dtype=np.float64)

    up = float(cfg.rc_up if up_override is None else up_override)
    fov_m = 3.0 * agl_est * math.hypot(w_s * 0.5, h_s * 0.5) / float(K_cal[0, 0])
    g_nat = max(0.30, agl_est / max(float(K_cal[0, 0]), 200.0) / max(1.0, up * 0.85), fov_m / 1800.0)
    cpx = int(min(1800, max(512, round(fov_m / g_nat))))
    sat_c, sat_v = maps.render(float(lat_fp), float(lon_fp), float(g_nat), cpx, cpx)
    if sat_c is None or sat_v.mean() < 0.2:
        return None, None, 0.0, agl_expected_m

    I_r, M_r, P_ned = render_dem_perspective(
        sat_c, sat_v, g_nat, lat_fp, lon_fp, K_cal, w_s, h_s, init_R_cam2ned, C_fp, dem, z_fp, up=up, n_iters=5
    )
    W_r, H_r = I_r.shape[1], I_r.shape[0]
    if abs(up - 1.0) > 1e-3:
        interp = cv2.INTER_AREA if up < 1.0 else cv2.INTER_LINEAR
        qm_up = cv2.resize(q_valid.astype(np.uint8), (W_r, H_r), interpolation=cv2.INTER_NEAREST) > 0
    else:
        interp = None
        qm_up = q_valid

    s_feat = extract_disk_features(matcher_obj, I_r, M_r, subpixel=True)
    if s_feat is None:
        return None, None, 0.0, agl_expected_m

    uv_parts: List[np.ndarray] = []
    obj_parts: List[np.ndarray] = []
    sc_parts: List[np.ndarray] = []
    for q_im in q_views:
        q_up = cv2.resize(q_im, (W_r, H_r), interpolation=interp) if interp is not None else q_im
        q_feat = extract_disk_features(matcher_obj, q_up, qm_up, subpixel=True)
        if q_feat is None:
            continue
        mm = match_preextracted_disk(matcher_obj, q_feat, s_feat, filter_threshold=filter_threshold)
        p0, p1, sc = mm["p0"], mm["p1"], mm["scores"]
        if len(p0) < 10:
            continue
        x1i = np.clip(np.rint(p1[:, 0]).astype(int), 0, W_r - 1)
        y1i = np.clip(np.rint(p1[:, 1]).astype(int), 0, H_r - 1)
        x0i = np.clip(np.rint(p0[:, 0]).astype(int), 0, W_r - 1)
        y0i = np.clip(np.rint(p0[:, 1]).astype(int), 0, H_r - 1)
        good = M_r[y1i, x1i] & qm_up[y0i, x0i]
        if int(good.sum()) < 10:
            continue
        uv_parts.append((p0[good] + 0.5) / up - 0.5)
        obj_parts.append(bilinear_sample_3d(P_ned, p1[good]))
        sc_parts.append(sc[good])

    if not uv_parts:
        return None, None, 0.0, agl_expected_m

    uv_rc = np.vstack(uv_parts)
    obj_rc = np.vstack(obj_parts)
    sc_rc = np.concatenate(sc_parts)
    if len(uv_rc) < 15:
        return None, None, 0.0, agl_expected_m

    ransac_px = 2.0 if up >= 0.9 else 2.5

    def _fit(obj_a: np.ndarray, uv_a: np.ndarray, *, det_two_step: bool = False, sc_a: Optional[np.ndarray] = None) -> Tuple[PnPResult, np.ndarray]:
        return solve_dem_map_pnp(
            obj_a, uv_a, K_cal, lat_fp, lon_fp, z_fp,
            init_lat, init_lon, yaw_i, pitch_i, roll_i, alt_i,
            takeoff_dem_m=cfg.takeoff_dem_m,
            boresight_pitch_deg=cfg.boresight_pitch_deg,
            boresight_roll_deg=cfg.boresight_roll_deg,
            inv_sigma_tilt_px_per_rad=cfg.rc_inv_st,
            ransac_reproj_px=ransac_px,
            loss_f_scale=cfg.rc_loss_f_scale,
            max_alt_rel_diff=cfg.rc_max_alt_rel,
            init_R_cam2ned=init_R_cam2ned,
            init_C_ned=C_fp,
            two_step_det=det_two_step,
            two_step_inl_px=2.5,
            strat_scores=sc_a,
            strat_w=w_s,
            strat_h=h_s,
            strat_grid=cfg.rc_strat_grid if det_two_step else 0,
            strat_cap=cfg.rc_strat_cap if det_two_step else 0,
            return_inliers_uv=True,
        )

    p_strat, uv_in_strat = _fit(obj_rc, uv_rc, det_two_step=True, sc_a=sc_rc)

    if return_both_unstrat_and_strat:
        p_unstrat, uv_in_ver = _fit(obj_rc, uv_rc, det_two_step=False)
        inlier_occ = _grid_occupancy_4x4(uv_in_ver, w_s, h_s)
        return p_unstrat, p_strat, inlier_occ, agl_expected_m
    inlier_occ = _grid_occupancy_4x4(uv_in_strat, w_s, h_s)
    return p_strat, p_strat, inlier_occ, agl_expected_m


def prepare_northup_query(
    FM: Any,
    G: Any,
    S: Any,
    q_northup: Dict[str, Any],
    tile_m: float,
    upsample: float,
    margin: float = 0.10,
    long_side: int = 1440,
) -> Dict[str, Any]:
    orig_m, orig_up, orig_ls = S.CROP_MARGIN_TILES, S.MATCH_UPSAMPLE, S.MATCH_LONG_SIDE
    S.CROP_MARGIN_TILES = float(margin)
    S.MATCH_UPSAMPLE = float(upsample)
    S.MATCH_LONG_SIDE = int(long_side)
    try:
        geo_d = G.match_geometry(q_northup["info"], tile_m / FM.TILE_PX)
        qimg, qmask = G.resize_query(q_northup["image"], q_northup["valid"], geo_d["rw"], geo_d["rh"])
        return {"geo_d": geo_d, "qimg": qimg, "qmask": qmask}
    finally:
        S.CROP_MARGIN_TILES, S.MATCH_UPSAMPLE, S.MATCH_LONG_SIDE = orig_m, orig_up, orig_ls


def solve_northup_candidate(
    matcher: Any,
    maps: Any,
    FM: Any,
    G: Any,
    S: Any,
    q_northup: Dict[str, Any],
    tile_m: float,
    lat_c: float,
    lon_c: float,
    lat_sc: float,
    lon_sc: float,
    upsample: float,
    margin: float = 0.10,
    long_side: int = 1440,
    q_prepared: Optional[Dict[str, Any]] = None,
    crop_override: Optional[Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = None,
    q_feat: Optional[Dict[str, Any]] = None,
    s_feat: Optional[Dict[str, Any]] = None,
    filter_threshold: float = 0.10,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]]]:
    orig_m, orig_up, orig_ls = S.CROP_MARGIN_TILES, S.MATCH_UPSAMPLE, S.MATCH_LONG_SIDE
    S.CROP_MARGIN_TILES = float(margin)
    S.MATCH_UPSAMPLE = float(upsample)
    S.MATCH_LONG_SIDE = int(long_side)
    try:
        if q_prepared is None:
            geo_d = G.match_geometry(q_northup["info"], tile_m / FM.TILE_PX)
            qimg, qmask = G.resize_query(q_northup["image"], q_northup["valid"], geo_d["rw"], geo_d["rh"])
            q_prepared = {"geo_d": geo_d, "qimg": qimg, "qmask": qmask}
        geo_d, qmask = q_prepared["geo_d"], q_prepared["qmask"]
        if q_feat is None:
            q_feat = extract_disk_features(matcher, q_prepared["qimg"], qmask, subpixel=False)
        if q_feat is None:
            return {"inliers": 0, "fail": -3, "est_lat": float("nan"), "est_lon": float("nan")}, {}, geo_d, s_feat

        if crop_override is not None:
            cimg, cmask = crop_override
        else:
            cimg, cmask = maps.render(float(lat_c), float(lon_c), geo_d["g_m"], geo_d["wc"], geo_d["hc"])
        if cimg is None or cmask is None or cmask.mean() < S.MIN_CROP_VALID:
            return {"inliers": 0, "fail": -2, "est_lat": float("nan"), "est_lon": float("nan")}, {}, geo_d, s_feat

        if s_feat is None:
            s_feat = extract_disk_features(matcher, cimg, cmask, subpixel=False)
        if s_feat is None:
            return {"inliers": 0, "fail": -2, "est_lat": float("nan"), "est_lon": float("nan")}, {}, geo_d, None

        mm = match_preextracted_disk(matcher, q_feat, s_feat, filter_threshold=filter_threshold)
        detail: Dict[str, Any] = {}
        res, _ = FM.evaluate_pair(
            mm["p0"], mm["p1"], qmask, cmask,
            geo_d["quav"], geo_d["g_m"], geo_d["wc"], geo_d["hc"],
            lat_c, lon_c, lat_sc, lon_sc, 20, detail=detail,
        )
        return res, detail, geo_d, s_feat
    finally:
        S.CROP_MARGIN_TILES, S.MATCH_UPSAMPLE, S.MATCH_LONG_SIDE = orig_m, orig_up, orig_ls


def solve_pass1_from_northup(
    res: Dict[str, Any],
    detail: Dict[str, Any],
    geo_d: Dict[str, Any],
    q_info: Dict[str, Any],
    K: np.ndarray,
    lat_c: float,
    lon_c: float,
    yaw_i: float,
    pitch_i: float,
    roll_i: float,
    alt_i: float,
    dem: DemSampler,
    cfg: CascadeV2Config,
) -> Tuple[PnPResult, np.ndarray, float]:
    R_nom = body_to_ned(yaw_i, pitch_i, roll_i) @ R_BODY_FROM_CAM
    inl = detail.get("inl", np.zeros(0, dtype=bool))
    p0_in = detail["p0"][inl] if len(inl) else np.zeros((0, 2))
    p1_in = detail["p1"][inl] if len(inl) else np.zeros((0, 2))
    uv = northup_match_to_undistorted_uv(p0_in, q_info, geo_d["rw"], geo_d["rh"], K, R_nom, alt_i)
    obj, zref = crop_px_to_local_ned(p1_in, geo_d["g_m"], geo_d["wc"], geo_d["hc"], lat_c, lon_c, dem=dem)
    K_cal = np.array(K, dtype=np.float64).copy()
    K_cal[0, 0] *= float(cfg.focal_scale)
    K_cal[1, 1] *= float(cfg.focal_scale)
    pnp = solve_dem_map_pnp(
        obj, uv, K_cal, lat_c, lon_c, zref,
        float(res["est_lat"]), float(res["est_lon"]),
        yaw_i, pitch_i, roll_i, alt_i,
        takeoff_dem_m=cfg.takeoff_dem_m,
        boresight_pitch_deg=cfg.boresight_pitch_deg,
        boresight_roll_deg=cfg.boresight_roll_deg,
        inv_sigma_tilt_px_per_rad=cfg.p1_inv_st,
        max_alt_rel_diff=cfg.rc_max_alt_rel,
    )
    if pnp.used_pnp:
        R_init = body_to_ned(pnp.yaw_pnp_deg, pnp.pitch_pnp_deg, pnp.roll_pnp_deg) @ R_BODY_FROM_CAM
        z_cam_asl = float(pnp.z_cam_asl_m)
    else:
        R_init = body_to_ned(yaw_i, pitch_i + cfg.boresight_pitch_deg, roll_i + cfg.boresight_roll_deg) @ R_BODY_FROM_CAM
        z_cam_asl = (float(cfg.takeoff_dem_m) if cfg.takeoff_dem_m is not None else float(zref)) + float(alt_i)
    return pnp, R_init, z_cam_asl


def calibrated_orin_nx_15w_s(ops: Dict[str, float]) -> float:
    """Conservative Jetson Orin NX 15W FINE-STAGE latency (s), anchored verbatim to common.py."""
    ms = (
        75.0 * ops["qprep"]
        + 145.0 * ops["render_std"]
        + 145.0 * ops["render_quad_area"]
        + 65.0 * ops["feat_065"]
        + 131.0 * ops["feat_10"]
        + 161.0 * ops["feat_15"]
        + 70.0 * ops["lg_065"]
        + 93.0 * ops["lg_10"]
        + 93.0 * ops["lg_15"]
        + 700.0 * ops["rc_dual"]
        + 800.0 * ops.get("rc_dual_up20", 0)
    )
    return ms / 1000.0


def coarse_orin_nx_15w_s(alt_m: float, n_pool: int = 128, use_dsmac: bool = True) -> float:
    """Measured-anchor Jetson Orin NX 15W COARSE-STAGE latency (s) from fusion_sweep/JETSON_RESULTS.md."""
    front_s = 0.10
    rerank_s = 0.0283 * float(max(0, n_pool))
    if not use_dsmac:
        return front_s + rerank_s
    if alt_m < 150.0:
        dsmac_s = 5.9 + 0.65 + 0.35
    elif alt_m < 300.0:
        dsmac_s = 6.1 + 0.97 + 0.35
    elif alt_m < 500.0:
        dsmac_s = 7.3 + 1.04 + 0.35
    elif alt_m < 800.0:
        dsmac_s = 1.9 + 0.28 + 0.15
    elif alt_m < 1200.0:
        dsmac_s = 0.9 + 0.11 + 0.12
    else:
        dsmac_s = 0.5 + 0.10 + 0.12
    return front_s + dsmac_s + rerank_s


class CascadeV2Runner:
    """Unified T8/T9/T10 cascade runner sharing ONE 49 MB model instance and honest per-run op counters."""

    def __init__(self, matcher: Any, maps: Any, dem: DemSampler, mods: Dict[str, Any], G: Any, S: Any):
        self.m = matcher
        self.maps = maps
        self.dem = dem
        self.FM = mods["FM"]
        self.vquery = mods["vquery"]
        self.G = G
        self.S = S

    def run_on_list(
        self,
        ctx: Dict[str, Any],
        cands_latlon: List[Tuple[float, float]],
        cfg: CascadeV2Config,
        fcache: Dict[str, Any],
    ) -> Dict[str, Any]:
        meta = ctx["meta"]
        yaw_i = self.vquery.fnum(meta, "yaw")
        pitch_i = self.vquery.fnum(meta, "pitch")
        roll_i = self.vquery.fnum(meta, "roll")
        alt_i = self.vquery.fnum(meta, "alt")
        tile_m = float(ctx["tile_m"])
        lat_sc, lon_sc = float(ctx["lat_sc"]), float(ctx["lon_sc"])

        if "K" not in fcache:
            K, q_val, _, modes = prepare_undistorted_modes(self.vquery, meta, ctx["image_path"])
            R_m = self.vquery.body_to_ned(yaw_i, pitch_i, roll_i) @ self.vquery.R_BODY_FROM_CAM
            fcache["K"] = K
            fcache["q_val"] = q_val
            fcache["modes"] = modes
            fcache["R_m"] = R_m
            fcache["nu"] = {}
            fcache["qprep"] = {}
            fcache["qfeat"] = {}
            fcache["cand_memo"] = {}
            fcache["s1_crops"] = {}
            fcache["s2a_sfeat"] = {}
            fcache["quad_patches"] = {}
        K, q_val, modes, R_m = fcache["K"], fcache["q_val"], fcache["modes"], fcache["R_m"]

        def _get_nu(mode_k: str) -> Dict[str, Any]:
            if mode_k not in fcache["nu"]:
                img, mask, info = self.vquery.north_up(modes[mode_k], q_val, K, R_m, alt_i)
                fcache["nu"][mode_k] = {"image": img, "valid": mask, "info": info}
            return fcache["nu"][mode_k]

        ops: Dict[str, float] = {
            "qprep": 0, "render_std": 0, "render_quad_area": 0.0,
            "feat_065": 0, "feat_10": 0, "feat_15": 0,
            "lg_065": 0, "lg_10": 0, "lg_15": 0,
            "rc_dual": 0, "rc_dual_up20": 0,
        }
        run_qprep_done = set()
        run_065_feated = set()
        run_quad_rendered = set()
        t0 = time.perf_counter()

        def _ensure_qprep(mode_k: str, up: float) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
            qk = (mode_k, up, cfg.match_long_side)
            if qk not in fcache["qprep"]:
                fcache["qprep"][qk] = prepare_northup_query(
                    self.FM, self.G, self.S, _get_nu(mode_k), tile_m, up,
                    margin=cfg.crop_margin, long_side=cfg.match_long_side,
                )
            qp = fcache["qprep"][qk]
            if qk not in fcache["qfeat"]:
                fcache["qfeat"][qk] = extract_disk_features(self.m, qp["qimg"], qp["qmask"], subpixel=False)
            if qk not in run_qprep_done:
                run_qprep_done.add(qk)
                ops["qprep"] += 1
            return qp, fcache["qfeat"][qk]

        def _get_geo(up: float) -> Dict[str, Any]:
            gk = ("geo", up, cfg.match_long_side)
            if gk not in fcache["qprep"]:
                fcache["qprep"][gk] = prepare_northup_query(
                    self.FM, self.G, self.S, _get_nu("raw"), tile_m, up,
                    margin=cfg.crop_margin, long_side=cfg.match_long_side,
                )["geo_d"]
            return fcache["qprep"][gk]

        def _get_quad_slices(la: float, lo: float, up: float, sh_frac: float) -> List[Tuple[float, float, Optional[np.ndarray], Optional[np.ndarray]]]:
            gd_hi = _get_geo(cfg.s2d_scale)
            ck_q = (round(la, 7), round(lo, 7), round(sh_frac, 3))
            if ck_q not in fcache["quad_patches"]:
                g_hi, wc_hi, hc_hi = gd_hi["g_m"], gd_hi["wc"], gd_hi["hc"]
                sh_px = int(round(sh_frac * tile_m / g_hi))
                W_big, H_big = wc_hi + 2 * sh_px, hc_hi + 2 * sh_px
                bimg, bmask = self.maps.render(float(la), float(lo), g_hi, W_big, H_big)
                area_ratio = max(1.0, float(W_big * H_big) / (960.0 * 900.0))
                fcache["quad_patches"][ck_q] = (bimg, bmask, sh_px, wc_hi, hc_hi, g_hi, area_ratio)
            bimg, bmask, sh_px, wc_hi, hc_hi, g_hi, area_ratio = fcache["quad_patches"][ck_q]
            if ck_q not in run_quad_rendered:
                run_quad_rendered.add(ck_q)
                ops["render_quad_area"] += area_ratio
            gd_t = _get_geo(up)
            wc_t, hc_t = gd_t["wc"], gd_t["hc"]
            out_slices = []
            for de_s, dn_s in [(sh_px, sh_px), (sh_px, -sh_px), (-sh_px, sh_px), (-sh_px, -sh_px)]:
                la_s, lo_s = wgs84_local_to_latlon(de_s * g_hi, dn_s * g_hi, la, lo)
                if bimg is None:
                    out_slices.append((la_s, lo_s, None, None))
                    continue
                x0 = sh_px + de_s
                y0 = sh_px - dn_s
                sl_i = bimg[y0 : y0 + hc_hi, x0 : x0 + wc_hi]
                sl_m = bmask[y0 : y0 + hc_hi, x0 : x0 + wc_hi]
                if (wc_t, hc_t) != (wc_hi, hc_hi):
                    interp = cv2.INTER_AREA if wc_t < wc_hi else cv2.INTER_LINEAR
                    sl_i = cv2.resize(sl_i, (wc_t, hc_t), interpolation=interp)
                    sl_m = cv2.resize(sl_m.astype(np.uint8), (wc_t, hc_t), interpolation=cv2.INTER_NEAREST) > 0
                out_slices.append((la_s, lo_s, sl_i, sl_m))
            return out_slices

        def _match_nu(
            crop_tag: str,
            mode_k: str,
            up: float,
            la: float,
            lo: float,
            ft: float,
            crop_override: Optional[Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = None,
            is_fresh_render: bool = True,
            reuse_sfeat_key: Optional[Any] = None,
        ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
            qp, q_feat = _ensure_qprep(mode_k, up)
            if is_fresh_render:
                ops["render_std"] += 1
            if up <= 0.75:
                if reuse_sfeat_key is None or reuse_sfeat_key not in run_065_feated:
                    ops["feat_065"] += 1
                    if reuse_sfeat_key is not None:
                        run_065_feated.add(reuse_sfeat_key)
                ops["lg_065"] += 1
            elif up <= 1.15:
                ops["feat_10"] += 1
                ops["lg_10"] += 1
            else:
                ops["feat_15"] += 1
                ops["lg_15"] += 1

            mk = (crop_tag, mode_k, up, ft, cfg.match_long_side, round(la, 7), round(lo, 7))
            if mk in fcache["cand_memo"]:
                return fcache["cand_memo"][mk]

            cached_sf = fcache["s2a_sfeat"].get(reuse_sfeat_key) if reuse_sfeat_key is not None else None
            res, detail, geo_d, sf_out = solve_northup_candidate(
                self.m, self.maps, self.FM, self.G, self.S,
                _get_nu(mode_k), tile_m, la, lo, lat_sc, lon_sc,
                upsample=up, margin=cfg.crop_margin, long_side=cfg.match_long_side,
                q_prepared=qp, crop_override=crop_override,
                q_feat=q_feat, s_feat=cached_sf, filter_threshold=ft,
            )
            if reuse_sfeat_key is not None and cached_sf is None and sf_out is not None:
                fcache["s2a_sfeat"][reuse_sfeat_key] = sf_out
            fcache["cand_memo"][mk] = (res, detail, geo_d)
            return res, detail, geo_d

        def _verify_and_refine(
            stage_name: str,
            cand_idx: int,
            p1: Any,
            R_init: np.ndarray,
            z_cam_asl: float,
            require_double_lock: bool,
            verify_mode: str = "raw",
        ) -> Optional[Dict[str, Any]]:
            if require_double_lock:
                alt_tol_m = cfg.verify_alt_abs_tol_m + cfg.verify_alt_rel_tol * float(alt_i)
                if calibrated_orin_nx_15w_s(ops) > 23.1:
                    return None
                q_views_15 = [modes[verify_mode], modes["ff_dde"]] if verify_mode not in ("raw", "ff_dde") else [modes["raw"], modes["ff_dde"]]
                q_views_10 = [modes["raw"], modes["ff_dde"]]
                p_ver, p_pol, ok_dl = None, None, False
                up_used, views_used = cfg.rc_up, q_views_15
                allow_up10 = stage_name in ("stage2a_ff065", "stage2a_raw065", "stage2c_quad_ff065")
                trials = [(cfg.rc_up, q_views_15)] + ([(1.0, q_views_10)] if allow_up10 else [])
                for ti, (try_up, try_views) in enumerate(trials):
                    if ti > 0 and calibrated_orin_nx_15w_s(ops) > 22.4:
                        break
                    if calibrated_orin_nx_15w_s(ops) > 23.1:
                        break
                    ops["rc_dual"] += 1
                    pv_i, pp_i, occ_i, agl_exp_i = run_pass2_dual_render_compare(
                        self.m, self.maps, self.dem, try_views, q_val, K,
                        yaw_i, pitch_i, roll_i, alt_i,
                        p1.est_lat, p1.est_lon, R_init, z_cam_asl, cfg,
                        up_override=try_up, return_both_unstrat_and_strat=True,
                        filter_threshold=0.05,
                    )
                    pol_px_ok = bool(pp_i is not None and pp_i.used_pnp and pp_i.reproj_med_px <= cfg.verify_max_pol_px)
                    if (
                        pv_i is not None and pv_i.used_pnp
                        and pv_i.n_pnp_inliers >= cfg.verify_min_pnp_inliers
                        and pv_i.reproj_med_px <= cfg.verify_max_reproj_px
                        and pol_px_ok
                        and occ_i >= cfg.verify_min_grid_occ
                        and abs(pv_i.cam_agl_m - agl_exp_i) <= alt_tol_m
                        and pv_i.rot_diff_deg <= cfg.verify_max_rot_deg
                    ):
                        p_ver, p_pol, ok_dl = pv_i, pp_i, True
                        up_used, views_used = try_up, try_views
                        break
                if not ok_dl:
                    return None
                p_use = p_pol if (p_pol is not None and p_pol.used_pnp and p_pol.n_pnp_inliers >= 40 and p_pol.reproj_med_px <= cfg.rc_max_reproj_px) else p_ver
                R_clean = body_to_ned(yaw_i, pitch_i + cfg.boresight_pitch_deg, roll_i + cfg.boresight_roll_deg) @ R_BODY_FROM_CAM
                polish_passes: List[Tuple[float, List[np.ndarray], bool]] = [(up_used, views_used, True)]
                if cfg.rc_polish_up > 0.0:
                    polish_passes.append((cfg.rc_polish_up, [modes["raw"], modes["ff_dde"]], False))
                for p_up, p_views, check_inl_frac in polish_passes:
                    budget_lim = 23.1 if p_up <= cfg.rc_up + 1e-3 else 23.0
                    if calibrated_orin_nx_15w_s(ops) > budget_lim:
                        break
                    if p_up <= cfg.rc_up + 1e-3:
                        ops["rc_dual"] += 1
                    else:
                        ops["rc_dual_up20"] += 1
                    z_clean = (float(cfg.takeoff_dem_m) if cfg.takeoff_dem_m is not None else float(self.dem.sample(p_use.est_lat, p_use.est_lon))) + float(alt_i)
                    _, p_clean, _, agl_exp_b = run_pass2_dual_render_compare(
                        self.m, self.maps, self.dem, p_views, q_val, K,
                        yaw_i, pitch_i, roll_i, alt_i,
                        p_use.est_lat, p_use.est_lon, R_clean, z_clean, cfg,
                        up_override=p_up, return_both_unstrat_and_strat=False,
                        filter_threshold=0.10,
                    )
                    if p_clean is not None and p_clean.used_pnp:
                        shift_b_m = geodesic_m(p_clean.est_lat, p_clean.est_lon, p_use.est_lat, p_use.est_lon)
                        max_shift_b_m = 15.0 + 0.05 * float(alt_i)
                        min_inl_b = max(60, int(0.5 * p_ver.n_pnp_inliers)) if check_inl_frac else 60
                        max_px_b = min(cfg.rc_max_reproj_px, p_use.reproj_med_px + 0.10) if check_inl_frac else cfg.rc_max_reproj_px
                        if (
                            p_clean.n_pnp_inliers >= min_inl_b
                            and p_clean.reproj_med_px <= max_px_b
                            and abs(p_clean.cam_agl_m - agl_exp_b) <= alt_tol_m
                            and p_clean.rot_diff_deg <= cfg.verify_max_rot_deg
                            and shift_b_m <= max_shift_b_m
                        ):
                            p_use = p_clean
                return {
                    "answered": True, "stage": stage_name, "cand_idx": cand_idx,
                    "est_lat": p_use.est_lat, "est_lon": p_use.est_lon,
                    "inliers": p_ver.n_pnp_inliers, "reproj_px": p_use.reproj_med_px,
                    "used_rc": True, "ops": ops, "wall_s": time.perf_counter() - t0,
                }
            else:
                s1_alt_tol_m = cfg.s1_veto_alt_abs_tol_m + cfg.s1_veto_alt_rel_tol * float(alt_i)
                ops["rc_dual"] += 1
                R_clean = body_to_ned(yaw_i, pitch_i + cfg.boresight_pitch_deg, roll_i + cfg.boresight_roll_deg) @ R_BODY_FROM_CAM
                z_clean = (float(cfg.takeoff_dem_m) if cfg.takeoff_dem_m is not None else float(self.dem.sample(p1.est_lat, p1.est_lon))) + float(alt_i)
                p2_ver, p2, _, agl_exp2 = run_pass2_dual_render_compare(
                    self.m, self.maps, self.dem, [modes["raw"], modes["ff_dde"]], q_val, K,
                    yaw_i, pitch_i, roll_i, alt_i,
                    p1.est_lat, p1.est_lon, R_clean, z_clean, cfg,
                    up_override=cfg.rc_up, return_both_unstrat_and_strat=True,
                    filter_threshold=0.10,
                )
                ok_s1_veto = bool(
                    p2_ver is not None and p2_ver.used_pnp
                    and p2_ver.n_pnp_inliers >= cfg.s1_veto_min_pnp_inliers
                    and p2_ver.reproj_med_px <= cfg.s1_veto_max_reproj_px
                    and abs(p2_ver.cam_agl_m - agl_exp2) <= s1_alt_tol_m
                )
                if not ok_s1_veto:
                    return None
                ok_ref = bool(
                    cfg.rc_enabled and p2 is not None and p2.used_pnp
                    and p2.n_pnp_inliers >= cfg.rc_min_inliers_refine
                    and p2.reproj_med_px <= cfg.rc_max_reproj_px
                )
                p_use = p2 if ok_ref else p2_ver
                if cfg.rc_polish_up > 0.0 and calibrated_orin_nx_15w_s(ops) <= 23.0:
                    ops["rc_dual_up20"] += 1
                    z_clean2 = (float(cfg.takeoff_dem_m) if cfg.takeoff_dem_m is not None else float(self.dem.sample(p_use.est_lat, p_use.est_lon))) + float(alt_i)
                    _, p_pol2, _, agl_exp_p2 = run_pass2_dual_render_compare(
                        self.m, self.maps, self.dem, [modes["raw"], modes["ff_dde"]], q_val, K,
                        yaw_i, pitch_i, roll_i, alt_i,
                        p_use.est_lat, p_use.est_lon, R_clean, z_clean2, cfg,
                        up_override=cfg.rc_polish_up, return_both_unstrat_and_strat=False,
                        filter_threshold=0.10,
                    )
                    if p_pol2 is not None and p_pol2.used_pnp:
                        shift_p2_m = geodesic_m(p_pol2.est_lat, p_pol2.est_lon, p_use.est_lat, p_use.est_lon)
                        max_shift_p2_m = 15.0 + 0.05 * float(alt_i)
                        if (
                            p_pol2.n_pnp_inliers >= 60
                            and p_pol2.reproj_med_px <= cfg.rc_max_reproj_px
                            and abs(p_pol2.cam_agl_m - agl_exp_p2) <= s1_alt_tol_m
                            and p_pol2.rot_diff_deg <= cfg.verify_max_rot_deg
                            and shift_p2_m <= max_shift_p2_m
                        ):
                            p_use = p_pol2
                return {
                    "answered": True, "stage": stage_name, "cand_idx": cand_idx,
                    "est_lat": p_use.est_lat, "est_lon": p_use.est_lon,
                    "inliers": p2_ver.n_pnp_inliers, "reproj_px": p_use.reproj_med_px,
                    "used_rc": True, "ops": ops, "wall_s": time.perf_counter() - t0,
                }

        # ---- STAGE 1: 1.0x raw north-up, k = 1..s1_k ----
        qp_s1, _ = _ensure_qprep("raw", 1.0)
        gd_s1 = qp_s1["geo_d"]
        s1_cands = cands_latlon[: cfg.s1_k]
        s1_outs = []
        for idx, (la, lo) in enumerate(s1_cands):
            ck1 = (round(la, 7), round(lo, 7))
            if ck1 not in fcache["s1_crops"]:
                fcache["s1_crops"][ck1] = self.maps.render(float(la), float(lo), gd_s1["g_m"], gd_s1["wc"], gd_s1["hc"])
            res, detail, geo_d = _match_nu(
                "s1", "raw", 1.0, la, lo, ft=0.10,
                crop_override=fcache["s1_crops"][ck1], is_fresh_render=True,
            )
            s1_outs.append((idx, la, lo, res, detail, geo_d))
            if int(res["fail"]) == 0 and int(res["inliers"]) >= cfg.s1_thr and math.isfinite(res["est_lat"]):
                p1, R_i, z_asl = solve_pass1_from_northup(res, detail, geo_d, _get_nu("raw")["info"], K, la, lo, yaw_i, pitch_i, roll_i, alt_i, self.dem, cfg)
                out = _verify_and_refine("stage1", idx, p1, R_i, z_asl, require_double_lock=False)
                if out is not None:
                    return out

        # Stage 1 zero-cost post-check: B_INSIDE (ratio guard OFF when min_ratio <= 0, relies on Block 8 veto!)
        inls_s1 = [int(x[3]["inliers"]) if int(x[3]["fail"]) >= 0 else 0 for x in s1_outs]
        bi_cands = [
            x for x in s1_outs
            if int(x[3]["fail"]) >= 0 and (int(x[3]["fail"]) & ~9) == 0 and (int(x[3]["fail"]) & 8) != 0
            and int(x[3]["inliers"]) >= cfg.s1_b_inside_thr and math.isfinite(x[3]["est_lat"])
        ]
        if bi_cands:
            bi_cands.sort(key=lambda x: (-int(x[3]["inliers"]), x[0]))
            best = bi_cands[0]
            others = [inls_s1[i] for i in range(len(inls_s1)) if i != best[0]]
            sec = max(others) if others else 0
            ratio_ok = (cfg.s1_b_inside_min_ratio <= 0.0) or (float(best[3]["inliers"]) / float(max(1, sec)) >= cfg.s1_b_inside_min_ratio)
            if ratio_ok:
                p1, R_i, z_asl = solve_pass1_from_northup(best[3], best[4], best[5], _get_nu("raw")["info"], K, best[1], best[2], yaw_i, pitch_i, roll_i, alt_i, self.dem, cfg)
                out = _verify_and_refine("stage1_b_inside", best[0], p1, R_i, z_asl, require_double_lock=False)
                if out is not None:
                    return out

        # ---- BLOCK C: Fast non-shifted 1.5x glow-removed fallback (T8 only, k=4) ----
        if cfg.s2_up15_k > 0:
            for idx, (la, lo) in enumerate(cands_latlon[: cfg.s2_up15_k]):
                res, detail, geo_d = _match_nu(
                    "s2_up15_ff", cfg.s2_up15_mode, cfg.s2_up15_scale, la, lo,
                    ft=cfg.s2_up15_ft, is_fresh_render=True,
                )
                fv = int(res["fail"])
                if fv >= 0 and (fv & ~9) == 0 and int(res["inliers"]) >= cfg.s2_up15_thr and math.isfinite(res["est_lat"]):
                    p1, R_i, z_asl = solve_pass1_from_northup(res, detail, geo_d, _get_nu(cfg.s2_up15_mode)["info"], K, la, lo, yaw_i, pitch_i, roll_i, alt_i, self.dem, cfg)
                    out = _verify_and_refine("stage2_up15_ff", idx, p1, R_i, z_asl, require_double_lock=True, verify_mode=cfg.s2_up15_mode)
                    if out is not None:
                        return out

        # ---- BLOCK 2 (Stage 2a): 0.65x zoom-out reusing S1 crops & cached crop DISK (T9, T10) ----
        if cfg.s2a_enabled:
            qp_2a, _ = _ensure_qprep("ff_clahe", cfg.s2a_scale)
            gd_065 = qp_2a["geo_d"]
            wc6, hc6 = gd_065["wc"], gd_065["hc"]
            for mode_2a, k_2a, st_2a in [("ff_clahe", cfg.s2a_k_ff, "stage2a_ff065"), ("raw", cfg.s2a_k_raw, "stage2a_raw065")]:
                for idx, (la, lo) in enumerate(cands_latlon[: k_2a]):
                    ck1 = (round(la, 7), round(lo, 7))
                    s1_pair = fcache["s1_crops"].get(ck1)
                    is_fresh = False
                    if s1_pair is None:
                        s1_pair = self.maps.render(float(la), float(lo), gd_s1["g_m"], gd_s1["wc"], gd_s1["hc"])
                        fcache["s1_crops"][ck1] = s1_pair
                        is_fresh = True
                    c1, m1 = s1_pair
                    if c1 is not None:
                        c1_b = cv2.GaussianBlur(c1, (0, 0), 1.2)
                        c6 = cv2.resize(c1_b, (wc6, hc6), interpolation=cv2.INTER_AREA)
                        m6 = cv2.resize(m1.astype(np.uint8), (wc6, hc6), interpolation=cv2.INTER_NEAREST) > 0
                        ov = (c6, m6)
                    else:
                        ov = (None, None)
                    res, detail, geo_d = _match_nu(
                        "s2a_blur", mode_2a, cfg.s2a_scale, la, lo, ft=0.05,
                        crop_override=ov, is_fresh_render=is_fresh, reuse_sfeat_key=ck1,
                    )
                    fv = int(res["fail"])
                    if fv >= 0 and (fv & ~9) == 0 and int(res["inliers"]) >= cfg.s2a_thr and math.isfinite(res["est_lat"]):
                        p1, R_i, z_asl = solve_pass1_from_northup(res, detail, geo_d, _get_nu(mode_2a)["info"], K, la, lo, yaw_i, pitch_i, roll_i, alt_i, self.dem, cfg)
                        out = _verify_and_refine(st_2a, idx, p1, R_i, z_asl, require_double_lock=True, verify_mode=mode_2a)
                        if out is not None:
                            return out

        # ---- BLOCK 3 (Stage 2b): Deeper coarse ranks #17..#20 (T9, T10) ----
        if cfg.s2b_enabled and cfg.s2b_k_tail_max > cfg.s1_k:
            for idx in range(cfg.s1_k, min(cfg.s2b_k_tail_max, len(cands_latlon))):
                la, lo = cands_latlon[idx]
                res, detail, geo_d = _match_nu("s2b_tail", "raw", 1.0, la, lo, ft=0.05, is_fresh_render=True)
                fv = int(res["fail"])
                if fv >= 0 and (fv & ~9) == 0 and int(res["inliers"]) >= cfg.s2b_thr and math.isfinite(res["est_lat"]):
                    p1, R_i, z_asl = solve_pass1_from_northup(res, detail, geo_d, _get_nu("raw")["info"], K, la, lo, yaw_i, pitch_i, roll_i, alt_i, self.dem, cfg)
                    out = _verify_and_refine("stage2b_tail_raw", idx, p1, R_i, z_asl, require_double_lock=True, verify_mode="raw")
                    if out is not None:
                        return out

        # ---- BLOCK 4 (Stage 2c & 2d): 4-corner shifted crops (T10 only) ----
        if cfg.s2c_enabled:
            for idx, (la, lo) in enumerate(cands_latlon[: cfg.s2c_k]):
                if calibrated_orin_nx_15w_s(ops) > 22.9:
                    break
                slices = _get_quad_slices(la, lo, cfg.s2a_scale, cfg.s2c_shift_frac)
                for la_s, lo_s, sl_i, sl_m in slices:
                    if calibrated_orin_nx_15w_s(ops) > 22.9:
                        break
                    res, detail, geo_d = _match_nu("s2c_quad", "ff_clahe", cfg.s2a_scale, la_s, lo_s, ft=0.05, crop_override=(sl_i, sl_m), is_fresh_render=False)
                    fv = int(res["fail"])
                    if fv >= 0 and (fv & ~9) == 0 and int(res["inliers"]) >= cfg.s2c_thr and math.isfinite(res["est_lat"]):
                        p1, R_i, z_asl = solve_pass1_from_northup(res, detail, geo_d, _get_nu("ff_clahe")["info"], K, la_s, lo_s, yaw_i, pitch_i, roll_i, alt_i, self.dem, cfg)
                        out = _verify_and_refine("stage2c_quad_ff065", idx, p1, R_i, z_asl, require_double_lock=True, verify_mode="ff_clahe")
                        if out is not None:
                            return out

        if cfg.s2d_enabled:
            hit_deadline = False
            for idx, (la, lo) in enumerate(cands_latlon[: cfg.s2d_k]):
                if hit_deadline or calibrated_orin_nx_15w_s(ops) > 22.9:
                    break
                slices = _get_quad_slices(la, lo, cfg.s2d_scale, cfg.s2d_shift_frac)
                for la_s, lo_s, sl_i, sl_m in slices:
                    if calibrated_orin_nx_15w_s(ops) > 22.9:
                        hit_deadline = True
                        break
                    res, detail, geo_d = _match_nu("s2d_quad", "raw", cfg.s2d_scale, la_s, lo_s, ft=0.05, crop_override=(sl_i, sl_m), is_fresh_render=False)
                    fv = int(res["fail"])
                    if fv >= 0 and (fv & ~9) == 0 and int(res["inliers"]) >= cfg.s2d_thr and math.isfinite(res["est_lat"]):
                        p1, R_i, z_asl = solve_pass1_from_northup(res, detail, geo_d, _get_nu("raw")["info"], K, la_s, lo_s, yaw_i, pitch_i, roll_i, alt_i, self.dem, cfg)
                        out = _verify_and_refine("stage2d_quad_raw15", idx, p1, R_i, z_asl, require_double_lock=True, verify_mode="raw")
                        if out is not None:
                            return out

        return {
            "answered": False, "stage": "rejected", "cand_idx": -1,
            "est_lat": float("nan"), "est_lon": float("nan"),
            "inliers": 0, "reproj_px": float("nan"),
            "used_rc": False, "ops": ops, "wall_s": time.perf_counter() - t0,
        }
