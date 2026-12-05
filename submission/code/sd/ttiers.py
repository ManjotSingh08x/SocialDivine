"""FINE_SCHEDULE "t11" (default) / "t11_fast" / "t8" / "t9" / "t10": cascade_v2 tiers on live coarse candidates.

Port of fine_ret_cascade_integration/cascade_v2_engine.py (0f1532d, sha256 2bf1fdad...; spec: frozen/
t8_t9_t10_test320_manifest.json). Function for function:

  his (cascade_v2_engine.py)            here                      change
  ----------------------------------    ----------------------    ------------------------------------------------------
  geodesic_m, _grid_occupancy_4x4,      same names                none (verbatim)
  calibrated_orin_nx_15w_s
  run_pass2_dual_render_compare         same name                 none in the maths; the matcher calls go through
                                                                  extract_disk_features / match_preextracted_disk below
  solve_pass1_from_northup              same name                 none (geo_d / detail come from solve_northup_candidate)
  extract_disk_features                 same name                 calls DiskLG.featnet_extract (= fre FeatNet.extract)
  match_preextracted_disk               same name                 calls DiskLG.match_feats (= FreLG lg under inference
                                                                  mode + autocast, filter_threshold per call)
  prepare_undistorted_modes             prepare_modes             takes our query.prepare output (same undistortion,
                                                                  K and valid mask) instead of re-reading the image
  prepare_northup_query                 same name                 localise.match_geom (== geometry.match_geometry, test_
                                                                  legacy_final) + the same resize, no settings patching
  solve_northup_candidate               same name                 Localiser.evaluate_matches(min_inliers=20) mapped to
                                                                  his evaluate_pair bitmask (B_INLIERS 1, B_SCALE 2,
                                                                  B_ROT 4, B_INSIDE 8, B_PRIOR 16; no fit = -2)
  CascadeV2Runner.run_on_list           run_on_list               same control flow, ops counters and op-model limits;
                                                                  + wall-clock deadline checks (Budget), timeline marks,
                                                                  the optional fast-fallback switch (T_FAST_*), a
                                                                  per-frame cache instead of his cross-tier one

The maths of the projection / PnP is vendored verbatim (sd/render_compare_pnp.py, sd/thermal_preproc.py, sd/pnp_pose.py).
tests/test_ttiers.py checks each function against his on random and real inputs; scripts/ttiers_replay.py replays whole
frames through his CascadeV2Runner and this port on the same candidate lists.
"""
from __future__ import annotations

import math
import time
from types import SimpleNamespace

import cv2
import numpy as np

from .pnp_pose import (R_BODY_FROM_CAM, body_to_ned, crop_px_to_local_ned,  # noqa: F401
                       northup_match_to_undistorted_uv)
from .query import fnum, north_up
from .render_compare_pnp import (bilinear_sample_3d, render_dem_perspective, solve_dem_map_pnp,
                                 wgs84_latlon_to_local, wgs84_local_to_latlon)
from .thermal_preproc import restore_thermal_frame

TILE_PX = 256
MIN_CROP_VALID = 0.2
B_INLIERS, B_SCALE, B_ROT, B_INSIDE, B_PRIOR, B_RATIO = 1, 2, 4, 8, 16, 32
F_NOFIT, F_ERROR = -2, -3
_BITS = {"inliers": B_INLIERS, "scale": B_SCALE, "rot": B_ROT, "inside": B_INSIDE, "prior": B_PRIOR,
         "ratio": B_RATIO}   # ratio never fails with MIN_INLIER_RATIO 0 (his evaluate_pair has no ratio check)


def tier_cfg(d):
    """A T_TIERS entry -> attribute access like his CascadeV2Config."""
    return SimpleNamespace(**d)


# ---- verbatim helpers (cascade_v2_engine.py) ---------------------------------------------------------------------

def geodesic_m(la1: float, lo1: float, la2: float, lo2: float) -> float:
    R = 6371008.8
    p1, p2 = math.radians(la1), math.radians(la2)
    dp, dl = math.radians(la2 - la1), math.radians(lo2 - lo1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * R * math.asin(min(1.0, math.sqrt(a)))


def _grid_occupancy_4x4(uv: np.ndarray, w: int, h: int) -> float:
    if len(uv) == 0:
        return 0.0
    gx = np.clip((uv[:, 0] / max(1.0, float(w)) * 4.0).astype(np.int32), 0, 3)
    gy = np.clip((uv[:, 1] / max(1.0, float(h)) * 4.0).astype(np.int32), 0, 3)
    return float(len(np.unique(gy * 4 + gx))) / 16.0


def calibrated_orin_nx_15w_s(ops):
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


# ---- matcher adapters ----------------------------------------------------------------------------------------------

def extract_disk_features(matcher, img, mask, subpixel=False):
    """DISK features of one image (None when the image has no valid content), as FreLG(fp16=T_DISK_AMP) extracts."""
    from . import settings
    try:
        return matcher.featnet_extract(img, mask, subpixel=bool(subpixel), amp=settings.T_DISK_AMP)
    except ValueError:
        return None


def match_preextracted_disk(matcher, q_feat, s_feat, filter_threshold=0.10):
    from . import settings
    return matcher.match_feats(q_feat, s_feat, filter_threshold=filter_threshold, amp=settings.T_DISK_AMP)


# ---- query views -------------------------------------------------------------------------------------------------

def prepare_modes(q, use_fast=False):
    """(K, valid, und, modes) = his prepare_undistorted_modes on the frame query.prepare already undistorted."""
    if use_fast:
        from . import t12_ops
        return t12_ops.prepare_modes_fast(q)
    K, valid, und = q["K"], q["und_valid"], q["und"]
    if not np.any(valid):
        z = np.zeros_like(und, dtype=np.float32)
        return K, valid, und, {"raw": z, "ff_clahe": z.copy(), "ff_dde": z.copy()}
    return K, valid, und, {
        "raw": restore_thermal_frame(und, valid, mode="raw"),
        "ff_clahe": restore_thermal_frame(und, valid, mode="flatfield_clahe"),
        "ff_dde": restore_thermal_frame(und, valid, mode="flatfield_dde"),
    }


def prepare_northup_query(q_northup, g, upsample, margin=0.10, long_side=1440):
    """His prepare_northup_query: geometry.match_geometry with (margin, upsample, long side) + resize_query."""
    from .localise import match_geom
    qi = q_northup["info"]
    g_m, wc, hc, rw, rh, quav = match_geom(qi, g, margin, upsample, long_side)
    geo_d = {"g_m": g_m, "wc": wc, "hc": hc, "rw": rw, "rh": rh, "quav": quav}
    wo = q_northup["image"].shape[1]
    qimg = cv2.resize(q_northup["image"], (rw, rh), interpolation=cv2.INTER_AREA if rw <= wo else cv2.INTER_LINEAR)
    qmask = cv2.resize(q_northup["valid"].astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
    return {"geo_d": geo_d, "qimg": qimg, "qmask": qmask}


def _nan_res(fail):
    return {"inliers": 0, "fail": fail, "est_lat": float("nan"), "est_lon": float("nan")}


def _eval_match_result(env, mm, qmask, cmask, geo_d, lat_c, lon_c, lat_sc, lon_sc):
    r = env["evaluate"](mm["p0"], mm["p1"], qmask, cmask, geo_d["quav"], geo_d["g_m"], lat_c, lon_c,
                        geo_d["wc"], geo_d["hc"], lat_sc, lon_sc, min_inliers=20, keep_inliers=True)
    p_in0 = r.get("_p0", np.zeros((0, 2)))
    p_in1 = r.get("_p1", np.zeros((0, 2)))
    detail = {"p0": p_in0, "p1": p_in1, "inl": np.ones(len(p_in0), bool)}
    if "fail" not in r:   # no homography, or the nadir maps to infinity: his empty_result(F_NOFIT)
        res = {"inliers": int(r["inliers"]), "fail": F_NOFIT, "est_lat": float("nan"), "est_lon": float("nan")}
    else:
        fail = 0
        for k in r["fail"]:
            fail |= _BITS[k]
        res = {"inliers": int(r["inliers"]), "fail": fail, "est_lat": float(r["lat"]), "est_lon": float(r["lon"])}
    return res, detail


def solve_northup_candidate(env, q_northup, g, lat_c, lon_c, lat_sc, lon_sc, upsample, margin=0.10, long_side=1440,
                            q_prepared=None, crop_override=None, q_feat=None, s_feat=None, filter_threshold=0.10):
    """His solve_northup_candidate. -> (res {inliers, fail bitmask, est_lat, est_lon}, detail {p0, p1, inl}, geo_d,
    s_feat). env: matcher, maps, evaluate (= Localiser.evaluate_matches)."""
    matcher = env["matcher"]
    if q_prepared is None:
        q_prepared = prepare_northup_query(q_northup, g, upsample, margin, long_side)
    geo_d, qmask = q_prepared["geo_d"], q_prepared["qmask"]
    if q_feat is None:
        q_feat = extract_disk_features(matcher, q_prepared["qimg"], qmask, subpixel=False)
    if q_feat is None:
        return _nan_res(F_ERROR), {}, geo_d, s_feat
    if crop_override is not None:
        cimg, cmask = crop_override
    else:
        cimg, cmask = env["maps"].render(float(lat_c), float(lon_c), geo_d["g_m"], geo_d["wc"], geo_d["hc"])
    if cimg is None or cmask is None or cmask.mean() < MIN_CROP_VALID:
        return _nan_res(F_NOFIT), {}, geo_d, s_feat
    if s_feat is None:
        s_feat = extract_disk_features(matcher, cimg, cmask, subpixel=False)
    if s_feat is None:
        return _nan_res(F_NOFIT), {}, geo_d, None
    mm = match_preextracted_disk(matcher, q_feat, s_feat, filter_threshold=filter_threshold)
    res, detail = _eval_match_result(env, mm, qmask, cmask, geo_d, lat_c, lon_c, lat_sc, lon_sc)
    return res, detail, geo_d, s_feat


# ---- projection + PnP (cascade_v2_engine.py, verbatim maths) ------------------------------------------------------

def run_pass2_dual_render_compare(matcher_obj, maps, dem, q_views, q_valid, K, yaw_i, pitch_i, roll_i, alt_i,
                                  init_lat, init_lon, init_R_cam2ned, init_z_cam_asl, cfg, up_override=None,
                                  return_both_unstrat_and_strat=False, filter_threshold=0.10,
                                  max_shift_m=200.0, view_keys=None, qfeat_cache=None, qmask_cache=None,
                                  return_render_bundle=False):
    """Satellite-on-DEM perspective projection + dual-view cached DISK matching + stratified MAP-PnP."""
    from . import settings

    h_s, w_s = q_valid.shape
    s_cam = max(1.0, float(max(w_s, h_s)) / 320.0)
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

    def _empty_ret():
        if return_render_bundle:
            return None, None, 0.0, agl_expected_m, None
        return None, None, 0.0, agl_expected_m

    up = float(cfg.rc_up if up_override is None else up_override)
    max_rpx = int(
        getattr(settings, "T_PASS2_MAX_POLISH_PX", 1152) if up > 1.75
        else getattr(settings, "T_PASS2_MAX_RENDER_PX", 960)
    )
    fov_m = 3.0 * agl_est * math.hypot(w_s * 0.5, h_s * 0.5) / float(K_cal[0, 0])
    g_nat = max(0.30, agl_est / max(float(K_cal[0, 0]), 200.0) / max(1.0, up * 0.85), fov_m / 1800.0)
    cpx = int(min(1800, max(512, round(fov_m / g_nat))))
    sat_c, sat_v = maps.render(float(lat_fp), float(lon_fp), float(g_nat), cpx, cpx)
    if sat_c is None or sat_v.mean() < 0.2:
        return _empty_ret()

    I_r, M_r, P_ned = render_dem_perspective(
        sat_c, sat_v, g_nat, lat_fp, lon_fp, K_cal, w_s, h_s, init_R_cam2ned, C_fp, dem, z_fp,
        up=up, n_iters=5, max_render_px=max_rpx,
    )
    W_r, H_r = I_r.shape[1], I_r.shape[0]
    sx = float(W_r) / float(max(1, w_s))
    sy = float(H_r) / float(max(1, h_s))
    if (W_r, H_r) != (w_s, h_s):
        interp = cv2.INTER_AREA if W_r < w_s else cv2.INTER_LINEAR
        mk = (W_r, H_r)
        if qmask_cache is not None and mk in qmask_cache:
            qm_up = qmask_cache[mk]
        else:
            qm_up = cv2.resize(q_valid.astype(np.uint8), (W_r, H_r), interpolation=cv2.INTER_NEAREST) > 0
            if qmask_cache is not None:
                qmask_cache[mk] = qm_up
    else:
        interp = None
        qm_up = q_valid

    s_feat = extract_disk_features(matcher_obj, I_r, M_r, subpixel=True)
    if s_feat is None:
        return _empty_ret()

    uv_parts = []
    obj_parts = []
    sc_parts = []
    for vi, q_im in enumerate(q_views):
        vk = view_keys[vi] if (view_keys is not None and vi < len(view_keys)) else None
        ck = (vk, W_r, H_r) if (vk is not None and qfeat_cache is not None) else None
        if ck is not None and ck in qfeat_cache:
            q_feat = qfeat_cache[ck]
        else:
            q_up = cv2.resize(q_im, (W_r, H_r), interpolation=interp) if interp is not None else q_im
            q_feat = extract_disk_features(matcher_obj, q_up, qm_up, subpixel=True)
            if ck is not None:
                qfeat_cache[ck] = q_feat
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
        pg = p0[good]
        uv_parts.append(np.column_stack([(pg[:, 0] + 0.5) / sx - 0.5, (pg[:, 1] + 0.5) / sy - 0.5]))
        obj_parts.append(bilinear_sample_3d(P_ned, p1[good]))
        sc_parts.append(sc[good])

    if not uv_parts:
        return _empty_ret()

    uv_rc = np.vstack(uv_parts)
    obj_rc = np.vstack(obj_parts)
    sc_rc = np.concatenate(sc_parts)
    if len(uv_rc) < 15:
        return _empty_ret()

    ransac_px = (2.0 if sx >= 0.9 else 2.5) * s_cam
    max_yaw_deg = getattr(cfg, "verify_max_yaw_deg", None)
    max_shift_rel = float(getattr(cfg, "pnp_max_shift_rel_alt", 0.0) or 0.0)

    def _fit(obj_a, uv_a, *, det_two_step=False, sc_a=None):
        return solve_dem_map_pnp(
            obj_a, uv_a, K_cal, lat_fp, lon_fp, z_fp,
            init_lat, init_lon, yaw_i, pitch_i, roll_i, alt_i,
            takeoff_dem_m=cfg.takeoff_dem_m,
            boresight_pitch_deg=cfg.boresight_pitch_deg,
            boresight_roll_deg=cfg.boresight_roll_deg,
            inv_sigma_tilt_px_per_rad=float(cfg.rc_inv_st) * s_cam,
            ransac_reproj_px=ransac_px,
            loss_f_scale=float(cfg.rc_loss_f_scale) * s_cam,
            max_reproj_med_px=2.5 * s_cam,
            max_alt_rel_diff=cfg.rc_max_alt_rel,
            max_yaw_diff_deg=max_yaw_deg,
            max_shift_m=float(max_shift_m),
            max_shift_rel_alt=max_shift_rel,
            init_R_cam2ned=init_R_cam2ned,
            init_C_ned=C_fp,
            two_step_det=det_two_step,
            two_step_inl_px=2.5 * s_cam,
            strat_scores=sc_a,
            strat_w=w_s,
            strat_h=h_s,
            strat_grid=cfg.rc_strat_grid if det_two_step else 0,
            strat_cap=cfg.rc_strat_cap if det_two_step else 0,
            return_inliers_uv=True,
        )

    p_strat, uv_in_strat = _fit(obj_rc, uv_rc, det_two_step=True, sc_a=sc_rc)
    bundle = None
    if return_render_bundle:
        bundle = {
            "I_r": I_r, "M_r": M_r, "P_ned": P_ned,
            "lat_fp": lat_fp, "lon_fp": lon_fp, "z_fp": z_fp,
            "K_cal": K_cal, "C_fp": C_fp, "R_init": init_R_cam2ned,
            "sx": sx, "sy": sy, "W_r": W_r, "H_r": H_r,
        }

    if return_both_unstrat_and_strat:
        p_unstrat, uv_in_ver = _fit(obj_rc, uv_rc, det_two_step=False)
        inlier_occ = _grid_occupancy_4x4(uv_in_ver, w_s, h_s)
        if return_render_bundle:
            return p_unstrat, p_strat, inlier_occ, agl_expected_m, bundle
        return p_unstrat, p_strat, inlier_occ, agl_expected_m
    inlier_occ = _grid_occupancy_4x4(uv_in_strat, w_s, h_s)
    if return_render_bundle:
        return p_strat, p_strat, inlier_occ, agl_expected_m, bundle
    return p_strat, p_strat, inlier_occ, agl_expected_m


def solve_pass1_from_northup(res, detail, geo_d, q_info, K, lat_c, lon_c, yaw_i, pitch_i, roll_i, alt_i, dem, cfg, s_cam=1.0):
    R_nom = body_to_ned(yaw_i, pitch_i, roll_i) @ R_BODY_FROM_CAM
    inl = detail.get("inl", np.zeros(0, dtype=bool))
    p0_in = detail["p0"][inl] if len(inl) else np.zeros((0, 2))
    p1_in = detail["p1"][inl] if len(inl) else np.zeros((0, 2))
    uv = northup_match_to_undistorted_uv(p0_in, q_info, geo_d["rw"], geo_d["rh"], K, R_nom, alt_i)
    obj, zref = crop_px_to_local_ned(p1_in, geo_d["g_m"], geo_d["wc"], geo_d["hc"], lat_c, lon_c, dem=dem)
    K_cal = np.array(K, dtype=np.float64).copy()
    K_cal[0, 0] *= float(cfg.focal_scale)
    K_cal[1, 1] *= float(cfg.focal_scale)
    s_cam = max(1.0, float(s_cam))
    pnp = solve_dem_map_pnp(
        obj, uv, K_cal, lat_c, lon_c, zref,
        float(res["est_lat"]), float(res["est_lon"]),
        yaw_i, pitch_i, roll_i, alt_i,
        takeoff_dem_m=cfg.takeoff_dem_m,
        boresight_pitch_deg=cfg.boresight_pitch_deg,
        boresight_roll_deg=cfg.boresight_roll_deg,
        inv_sigma_tilt_px_per_rad=float(cfg.p1_inv_st) * s_cam,
        ransac_reproj_px=2.0 * s_cam,
        loss_f_scale=1.0 * s_cam,
        max_reproj_med_px=2.5 * s_cam,
        max_alt_rel_diff=cfg.rc_max_alt_rel,
        max_yaw_diff_deg=getattr(cfg, "verify_max_yaw_deg", None),
        max_shift_rel_alt=float(getattr(cfg, "pnp_max_shift_rel_alt", 0.0) or 0.0),
    )
    if pnp.used_pnp:
        R_init = body_to_ned(pnp.yaw_pnp_deg, pnp.pitch_pnp_deg, pnp.roll_pnp_deg) @ R_BODY_FROM_CAM
        z_cam_asl = float(pnp.z_cam_asl_m)
    else:
        R_init = body_to_ned(yaw_i, pitch_i + cfg.boresight_pitch_deg, roll_i + cfg.boresight_roll_deg) @ R_BODY_FROM_CAM
        z_cam_asl = (float(cfg.takeoff_dem_m) if cfg.takeoff_dem_m is not None else float(zref)) + float(alt_i)
    return pnp, R_init, z_cam_asl


# ---- wall clock --------------------------------------------------------------------------------------------------

class Budget:
    """Wall-clock admission: late(kinds) is True when elapsed + the expected cost of those operations (slowest measured
    in this frame, else the prior) would pass `end`, or the frame was cancelled (HARD_DEADLINE_S). t0=None: never late
    (replays / tests). The `late` log keeps every refusal (stage, kinds) for the frame's info."""

    def __init__(self, t0, end, prior, cancel=None):
        self.t0, self.end, self.prior, self.cancel = t0, end, dict(prior), cancel
        self.cost, self.refused = {}, []

    def left(self):
        return float("inf") if self.t0 is None else self.end - (time.time() - self.t0)

    def late(self, where, *kinds):
        if self.t0 is None:
            return False
        if self.cancel is not None and self.cancel.is_set():
            self.refused.append((where, "cancel"))
            return True
        need = sum(self.cost.get(k, self.prior.get(k, 0.0)) for k in kinds)
        if time.time() - self.t0 + need > self.end:
            self.refused.append((where, "+".join(kinds), round(time.time() - self.t0, 2)))
            return True
        return False

    def took(self, kind, dt):
        self.cost[kind] = max(self.cost.get(kind, 0.0), float(dt))


def _match_kind(up):
    return "match065" if up <= 0.75 else ("match10" if up <= 1.15 else "match15")


# ---- the cascade (CascadeV2Runner.run_on_list) ---------------------------------------------------------------------

def run_on_list(env, q, meta, g, lat_sc, lon_sc, cands_latlon, cfg, fcache, budget=None, mark=None, cfg_fast=None,
                fast_left_s2=None, trace=None, global_peaks_uav=None):
    """His CascadeV2Runner.run_on_list for one candidate list (coarse order). env: matcher, maps, dem, evaluate.
    q: query.prepare output; g: retrieval level (tile m/px). budget: Budget (None: never late). mark(stage, start):
    timeline. cfg_fast / fast_left_s2: after stage 1 + B_INSIDE, continue with cfg_fast when budget.left() < fast_left_s2.
    trace: list, gets one entry per decision step (tests). Returns his output dict (+ "fast" / "refused")."""
    budget = budget or Budget(None, 0.0, {})
    mark = mark or (lambda stage, start: None)
    T = trace if trace is not None else []
    matcher, maps, dem = env["matcher"], env["maps"], env["dem"]
    yaw_i = fnum(meta, "yaw")
    pitch_i = fnum(meta, "pitch")
    roll_i = fnum(meta, "roll")
    alt_i = fnum(meta, "alt")
    tile_m = float(TILE_PX * g)
    lat_sc, lon_sc = float(lat_sc), float(lon_sc)
    holder = {"cfg": cfg, "fast": False}

    if budget.cancel is not None and budget.cancel.is_set():
        return {
            "answered": False, "stage": "cancelled", "cand_idx": -1, "inliers": 0,
            "reproj_px": float("nan"), "used_rc": False,
            "ops": {k: 0 for k in ("qprep", "render_std", "feat_065", "feat_10", "feat_15",
                                   "lg_065", "lg_10", "lg_15", "rc_dual", "rc_dual_up20")},
            "wall_s": 0.0, "fast": False, "refused": list(budget.refused),
        }

    if "K" not in fcache:
        t = time.time()
        if getattr(cfg, "opt_shared_flatfield_cache", False):
            from . import t12_ops
            K, q_val, _, modes = t12_ops.prepare_modes_fast(q)
        else:
            K, q_val, _, modes = prepare_modes(q)
        R_m = body_to_ned_q(yaw_i, pitch_i, roll_i)
        fcache.update(K=K, q_val=q_val, modes=modes, R_m=R_m, nu={}, qprep={}, qfeat={}, cand_memo={}, s1_crops={},
                      s2a_sfeat={}, quad_patches={}, rc_qfeat={}, rc_qmask={})
        mark("t_modes", t)
    K, q_val, modes, R_m = fcache["K"], fcache["q_val"], fcache["modes"], fcache["R_m"]
    s_cam = max(1.0, float(max(q_val.shape)) / 320.0)

    def _get_nu(mode_k):
        if mode_k not in fcache["nu"]:
            if mode_k == "raw":   # = north_up(modes["raw"], ...): query.prepare's image (same stretch, same warp)
                fcache["nu"][mode_k] = {"image": q["image"], "valid": q["valid"], "info": q["info"]}
            else:
                img, mask, info = north_up(modes[mode_k], q_val, K, R_m, alt_i)
                fcache["nu"][mode_k] = {"image": img, "valid": mask, "info": info}
        return fcache["nu"][mode_k]

    ops = {
        "qprep": 0, "render_std": 0, "render_quad_area": 0.0,
        "feat_065": 0, "feat_10": 0, "feat_15": 0,
        "lg_065": 0, "lg_10": 0, "lg_15": 0,
        "rc_dual": 0, "rc_dual_up20": 0,
    }
    run_qprep_done = set()
    run_065_feated = set()
    run_quad_rendered = set()
    t0 = time.perf_counter()

    def C():
        return holder["cfg"]

    def _ensure_qprep(mode_k, up):
        cfg = C()
        qk = (mode_k, up, cfg.match_long_side)
        t = time.time()
        if qk not in fcache["qprep"]:
            fcache["qprep"][qk] = prepare_northup_query(_get_nu(mode_k), g, up, margin=cfg.crop_margin,
                                                        long_side=cfg.match_long_side)
        qp = fcache["qprep"][qk]
        if qk not in fcache["qfeat"]:
            fcache["qfeat"][qk] = extract_disk_features(matcher, qp["qimg"], qp["qmask"], subpixel=False)
            mark("t_qprep", t)
        if qk not in run_qprep_done:
            run_qprep_done.add(qk)
            ops["qprep"] += 1
        return qp, fcache["qfeat"][qk]

    def _get_geo(up):
        cfg = C()
        gk = ("geo", up, cfg.match_long_side)
        if gk not in fcache["qprep"]:
            fcache["qprep"][gk] = prepare_northup_query(_get_nu("raw"), g, up, margin=cfg.crop_margin,
                                                        long_side=cfg.match_long_side)["geo_d"]
        return fcache["qprep"][gk]

    def _quad_cache_key(la, lo, up, sh_frac):
        cfg = C()
        own_scale = bool(getattr(cfg, "s2c_render_at_own_scale", False))
        ren_up = up if (own_scale and up < cfg.s2d_scale - 1e-3) else cfg.s2d_scale
        return (round(la, 7), round(lo, 7), round(sh_frac, 3), round(float(ren_up), 3)), float(ren_up)

    def _ensure_quad_patch(la, lo, up, sh_frac):
        ck_q, ren_up = _quad_cache_key(la, lo, up, sh_frac)
        gd_hi = _get_geo(ren_up)
        if ck_q not in fcache["quad_patches"]:
            t = time.time()
            g_hi, wc_hi, hc_hi = gd_hi["g_m"], gd_hi["wc"], gd_hi["hc"]
            sh_px = int(round(sh_frac * tile_m / g_hi))
            W_big, H_big = wc_hi + 2 * sh_px, hc_hi + 2 * sh_px
            bimg, bmask = maps.render(float(la), float(lo), g_hi, W_big, H_big)
            area_ratio = max(1.0, float(W_big * H_big) / (960.0 * 900.0))
            fcache["quad_patches"][ck_q] = (bimg, bmask, sh_px, wc_hi, hc_hi, g_hi, area_ratio)
            budget.took("render_quad", time.time() - t)
            mark("t_render_quad", t)
        tup = fcache["quad_patches"][ck_q]
        if ck_q not in run_quad_rendered:
            run_quad_rendered.add(ck_q)
            ops["render_quad_area"] += tup[6]
        return tup

    def _get_quad_slices(la, lo, up, sh_frac):
        bimg, bmask, sh_px, wc_hi, hc_hi, g_hi, _ = _ensure_quad_patch(la, lo, up, sh_frac)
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
            sl_i = bimg[y0: y0 + hc_hi, x0: x0 + wc_hi]
            sl_m = bmask[y0: y0 + hc_hi, x0: x0 + wc_hi]
            if (wc_t, hc_t) != (wc_hi, hc_hi):
                interp = cv2.INTER_AREA if wc_t < wc_hi else cv2.INTER_LINEAR
                sl_i = cv2.resize(sl_i, (wc_t, hc_t), interpolation=interp)
                sl_m = cv2.resize(sl_m.astype(np.uint8), (wc_t, hc_t), interpolation=cv2.INTER_NEAREST) > 0
            out_slices.append((la_s, lo_s, sl_i, sl_m))
        return out_slices

    def _match_quad_bigpatch_batch(crop_tag, mode_k, up, la, lo, sh_frac, ft):
        """Config I logical speedup: 1x DISK U-Net on the big quad patch + batched B=4 standard LightGlue."""
        from . import settings as _sd_settings
        bimg, bmask, sh_px, wc_hi, hc_hi, g_hi, _ = _ensure_quad_patch(la, lo, up, sh_frac)
        qp, q_feat = _ensure_qprep(mode_k, up)
        qmask, gd_t = qp["qmask"], qp["geo_d"]
        wc_t, hc_t = gd_t["wc"], gd_t["hc"]
        if bimg is None or bmask is None or q_feat is None:
            return []
        if (wc_t, hc_t) != (wc_hi, hc_hi):
            sx, sy = wc_t / float(wc_hi), hc_t / float(hc_hi)
            Wb_s = max(16, int(round(bimg.shape[1] * sx)))
            Hb_s = max(16, int(round(bimg.shape[0] * sy)))
            interp = cv2.INTER_AREA if wc_t < wc_hi else cv2.INTER_LINEAR
            bimg_s = cv2.resize(bimg, (Wb_s, Hb_s), interpolation=interp)
            bmask_s = cv2.resize(bmask.astype(np.uint8), (Wb_s, Hb_s), interpolation=cv2.INTER_NEAREST) > 0
            sh_x, sh_y = int(round(sh_px * sx)), int(round(sh_px * sy))
        else:
            bimg_s, bmask_s = bimg, bmask
            sx = sy = 1.0
            sh_x, sh_y = sh_px, sh_px
            Wb_s, Hb_s = bimg.shape[1], bimg.shape[0]

        corners, latlons, corner_masks = [], [], []
        for de_s, dn_s in [(sh_px, sh_px), (sh_px, -sh_px), (-sh_px, sh_px), (-sh_px, -sh_px)]:
            la_s, lo_s = wgs84_local_to_latlon(de_s * g_hi, dn_s * g_hi, la, lo)
            x0 = max(0, min(Wb_s - wc_t, sh_x + int(round(de_s * sx))))
            y0 = max(0, min(Hb_s - hc_t, sh_y - int(round(dn_s * sy))))
            corners.append((x0, y0, wc_t, hc_t))
            latlons.append((la_s, lo_s))
            corner_masks.append(bmask_s[y0: y0 + hc_t, x0: x0 + wc_t])

        t = time.time()
        s_feats = matcher.extract_bigpatch_corners(bimg_s, bmask_s, corners, amp=_sd_settings.T_DISK_AMP)
        if s_feats is None:
            return None  # signal caller to fall back to per-corner loop
        for ci, cm in enumerate(corner_masks):
            if cm.mean() < MIN_CROP_VALID:
                s_feats[ci] = None
        try:
            m_outs = matcher.match_feats_batch(q_feat, s_feats, filter_threshold=ft, amp=_sd_settings.T_DISK_AMP)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return None  # clean OOM fallback to B=1 per-corner loop
            raise
        dt = time.time() - t
        if up <= 0.75:
            ops["feat_065"] += 1
            ops["lg_065"] += 4
        elif up <= 1.15:
            ops["feat_10"] += 1
            ops["lg_10"] += 4
        else:
            ops["feat_15"] += 1
            ops["lg_15"] += 4
        budget.took("match_quad", dt)
        mark("t_" + crop_tag, t)

        results = []
        for ci, ((la_s, lo_s), cm, mm) in enumerate(zip(latlons, corner_masks, m_outs)):
            if s_feats[ci] is None or len(mm["p0"]) < 4:
                res, detail = _nan_res(F_NOFIT), {}
            else:
                res, detail = _eval_match_result(env, mm, qmask, cm, gd_t, la_s, lo_s, lat_sc, lon_sc)
            T.append(("match", crop_tag, mode_k, up, round(la_s, 7), round(lo_s, 7), int(res["fail"]), int(res["inliers"])))
            results.append((la_s, lo_s, res, detail, gd_t))
        return results

    def _match_nu(crop_tag, mode_k, up, la, lo, ft, crop_override=None, is_fresh_render=True, reuse_sfeat_key=None):
        cfg = C()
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

        t = time.time()
        cached_sf = fcache["s2a_sfeat"].get(reuse_sfeat_key) if reuse_sfeat_key is not None else None
        res, detail, geo_d, sf_out = solve_northup_candidate(
            env, _get_nu(mode_k), g, la, lo, lat_sc, lon_sc,
            upsample=up, margin=cfg.crop_margin, long_side=cfg.match_long_side,
            q_prepared=qp, crop_override=crop_override,
            q_feat=q_feat, s_feat=cached_sf, filter_threshold=ft,
        )
        if reuse_sfeat_key is not None and cached_sf is None and sf_out is not None:
            fcache["s2a_sfeat"][reuse_sfeat_key] = sf_out
        fcache["cand_memo"][mk] = (res, detail, geo_d)
        budget.took(_match_kind(up), time.time() - t)
        mark("t_" + crop_tag, t)
        T.append(("match", crop_tag, mode_k, up, round(la, 7), round(lo, 7), int(res["fail"]), int(res["inliers"])))
        return res, detail, geo_d

    def _pass2(kind, *a, view_keys=None, want_bundle=False, **kw):
        cfg_cur = C()
        if getattr(cfg_cur, "opt_rc_qfeat_cache", False) and view_keys is not None:
            kw["view_keys"] = view_keys
            kw["qfeat_cache"] = fcache.setdefault("rc_qfeat", {})
            kw["qmask_cache"] = fcache.setdefault("rc_qmask", {})
        if want_bundle:
            kw["return_render_bundle"] = True
        t = time.time()
        out = run_pass2_dual_render_compare(*a, **kw)
        budget.took(kind, time.time() - t)
        if want_bundle:
            return out
        return (*out, None)

    def _pass1(*a):
        t = time.time()
        out = solve_pass1_from_northup(*a, s_cam=s_cam) if s_cam > 1.0 + 1e-6 else solve_pass1_from_northup(*a)
        mark("t_pnp1", t)
        return out

    def _rot_ok(p_res, cfg):
        max_yaw = getattr(cfg, "verify_max_yaw_deg", None)
        if max_yaw is not None:
            return (
                float(getattr(p_res, "tilt_diff_deg", p_res.rot_diff_deg)) <= cfg.verify_max_rot_deg
                and float(getattr(p_res, "yaw_diff_deg", 0.0)) <= float(max_yaw)
            )
        return p_res.rot_diff_deg <= cfg.verify_max_rot_deg

    def _verify_and_refine(stage_name, cand_idx, p1, R_init, z_cam_asl, require_double_lock, verify_mode="raw"):
        cfg = C()
        T.append(("verify", stage_name, cand_idx, bool(require_double_lock)))
        max_yaw_lim = float(getattr(cfg, "verify_max_yaw_deg", None) or 25.0)
        use_p1_rot = bool(getattr(cfg, "s1_veto_use_p1_rot", False))

        def _yaw_only_rot(p_obj, R_fallback):
            """Keep clean IMU gravity-aligned pitch/roll; only borrow Pass-1 yaw on compass storms (>5 deg)."""
            if not (use_p1_rot and p_obj is not None and p_obj.used_pnp):
                return R_fallback
            yd = float(getattr(p_obj, "yaw_diff_deg", 0.0))
            if 5.0 < yd <= max_yaw_lim:
                return body_to_ned(
                    p_obj.yaw_pnp_deg,
                    pitch_i + cfg.boresight_pitch_deg,
                    roll_i + cfg.boresight_roll_deg,
                ) @ R_BODY_FROM_CAM
            return R_fallback

        want_bnd = bool(getattr(cfg, "b7_dem_patch_polish", False) and getattr(cfg, "opt_share_b7_render", False))
        if require_double_lock:
            alt_tol_m = cfg.verify_alt_abs_tol_m + cfg.verify_alt_rel_tol * float(alt_i)
            if _ops_over(ops, 23.1, cfg):
                return None
            vkeys_15 = (verify_mode, "ff_dde") if verify_mode not in ("raw", "ff_dde") else ("raw", "ff_dde")
            vkeys_10 = ("raw", "ff_dde")
            q_views_15 = [modes[vkeys_15[0]], modes[vkeys_15[1]]]
            q_views_10 = [modes["raw"], modes["ff_dde"]]
            p_ver, p_pol, ok_dl, bundle_last = None, None, False, None
            up_used, views_used, vkeys_used = cfg.rc_up, q_views_15, vkeys_15
            allow_up10 = stage_name in ("stage2a_ff065", "stage2a_raw065", "stage2c_quad_ff065")
            is_quad = stage_name in ("stage2c_quad_ff065", "stage2d_quad_raw15")
            min_dl_inl = int(getattr(cfg, "s2cd_verify_min_pnp_inliers", cfg.verify_min_pnp_inliers)) if is_quad else int(cfg.verify_min_pnp_inliers)
            min_dl_occ = float(getattr(cfg, "s2cd_verify_min_grid_occ", cfg.verify_min_grid_occ)) if is_quad else float(cfg.verify_min_grid_occ)
            max_reproj = float(cfg.verify_max_reproj_px) * s_cam
            max_pol_px = float(cfg.verify_max_pol_px) * s_cam
            rc_max_px = float(cfg.rc_max_reproj_px) * s_cam
            trials = [(cfg.rc_up, q_views_15, vkeys_15)] + ([(1.0, q_views_10, vkeys_10)] if allow_up10 else [])
            for ti, (try_up, try_views, try_vkeys) in enumerate(trials):
                if ti > 0 and _ops_over(ops, 22.4, cfg):
                    break
                if _ops_over(ops, 23.1, cfg):
                    break
                if budget.late(stage_name + ":verify", "rc"):
                    break
                ops["rc_dual"] += 1
                t = time.time()
                pv_i, pp_i, occ_i, agl_exp_i, bnd_i = _pass2(
                    "rc", matcher, maps, dem, try_views, q_val, K,
                    yaw_i, pitch_i, roll_i, alt_i,
                    p1.est_lat, p1.est_lon, R_init, z_cam_asl, cfg,
                    up_override=try_up, return_both_unstrat_and_strat=True,
                    filter_threshold=0.05, view_keys=try_vkeys, want_bundle=want_bnd,
                )
                mark("t_rc_verify", t)
                pol_px_ok = bool(pp_i is not None and pp_i.used_pnp and pp_i.reproj_med_px <= max_pol_px)
                ok_i = bool(
                    pv_i is not None and pv_i.used_pnp
                    and pv_i.n_pnp_inliers >= min_dl_inl
                    and pv_i.reproj_med_px <= max_reproj
                    and pol_px_ok
                    and occ_i >= min_dl_occ
                    and abs(pv_i.cam_agl_m - agl_exp_i) <= alt_tol_m
                    and _rot_ok(pv_i, cfg)
                )
                T.append(("rc_verify", try_up, ok_i, None if pv_i is None else int(pv_i.n_pnp_inliers)))
                if ok_i:
                    p_ver, p_pol, ok_dl, bundle_last = pv_i, pp_i, True, bnd_i
                    up_used, views_used, vkeys_used = try_up, try_views, try_vkeys
                    break
            if not ok_dl:
                return None
            p_use = p_pol if (p_pol is not None and p_pol.used_pnp and p_pol.n_pnp_inliers >= 40 and p_pol.reproj_med_px <= rc_max_px) else p_ver
            R_clean = body_to_ned(yaw_i, pitch_i + cfg.boresight_pitch_deg, roll_i + cfg.boresight_roll_deg) @ R_BODY_FROM_CAM
            polish_passes = [(up_used, views_used, vkeys_used, True)]
            if cfg.rc_polish_up > 0.0:
                if getattr(cfg, "b11_polish_view_carryover", False) and verify_mode not in ("raw", "ff_dde"):
                    pol20_vk = (verify_mode, "ff_dde")
                    pol20_v = [modes[verify_mode], modes["ff_dde"]]
                else:
                    pol20_vk = ("raw", "ff_dde")
                    pol20_v = [modes["raw"], modes["ff_dde"]]
                polish_passes.append((cfg.rc_polish_up, pol20_v, pol20_vk, False))
            for p_up, p_views, p_vkeys, check_inl_frac in polish_passes:
                budget_lim = 23.1 if p_up <= cfg.rc_up + 1e-3 else 23.0
                if _ops_over(ops, budget_lim, cfg):
                    break
                kind = "rc" if p_up <= cfg.rc_up + 1e-3 else "rc20"
                if budget.late(stage_name + ":polish", kind):
                    break
                if p_up <= cfg.rc_up + 1e-3:
                    ops["rc_dual"] += 1
                else:
                    ops["rc_dual_up20"] += 1
                z_clean = (float(cfg.takeoff_dem_m) if cfg.takeoff_dem_m is not None else float(dem.sample(p_use.est_lat, p_use.est_lon))) + float(alt_i)
                R_pol_init = _yaw_only_rot(p_use, R_clean)
                t = time.time()
                _, p_clean, _, agl_exp_b, bnd_b = _pass2(
                    kind, matcher, maps, dem, p_views, q_val, K,
                    yaw_i, pitch_i, roll_i, alt_i,
                    p_use.est_lat, p_use.est_lon, R_pol_init, z_clean, cfg,
                    up_override=p_up, return_both_unstrat_and_strat=False,
                    filter_threshold=0.10, view_keys=p_vkeys, want_bundle=want_bnd,
                )
                mark("t_rc_polish" + ("15" if kind == "rc" else "20"), t)
                took = False
                if p_clean is not None and p_clean.used_pnp:
                    shift_b_m = geodesic_m(p_clean.est_lat, p_clean.est_lon, p_use.est_lat, p_use.est_lon)
                    max_shift_b_m = 15.0 + 0.05 * float(alt_i)
                    min_inl_b = max(60, int(0.5 * p_ver.n_pnp_inliers)) if check_inl_frac else 60
                    max_px_b = min(rc_max_px, p_use.reproj_med_px + 0.10 * s_cam) if check_inl_frac else rc_max_px
                    if (
                        p_clean.n_pnp_inliers >= min_inl_b
                        and p_clean.reproj_med_px <= max_px_b
                        and abs(p_clean.cam_agl_m - agl_exp_b) <= alt_tol_m
                        and _rot_ok(p_clean, cfg)
                        and shift_b_m <= max_shift_b_m
                    ):
                        p_use = p_clean
                        bundle_last = bnd_b
                        took = True
                T.append(("polish", p_up, took))
            return {
                "answered": True, "stage": stage_name, "cand_idx": cand_idx,
                "est_lat": p_use.est_lat, "est_lon": p_use.est_lon,
                "inliers": p_ver.n_pnp_inliers, "reproj_px": p_use.reproj_med_px,
                "used_rc": True, "ops": ops, "wall_s": time.perf_counter() - t0,
                "_p_use": p_use, "_bundle": bundle_last,
            }
        else:
            s1_alt_tol_m = cfg.s1_veto_alt_abs_tol_m + cfg.s1_veto_alt_rel_tol * float(alt_i)
            s1_max_px = float(cfg.s1_veto_max_reproj_px) * s_cam
            rc_max_px = float(cfg.rc_max_reproj_px) * s_cam
            s1_min_occ = float(getattr(cfg, "s1_veto_min_grid_occ", 0.0) or 0.0)
            if budget.late(stage_name + ":veto", "rc"):
                return None
            ops["rc_dual"] += 1
            R_clean = body_to_ned(yaw_i, pitch_i + cfg.boresight_pitch_deg, roll_i + cfg.boresight_roll_deg) @ R_BODY_FROM_CAM
            R_veto_init = _yaw_only_rot(p1, R_clean)
            z_clean = (float(cfg.takeoff_dem_m) if cfg.takeoff_dem_m is not None else float(dem.sample(p1.est_lat, p1.est_lon))) + float(alt_i)
            t = time.time()
            p2_ver, p2, occ2, agl_exp2, bundle_last = _pass2(
                "rc", matcher, maps, dem, [modes["raw"], modes["ff_dde"]], q_val, K,
                yaw_i, pitch_i, roll_i, alt_i,
                p1.est_lat, p1.est_lon, R_veto_init, z_clean, cfg,
                up_override=cfg.rc_up, return_both_unstrat_and_strat=True,
                filter_threshold=0.10, view_keys=("raw", "ff_dde"), want_bundle=want_bnd,
            )
            mark("t_rc_veto", t)
            ok_s1_veto = bool(
                p2_ver is not None and p2_ver.used_pnp
                and p2_ver.n_pnp_inliers >= cfg.s1_veto_min_pnp_inliers
                and p2_ver.reproj_med_px <= s1_max_px
                and occ2 >= s1_min_occ
                and abs(p2_ver.cam_agl_m - agl_exp2) <= s1_alt_tol_m
            )
            T.append(("veto", ok_s1_veto, None if p2_ver is None else int(p2_ver.n_pnp_inliers)))
            if not ok_s1_veto:
                return None
            ok_ref = bool(
                cfg.rc_enabled and p2 is not None and p2.used_pnp
                and p2.n_pnp_inliers >= cfg.rc_min_inliers_refine
                and p2.reproj_med_px <= rc_max_px
            )
            p_use = p2 if ok_ref else p2_ver
            if cfg.rc_polish_up > 0.0 and not _ops_over(ops, 23.0, cfg) and not budget.late(stage_name + ":polish", "rc20"):
                ops["rc_dual_up20"] += 1
                z_clean2 = (float(cfg.takeoff_dem_m) if cfg.takeoff_dem_m is not None else float(dem.sample(p_use.est_lat, p_use.est_lon))) + float(alt_i)
                R_pol2_init = _yaw_only_rot(p_use, R_clean)
                t = time.time()
                _, p_pol2, _, agl_exp_p2, bnd_p2 = _pass2(
                    "rc20", matcher, maps, dem, [modes["raw"], modes["ff_dde"]], q_val, K,
                    yaw_i, pitch_i, roll_i, alt_i,
                    p_use.est_lat, p_use.est_lon, R_pol2_init, z_clean2, cfg,
                    up_override=cfg.rc_polish_up, return_both_unstrat_and_strat=False,
                    filter_threshold=0.10, view_keys=("raw", "ff_dde"), want_bundle=want_bnd,
                )
                mark("t_rc_polish20", t)
                took = False
                if p_pol2 is not None and p_pol2.used_pnp:
                    shift_p2_m = geodesic_m(p_pol2.est_lat, p_pol2.est_lon, p_use.est_lat, p_use.est_lon)
                    max_shift_p2_m = 15.0 + 0.05 * float(alt_i)
                    if (
                        p_pol2.n_pnp_inliers >= 60
                        and p_pol2.reproj_med_px <= rc_max_px
                        and abs(p_pol2.cam_agl_m - agl_exp_p2) <= s1_alt_tol_m
                        and _rot_ok(p_pol2, cfg)
                        and shift_p2_m <= max_shift_p2_m
                    ):
                        p_use = p_pol2
                        bundle_last = bnd_p2
                        took = True
                T.append(("polish", cfg.rc_polish_up, took))
            return {
                "answered": True, "stage": stage_name, "cand_idx": cand_idx,
                "est_lat": p_use.est_lat, "est_lon": p_use.est_lon,
                "inliers": p2_ver.n_pnp_inliers, "reproj_px": p_use.reproj_med_px,
                "used_rc": True, "ops": ops, "wall_s": time.perf_counter() - t0,
                "_p_use": p_use, "_bundle": bundle_last,
            }

    def _fin(out):
        p_use = out.pop("_p_use", None)
        bundle = out.pop("_bundle", None)
        cfg_f = C()
        if out.get("answered") and p_use is not None and getattr(cfg_f, "b7_dem_patch_polish", False):
            from . import t12_ops
            b7_view = modes.get("ff_clahe", modes["raw"])
            p_b7, b7_info = t12_ops.run_b7_dem_patch_polish(
                maps, dem, b7_view, q_val, K,
                yaw_i, pitch_i, roll_i, alt_i, lat_sc, lon_sc, p_use, cfg_f,
                render_bundle=bundle if getattr(cfg_f, "opt_share_b7_render", False) else None,
                budget=budget, mark=mark,
                up=float(getattr(cfg_f, "b7_up", 1.5)),
                grid_n=int(getattr(cfg_f, "b7_grid_n", 4)),
                patch_frac=float(getattr(cfg_f, "b7_patch_frac", 0.22)),
                search_px_base=float(getattr(cfg_f, "b7_search_px", 14.0)),
                min_patch_score=float(getattr(cfg_f, "b7_min_score", 0.25)),
                min_valid_patches=int(getattr(cfg_f, "b7_min_valid", 12)),
                min_inlier_frac=float(getattr(cfg_f, "b7_min_inl_frac", 0.50)),
                max_reproj_base_px=float(getattr(cfg_f, "b7_max_reproj", 1.8)),
                min_occ=float(getattr(cfg_f, "b7_min_occ", 0.50)),
            )
            out["b7"] = b7_info
            if b7_info.get("b7_applied"):
                out["est_lat"] = float(p_b7.est_lat)
                out["est_lon"] = float(p_b7.est_lon)
                out["reproj_px"] = float(p_b7.reproj_med_px)
            out["wall_s"] = time.perf_counter() - t0
        out.update(fast=holder["fast"], refused=list(budget.refused))
        return out

    def _start(where, up):
        """Wall clock: may a candidate (its match + one projection pass) start? (his code has no such check)"""
        return not budget.late(where, _match_kind(up), "rc")

    cfg = C()
    # ---- STAGE 1: 1.0x raw north-up, k = 1..s1_k ----
    s1_cands = cands_latlon[: cfg.s1_k]
    s1_outs = []
    gd_s1 = None
    if s1_cands and _start("stage1", 1.0):
        qp_s1, _ = _ensure_qprep("raw", 1.0)
        gd_s1 = qp_s1["geo_d"]
        for idx, (la, lo) in enumerate(s1_cands):
            if idx > 0 and not _start("stage1", 1.0):
                break
            ck1 = (round(la, 7), round(lo, 7))
            if ck1 not in fcache["s1_crops"]:
                t = time.time()
                fcache["s1_crops"][ck1] = maps.render(float(la), float(lo), gd_s1["g_m"], gd_s1["wc"], gd_s1["hc"])
                mark("t_render", t)
            res, detail, geo_d = _match_nu(
                "s1", "raw", 1.0, la, lo, ft=0.10,
                crop_override=fcache["s1_crops"][ck1], is_fresh_render=True,
            )
            s1_outs.append((idx, la, lo, res, detail, geo_d))
            if int(res["fail"]) == 0 and int(res["inliers"]) >= cfg.s1_thr and math.isfinite(res["est_lat"]):
                p1, R_i, z_asl = _pass1(res, detail, geo_d, _get_nu("raw")["info"], K, la, lo, yaw_i, pitch_i, roll_i, alt_i, dem, cfg)
                out = _verify_and_refine("stage1", idx, p1, R_i, z_asl, require_double_lock=False)
                if out is not None:
                    return _fin(out)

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
            p1, R_i, z_asl = _pass1(best[3], best[4], best[5], _get_nu("raw")["info"], K, best[1], best[2], yaw_i, pitch_i, roll_i, alt_i, dem, cfg)
            out = _verify_and_refine("stage1_b_inside", best[0], p1, R_i, z_asl, require_double_lock=False)
            if out is not None:
                return _fin(out)

    # fast fallback (T_FAST_*): the stages from here on run the fast tier's configuration
    if cfg_fast is not None and fast_left_s2 and budget.left() < fast_left_s2:
        holder["cfg"], holder["fast"] = cfg_fast, "s2"
        T.append(("fast", "s2"))
    cfg = C()

    # ---- BLOCK C: Fast non-shifted 1.5x glow-removed fallback (T8 only, k=4) ----
    if cfg.s2_up15_k > 0:
        for idx, (la, lo) in enumerate(cands_latlon[: cfg.s2_up15_k]):
            if not _start("stage2_up15_ff", cfg.s2_up15_scale):
                break
            res, detail, geo_d = _match_nu(
                "s2_up15_ff", cfg.s2_up15_mode, cfg.s2_up15_scale, la, lo,
                ft=cfg.s2_up15_ft, is_fresh_render=True,
            )
            fv = int(res["fail"])
            if fv >= 0 and (fv & ~9) == 0 and int(res["inliers"]) >= cfg.s2_up15_thr and math.isfinite(res["est_lat"]):
                p1, R_i, z_asl = _pass1(res, detail, geo_d, _get_nu(cfg.s2_up15_mode)["info"], K, la, lo, yaw_i, pitch_i, roll_i, alt_i, dem, cfg)
                out = _verify_and_refine("stage2_up15_ff", idx, p1, R_i, z_asl, require_double_lock=True, verify_mode=cfg.s2_up15_mode)
                if out is not None:
                    return _fin(out)

    # ---- BLOCK 2 (Stage 2a): 0.65x zoom-out reusing S1 crops & cached crop DISK (T9, T10) ----
    if cfg.s2a_enabled and cands_latlon and _start("stage2a_ff065", cfg.s2a_scale):
        if gd_s1 is None:
            gd_s1 = _get_geo(1.0)
        qp_2a, _ = _ensure_qprep("ff_clahe", cfg.s2a_scale)
        gd_065 = qp_2a["geo_d"]
        wc6, hc6 = gd_065["wc"], gd_065["hc"]
        stop_2a = False
        for mode_2a, k_2a, st_2a in [("ff_clahe", cfg.s2a_k_ff, "stage2a_ff065"), ("raw", cfg.s2a_k_raw, "stage2a_raw065")]:
            if stop_2a:
                break
            for idx, (la, lo) in enumerate(cands_latlon[: k_2a]):
                if not _start(st_2a, cfg.s2a_scale):
                    stop_2a = True
                    break
                ck1 = (round(la, 7), round(lo, 7))
                s1_pair = fcache["s1_crops"].get(ck1)
                is_fresh = False
                if s1_pair is None:
                    t = time.time()
                    s1_pair = maps.render(float(la), float(lo), gd_s1["g_m"], gd_s1["wc"], gd_s1["hc"])
                    fcache["s1_crops"][ck1] = s1_pair
                    is_fresh = True
                    mark("t_render", t)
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
                    p1, R_i, z_asl = _pass1(res, detail, geo_d, _get_nu(mode_2a)["info"], K, la, lo, yaw_i, pitch_i, roll_i, alt_i, dem, cfg)
                    out = _verify_and_refine(st_2a, idx, p1, R_i, z_asl, require_double_lock=True, verify_mode=mode_2a)
                    if out is not None:
                        return _fin(out)

    # ---- BLOCK 3 (Stage 2b): Deeper coarse ranks after Stage 1 (never re-running ranks already checked in Stage 1) ----
    s2b_start = max(int(cfg.s1_k), len(s1_outs))
    if cfg.s2b_enabled and cfg.s2b_k_tail_max > s2b_start:
        for idx in range(s2b_start, min(cfg.s2b_k_tail_max, len(cands_latlon))):
            if not _start("stage2b_tail_raw", 1.0):
                break
            la, lo = cands_latlon[idx]
            res, detail, geo_d = _match_nu("s2b_tail", "raw", 1.0, la, lo, ft=0.05, is_fresh_render=True)
            fv = int(res["fail"])
            if fv >= 0 and (fv & ~9) == 0 and int(res["inliers"]) >= cfg.s2b_thr and math.isfinite(res["est_lat"]):
                p1, R_i, z_asl = _pass1(res, detail, geo_d, _get_nu("raw")["info"], K, la, lo, yaw_i, pitch_i, roll_i, alt_i, dem, cfg)
                out = _verify_and_refine("stage2b_tail_raw", idx, p1, R_i, z_asl, require_double_lock=True, verify_mode="raw")
                if out is not None:
                    return _fin(out)

    # ---- BLOCK 4 (Stage 2c & 2d): 4-corner shifted crops (T10; T11 gated by FOV-invariant footprint width or alt) ----
    if cfg_fast is not None and not holder["fast"] and fast_left_s2 and budget.left() < fast_left_s2:
        holder["cfg"], holder["fast"] = cfg_fast, "s2cd"
        T.append(("fast", "s2cd"))
    cfg = C()
    s2cd_min_fp = float(getattr(cfg, "s2cd_min_footprint_m", 0.0) or 0.0)
    s2cd_min_alt = float(getattr(cfg, "s2cd_min_alt_m", 0.0) or 0.0)
    w_fp_m = float(alt_i) * float(q_val.shape[1]) / max(float(K[0, 0]), 1.0)
    s2cd_gate_ok = (w_fp_m >= s2cd_min_fp) if s2cd_min_fp > 0.0 else (alt_i >= s2cd_min_alt)

    use_bigpatch_batch = bool(
        getattr(cfg, "quad_bigpatch_batch", False)
        and hasattr(matcher, "extract_bigpatch_corners")
        and hasattr(matcher, "match_feats_batch")
    )

    def _start_quad(where, up, la, lo, sh_frac):
        ck_q, _ = _quad_cache_key(la, lo, up, sh_frac)
        m_cost = "match_quad" if use_bigpatch_batch else _match_kind(up)
        if ck_q not in fcache["quad_patches"]:
            return not budget.late(where + ":render", "render_quad", m_cost, "rc")
        return not budget.late(where, m_cost, "rc")

    if cfg.s2c_enabled and s2cd_gate_ok:
        stop_c = False
        for idx, (la, lo) in enumerate(cands_latlon[: cfg.s2c_k]):
            if stop_c or _ops_over(ops, 22.9, cfg):
                break
            if not _start_quad("stage2c_quad_ff065", cfg.s2a_scale, la, lo, cfg.s2c_shift_frac):
                break
            batched = (
                _match_quad_bigpatch_batch("s2c_quad", "ff_clahe", cfg.s2a_scale, la, lo, cfg.s2c_shift_frac, ft=0.05)
                if use_bigpatch_batch else None
            )
            if batched is not None:
                for la_s, lo_s, res, detail, geo_d in batched:
                    fv = int(res["fail"])
                    if fv >= 0 and (fv & ~9) == 0 and int(res["inliers"]) >= cfg.s2c_thr and math.isfinite(res["est_lat"]):
                        p1, R_i, z_asl = _pass1(res, detail, geo_d, _get_nu("ff_clahe")["info"], K, la_s, lo_s, yaw_i, pitch_i, roll_i, alt_i, dem, cfg)
                        out = _verify_and_refine("stage2c_quad_ff065", idx, p1, R_i, z_asl, require_double_lock=True, verify_mode="ff_clahe")
                        if out is not None:
                            return _fin(out)
                continue
            slices = _get_quad_slices(la, lo, cfg.s2a_scale, cfg.s2c_shift_frac)
            for la_s, lo_s, sl_i, sl_m in slices:
                if _ops_over(ops, 22.9, cfg):
                    break
                if not _start("stage2c_quad_ff065", cfg.s2a_scale):
                    stop_c = True
                    break
                res, detail, geo_d = _match_nu("s2c_quad", "ff_clahe", cfg.s2a_scale, la_s, lo_s, ft=0.05, crop_override=(sl_i, sl_m), is_fresh_render=False)
                fv = int(res["fail"])
                if fv >= 0 and (fv & ~9) == 0 and int(res["inliers"]) >= cfg.s2c_thr and math.isfinite(res["est_lat"]):
                    p1, R_i, z_asl = _pass1(res, detail, geo_d, _get_nu("ff_clahe")["info"], K, la_s, lo_s, yaw_i, pitch_i, roll_i, alt_i, dem, cfg)
                    out = _verify_and_refine("stage2c_quad_ff065", idx, p1, R_i, z_asl, require_double_lock=True, verify_mode="ff_clahe")
                    if out is not None:
                        return _fin(out)

    if cfg.s2d_enabled and s2cd_gate_ok:
        hit_deadline = False
        for idx, (la, lo) in enumerate(cands_latlon[: cfg.s2d_k]):
            if hit_deadline or _ops_over(ops, 22.9, cfg):
                break
            if not _start_quad("stage2d_quad_raw15", cfg.s2d_scale, la, lo, cfg.s2d_shift_frac):
                break
            batched = (
                _match_quad_bigpatch_batch("s2d_quad", "raw", cfg.s2d_scale, la, lo, cfg.s2d_shift_frac, ft=0.05)
                if use_bigpatch_batch else None
            )
            if batched is not None:
                for la_s, lo_s, res, detail, geo_d in batched:
                    fv = int(res["fail"])
                    if fv >= 0 and (fv & ~9) == 0 and int(res["inliers"]) >= cfg.s2d_thr and math.isfinite(res["est_lat"]):
                        p1, R_i, z_asl = _pass1(res, detail, geo_d, _get_nu("raw")["info"], K, la_s, lo_s, yaw_i, pitch_i, roll_i, alt_i, dem, cfg)
                        out = _verify_and_refine("stage2d_quad_raw15", idx, p1, R_i, z_asl, require_double_lock=True, verify_mode="raw")
                        if out is not None:
                            return _fin(out)
                continue
            slices = _get_quad_slices(la, lo, cfg.s2d_scale, cfg.s2d_shift_frac)
            for la_s, lo_s, sl_i, sl_m in slices:
                if _ops_over(ops, 22.9, cfg):
                    hit_deadline = True
                    break
                if not _start("stage2d_quad_raw15", cfg.s2d_scale):
                    hit_deadline = True
                    break
                res, detail, geo_d = _match_nu("s2d_quad", "raw", cfg.s2d_scale, la_s, lo_s, ft=0.05, crop_override=(sl_i, sl_m), is_fresh_render=False)
                fv = int(res["fail"])
                if fv >= 0 and (fv & ~9) == 0 and int(res["inliers"]) >= cfg.s2d_thr and math.isfinite(res["est_lat"]):
                    p1, R_i, z_asl = _pass1(res, detail, geo_d, _get_nu("raw")["info"], K, la_s, lo_s, yaw_i, pitch_i, roll_i, alt_i, dem, cfg)
                    out = _verify_and_refine("stage2d_quad_raw15", idx, p1, R_i, z_asl, require_double_lock=True, verify_mode="raw")
                    if out is not None:
                        return _fin(out)

    # ---- STAGE 2e (T12 B6): Gradient-orientation alignment -> hardened 3D Double-Lock ----
    cfg = C()
    if getattr(cfg, "b6_stage2e_orient_rc", False):
        from . import t12_ops
        want_b7_bnd = bool(getattr(cfg, "b7_dem_patch_polish", False) and getattr(cfg, "opt_share_b7_render", False))
        b6_ret = t12_ops.run_b6_stage2e_orient_rc(
            env, q, meta, g, lat_sc, lon_sc, cands_latlon, cfg, fcache, ops,
            global_peaks_uav=global_peaks_uav, budget=budget, mark=mark,
            return_render_bundle=want_b7_bnd,
        )
        if b6_ret is not None:
            out_b6, p_b6, bnd_b6 = b6_ret
            out_b6["_p_use"] = p_b6
            out_b6["_bundle"] = bnd_b6
            out_b6["b6_s"] = round(float(out_b6.get("wall_s", 0.0)), 4)
            out_b6["wall_s"] = time.perf_counter() - t0
            return _fin(out_b6)

    return _fin({
        "answered": False, "stage": "rejected", "cand_idx": -1,
        "est_lat": float("nan"), "est_lon": float("nan"),
        "inliers": 0, "reproj_px": float("nan"),
        "used_rc": False, "ops": ops, "wall_s": time.perf_counter() - t0,
        "s1": [(x[0], int(x[3]["inliers"]), int(x[3]["fail"])) for x in s1_outs],
    })


def body_to_ned_q(yaw, pitch, roll):
    """His R_m = vquery.body_to_ned(...) @ vquery.R_BODY_FROM_CAM (cre/vendor/query.py == sd/query.py)."""
    from . import query
    return query.body_to_ned(yaw, pitch, roll) @ query.R_BODY_FROM_CAM


def _ops_over(ops, limit, cfg=None):
    """His op-model limit (T_OPS_BUDGET): modelled Orin fine time > limit. Disabled when cfg.ops_budget_enabled=False."""
    from . import settings
    if cfg is not None and not getattr(cfg, "ops_budget_enabled", True):
        return False
    return bool(settings.T_OPS_BUDGET) and calibrated_orin_nx_15w_s(ops) > limit
