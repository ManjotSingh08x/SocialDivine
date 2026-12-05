#!/usr/bin/env python3
"""Zero-Loss Local Redundancy Optimizations (OPT-6, OPT-7, OPT-8) for T12 on Jetson Orin NX 15W.

Strictly sandboxed inside coarse-retrieval-explore/T12/ (ZERO edits to submission/ or t12_blocks.py).
Extends OPT-1..5 already implemented in t12_blocks.py with three additional Jetson-focused speedups
that preserve numerical parity (< 1e-4 max diff) while reducing Python/OpenCV call overhead,
unified-memory NvMap churn under 2 GPU cores, and redundant GeoTIFF disk reads:

  OPT-6 : Batched GPU/FFT/Conv2D patch orientation correlation for B7 (5x5 = 25 patches) + single
          2D summed-area table for local map energy, with automatic CPU OpenCV fallback.
  OPT-7 : Fused algebraic gradient-orientation + scaled half-precision map energy + reusable
          precomputed `Gi` buffer + zero-energy template pre-filtering + in-place single-buffer
          FFT sweep + OOM-safe row-chunked separable peak extraction for B2 DSMAC sweeps.
  OPT-8 : Stage-1 / Quad-patch -> Stage-2e (`B6`) `maps.render` satellite crop reuse from
          `fcache["s1_crops"]` and `fcache["quad_patches"]`, avoiding redundant GeoTIFF reads.
"""
from __future__ import annotations

import os

# Single-thread BLAS / OMP discipline BEFORE numpy / cv2 / torch imports
for _env_var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import gc
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

cv2.setNumThreads(1)
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

# Resolve sibling submission/code and T12 paths dynamically (no hardcoded user paths)
_T12_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _T12_DIR.parent.parent
_SUBMISSION_CODE = _REPO_ROOT / "submission" / "code"
for _p in (str(_T12_DIR), str(_SUBMISSION_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sd import blas as sd_blas
from sd import dsmac as sd_dsmac
from sd import geo
from sd import kernels as sd_kernels
from sd import query as sd_query
from sd import settings
from sd import ttiers
from sd.handcrafted import next_fast_len
from sd.pnp_pose import R_BODY_FROM_CAM, body_to_ned
from sd.render_compare_pnp import (
    bilinear_sample_3d,
    render_dem_perspective,
    solve_dem_map_pnp,
    wgs84_latlon_to_local,
    wgs84_local_to_latlon,
)

import t12_blocks as tb

sd_blas.set_threads(1)


# ---------------------------------------------------------------------------
# OPT-6: Batched GPU/FFT/Conv2D Patch Orientation Correlation for B7
# ---------------------------------------------------------------------------

def _box_sum_2d(arr: np.ndarray, ph: int, pw: int) -> np.ndarray:
    """Exact 2D sliding-window box sum of shape `(H - ph + 1, W - pw + 1)` via float64 integral image."""
    h, w = arr.shape
    sat = np.zeros((h + 1, w + 1), dtype=np.float64)
    np.cumsum(np.cumsum(arr.astype(np.float64, copy=False), axis=0), axis=1, out=sat[1:, 1:])
    box = sat[ph:, pw:] - sat[:-ph, pw:] - sat[ph:, :-pw] + sat[:-ph, :-pw]
    np.maximum(box, 0.0, out=box)
    return box.astype(np.float32)


def _correlate_b7_cv2_fallback(
    ws_ri: np.ndarray,
    tq_ri: np.ndarray,
    e_loc_batch: np.ndarray,
    eq_sum_arr: np.ndarray,
) -> np.ndarray:
    """Reference CPU OpenCV matchTemplate correlation over pre-sliced patch batches."""
    n = ws_ri.shape[0]
    out_h, out_w = e_loc_batch.shape[1], e_loc_batch.shape[2]
    out = np.empty((n, out_h, out_w), dtype=np.float32)
    for i in range(n):
        num = (
            cv2.matchTemplate(ws_ri[i, 0], tq_ri[i, 0], cv2.TM_CCORR)
            + cv2.matchTemplate(ws_ri[i, 1], tq_ri[i, 1], cv2.TM_CCORR)
        )
        out[i] = num / np.sqrt(np.maximum(e_loc_batch[i] * float(eq_sum_arr[i]), 1e-8))
    return out


def correlate_b7_patches_opt6(
    Cq: np.ndarray,
    Eq: np.ndarray,
    Cs: np.ndarray,
    Es: np.ndarray,
    qm_up: np.ndarray,
    M_r: np.ndarray,
    xs_c: np.ndarray,
    ys_c: np.ndarray,
    pw: int,
    ph: int,
    sr: int,
    *,
    device: Optional[torch.device] = None,
    backend: str = "auto",
) -> Tuple[np.ndarray, List[Tuple[int, int, float]], str]:
    """OPT-6: Vectorized batched patch orientation correlation for B7 (5x5 = 25 patches in ONE call).

    Replaces B7's sequential 25x3 OpenCV `matchTemplate` loop with:
      1. One float64 2D integral image for all 25 local satellite gradient energies `e_loc`.
      2. One batched GPU/CPU `torch.fft.rfft2` (for large patches) or grouped `F.conv2d(..., groups=N)`
         (for small patches `ph * pw <= 256`) summing real and imaginary channels before inverse FFT.
      3. Automatic fallback to CPU OpenCV `matchTemplate` if GPU raises OOM or runtime errors.

    Returns `(S_cc_batch, patch_meta, backend_used)` where `S_cc_batch` has shape `(N, 2*sr+1, 2*sr+1)`
    and `patch_meta` is `[(cx, cy, eq_sum), ...]`.
    """
    H_r, W_r = Cq.shape
    half_w, half_h = pw // 2, ph // 2
    hs = ph + 2 * sr
    ws = pw + 2 * sr
    out_h = 2 * sr + 1
    out_w = 2 * sr + 1

    # Single O(H*W) integral image replaces all 25 matchTemplate(es_w, ones) calls
    es_box = _box_sum_2d(Es, ph, pw)

    coords: List[Tuple[int, int, int, int, int, int, float]] = []
    for yc in ys_c:
        cy = int(round(float(yc)))
        y0, y1 = cy - half_h, cy - half_h + ph
        sy0, sy1 = y0 - sr, y1 + sr
        if sy0 < 0 or sy1 > H_r:
            continue
        for xc in xs_c:
            cx = int(round(float(xc)))
            x0, x1 = cx - half_w, cx - half_w + pw
            sx0, sx1 = x0 - sr, x1 + sr
            if sx0 < 0 or sx1 > W_r:
                continue
            if float(qm_up[y0:y1, x0:x1].mean()) < 0.75 or float(M_r[sy0:sy1, sx0:sx1].mean()) < 0.75:
                continue
            eq_sum = float(Eq[y0:y1, x0:x1].sum())
            if eq_sum < 1e-4:
                continue
            coords.append((cx, cy, x0, y0, sx0, sy0, eq_sum))

    n = len(coords)
    if n == 0:
        return np.empty((0, out_h, out_w), dtype=np.float32), [], "empty"

    if backend == "cv2":
        ws_ri = np.empty((n, 2, hs, ws), dtype=np.float32)
        tq_ri = np.empty((n, 2, ph, pw), dtype=np.float32)
        e_loc_batch = np.empty((n, out_h, out_w), dtype=np.float32)
        eq_sum_arr = np.empty((n,), dtype=np.float32)
        patch_meta: List[Tuple[int, int, float]] = []
        cs_real, cs_imag = Cs.real, Cs.imag
        cq_real, cq_imag = Cq.real, Cq.imag
        for i, (cx, cy, x0, y0, sx0, sy0, eq_sum) in enumerate(coords):
            ws_ri[i, 0] = cs_real[sy0 : sy0 + hs, sx0 : sx0 + ws]
            ws_ri[i, 1] = cs_imag[sy0 : sy0 + hs, sx0 : sx0 + ws]
            tq_ri[i, 0] = cq_real[y0 : y0 + ph, x0 : x0 + pw]
            tq_ri[i, 1] = cq_imag[y0 : y0 + ph, x0 : x0 + pw]
            e_loc_batch[i] = es_box[sy0 : sy0 + out_h, sx0 : sx0 + out_w]
            eq_sum_arr[i] = eq_sum
            patch_meta.append((cx, cy, eq_sum))
        return _correlate_b7_cv2_fallback(ws_ri, tq_ri, e_loc_batch, eq_sum_arr), patch_meta, "cv2"

    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chosen = backend
    if chosen == "auto":
        if dev.type == "cpu":
            chosen = "cv2"
        else:
            chosen = "conv2d" if (ph * pw <= 256) else "rfft2"

    patch_meta = [(cx, cy, eq_sum) for (cx, cy, _x0, _y0, _sx0, _sy0, eq_sum) in coords]

    if chosen == "cv2":
        ws_ri = np.empty((n, 2, hs, ws), dtype=np.float32)
        tq_ri = np.empty((n, 2, ph, pw), dtype=np.float32)
        e_loc_batch = np.empty((n, out_h, out_w), dtype=np.float32)
        eq_sum_arr = np.empty((n,), dtype=np.float32)
        cs_real, cs_imag = Cs.real, Cs.imag
        cq_real, cq_imag = Cq.real, Cq.imag
        for i, (_cx, _cy, x0, y0, sx0, sy0, eq_sum) in enumerate(coords):
            ws_ri[i, 0] = cs_real[sy0 : sy0 + hs, sx0 : sx0 + ws]
            ws_ri[i, 1] = cs_imag[sy0 : sy0 + hs, sx0 : sx0 + ws]
            tq_ri[i, 0] = cq_real[y0 : y0 + ph, x0 : x0 + pw]
            tq_ri[i, 1] = cq_imag[y0 : y0 + ph, x0 : x0 + pw]
            e_loc_batch[i] = es_box[sy0 : sy0 + out_h, sx0 : sx0 + out_w]
            eq_sum_arr[i] = eq_sum
        return _correlate_b7_cv2_fallback(ws_ri, tq_ri, e_loc_batch, eq_sum_arr), patch_meta, "cv2:cpu"

    try:
        with torch.inference_mode():
            # Upload full Cs, Cq, es_box ONCE and slice patches directly on device (avoids 25 CPU copies + 3 H2D bursts)
            cs_t = torch.from_numpy(np.ascontiguousarray(Cs)).to(dev)
            cq_t = torch.from_numpy(np.ascontiguousarray(Cq)).to(dev)
            eb_t = torch.from_numpy(es_box).to(dev)
            cs_ri = torch.stack((cs_t.real, cs_t.imag), dim=0)
            cq_ri = torch.stack((cq_t.real, cq_t.imag), dim=0)
            del cs_t, cq_t

            ws_t = torch.stack([cs_ri[:, sy0 : sy0 + hs, sx0 : sx0 + ws] for (_cx, _cy, _x0, _y0, sx0, sy0, _e) in coords], dim=0)
            tq_t = torch.stack([cq_ri[:, y0 : y0 + ph, x0 : x0 + pw] for (_cx, _cy, x0, y0, _sx0, _sy0, _e) in coords], dim=0)
            e_loc_t = torch.stack([eb_t[sy0 : sy0 + out_h, sx0 : sx0 + out_w] for (_cx, _cy, _x0, _y0, sx0, sy0, _e) in coords], dim=0)
            eq_t = torch.tensor([c[6] for c in coords], dtype=torch.float32, device=dev)[:, None, None]
            del cs_ri, cq_ri, eb_t

            if chosen == "conv2d":
                num_t = F.conv2d(ws_t.reshape(1, 2 * n, hs, ws), tq_t, groups=n)[0]
            else:
                fft_shape = (next_fast_len(hs), next_fast_len(ws))
                fw = torch.fft.rfft2(ws_t, s=fft_shape)
                ft = torch.fft.rfft2(tq_t, s=fft_shape)
                cross = (fw * torch.conj(ft)).sum(dim=1)
                del fw, ft
                num_t = torch.fft.irfft2(cross, s=fft_shape)[:, :out_h, :out_w]
                del cross
            del ws_t, tq_t

            denom_t = torch.sqrt(torch.clamp(e_loc_t * eq_t, min=1e-8))
            s_cc_t = num_t / denom_t
            s_cc_batch = s_cc_t.detach().cpu().numpy()
            del num_t, e_loc_t, eq_t, denom_t, s_cc_t
        return s_cc_batch, patch_meta, f"{chosen}:{dev.type}"
    except (torch.OutOfMemoryError, RuntimeError):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ws_ri = np.empty((n, 2, hs, ws), dtype=np.float32)
        tq_ri = np.empty((n, 2, ph, pw), dtype=np.float32)
        e_loc_batch = np.empty((n, out_h, out_w), dtype=np.float32)
        eq_sum_arr = np.empty((n,), dtype=np.float32)
        cs_real, cs_imag = Cs.real, Cs.imag
        cq_real, cq_imag = Cq.real, Cq.imag
        for i, (_cx, _cy, x0, y0, sx0, sy0, eq_sum) in enumerate(coords):
            ws_ri[i, 0] = cs_real[sy0 : sy0 + hs, sx0 : sx0 + ws]
            ws_ri[i, 1] = cs_imag[sy0 : sy0 + hs, sx0 : sx0 + ws]
            tq_ri[i, 0] = cq_real[y0 : y0 + ph, x0 : x0 + pw]
            tq_ri[i, 1] = cq_imag[y0 : y0 + ph, x0 : x0 + pw]
            e_loc_batch[i] = es_box[sy0 : sy0 + out_h, sx0 : sx0 + out_w]
            eq_sum_arr[i] = eq_sum
        return _correlate_b7_cv2_fallback(ws_ri, tq_ri, e_loc_batch, eq_sum_arr), patch_meta, "cv2_fallback"


def run_b7_dem_patch_polish_opt6(
    maps: Any,
    dem: Any,
    q_view: np.ndarray,
    q_valid: np.ndarray,
    K: np.ndarray,
    yaw_i: float,
    pitch_i: float,
    roll_i: float,
    alt_i: float,
    lat_sc: float,
    lon_sc: float,
    init_pose: Any,
    cfg: Any,
    *,
    render_bundle: Optional[Dict[str, Any]] = None,
    up: float = 1.5,
    grid_n: int = 5,
    patch_frac: float = 0.22,
    search_px_base: float = 14.0,
    min_patch_score: float = 0.20,
    min_valid_patches: int = 12,
    min_inlier_frac: float = 0.55,
    max_reproj_base_px: float = 1.8,
    min_occ: float = 0.50,
    max_shift_rel_alt: float = 0.08,
    device: Optional[torch.device] = None,
    backend: str = "auto",
) -> Tuple[Any, Dict[str, Any]]:
    """Drop-in OPT-6 accelerated replacement for `t12_blocks.run_b7_dem_patch_polish`."""
    t0 = time.perf_counter()
    h_s, w_s = q_valid.shape
    s_cam = max(1.0, float(max(w_s, h_s)) / 320.0)

    def _keep(reason: str, extra: Optional[Dict[str, Any]] = None):
        d = {"b7_applied": False, "reason": reason, "b7_s": round(time.perf_counter() - t0, 4)}
        if extra:
            d.update(extra)
        return init_pose, d

    init_lat = float(init_pose.est_lat)
    init_lon = float(init_pose.est_lon)
    if getattr(init_pose, "used_pnp", False) and math.isfinite(getattr(init_pose, "z_cam_asl_m", float("nan"))):
        R_init = body_to_ned(init_pose.yaw_pnp_deg, init_pose.pitch_pnp_deg, init_pose.roll_pnp_deg) @ R_BODY_FROM_CAM
        z_cam_asl = float(init_pose.z_cam_asl_m)
    else:
        R_init = body_to_ned(yaw_i, pitch_i + cfg.boresight_pitch_deg, roll_i + cfg.boresight_roll_deg) @ R_BODY_FROM_CAM
        z_cam_asl = (
            float(cfg.takeoff_dem_m) if cfg.takeoff_dem_m is not None else float(dem.sample(init_lat, init_lon))
        ) + float(alt_i)

    if render_bundle is not None:
        I_r = render_bundle["I_r"]
        M_r = render_bundle["M_r"]
        P_ned = render_bundle["P_ned"]
        lat_fp = render_bundle["lat_fp"]
        lon_fp = render_bundle["lon_fp"]
        z_fp = render_bundle["z_fp"]
        K_cal = render_bundle["K_cal"]
        C_fp = render_bundle["C_fp"]
        R_render = render_bundle["R_init"]
        sx, sy = render_bundle["sx"], render_bundle["sy"]
        W_r, H_r = render_bundle["W_r"], render_bundle["H_r"]
    else:
        K_cal = np.array(K, dtype=np.float64).copy()
        K_cal[0, 0] *= float(cfg.focal_scale)
        K_cal[1, 1] *= float(cfg.focal_scale)
        z_g = float(dem.sample(init_lat, init_lon))
        agl_est = max(40.0, z_cam_asl - z_g)
        d_ax = R_init[:, 2]
        lam_ax = agl_est / max(float(d_ax[2]), 0.3)
        lat_fp, lon_fp = wgs84_local_to_latlon(float(lam_ax * d_ax[1]), float(lam_ax * d_ax[0]), init_lat, init_lon)
        z_fp = float(dem.sample(lat_fp, lon_fp))
        e_c, n_c = wgs84_latlon_to_local(init_lat, init_lon, lat_fp, lon_fp)
        C_fp = np.array([n_c, e_c, -(z_cam_asl - z_fp)], dtype=np.float64)
        fov_m = 3.0 * agl_est * math.hypot(w_s * 0.5, h_s * 0.5) / float(K_cal[0, 0])
        g_nat = max(0.30, agl_est / max(float(K_cal[0, 0]), 200.0) / max(1.0, float(up) * 0.85), fov_m / 1800.0)
        cpx = int(min(1800, max(512, round(fov_m / g_nat))))
        sat_c, sat_v = maps.render(float(lat_fp), float(lon_fp), float(g_nat), cpx, cpx)
        if sat_c is None or sat_v.mean() < 0.2:
            return _keep("empty_sat_crop")
        I_r, M_r, P_ned = render_dem_perspective(
            sat_c, sat_v, g_nat, lat_fp, lon_fp, K_cal, w_s, h_s, R_init, C_fp, dem, z_fp,
            up=float(up), n_iters=5, max_render_px=960,
        )
        W_r, H_r = I_r.shape[1], I_r.shape[0]
        sx, sy = float(W_r) / float(max(1, w_s)), float(H_r) / float(max(1, h_s))
        R_render = R_init

    interp = (cv2.INTER_AREA if W_r < w_s else cv2.INTER_LINEAR) if (W_r, H_r) != (w_s, h_s) else None
    q_up = (
        cv2.resize(q_view.astype(np.float32), (W_r, H_r), interpolation=interp)
        if interp is not None
        else q_view.astype(np.float32)
    )
    qm_up = (
        cv2.resize(q_valid.astype(np.uint8), (W_r, H_r), interpolation=cv2.INTER_NEAREST) > 0
        if interp is not None
        else q_valid
    )

    Cq, Eq = tb._complex_grad_orient(q_up, qm_up)
    Cs, Es = tb._complex_grad_orient(I_r, M_r)

    pw = max(24, int(round(W_r * float(patch_frac))))
    ph = max(24, int(round(H_r * float(patch_frac))))
    sr = max(6, int(round(float(search_px_base) * (sx / 1.0))))
    half_w, half_h = pw // 2, ph // 2

    xs_c = np.linspace(half_w + sr + 2, W_r - half_w - sr - 3, int(grid_n))
    ys_c = np.linspace(half_h + sr + 2, H_r - half_h - sr - 3, int(grid_n))
    if len(xs_c) == 0 or len(ys_c) == 0 or xs_c[0] >= xs_c[-1] or ys_c[0] >= ys_c[-1]:
        return _keep("grid_too_small")

    s_cc_batch, patch_meta, backend_used = correlate_b7_patches_opt6(
        Cq, Eq, Cs, Es, qm_up, M_r, xs_c, ys_c, pw, ph, sr,
        device=device, backend=backend,
    )
    n_tried = len(patch_meta)

    uv_pts, obj_pts, sc_pts = [], [], []
    for i, (cx, cy, _eq_sum) in enumerate(patch_meta):
        px_p, py_p, pk = tb._subpixel_peak_2d(s_cc_batch[i])
        if pk < float(min_patch_score):
            continue
        du = px_p - float(sr)
        dv = py_p - float(sr)
        if abs(du) >= float(sr) - 0.75 or abs(dv) >= float(sr) - 0.75:
            continue
        sat_x = float(cx) + du
        sat_y = float(cy) + dv
        if not (1.0 <= sat_x < W_r - 1.0 and 1.0 <= sat_y < H_r - 1.0):
            continue
        if not M_r[int(round(sat_y)), int(round(sat_x))]:
            continue
        uv_pts.append([(float(cx) + 0.5) / sx - 0.5, (float(cy) + 0.5) / sy - 0.5])
        obj_pts.append(bilinear_sample_3d(P_ned, np.array([[sat_x, sat_y]], dtype=np.float64))[0])
        sc_pts.append(pk)

    n_valid = len(uv_pts)
    if n_valid < int(min_valid_patches):
        return _keep("too_few_valid_patches", {"n_tried": n_tried, "n_valid": n_valid, "opt6_backend": backend_used})

    uv_arr = np.asarray(uv_pts, dtype=np.float64)
    obj_arr = np.asarray(obj_pts, dtype=np.float64)
    min_inl = max(8, int(math.ceil(float(min_inlier_frac) * n_valid)))
    max_shift_b7 = 15.0 + float(max_shift_rel_alt) * float(alt_i)

    p_b7, uv_in = solve_dem_map_pnp(
        obj_arr, uv_arr, K_cal, lat_fp, lon_fp, z_fp,
        init_lat, init_lon, yaw_i, pitch_i, roll_i, alt_i,
        takeoff_dem_m=cfg.takeoff_dem_m,
        boresight_pitch_deg=cfg.boresight_pitch_deg,
        boresight_roll_deg=cfg.boresight_roll_deg,
        inv_sigma_tilt_px_per_rad=float(cfg.rc_inv_st) * s_cam,
        ransac_reproj_px=2.2 * s_cam,
        loss_f_scale=1.0 * s_cam,
        max_reproj_med_px=float(max_reproj_base_px) * s_cam,
        max_alt_rel_diff=cfg.rc_max_alt_rel,
        max_rot_diff_deg=cfg.verify_max_rot_deg,
        max_yaw_diff_deg=getattr(cfg, "verify_max_yaw_deg", None),
        max_shift_m=max_shift_b7,
        max_shift_rel_alt=0.0,
        min_inliers=min_inl,
        init_R_cam2ned=R_render,
        init_C_ned=C_fp,
        return_inliers_uv=True,
    )

    if not p_b7.used_pnp:
        return _keep(f"pnp_{p_b7.reason}", {"n_valid": n_valid, "opt6_backend": backend_used})

    occ = ttiers._grid_occupancy_4x4(uv_in, w_s, h_s)
    inl_frac = float(p_b7.n_pnp_inliers) / float(max(1, n_valid))
    shift_m = ttiers.geodesic_m(p_b7.est_lat, p_b7.est_lon, init_lat, init_lon)
    dist_sc = ttiers.geodesic_m(p_b7.est_lat, p_b7.est_lon, lat_sc, lon_sc)
    agl_exp = (
        max(20.0, float(alt_i) + float(cfg.takeoff_dem_m) - float(dem.sample(p_b7.est_lat, p_b7.est_lon)))
        if cfg.takeoff_dem_m is not None
        else max(20.0, float(alt_i))
    )
    alt_tol_m = cfg.verify_alt_abs_tol_m + cfg.verify_alt_rel_tol * float(alt_i)

    if occ < float(min_occ):
        return _keep("low_occ", {"occ": round(occ, 3), "n_valid": n_valid, "opt6_backend": backend_used})
    if inl_frac < float(min_inlier_frac):
        return _keep("low_inl_frac", {"inl_frac": round(inl_frac, 3), "n_valid": n_valid, "opt6_backend": backend_used})
    if shift_m > max_shift_b7:
        return _keep("shift_exceeded", {"shift_m": round(shift_m, 2), "lim_m": round(max_shift_b7, 2), "opt6_backend": backend_used})
    if dist_sc > float(settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M):
        return _keep("outside_search_disc", {"dist_sc": round(dist_sc, 1), "opt6_backend": backend_used})
    if abs(p_b7.cam_agl_m - agl_exp) > alt_tol_m:
        return _keep("alt_mismatch", {"cam_agl": round(p_b7.cam_agl_m, 1), "agl_exp": round(agl_exp, 1), "opt6_backend": backend_used})

    return p_b7, {
        "b7_applied": True,
        "n_tried": n_tried,
        "n_valid": n_valid,
        "n_inl": int(p_b7.n_pnp_inliers),
        "inl_frac": round(inl_frac, 3),
        "occ": round(occ, 3),
        "reproj_px": round(float(p_b7.reproj_med_px), 3),
        "shift_m": round(shift_m, 2),
        "opt6_backend": backend_used,
        "b7_s": round(time.perf_counter() - t0, 4),
    }


# ---------------------------------------------------------------------------
# OPT-7: Fused Half-Precision Map Energy + Reusable Precomputed Gi Buffer +
#        Zero-Energy Pre-Filter + In-Place FFT + OOM-Safe Chunked Peak Extraction
# ---------------------------------------------------------------------------

def _fft2_inplace_safe(buf: torch.Tensor) -> torch.Tensor:
    """In-place complex 2D FFT avoiding a second full-disc buffer; safe fallback if aliasing unsupported."""
    try:
        torch.fft.fft2(buf, out=buf)
        return buf
    except RuntimeError:
        return torch.fft.fft2(buf)


def _ifft2_inplace_safe(buf: torch.Tensor) -> torch.Tensor:
    """In-place complex 2D IFFT avoiding a second full-disc buffer; safe fallback if aliasing unsupported."""
    try:
        torch.fft.ifft2(buf, out=buf)
        return buf
    except RuntimeError:
        return torch.fft.ifft2(buf)


def _write_doubled_angle_complex_into(
    dst_slice: torch.Tensor,
    gx: torch.Tensor,
    gy: torch.Tensor,
    weight: torch.Tensor,
    scale: float = 1.0,
) -> None:
    """Fused algebraic replacement for `torch.polar(mag, 2 * torch.atan2(gy, gx))` written into `dst_slice`.

    Algebraic identity (zero atan2 / sin / cos temporaries):
      r = sqrt(gx^2 + gy^2)
      mag * cos(2*theta) = ((gx^2 - gy^2) / r) * weight
      mag * sin(2*theta) = ((2 * gx * gy) / r) * weight
    Zero-gradient pixels (`r == 0`) yield exact 0 + 0j.
    """
    r2 = gx * gx + gy * gy
    inv_r = torch.where(r2 > 0.0, torch.rsqrt(r2.clamp_min(1e-24)), torch.zeros_like(r2))
    factor = inv_r * weight
    if scale != 1.0:
        factor = factor * float(scale)
    dst_slice.real.copy_((gx * gx - gy * gy) * factor)
    dst_slice.imag.copy_((2.0 * gx * gy) * factor)


@dataclass
class PrecomputedDSMACMap:
    """Reusable precomputed map FFT & energy state for OPT-7 multi-template sweeps."""

    Gi: torch.Tensor
    inv_sqrt_e_i: torch.Tensor
    valid_frac: torch.Tensor
    shape: Tuple[int, int]
    H: int
    W: int
    h: int
    w: int
    oh: int
    ow: int


def precompute_dsmac_map_opt7(
    I: torch.Tensor,
    Vi: torch.Tensor,
    Vt: torch.Tensor,
    *,
    use_fp16_energy: bool = True,
) -> PrecomputedDSMACMap:
    """OPT-7: Precompute map `Gi` (in-place FFT), `valid_frac`, and `inv_sqrt_e_i` ONCE.

    Uses scaled half-precision (`float16`) storage for the map gradient-energy intermediate while
    building `Gi`, eliminates `atan2` / `torch.polar` full-disc temporaries, and frees `Mf` before
    allocating `Gi` so unified-RAM peak stays minimal on Jetson Orin NX.
    """
    H, W = I.shape
    h, w = Vt.shape
    shape = (next_fast_len(H), next_fast_len(W))
    oh, ow = H - h + 1, W - w + 1

    with torch.inference_mode():
        M = Vt.float().contiguous()
        n_m = M.sum().clamp_min(1.0)
        Mf = torch.conj(torch.fft.rfft2(M, s=shape))
        Vi_c = Vi.float().contiguous()
        valid_frac = (sd_dsmac._rcorr(Vi_c, Mf, shape)[:oh, :ow] / n_m).contiguous()

        if I.is_cuda and sd_kernels.enabled("dsmac_grad"):
            ops = sd_kernels.load()
            g_k = torch.from_numpy(sd_dsmac._GAUSS).to(I)
            g_mode = int(getattr(sd_dsmac, "GRAD_MODE", 0))
            xb = ops.gauss7(I.contiguous(), g_k, g_mode)
            mag2 = ops.sobel_orient(xb, Vi_c, shape[0], shape[1], g_mode, False, 2)[1]
            e_i = sd_dsmac._rcorr(mag2, Mf, shape)[:oh, :ow].clamp_min_(1e-8)
            del mag2, Mf
            inv_sqrt_e_i = torch.rsqrt(e_i).contiguous()
            del e_i
            Gi = ops.sobel_orient(xb, Vi_c, shape[0], shape[1], g_mode, False, 1)[0]
            del xb
            Gi = _fft2_inplace_safe(Gi)
        else:
            gx, gy = sd_dsmac._grad(I)
            r2 = gx * gx + gy * gy
            vi_sq = Vi_c * Vi_c
            mag2 = r2 * vi_sq

            if use_fp16_energy:
                # Scale into clean float16 range to avoid subnormal underflow; averaging over M keeps err < 2e-5
                e_scale = float(mag2.max().item())
                if e_scale > 0.0:
                    mag2_fp16 = (mag2 * (1.0 / e_scale)).to(torch.float16)
                    del mag2
                    e_i_scaled = sd_dsmac._rcorr(mag2_fp16.float(), Mf, shape)[:oh, :ow]
                    del mag2_fp16
                    e_i = (e_i_scaled * e_scale).clamp_min_(1e-8)
                    del e_i_scaled
                else:
                    del mag2
                    e_i = torch.full((oh, ow), 1e-8, dtype=torch.float32, device=I.device)
            else:
                e_i = sd_dsmac._rcorr(mag2, Mf, shape)[:oh, :ow].clamp_min_(1e-8)
                del mag2

            inv_sqrt_e_i = torch.rsqrt(e_i).contiguous()
            del e_i, Mf, vi_sq

            # Allocate Gi only AFTER Mf and energy temporaries are freed; fill algebraically (zero polar/atan2)
            Gi = torch.zeros(shape, dtype=torch.complex64, device=I.device)
            inv_r = torch.where(r2 > 0.0, torch.rsqrt(r2.clamp_min(1e-24)), torch.zeros_like(r2))
            factor = inv_r * Vi_c
            del r2, inv_r
            Gi[:H, :W].real.copy_((gx * gx - gy * gy) * factor)
            Gi[:H, :W].imag.copy_((2.0 * gx * gy) * factor)
            del gx, gy, factor

            Gi = _fft2_inplace_safe(Gi)

    return PrecomputedDSMACMap(
        Gi=Gi,
        inv_sqrt_e_i=inv_sqrt_e_i,
        valid_frac=valid_frac,
        shape=shape,
        H=H,
        W=W,
        h=h,
        w=w,
        oh=oh,
        ow=ow,
    )


def orient_scores_sweep_opt7(
    I: torch.Tensor,
    Vi: torch.Tensor,
    Ts: Sequence[torch.Tensor],
    Vt: torch.Tensor,
    *,
    return_best_idx: bool = False,
    precomputed: Optional[PrecomputedDSMACMap] = None,
    use_fp16_energy: bool = True,
    energy_eps: float = 1e-8,
    collect_gc_threshold_px: int = 2048,
    return_stats: bool = False,
) -> Any:
    """OPT-7: Zero-loss memory-lean multi-template orientation correlation sweep.

    Improvements over OPT-4:
      - Pre-filters zero-energy templates BEFORE allocating `Gt` or running map `fft2(Gi)` (early zero
        exit if all templates are blank).
      - Folds `1 / sqrt(e_t)` into each tiny `(h, w)` template before `fft2`, eliminating per-template
        full-disc float32 division allocations.
      - Uses algebraic doubled-angle complex gradients + in-place `fft2` / `ifft2` on a single reusable
        `Gt` buffer, plus reusable `PrecomputedDSMACMap` (`Gi`) across sweeps.
      - Explicit `del` + conditional `gc.collect()` discipline for Jetson 16 GB unified memory stability.
    """
    H, W = I.shape
    h, w = Vt.shape
    oh, ow = H - h + 1, W - w + 1
    dev = I.device

    with torch.inference_mode():
        M = Vt.float()
        # 1. Pre-filter zero-energy templates on tiny (h, w) patches BEFORE big map allocations!
        active_templates: List[Tuple[int, torch.Tensor]] = []
        skipped_zero_indices: List[int] = []
        use_grad_k = bool(I.is_cuda and sd_kernels.enabled("dsmac_grad"))
        ops_g = sd_kernels.load() if use_grad_k else None
        g_k = torch.from_numpy(sd_dsmac._GAUSS).to(I) if use_grad_k else None
        g_mode = int(getattr(sd_dsmac, "GRAD_MODE", 0))
        M_c = M.contiguous()
        for ti, T in enumerate(Ts):
            if use_grad_k and ops_g is not None and g_k is not None:
                tb = ops_g.gauss7(T.contiguous(), g_k, g_mode)
                tcpx_raw, tmag2, _, _ = ops_g.sobel_orient(tb, M_c, h, w, g_mode, False, 3)
                e_t = float(tmag2.sum().item())
                del tb, tmag2
                if e_t <= float(energy_eps):
                    skipped_zero_indices.append(ti)
                    del tcpx_raw
                    continue
                tcpx_raw.mul_(1.0 / math.sqrt(e_t))
                active_templates.append((ti, tcpx_raw))
            else:
                tx, ty = sd_dsmac._grad(T)
                tr2 = tx * tx + ty * ty
                e_t = float((tr2 * (M * M)).sum().item())
                if e_t <= float(energy_eps):
                    skipped_zero_indices.append(ti)
                    del tx, ty, tr2
                    continue
                inv_sqrt_et = 1.0 / math.sqrt(e_t)
                tcpx = torch.empty((h, w), dtype=torch.complex64, device=dev)
                _write_doubled_angle_complex_into(tcpx, tx, ty, M, scale=inv_sqrt_et)
                del tx, ty, tr2
                active_templates.append((ti, tcpx))

        # Fast-path: all templates zero-energy -> skip map FFT completely!
        if not active_templates:
            if precomputed is not None:
                valid_frac = precomputed.valid_frac
            else:
                shape = (next_fast_len(H), next_fast_len(W))
                n_m = M.sum().clamp_min(1.0)
                Mf = torch.conj(torch.fft.rfft2(M, s=shape))
                valid_frac = (sd_dsmac._rcorr(Vi, Mf, shape)[:oh, :ow] / n_m).contiguous()
                del Mf
            score = torch.zeros((oh, ow), dtype=torch.float32, device=dev)
            best_idx = torch.zeros((oh, ow), dtype=torch.int16, device=dev) if return_best_idx else None
            stats = {"skipped_zero_templates": len(skipped_zero_indices), "active_templates": 0, "reused_gi": precomputed is not None}
            return (score, valid_frac, best_idx, stats) if return_stats else (score, valid_frac, best_idx)

        own_pre = precomputed is None
        ctx = (
            precompute_dsmac_map_opt7(I, Vi, Vt, use_fp16_energy=use_fp16_energy)
            if own_pre
            else precomputed
        )

        # Single reusable complex64 workspace buffer `Gt` (in-place fft2 -> conj_ -> mul_ -> in-place ifft2)
        Gt = torch.empty(ctx.shape, dtype=torch.complex64, device=dev)
        best = torch.empty((oh, ow), dtype=torch.float32, device=dev)
        best_idx: Optional[torch.Tensor] = (
            torch.empty((oh, ow), dtype=torch.int16, device=dev) if return_best_idx else None
        )

        for loop_i, (ti, tcpx) in enumerate(active_templates):
            Gt.zero_()
            Gt[:h, :w].copy_(tcpx)
            Gt = _fft2_inplace_safe(Gt)
            Gt.imag.neg_()
            Gt.mul_(ctx.Gi)
            Gt = _ifft2_inplace_safe(Gt)
            num_view = Gt.real[:oh, :ow]
            if loop_i == 0:
                best.copy_(num_view)
                if best_idx is not None:
                    best_idx.fill_(int(ti))
            else:
                if best_idx is not None:
                    better = num_view > best
                    best = torch.where(better, num_view, best)
                    best_idx = torch.where(better, torch.full_like(best_idx, int(ti)), best_idx)
                    del better
                else:
                    torch.maximum(best, num_view, out=best)

        # Exact mathematical parity if any zero-energy template was skipped (its score is identically 0.0)
        if skipped_zero_indices:
            if best_idx is not None:
                neg = best < 0.0
                best_idx = torch.where(neg, torch.full_like(best_idx, int(skipped_zero_indices[0])), best_idx)
                del neg
            best.clamp_min_(0.0)

        del Gt, active_templates
        best.mul_(ctx.inv_sqrt_e_i)
        valid_frac = ctx.valid_frac
        if own_pre:
            del ctx

    if max(H, W) >= int(collect_gc_threshold_px):
        gc.collect()

    stats = {
        "skipped_zero_templates": len(skipped_zero_indices),
        "active_templates": len(Ts) - len(skipped_zero_indices),
        "reused_gi": not own_pre,
    }
    return (best, valid_frac, best_idx, stats) if return_stats else (best, valid_frac, best_idx)


def peaks_chunked_opt7(
    S: torch.Tensor,
    ok: torch.Tensor,
    nms_px: float,
    k: int,
    *,
    chunk_rows: int = 512,
) -> List[Tuple[int, int]]:
    """OPT-7: OOM-safe row-chunked separable max-pool peak extraction (bit-identical to `sd.dsmac.peaks`).

    Processes the `(H, W)` score surface in horizontal strips of `chunk_rows` padded vertically by
    `r = max(1, int(nms_px))` so peak GPU memory stays ~15 MB instead of ~220 MB on 3.5k-7.4k discs.
    """
    H, W = S.shape
    r = max(1, int(nms_px))
    k_keep = max(1, 20 * int(k))
    step = max(64, int(chunk_rows))

    all_vals: List[np.ndarray] = []
    all_ys: List[np.ndarray] = []
    all_xs: List[np.ndarray] = []

    with torch.inference_mode():
        for y0 in range(0, H, step):
            y1 = min(H, y0 + step)
            yp0 = max(0, y0 - r)
            yp1 = min(H, y1 + r)
            s_strip = S[yp0:yp1]
            ok_strip = ok[yp0:yp1]
            if not bool(ok_strip[y0 - yp0 : y1 - yp0].any().item()):
                continue
            masked = torch.where(ok_strip, s_strip, torch.full_like(s_strip, -1e9))
            mx = F.max_pool2d(masked[None, None], (1, 2 * r + 1), stride=1, padding=(0, r))
            mx = F.max_pool2d(mx, (2 * r + 1, 1), stride=1, padding=(r, 0))[0, 0]

            c0 = y0 - yp0
            c1 = y1 - yp0
            s_core = masked[c0:c1]
            mx_core = mx[c0:c1]
            ok_core = ok_strip[c0:c1]
            cand = torch.nonzero((s_core == mx_core) & ok_core)
            if cand.numel() > 0:
                vals = s_core[cand[:, 0], cand[:, 1]]
                if cand.shape[0] > k_keep:
                    top_v, top_i = torch.topk(vals, k_keep)
                    cand = cand[top_i]
                    vals = top_v
                all_vals.append(vals.cpu().numpy())
                all_ys.append((cand[:, 0] + y0).cpu().numpy())
                all_xs.append(cand[:, 1].cpu().numpy())
            del masked, mx, cand

    if not all_vals:
        return []

    vals_cat = np.concatenate(all_vals)
    ys_cat = np.concatenate(all_ys)
    xs_cat = np.concatenate(all_xs)
    # Stable descending sort matching PyTorch argsort on candidate maxima
    order = np.argsort(-vals_cat, kind="mergesort")[:k_keep]
    r2_lim = float(nms_px) * float(nms_px)
    kept: List[Tuple[int, int]] = []
    for idx in order:
        y = int(ys_cat[idx])
        x = int(xs_cat[idx])
        if all((y - a) ** 2 + (x - b) ** 2 > r2_lim for a, b in kept):
            kept.append((y, x))
            if len(kept) >= int(k):
                break
    return kept


def run_dsmac_t12_opt7(
    dsmac_runner: Any,
    q_for_dsmac: Dict[str, Any],
    g: float,
    lat_sc: float,
    lon_sc: float,
    k: int,
    *,
    erode_border: bool = True,
    sweep_k: int = 1,
    max_disc_px: Optional[int] = None,
    use_fp16_energy: bool = True,
    chunk_rows: int = 512,
    precomputed_holder: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Tuple[float, float, float]], Dict[str, Any]]:
    """Drop-in OPT-7 accelerated replacement for `t12_blocks.run_dsmac_t12`.

    Optionally accepts `precomputed_holder` (dict) to cache and reuse `PrecomputedDSMACMap` (`Gi`)
    across repeated sweep-k benchmarks on the same frame & disc GSD.
    """
    t0 = time.perf_counter()
    pairs = tb.SWEEP_GRIDS.get(int(sweep_k), tb.SWEEP_GRIDS[1])
    gsd_c = max(float(g), float(settings.DSMAC_MIN_GSD))
    tile_m = settings.TILE_PX * float(g)
    ce, cn = q_for_dsmac["centre_offset_m"]
    R = settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + tile_m * 0.5

    if max_disc_px is not None and max_disc_px > 0 and len(pairs) > 1:
        gsd_cap = (2.0 * R) / float(max_disc_px)
        gsd_c = max(gsd_c, gsd_cap)

    S = vfrac = best_idx = None
    opt7_stats: Dict[str, Any] = {}
    th = tw = S_px = 0
    for attempt in range(2):
        T, Vt = sd_dsmac.template(q_for_dsmac, gsd_c)
        th, tw = T.shape
        S_px = int(math.ceil(2.0 * R / gsd_c)) + max(th, tw)
        Ts_np, M_np = tb.build_sweep_templates(T, Vt, pairs, erode_border=erode_border)
        dev = dsmac_runner.device
        to_t = lambda a: (a.to(dev, torch.float32) if torch.is_tensor(a) else torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(dev))  # noqa: E731
        gpu_render = bool(dev.type == "cuda" and sd_kernels.enabled("render") and hasattr(dsmac_runner.maps, "render_gpu"))
        used_render_kernel = False
        t_render_s = 0.0
        t_fft_s = 0.0

        cache_key = (round(lat_sc, 6), round(lon_sc, 6), round(gsd_c, 4), S_px, th, tw, hash(M_np.tobytes()))
        pre_ctx = None
        if precomputed_holder is not None and precomputed_holder.get("key") == cache_key:
            pre_ctx = precomputed_holder.get("ctx")

        img = val = None
        if pre_ctx is None:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t_r0 = time.perf_counter()
            if gpu_render:
                try:
                    img, val = dsmac_runner.maps.render_gpu(lat_sc, lon_sc, gsd_c, S_px, S_px, dev)
                    used_render_kernel = True
                except torch.OutOfMemoryError:
                    img = val = None
                    used_render_kernel = False
                    torch.cuda.empty_cache()
            if img is None:
                img, val = dsmac_runner.maps.render(lat_sc, lon_sc, gsd_c, S_px, S_px)
                used_render_kernel = False
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t_render_s = time.perf_counter() - t_r0
            if not bool(val.any()) or not Vt.any() or (dsmac_runner.cancel is not None and dsmac_runner.cancel.is_set()):
                return [], {"dsmac_peaks": 0, "dsmac_render_s": round(t_render_s, 5), "dsmac_s": round(time.perf_counter() - t0, 4)}

        try:
            I_t = to_t(img) if img is not None else torch.empty((S_px, S_px), dtype=torch.float32, device=dev)
            Vi_t = to_t(val) if val is not None else torch.empty((S_px, S_px), dtype=torch.float32, device=dev)
            M_t = to_t(M_np)
            t_f0 = time.perf_counter()
            if pre_ctx is None and precomputed_holder is not None:
                pre_ctx = precompute_dsmac_map_opt7(I_t, Vi_t, M_t, use_fp16_energy=use_fp16_energy)
                precomputed_holder["key"] = cache_key
                precomputed_holder["ctx"] = pre_ctx
            S, vfrac, best_idx, opt7_stats = orient_scores_sweep_opt7(
                I_t,
                Vi_t,
                [to_t(x) for x in Ts_np],
                M_t,
                return_best_idx=(len(pairs) > 1),
                precomputed=pre_ctx,
                use_fp16_energy=use_fp16_energy,
                return_stats=True,
            )
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t_fft_s = time.perf_counter() - t_f0
            del I_t, Vi_t, M_t
            break
        except torch.OutOfMemoryError:
            if precomputed_holder is not None:
                precomputed_holder.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if attempt == 0 and dsmac_runner.device.type == "cuda":
                gsd_c *= 1.5
                continue
            return [], {"dsmac_peaks": 0, "dsmac_oom": True, "dsmac_gsd": round(gsd_c, 2), "dsmac_px": S_px}

    if S is None or vfrac is None:
        return [], {"dsmac_peaks": 0, "dsmac_oom": True}

    hh, ww = vfrac.shape
    yy = torch.arange(hh, device=S.device, dtype=torch.float32)[:, None]
    xx = torch.arange(ww, device=S.device, dtype=torch.float32)[None, :]
    east = (xx + tw * 0.5 - S_px * 0.5) * gsd_c
    north = (S_px * 0.5 - (yy + th * 0.5)) * gsd_c
    ok = (vfrac >= sd_dsmac.MIN_VALID) & (east * east + north * north <= R * R)
    if S.is_cuda:
        torch.cuda.synchronize(S.device)
    t_pk0 = time.perf_counter()
    if S.is_cuda and sd_kernels.enabled("dsmac_peaks"):
        pk = sd_dsmac.peaks(S, ok, 0.5 * tile_m / gsd_c, k)
    else:
        pk = peaks_chunked_opt7(S, ok, 0.5 * tile_m / gsd_c, k, chunk_rows=chunk_rows)
    if S.is_cuda:
        torch.cuda.synchronize(S.device)
    t_peaks_s = time.perf_counter() - t_pk0
    if not pk:
        del S, vfrac, ok, east, north
        return [], {"dsmac_peaks": 0, "dsmac_gsd": round(gsd_c, 2), "dsmac_px": S_px,
                    "dsmac_render_s": round(t_render_s, 5), "dsmac_fft_s": round(t_fft_s, 5),
                    "dsmac_peaks_s": round(t_peaks_s, 5), "dsmac_s": round(time.perf_counter() - t0, 4)}

    e = np.array([float(east[0, x]) for _, x in pk], dtype=np.float64)
    n = np.array([float(north[y, 0]) for y, _ in pk], dtype=np.float64)
    lat, lon = geo.local_to_latlon(e, n, lat_sc, lon_sc)
    lat_1d = np.atleast_1d(lat)
    lon_1d = np.atleast_1d(lon)

    out: List[Tuple[float, float, float]] = []
    global_uav: List[Dict[str, Any]] = []
    for (y, x), la_f, lo_f in zip(pk, lat_1d, lon_1d):
        sc = float(S[y, x].item())
        out.append((float(la_f), float(lo_f), sc))
        u_la, u_lo = wgs84_local_to_latlon(-ce, -cn, float(la_f), float(lo_f))
        if ttiers.geodesic_m(u_la, u_lo, lat_sc, lon_sc) <= float(settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M):
            ti = int(best_idx[y, x].item()) if best_idx is not None else 0
            y_best, s_best = pairs[ti]
            global_uav.append({
                "score": sc,
                "fp_lat": float(la_f),
                "fp_lon": float(lo_f),
                "uav_lat": float(u_la),
                "uav_lon": float(u_lo),
                "yaw_off_deg": float(y_best),
                "scale_off": float(s_best),
            })

    del S, vfrac, best_idx, ok, east, north
    ratio = (out[0][2] / max(out[1][2], 1e-6)) if len(out) >= 2 else 0.0
    return out, {
        "dsmac_peaks": len(out),
        "dsmac_gsd": round(gsd_c, 2),
        "dsmac_px": int(S_px),
        "dsmac_sweep_k": int(len(pairs)),
        "dsmac_ratio": round(float(ratio), 4),
        "dsmac_render_s": round(t_render_s, 5),
        "dsmac_fft_s": round(t_fft_s, 5),
        "dsmac_peaks_s": round(t_peaks_s, 5),
        "dsmac_s": round(time.perf_counter() - t0, 4),
        "used_render_kernel": used_render_kernel,
        "used_grad_kernel": bool(dev.type == "cuda" and sd_kernels.enabled("dsmac_grad")),
        "global_peaks_uav": global_uav[:8],
        "opt7_stats": opt7_stats,
    }


# ---------------------------------------------------------------------------
# OPT-8: Stage-1 / Quad-Patch -> Stage-2e `maps.render` Crop Reuse
# ---------------------------------------------------------------------------

def _discover_s1_gsd(fcache: Dict[str, Any], s1_img_shape: Tuple[int, int]) -> Optional[float]:
    """Recover Stage-1 crop GSD from `fcache['qprep']` matching `(wc, hc) == (shape[1], shape[0])`."""
    qprep = fcache.get("qprep")
    if not isinstance(qprep, dict):
        return None
    hc, wc = int(s1_img_shape[0]), int(s1_img_shape[1])
    for key, val in qprep.items():
        gd = val.get("geo_d") if isinstance(val, dict) and "geo_d" in val else val
        if not isinstance(gd, dict) or "g_m" not in gd:
            continue
        if int(gd.get("wc", -1)) == wc and int(gd.get("hc", -1)) == hc:
            return float(gd["g_m"])
    return None


def _slice_cached_crop(
    src_img: np.ndarray,
    src_val: np.ndarray,
    src_lat: float,
    src_lon: float,
    src_gsd: float,
    req_lat: float,
    req_lon: float,
    req_gsd: float,
    req_w: int,
    req_h: int,
    *,
    max_upsample_ratio: float = 1.05,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Extract and resample a requested north-up crop from a cached wider crop if fully covered.

    Follows `sd.mapsrc.MapSet.render` pixel convention verbatim:
      east  = (u + 0.5 - w/2) * gsd
      north = (h/2 - v - 0.5) * gsd
    Returns `(img_f32, valid_bool)` of shape `(req_h, req_w)`, or `None` if coverage/GSD is insufficient.
    """
    if src_img is None or src_val is None:
        return None
    if src_gsd <= 0.0 or req_gsd <= 0.0 or src_gsd > req_gsd * float(max_upsample_ratio):
        return None

    src_h, src_w = src_img.shape[:2]
    de_c, dn_c = wgs84_latlon_to_local(float(req_lat), float(req_lon), float(src_lat), float(src_lon))
    scale = float(req_gsd) / float(src_gsd)

    # Continuous source-pixel coordinates of requested pixel centers u_r in [0, req_w - 1], v_r in [0, req_h - 1]
    x_edge0 = src_w * 0.5 + (de_c - 0.5 * req_w * req_gsd) / src_gsd
    y_edge0 = src_h * 0.5 - (dn_c + 0.5 * req_h * req_gsd) / src_gsd
    u_s0 = x_edge0 + 0.5 * scale - 0.5
    v_s0 = y_edge0 + 0.5 * scale - 0.5
    u_s1 = u_s0 + (req_w - 1) * scale
    v_s1 = v_s0 + (req_h - 1) * scale

    margin_s = max(0.5, 0.5 * scale)
    if (
        u_s0 < margin_s - 1e-4
        or v_s0 < margin_s - 1e-4
        or u_s1 > (src_w - 1.0 - margin_s) + 1e-4
        or v_s1 > (src_h - 1.0 - margin_s) + 1e-4
    ):
        return None

    # Exact 1:1 integer-aligned fast path (bit-identical zero-resampling slice!)
    if (
        abs(scale - 1.0) < 1e-5
        and abs(u_s0 - round(u_s0)) < 1e-4
        and abs(v_s0 - round(v_s0)) < 1e-4
    ):
        ix0 = int(round(u_s0))
        iy0 = int(round(v_s0))
        if 0 <= ix0 and 0 <= iy0 and ix0 + req_w <= src_w and iy0 + req_h <= src_h:
            return (
                np.ascontiguousarray(src_img[iy0 : iy0 + req_h, ix0 : ix0 + req_w], dtype=np.float32),
                np.ascontiguousarray(src_val[iy0 : iy0 + req_h, ix0 : ix0 + req_w], dtype=bool),
            )

    # Slice tight ROI around requested region so any optional anti-aliasing touches minimal pixels
    pad = max(2, int(math.ceil(2.0 * scale)))
    rx0 = max(0, int(math.floor(u_s0)) - pad)
    ry0 = max(0, int(math.floor(v_s0)) - pad)
    rx1 = min(src_w, int(math.ceil(u_s1)) + pad + 1)
    ry1 = min(src_h, int(math.ceil(v_s1)) + pad + 1)
    roi_img = np.ascontiguousarray(src_img[ry0:ry1, rx0:rx1], dtype=np.float32)
    roi_val = np.ascontiguousarray(src_val[ry0:ry1, rx0:rx1], dtype=bool)

    if scale > 1.25:
        sigma = 0.45 * math.sqrt(max(0.0, scale * scale - 1.0))
        if roi_val.all():
            roi_img = cv2.GaussianBlur(roi_img, (0, 0), sigmaX=sigma, sigmaY=sigma)
        else:
            w_f = roi_val.astype(np.float32)
            num_b = cv2.GaussianBlur(roi_img * w_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
            den_b = cv2.GaussianBlur(w_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
            roi_img = np.where(den_b > 1e-6, num_b / np.maximum(den_b, 1e-6), 0.0).astype(np.float32)

    M_inv = np.array(
        [[scale, 0.0, u_s0 - float(rx0)], [0.0, scale, v_s0 - float(ry0)]],
        dtype=np.float64,
    )
    out_img = cv2.warpAffine(
        roi_img,
        M_inv,
        (int(req_w), int(req_h)),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    ).astype(np.float32)
    out_val = (
        cv2.warpAffine(
            roi_val.astype(np.uint8),
            M_inv,
            (int(req_w), int(req_h)),
            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    return out_img, out_val


def render_or_reuse_crop_opt8(
    maps: Any,
    fcache: Optional[Dict[str, Any]],
    lat: float,
    lon: float,
    gsd: float,
    w_px: int,
    h_px: int,
    *,
    s1_gsd: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """OPT-8: Reuse an already-rendered wide crop from `fcache` before calling `maps.render`.

    Checks `fcache["quad_patches"]`, `fcache["s1_crops"]`, and `fcache["opt8_crops"]` for any cached
    satellite crop whose spatial extent covers `[lat, lon, gsd, w_px, h_px]` at equal or finer GSD.
    Picks the sharpest covering crop closest to `gsd`; falls back cleanly to `maps.render` on miss.
    Returns `(img, valid, source_tag)` where `source_tag` is `"quad_patches"`, `"s1_crops"`,
    `"opt8_crops"`, or `"maps_render"`.
    """
    stats = fcache.setdefault("opt8_stats", {"hits": 0, "misses": 0, "sources": {}}) if fcache is not None else None
    candidates: List[Tuple[float, str, float, float, float, np.ndarray, np.ndarray]] = []

    if fcache is not None:
        # 1. Check quad_patches (widest crops: wc_hi + 2*sh_px, self-describing g_hi)
        qp_dict = fcache.get("quad_patches") or {}
        for ck_q, tup in qp_dict.items():
            if not isinstance(tup, tuple) or len(tup) < 6:
                continue
            bimg, bmask = tup[0], tup[1]
            g_hi = float(tup[5])
            if bimg is None or bmask is None or g_hi > gsd * 1.05:
                continue
            src_lat, src_lon = float(ck_q[0]), float(ck_q[1])
            candidates.append((abs(gsd - g_hi), "quad_patches", src_lat, src_lon, g_hi, bimg, bmask))

        # 2. Check s1_crops (recover g_s1 from fcache["qprep"] or explicit s1_gsd)
        s1_dict = fcache.get("s1_crops") or {}
        if s1_dict:
            resolved_s1_gsd = s1_gsd
            for ck1, pair in s1_dict.items():
                if not isinstance(pair, tuple) or len(pair) < 2:
                    continue
                c_img, c_val = pair[0], pair[1]
                if c_img is None or c_val is None:
                    continue
                if resolved_s1_gsd is None:
                    resolved_s1_gsd = _discover_s1_gsd(fcache, c_img.shape)
                if resolved_s1_gsd is None or resolved_s1_gsd > gsd * 1.05:
                    continue
                src_lat, src_lon = float(ck1[0]), float(ck1[1])
                candidates.append((abs(gsd - resolved_s1_gsd), "s1_crops", src_lat, src_lon, float(resolved_s1_gsd), c_img, c_val))

        # 3. Check opt8_crops (previously rendered Stage-2e crops in this frame)
        o8_list = fcache.get("opt8_crops") or []
        for entry in o8_list:
            src_lat, src_lon, src_gsd, c_img, c_val = entry
            if src_gsd <= gsd * 1.05:
                candidates.append((abs(gsd - src_gsd), "opt8_crops", src_lat, src_lon, src_gsd, c_img, c_val))

    # Prefer the covering crop whose GSD is closest to target `gsd` (minimal resampling distortion)
    candidates.sort(key=lambda item: item[0])
    for _diff, tag, src_lat, src_lon, src_gsd, c_img, c_val in candidates:
        sliced = _slice_cached_crop(c_img, c_val, src_lat, src_lon, src_gsd, lat, lon, gsd, w_px, h_px)
        if sliced is not None:
            if stats is not None:
                stats["hits"] += 1
                stats["sources"][tag] = stats["sources"].get(tag, 0) + 1
            return sliced[0], sliced[1], tag

    # Cache miss: render from MapSet and remember in opt8_crops for nearby Stage-2e candidates
    img, val = maps.render(float(lat), float(lon), float(gsd), int(w_px), int(h_px))
    if stats is not None:
        stats["misses"] += 1
        stats["sources"]["maps_render"] = stats["sources"].get("maps_render", 0) + 1
    if fcache is not None and img is not None and val is not None and val.any():
        o8 = fcache.setdefault("opt8_crops", [])
        if len(o8) < 16:
            o8.append((float(lat), float(lon), float(gsd), img, val))
    return img, val, "maps_render"


def run_b6_stage2e_orient_rc_opt8(
    env: Dict[str, Any],
    q: Dict[str, Any],
    meta: Dict[str, Any],
    g: float,
    lat_sc: float,
    lon_sc: float,
    cands_latlon: List[Tuple[float, float]],
    cfg: Any,
    fcache: Dict[str, Any],
    *,
    global_peaks_uav: Optional[List[Dict[str, Any]]] = None,
    local_k: int = 12,
    max_try: int = 4,
    local_sweep_k: int = 1,
    min_inl_override: Optional[int] = None,
    max_reproj_override: Optional[float] = None,
    max_shift_rel_alt: float = 0.25,
    polish_view_carryover: bool = True,
    use_opt7: bool = True,
    use_opt8: bool = True,
) -> Optional[Tuple[Dict[str, Any], Any, Optional[Dict[str, Any]]]]:
    """Drop-in OPT-8 (+ OPT-7) accelerated replacement for `t12_blocks.run_b6_stage2e_orient_rc`."""
    t0 = time.perf_counter()
    matcher, maps, dem = env["matcher"], env["maps"], env["dem"]
    yaw_i = float(sd_query.fnum(meta, "yaw"))
    pitch_i = float(sd_query.fnum(meta, "pitch"))
    roll_i = float(sd_query.fnum(meta, "roll"))
    alt_i = float(sd_query.fnum(meta, "alt"))
    tile_m = float(settings.TILE_PX * g)

    if "K" not in fcache:
        K, q_val, _, modes = tb.prepare_modes_fast(q)
        fcache.update(K=K, q_val=q_val, modes=modes)
    K, q_val, modes = fcache["K"], fcache["q_val"], fcache["modes"]
    h_s, w_s = q_val.shape
    s_cam = max(1.0, float(max(w_s, h_s)) / 320.0)

    q_ff = tb.ensure_shared_flatfield(q, meta)
    ce, cn = q_ff["centre_offset_m"]
    gsd_c = max(float(g), float(settings.DSMAC_MIN_GSD))
    T_img, Vt = sd_dsmac.template(q_ff, gsd_c)
    th, tw = T_img.shape
    if not Vt.any() or th < 8 or tw < 8:
        return None

    dev = matcher.device if hasattr(matcher, "device") else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(dev)  # noqa: E731
    pairs = tb.SWEEP_GRIDS.get(int(local_sweep_k), tb.SWEEP_GRIDS[1])
    Ts_np, M_np = tb.build_sweep_templates(T_img, Vt, pairs, erode_border=True)
    Ts_t = [to_t(x) for x in Ts_np]
    M_t = to_t(M_np)

    local_props: List[Tuple[float, int, float, float, float]] = []
    win_m = 1.5 * tile_m
    cw_px = max(tw + 16, int(math.ceil(win_m / gsd_c)) + tw)
    ch_px = max(th + 16, int(math.ceil(win_m / gsd_c)) + th)
    for idx, (la, lo) in enumerate(cands_latlon[: int(local_k)]):
        if use_opt8:
            sc_img, sc_val, _src = render_or_reuse_crop_opt8(maps, fcache, float(la), float(lo), gsd_c, cw_px, ch_px)
        else:
            sc_img, sc_val = maps.render(float(la), float(lo), gsd_c, cw_px, ch_px)
        if sc_img is None or not sc_val.any():
            continue
        try:
            if use_opt7:
                S_map, vf, bidx = orient_scores_sweep_opt7(
                    to_t(sc_img), to_t(sc_val), Ts_t, M_t, return_best_idx=(len(pairs) > 1),
                )
            else:
                S_map, vf, bidx = tb.orient_scores_sweep_opt(
                    to_t(sc_img), to_t(sc_val), Ts_t, M_t, return_best_idx=(len(pairs) > 1),
                )
        except torch.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        ok_m = vf >= sd_dsmac.MIN_VALID
        if not ok_m.any():
            continue
        S_valid = torch.where(ok_m, S_map, torch.full_like(S_map, -1e9))
        flat_i = int(torch.argmax(S_valid).item())
        py, px = divmod(flat_i, S_valid.shape[1])
        pk = float(S_valid[py, px].item())
        if pk <= 0.0:
            continue
        east_fp = (px + tw * 0.5 - cw_px * 0.5) * gsd_c
        north_fp = (ch_px * 0.5 - (py + th * 0.5)) * gsd_c
        fp_la, fp_lo = wgs84_local_to_latlon(east_fp, north_fp, float(la), float(lo))
        u_la, u_lo = wgs84_local_to_latlon(-ce, -cn, fp_la, fp_lo)
        if ttiers.geodesic_m(u_la, u_lo, lat_sc, lon_sc) <= float(settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M):
            y_off = float(pairs[int(bidx[py, px].item())][0]) if bidx is not None else 0.0
            local_props.append((pk, idx, float(u_la), float(u_lo), y_off))

    global_props: List[Tuple[float, int, float, float, float]] = []
    if global_peaks_uav:
        for gp in global_peaks_uav:
            global_props.append((
                float(gp["score"]), -1, float(gp["uav_lat"]), float(gp["uav_lon"]), float(gp.get("yaw_off_deg", 0.0)),
            ))

    local_props.sort(key=lambda x: -x[0])
    global_props.sort(key=lambda x: -x[0])
    merged: List[Tuple[float, int, float, float, float]] = []
    for i in range(max(len(local_props), len(global_props))):
        if i < len(global_props):
            merged.append(global_props[i])
        if i < len(local_props):
            merged.append(local_props[i])

    dedup: List[Tuple[float, int, float, float, float]] = []
    min_sep = 0.35 * tile_m
    for prop in merged:
        if all(ttiers.geodesic_m(prop[2], prop[3], d[2], d[3]) > min_sep for d in dedup):
            dedup.append(prop)
            if len(dedup) >= int(max_try):
                break

    if not dedup:
        return None

    min_inl_v = int(min_inl_override if min_inl_override is not None else cfg.verify_min_pnp_inliers)
    max_rpx_v = float(max_reproj_override if max_reproj_override is not None else cfg.verify_max_reproj_px) * s_cam
    max_pol_px = float(cfg.verify_max_pol_px) * s_cam
    rc_max_px = float(cfg.rc_max_reproj_px) * s_cam
    alt_tol_m = cfg.verify_alt_abs_tol_m + cfg.verify_alt_rel_tol * float(alt_i)
    max_yaw = getattr(cfg, "verify_max_yaw_deg", None)

    def _rot_ok(p_res):
        if max_yaw is not None:
            return (
                float(getattr(p_res, "tilt_diff_deg", p_res.rot_diff_deg)) <= cfg.verify_max_rot_deg
                and float(getattr(p_res, "yaw_diff_deg", 0.0)) <= float(max_yaw)
            )
        return p_res.rot_diff_deg <= cfg.verify_max_rot_deg

    view_keys = ("ff_clahe", "ff_dde")
    R_clean = body_to_ned(yaw_i, pitch_i + cfg.boresight_pitch_deg, roll_i + cfg.boresight_roll_deg) @ R_BODY_FROM_CAM

    for pk, idx, ula, ulo, y_off in dedup:
        z_asl = (
            float(cfg.takeoff_dem_m) if cfg.takeoff_dem_m is not None else float(dem.sample(ula, ulo))
        ) + float(alt_i)
        R_init = body_to_ned(yaw_i - y_off, pitch_i + cfg.boresight_pitch_deg, roll_i + cfg.boresight_roll_deg) @ R_BODY_FROM_CAM
        p_ver = p_pol = None
        bundle_last = None

        for try_up in (cfg.rc_up, 1.0):
            pv_i, pp_i, occ_i, agl_exp_i, bnd = tb.run_pass2_cached(
                matcher, maps, dem, view_keys, modes, q_val, K,
                yaw_i, pitch_i, roll_i, alt_i,
                ula, ulo, R_init, z_asl, cfg, fcache,
                up_override=try_up, return_both_unstrat_and_strat=True,
                filter_threshold=0.05, max_shift_m=max(200.0, float(max_shift_rel_alt) * alt_i),
                return_render_bundle=True,
            )
            pol_px_ok = bool(pp_i is not None and pp_i.used_pnp and pp_i.reproj_med_px <= max_pol_px)
            ok_i = bool(
                pv_i is not None and pv_i.used_pnp
                and pv_i.n_pnp_inliers >= min_inl_v
                and pv_i.reproj_med_px <= max_rpx_v
                and pol_px_ok
                and occ_i >= float(cfg.verify_min_grid_occ)
                and abs(pv_i.cam_agl_m - agl_exp_i) <= alt_tol_m
                and _rot_ok(pv_i)
            )
            if ok_i:
                p_ver, p_pol, bundle_last = pv_i, pp_i, bnd
                break

        if p_ver is None:
            continue

        p_use = (
            p_pol
            if (p_pol is not None and p_pol.used_pnp and p_pol.n_pnp_inliers >= 40 and p_pol.reproj_med_px <= rc_max_px)
            else p_ver
        )
        pol_views = view_keys if polish_view_carryover else ("raw", "ff_dde")
        if cfg.rc_polish_up > 0.0:
            z_cl = (
                float(cfg.takeoff_dem_m) if cfg.takeoff_dem_m is not None else float(dem.sample(p_use.est_lat, p_use.est_lon))
            ) + float(alt_i)
            _, p_clean, _, agl_exp_b, bnd2 = tb.run_pass2_cached(
                matcher, maps, dem, pol_views, modes, q_val, K,
                yaw_i, pitch_i, roll_i, alt_i,
                p_use.est_lat, p_use.est_lon, R_clean, z_cl, cfg, fcache,
                up_override=cfg.rc_polish_up, return_both_unstrat_and_strat=False,
                filter_threshold=0.10, return_render_bundle=True,
            )
            if p_clean is not None and p_clean.used_pnp:
                sh_m = ttiers.geodesic_m(p_clean.est_lat, p_clean.est_lon, p_use.est_lat, p_use.est_lon)
                if (
                    p_clean.n_pnp_inliers >= 60
                    and p_clean.reproj_med_px <= rc_max_px
                    and abs(p_clean.cam_agl_m - agl_exp_b) <= alt_tol_m
                    and _rot_ok(p_clean)
                    and sh_m <= (15.0 + 0.05 * float(alt_i))
                ):
                    p_use = p_clean
                    bundle_last = bnd2

        if ttiers.geodesic_m(p_use.est_lat, p_use.est_lon, lat_sc, lon_sc) > float(settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M):
            continue

        out = {
            "answered": True,
            "stage": "stage2e_orient_rc",
            "cand_idx": int(idx),
            "est_lat": float(p_use.est_lat),
            "est_lon": float(p_use.est_lon),
            "inliers": int(p_ver.n_pnp_inliers),
            "reproj_px": float(p_use.reproj_med_px),
            "used_rc": True,
            "wall_s": time.perf_counter() - t0,
        }
        return out, p_use, bundle_last

    return None


# ---------------------------------------------------------------------------
# Fast Self-Test: Numerical Parity (< 1e-4) + CPU Timing Speedup Verification
# ---------------------------------------------------------------------------

def _synthetic_scene(h: int, w: int, seed: int) -> np.ndarray:
    """Deterministic multi-frequency structured scene for gradient-orientation self-tests."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = (
        0.35
        + 0.20 * np.sin(2.0 * np.pi * xx / 37.0 + 0.4 * np.cos(2.0 * np.pi * yy / 53.0))
        + 0.18 * np.cos(2.0 * np.pi * (0.7 * xx + 0.6 * yy) / 29.0)
        + 0.12 * ((xx // 24 + yy // 31) % 2).astype(np.float32)
        + 0.05 * rng.standard_normal((h, w)).astype(np.float32)
    )
    img = cv2.GaussianBlur(img, (5, 5), 1.0)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def orient_scores_sweep_naive_ref(
    I: torch.Tensor,
    Vi: torch.Tensor,
    Ts: Sequence[torch.Tensor],
    Vt: torch.Tensor,
    *,
    return_best_idx: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Unoptimized reference multi-template sweep calling verbatim `sd.dsmac.orient_scores` per template.

    Used as the ground-truth numerical oracle in self-tests and as the `no_opts` baseline in paired
    OPT-1..8 ablation benchmarks (recomputes map FFT `K` times with zero buffer reuse).
    """
    best: Optional[torch.Tensor] = None
    vfrac_out: Optional[torch.Tensor] = None
    best_idx: Optional[torch.Tensor] = None
    for ti, T in enumerate(Ts):
        s_i, vf_i = sd_dsmac.orient_scores(I, Vi, T, Vt)
        if best is None:
            best = s_i
            vfrac_out = vf_i
            if return_best_idx:
                best_idx = torch.zeros(s_i.shape, dtype=torch.int16, device=I.device)
        else:
            if return_best_idx and best_idx is not None:
                better = s_i > best
                best = torch.where(better, s_i, best)
                best_idx = torch.where(better, torch.full_like(best_idx, int(ti)), best_idx)
            else:
                best = torch.maximum(best, s_i)
    assert best is not None and vfrac_out is not None
    return best, vfrac_out, best_idx


def run_local_opt_selftest(verbose: bool = True) -> Dict[str, Any]:
    """Verify numerical parity (< 1e-4 max diff) and CPU timing speedup of OPT-6, OPT-7, and OPT-8."""
    results: Dict[str, Any] = {"all_passed": True}

    # --- 1. OPT-6 Parity & CPU Timing (5x5 = 25 B7 patches) ---
    H_r, W_r = 384, 480
    sat_r = _synthetic_scene(H_r, W_r, seed=101)
    # Shift query by (+3.4, -2.6) px and flip thermal polarity to test polarity-invariant orientation correlation
    M_shift = np.array([[1.0, 0.0, -3.4], [0.0, 1.0, 2.6]], dtype=np.float32)
    q_r = 1.0 - cv2.warpAffine(sat_r, M_shift, (W_r, H_r), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    mask_r = np.ones((H_r, W_r), dtype=bool)
    mask_r[:6, :] = False
    mask_r[-6:, :] = False

    Cq, Eq = tb._complex_grad_orient(q_r, mask_r)
    Cs, Es = tb._complex_grad_orient(sat_r, mask_r)
    pw, ph, sr = 106, 84, 21
    half_w, half_h = pw // 2, ph // 2
    xs_c = np.linspace(half_w + sr + 2, W_r - half_w - sr - 3, 5)
    ys_c = np.linspace(half_h + sr + 2, H_r - half_h - sr - 3, 5)

    # Exact reference loop matching t12_blocks.py lines 779-807
    t0 = time.perf_counter()
    ref_surfaces: List[np.ndarray] = []
    ref_peaks: List[Tuple[float, float, float]] = []
    for yc in ys_c:
        cy = int(round(float(yc)))
        for xc in xs_c:
            cx = int(round(float(xc)))
            y0, y1 = cy - half_h, cy - half_h + ph
            x0, x1 = cx - half_w, cx - half_w + pw
            sy0, sy1 = y0 - sr, y1 + sr
            sx0, sx1 = x0 - sr, x1 + sr
            if sy0 < 0 or sx0 < 0 or sy1 > H_r or sx1 > W_r:
                continue
            if mask_r[y0:y1, x0:x1].mean() < 0.75 or mask_r[sy0:sy1, sx0:sx1].mean() < 0.75:
                continue
            tq = Cq[y0:y1, x0:x1]
            eq_sum = float(Eq[y0:y1, x0:x1].sum())
            if eq_sum < 1e-4:
                continue
            ws_patch = Cs[sy0:sy1, sx0:sx1]
            es_w = Es[sy0:sy1, sx0:sx1]
            num = (
                cv2.matchTemplate(ws_patch.real, tq.real, cv2.TM_CCORR)
                + cv2.matchTemplate(ws_patch.imag, tq.imag, cv2.TM_CCORR)
            )
            e_loc = cv2.matchTemplate(es_w, np.ones((ph, pw), dtype=np.float32), cv2.TM_CCORR)
            s_cc = num / np.sqrt(np.maximum(e_loc * eq_sum, 1e-8))
            ref_surfaces.append(s_cc)
            ref_peaks.append(tb._subpixel_peak_2d(s_cc))
    t_ref_opt6 = time.perf_counter() - t0
    ref_stack = np.stack(ref_surfaces, axis=0)

    # OPT-6 auto on CPU (integral-image energy + OpenCV) & batched rfft2 on CPU (and CUDA if present)
    t0 = time.perf_counter()
    opt6_cpu_auto, meta6, be_cpu_auto = correlate_b7_patches_opt6(
        Cq, Eq, Cs, Es, mask_r, mask_r, xs_c, ys_c, pw, ph, sr,
        device=torch.device("cpu"), backend="auto",
    )
    t_opt6_cpu_auto = time.perf_counter() - t0

    opt6_cpu_rfft, _, be_cpu_rfft = correlate_b7_patches_opt6(
        Cq, Eq, Cs, Es, mask_r, mask_r, xs_c, ys_c, pw, ph, sr,
        device=torch.device("cpu"), backend="rfft2",
    )
    opt6_peaks = [tb._subpixel_peak_2d(opt6_cpu_rfft[i]) for i in range(len(meta6))]

    opt6_max_diff = max(
        float(np.max(np.abs(opt6_cpu_rfft - ref_stack))),
        float(np.max(np.abs(opt6_cpu_auto - ref_stack))),
    )
    opt6_peak_shift_diff = float(
        max(
            max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2]))
            for a, b in zip(opt6_peaks, ref_peaks)
        )
    )

    # Also test small-patch grouped F.conv2d parity (< 1e-4)
    opt6_conv_small, _meta_sm, be_conv = correlate_b7_patches_opt6(
        Cq, Eq, Cs, Es, mask_r, mask_r, xs_c[:2], ys_c[:2], 16, 16, 6,
        device=torch.device("cpu"), backend="conv2d",
    )
    opt6_cv2_small, _, _ = correlate_b7_patches_opt6(
        Cq, Eq, Cs, Es, mask_r, mask_r, xs_c[:2], ys_c[:2], 16, 16, 6,
        device=torch.device("cpu"), backend="cv2",
    )
    opt6_conv2d_max_diff = float(np.max(np.abs(opt6_conv_small - opt6_cv2_small)))

    opt6_gpu_info: Dict[str, Any] = {}
    if torch.cuda.is_available():
        # Warm up cuFFT plan once, then measure steady-state GPU latency + parity
        _ = correlate_b7_patches_opt6(
            Cq, Eq, Cs, Es, mask_r, mask_r, xs_c, ys_c, pw, ph, sr,
            device=torch.device("cuda"), backend="auto",
        )
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt6_gpu, _, be_gpu = correlate_b7_patches_opt6(
            Cq, Eq, Cs, Es, mask_r, mask_r, xs_c, ys_c, pw, ph, sr,
            device=torch.device("cuda"), backend="auto",
        )
        torch.cuda.synchronize()
        t_opt6_gpu = time.perf_counter() - t0
        gpu_diff = float(np.max(np.abs(opt6_gpu - ref_stack)))
        opt6_max_diff = max(opt6_max_diff, gpu_diff)
        opt6_gpu_info = {
            "gpu_opt6_ms": round(t_opt6_gpu * 1000.0, 2),
            "gpu_speedup_vs_cpu_ref": round(t_ref_opt6 / max(t_opt6_gpu, 1e-9), 2),
            "gpu_max_diff": gpu_diff,
            "backend_gpu": be_gpu,
        }

    opt6_ok = (opt6_max_diff < 1e-4) and (opt6_peak_shift_diff < 1e-4) and (opt6_conv2d_max_diff < 1e-4)
    results["OPT-6"] = {
        "passed": opt6_ok,
        "n_patches": int(len(meta6)),
        "max_surface_diff": opt6_max_diff,
        "max_peak_diff": opt6_peak_shift_diff,
        "conv2d_small_max_diff": opt6_conv2d_max_diff,
        "cpu_ref_ms": round(t_ref_opt6 * 1000.0, 2),
        "cpu_opt6_ms": round(t_opt6_cpu_auto * 1000.0, 2),
        "cpu_speedup": round(t_ref_opt6 / max(t_opt6_cpu_auto, 1e-9), 2),
        "backend_cpu_auto": be_cpu_auto,
        "backend_cpu_rfft": be_cpu_rfft,
        "backend_conv2d": be_conv,
        **opt6_gpu_info,
    }

    # --- 2. OPT-7 Parity, Zero-Energy Pre-Filter, Precomputed Gi Reuse, Chunked Peaks & CPU Timing ---
    H_m, W_m = 320, 320
    h_t, w_t = 64, 64
    I_np = _synthetic_scene(H_m, W_m, seed=202)
    Vi_np = np.ones((H_m, W_m), dtype=np.float32)
    Vi_np[:4, :] = 0.0
    T0_np = 1.0 - I_np[110 : 110 + h_t, 130 : 130 + w_t].copy()
    Vt_np = np.ones((h_t, w_t), dtype=bool)
    pairs5 = tb.SWEEP_GRIDS[5]
    Ts_np, M_np = tb.build_sweep_templates(T0_np, Vt_np, pairs5, erode_border=True)
    # Append one zero-energy template to test zero-energy pre-filtering parity
    Ts_with_zero = list(Ts_np) + [np.zeros((h_t, w_t), dtype=np.float32)]

    I_t = torch.from_numpy(I_np)
    Vi_t = torch.from_numpy(Vi_np)
    M_t = torch.from_numpy(M_np.astype(np.float32))
    Ts_t = [torch.from_numpy(x) for x in Ts_with_zero]

    t0 = time.perf_counter()
    S_ref, vf_ref, idx_ref = orient_scores_sweep_naive_ref(I_t, Vi_t, Ts_t, M_t, return_best_idx=True)
    t_ref_opt7 = time.perf_counter() - t0

    t0 = time.perf_counter()
    pre_ctx = precompute_dsmac_map_opt7(I_t, Vi_t, M_t, use_fp16_energy=True)
    S_opt7, vf_opt7, idx_opt7, st7 = orient_scores_sweep_opt7(
        I_t, Vi_t, Ts_t, M_t, return_best_idx=True, precomputed=pre_ctx, use_fp16_energy=True, return_stats=True,
    )
    t_opt7_cold = time.perf_counter() - t0

    # Second sweep reusing precomputed Gi buffer (simulating sweep_k=9 after sweep_k=5)
    t0 = time.perf_counter()
    S_reuse, vf_reuse, idx_reuse, st7_r = orient_scores_sweep_opt7(
        I_t, Vi_t, Ts_t, M_t, return_best_idx=True, precomputed=pre_ctx, use_fp16_energy=True, return_stats=True,
    )
    t_opt7_reused = time.perf_counter() - t0

    # All-zero template fast exit check
    S_z, vf_z, _, st7_z = orient_scores_sweep_opt7(
        I_t, Vi_t, [torch.zeros((h_t, w_t), dtype=torch.float32)], M_t, return_best_idx=True, return_stats=True,
    )

    ok_mask = vf_ref >= sd_dsmac.MIN_VALID
    pk_ref = sd_dsmac.peaks(S_ref, ok_mask, 16.0, 16)
    pk_opt7 = peaks_chunked_opt7(S_opt7, ok_mask, 16.0, 16, chunk_rows=64)

    opt7_score_diff = float((S_opt7 - S_ref).abs().max().item())
    opt7_vfrac_diff = float((vf_opt7 - vf_ref).abs().max().item())
    opt7_reuse_diff = float((S_reuse - S_opt7).abs().max().item())
    opt7_peaks_exact = (pk_opt7 == pk_ref)
    opt7_zero_ok = (st7["skipped_zero_templates"] == 1) and (st7_z["active_templates"] == 0) and float(S_z.abs().max().item()) == 0.0
    opt7_ok = (opt7_score_diff < 1e-4) and (opt7_vfrac_diff < 1e-4) and (opt7_reuse_diff == 0.0) and opt7_peaks_exact and opt7_zero_ok

    results["OPT-7"] = {
        "passed": opt7_ok,
        "max_score_diff": opt7_score_diff,
        "max_vfrac_diff": opt7_vfrac_diff,
        "reused_gi_diff": opt7_reuse_diff,
        "peaks_exact_match": opt7_peaks_exact,
        "n_peaks": len(pk_opt7),
        "zero_energy_prefilter_ok": opt7_zero_ok,
        "cpu_ref_ms": round(t_ref_opt7 * 1000.0, 2),
        "cpu_opt7_cold_ms": round(t_opt7_cold * 1000.0, 2),
        "cpu_opt7_reused_gi_ms": round(t_opt7_reused * 1000.0, 2),
        "cpu_speedup_cold": round(t_ref_opt7 / max(t_opt7_cold, 1e-9), 2),
        "cpu_speedup_reused_gi": round(t_ref_opt7 / max(t_opt7_reused, 1e-9), 2),
    }

    # --- 3. OPT-8 Crop Reuse Parity & Render Avoidance Timing ---
    lat0, lon0 = 27.1000, 71.4500
    g_src = 3.2
    w_big, h_big = 360, 360
    big_img = _synthetic_scene(h_big, w_big, seed=303)
    big_val = np.ones((h_big, w_big), dtype=bool)

    class _MockMapSet:
        def __init__(self):
            self.render_calls = 0

        def render(self, lat_c, lon_c, gsd_r, w_r, h_r):
            self.render_calls += 1
            # Simulate realistic 2 ms disk/pyramid decode latency on mock render
            time.sleep(0.002)
            out = _slice_cached_crop(big_img, big_val, lat0, lon0, g_src, lat_c, lon_c, gsd_r, w_r, h_r)
            if out is None:
                return np.zeros((h_r, w_r), dtype=np.float32), np.zeros((h_r, w_r), dtype=bool)
            return out

    mock_maps = _MockMapSet()
    # Populate fcache with quad_patches (exact GSD match) and s1_crops (finer GSD)
    fcache_test: Dict[str, Any] = {
        "quad_patches": {
            (round(lat0, 7), round(lon0, 7), 0.25, 1.0): (big_img, big_val, 60, 240, 240, g_src, 1.0),
        },
        "s1_crops": {},
        "qprep": {},
    }
    # Test 1: Exact center & shifted center reuse from quad_patches (0 maps.render calls!)
    la_sh, lo_sh = wgs84_local_to_latlon(32.0, -64.0, lat0, lon0)  # exact +10/-20 px shift at 3.2 m/px
    t0 = time.perf_counter()
    ref_c1, ref_v1 = mock_maps.render(la_sh, lo_sh, g_src, 200, 200)
    t_ref_opt8 = time.perf_counter() - t0
    calls_before = mock_maps.render_calls

    t0 = time.perf_counter()
    got_c1, got_v1, src_tag1 = render_or_reuse_crop_opt8(mock_maps, fcache_test, la_sh, lo_sh, g_src, 200, 200)
    t_opt8 = time.perf_counter() - t0
    calls_after = mock_maps.render_calls

    # Test 2: s1_crops reuse with automatic GSD discovery from fcache["qprep"]
    fcache_s1: Dict[str, Any] = {
        "quad_patches": {},
        "s1_crops": {
            (round(lat0, 7), round(lon0, 7)): (big_img, big_val),
        },
        "qprep": {
            ("raw", 1.0, 1440): {"geo_d": {"g_m": g_src, "wc": w_big, "hc": h_big}},
        },
    }
    got_s1, got_v_s1, src_tag_s1 = render_or_reuse_crop_opt8(mock_maps, fcache_s1, la_sh, lo_sh, g_src, 200, 200)
    calls_after_s1 = mock_maps.render_calls

    # Test 3: Out-of-coverage fallback cleanly invokes maps.render
    la_far, lo_far = wgs84_local_to_latlon(2000.0, 2000.0, lat0, lon0)
    _c_far, _v_far, src_tag_far = render_or_reuse_crop_opt8(mock_maps, fcache_test, la_far, lo_far, g_src, 200, 200)

    opt8_max_diff = max(float(np.max(np.abs(got_c1 - ref_c1))), float(np.max(np.abs(got_s1 - ref_c1))))
    opt8_mask_match = bool(np.array_equal(got_v1, ref_v1) and np.array_equal(got_v_s1, ref_v1))
    opt8_ok = (
        opt8_max_diff < 1e-4
        and opt8_mask_match
        and src_tag1 == "quad_patches"
        and src_tag_s1 == "s1_crops"
        and calls_after == calls_before
        and calls_after_s1 == calls_before
        and src_tag_far == "maps_render"
    )
    results["OPT-8"] = {
        "passed": opt8_ok,
        "max_pixel_diff": opt8_max_diff,
        "mask_exact_match": opt8_mask_match,
        "hit_sources": [src_tag1, src_tag_s1],
        "miss_source": src_tag_far,
        "render_calls_on_hit": calls_after_s1 - calls_before,
        "cpu_ref_ms": round(t_ref_opt8 * 1000.0, 3),
        "cpu_opt8_ms": round(t_opt8 * 1000.0, 3),
        "cpu_speedup": round(t_ref_opt8 / max(t_opt8, 1e-9), 1),
    }

    results["all_passed"] = bool(opt6_ok and opt7_ok and opt8_ok)
    if verbose:
        import json
        print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    res = run_local_opt_selftest(verbose=True)
    sys.exit(0 if res["all_passed"] else 1)
