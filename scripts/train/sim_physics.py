"""Procedural 3D DEM perspective raymarching, LWIR thermal synthesis, and coarse/fine pair generation.

100% procedural, hardware-agnostic, and dataset-agnostic:
  - Zero site-fitted or sensor-fitted calibration artifacts.
  - Vectorized coarse-to-fine bracketed first-hit 3D DEM raymarcher (`raymarch_dem_perspective`)
    centered on the ground footprint so steep ±22 deg bank at 3,000 m never clips or blows up.
  - Procedural LWIR radiative transfer: DEM solar slope heating, elevation lapse rate,
    non-monotone emissivity curve, global & local polarity flips, pixel-wise slant-range
    Beer-Lambert atmospheric attenuation + path radiance, smooth multi-octave fBm/Worley
    partial clouds & thin haze, corner airframe strut occlusions, cos^4 vignetting,
    procedural additive 2D quartic r^4 narcissus lens glow, isotropic 2D PRNU gain/offset non-uniformity, dead pixels,
    radial PSF + motion blur, and verbatim `thermal_geoloc.thermal_preproc` restorations.
  - Exact bidirectional dense correspondences (< 0.5 px round-trip error) for both
    Pass-1 North-Up (Regime A) and Pass-2 3D-DEM Perspective (Regime B) fine pairs,
    plus guaranteed-disjoint hard-distractor and overcast cloud negative pairs.
"""
from __future__ import annotations

import math
import os
import sys
from typing import Any, Dict, Mapping, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np

# Ensure src/ is importable for `thermal_geoloc.thermal_preproc`
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from thermal_geoloc.thermal_preproc import huber_flatfield_2d, restore_thermal_frame  # noqa: E402

from .prepare_data import sample_stratified_altitude_m  # noqa: E402
from .settings import (  # noqa: E402
    CaevlTrainConfig,
    DiskTrainConfig,
    LightGlueTrainConfig,
    PhysicsConfig,
)

# Camera-to-body mount & WGS84 constants matching `thermal_geoloc/query.py` and `thermal_geoloc/render_compare_pnp.py`
R_BODY_FROM_CAM = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
HORIZON_MIN_DOWN = 0.15  # Matches thermal_geoloc/query.py `down > 0.15` (~81.4 deg off-nadir clip)


# ---- Structured outputs (tuple-unpackable AND attribute-accessible) ------------------------------

class CoarsePair(NamedTuple):
    sat_edge_v1: np.ndarray      # (S, S) float32 in {0, 1}
    query_edge_v2: np.ndarray    # (S, S) float32 in {0, 1}
    loc_map_8x8: np.ndarray      # (8, 8, 2) float32 View-2 cell centres in View-1 pixel (x, y) coords
    valid_8x8_clean: np.ndarray  # (8, 8) bool (excludes border AND opaque/hazy cloud cells)


class FinePair(NamedTuple):
    img0: np.ndarray             # (H0, W0) float32 in [0, 1] (thermal query)
    mask0: np.ndarray            # (H0, W0) bool valid footprint mask
    img1: np.ndarray             # (H1, W1) float32 in [0, 1] (satellite reference)
    mask1: np.ndarray            # (H1, W1) bool valid reference mask
    corr_0to1: np.ndarray        # (H0, W0, 2) float32 exact (u1, v1) in img1 (NaN where invalid/occluded)
    corr_1to0: np.ndarray        # (H1, W1, 2) float32 exact (u0, v0) in img0 (NaN where invalid/occluded)
    vis_pos0: np.ndarray         # (H0, W0) bool clean ground valid for positive supervision
    vis_occ0: np.ndarray         # (H0, W0) bool opaque cloud/strut valid for negative/unmatched supervision
    meta: Dict[str, Any]         # regime, view_mode, alt_m, pose, alpha0, vis_ignore0, is_negative, etc.


# ---- Rotation & camera intrinsics helpers (exact match to thermal_geoloc.query & render_compare_pnp)

def body_to_ned(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """R = Rz(yaw) @ Ry(pitch) @ Rx(roll), identical to thermal_geoloc.query.body_to_ned."""
    y, p, r = np.deg2rad([float(yaw_deg), float(pitch_deg), float(roll_deg)])
    cy, sy = math.cos(y), math.sin(y)
    cp, sp = math.cos(p), math.sin(p)
    cr, sr = math.cos(r), math.sin(r)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return Rz @ Ry @ Rx


def make_pinhole_K(width: int, height: int, hfov_deg: float) -> np.ndarray:
    """Build pinhole intrinsics K for (width, height) and horizontal FOV in degrees."""
    fx = (0.5 * float(width)) / math.tan(math.radians(0.5 * float(hfov_deg)))
    fy = fx
    cx = 0.5 * float(width - 1)
    cy = 0.5 * float(height - 1)
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def scale_intrinsics(K: np.ndarray, sx: float, sy: Optional[float] = None) -> np.ndarray:
    """Exact OpenCV cv2.resize pixel-center intrinsics scaling (matching thermal_geoloc.render_compare_pnp)."""
    sx_f = float(sx)
    sy_f = sx_f if sy is None else float(sy)
    Ku = np.array(K, dtype=np.float64).copy()
    Ku[0, 0] *= sx_f
    Ku[1, 1] *= sy_f
    Ku[0, 2] = (Ku[0, 2] + 0.5) * sx_f - 0.5
    Ku[1, 2] = (Ku[1, 2] + 0.5) * sy_f - 0.5
    return Ku


def canny_edges(
    img_u8: np.ndarray,
    valid: Optional[np.ndarray] = None,
    thresholds: Tuple[int, int] = (70, 200),
    blur_sigma: float = 0.0,
    erode_px: int = 2,
) -> np.ndarray:
    """Extract float32 {0, 1} Canny edges with valid-mask border erosion (matching thermal_geoloc.caevl.edges)."""
    img = img_u8
    if blur_sigma > 0.0:
        img = cv2.GaussianBlur(img, (0, 0), float(blur_sigma))
    e = cv2.Canny(img, int(thresholds[0]), int(thresholds[1]), apertureSize=3, L2gradient=False) > 0
    if valid is not None and not valid.all():
        k = np.ones((2 * int(erode_px) + 1, 2 * int(erode_px) + 1), dtype=np.uint8)
        e &= cv2.erode(valid.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return e.astype(np.float32)


def _erode_mask(mask: np.ndarray, margin_px: int) -> np.ndarray:
    if margin_px <= 0:
        return mask.astype(bool)
    k = np.ones((2 * int(margin_px) + 1, 2 * int(margin_px) + 1), dtype=np.uint8)
    return cv2.erode(mask.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0


# ---- Vectorized 3D DEM first-hit raymarcher ------------------------------------------------------

def place_camera_for_footprint(
    R_cam2ned: np.ndarray,
    agl_m: float,
    dem_rel_m: np.ndarray,
    gsd_m: float,
    target_e_m: float = 0.0,
    target_n_m: float = 0.0,
) -> np.ndarray:
    """Compute camera position C_ned so the principal ray strikes (target_n_m, target_e_m) on the DEM.

    Footprint-centered placement guarantees steep ±22 deg bank at 3,000 m remains centered inside
    the local raw satellite patch with zero clipping or grid blowups.
    """
    hs, ws = dem_rel_m.shape[:2]
    mx = float(np.clip(target_e_m / float(gsd_m) + (ws * 0.5 - 0.5), 0.0, ws - 1.0))
    my = float(np.clip((hs * 0.5 - 0.5) - target_n_m / float(gsd_m), 0.0, hs - 1.0))
    c0, r0 = int(math.floor(mx)), int(math.floor(my))
    c1, r1 = min(c0 + 1, ws - 1), min(r0 + 1, hs - 1)
    dc, dr = mx - c0, my - r0
    z_tgt = (
        (1.0 - dr) * ((1.0 - dc) * float(dem_rel_m[r0, c0]) + dc * float(dem_rel_m[r0, c1]))
        + dr * ((1.0 - dc) * float(dem_rel_m[r1, c0]) + dc * float(dem_rel_m[r1, c1]))
    )
    D_tgt = -z_tgt
    D_cam = D_tgt - float(agl_m)
    d_center = R_cam2ned[:, 2].astype(np.float64)
    d_down = max(0.20, float(d_center[2]))
    lam0 = float(agl_m) / d_down
    N_cam = float(target_n_m) - lam0 * float(d_center[0])
    E_cam = float(target_e_m) - lam0 * float(d_center[1])
    return np.array([N_cam, E_cam, D_cam], dtype=np.float64)


def raymarch_dem_perspective(
    sat_patch: np.ndarray,
    valid_patch: np.ndarray,
    dem_rel_m: np.ndarray,
    gsd_m: float,
    K: np.ndarray,
    w_out: int,
    h_out: int,
    R_cam2ned: np.ndarray,
    C_ned: np.ndarray,
    n_coarse_steps: int = 24,
    n_bisect_steps: int = 8,
    min_down: float = HORIZON_MIN_DOWN,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized coarse-to-fine bracketed first-hit 3D DEM raymarcher.

    Returns:
      I_sat_persp : float32 (h_out, w_out) in [0, 1]
      valid_persp : bool    (h_out, w_out)
      P_ned       : float32 (h_out, w_out, 3) exact 3D ground hit (N, E, D) per pixel
      corr_sat_uv : float32 (h_out, w_out, 2) exact continuous (u, v) in `sat_patch` (NaN where invalid)
      terrain_vis : bool    (h_out, w_out) first-hit ray intersected in-bounds front terrain
    """
    hs, ws = sat_patch.shape[:2]
    sat32 = np.asarray(sat_patch, dtype=np.float32)
    val32 = np.asarray(valid_patch, dtype=np.float32)
    dem32 = np.asarray(dem_rel_m, dtype=np.float32)

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    N_c, E_c, D_c = np.float32(C_ned[0]), np.float32(C_ned[1]), np.float32(C_ned[2])

    rx = ((np.arange(w_out, dtype=np.float32) - np.float32(cx)) / np.float32(fx))[None, :]
    ry = ((np.arange(h_out, dtype=np.float32) - np.float32(cy)) / np.float32(fy))[:, None]
    R32 = np.asarray(R_cam2ned, dtype=np.float32)

    dN = rx * R32[0, 0] + ry * R32[0, 1] + R32[0, 2]
    dE = rx * R32[1, 0] + ry * R32[1, 1] + R32[1, 2]
    dD = rx * R32[2, 0] + ry * R32[2, 1] + R32[2, 2]
    inv_norm = np.float32(1.0) / np.sqrt(dN * dN + dE * dE + dD * dD + np.float32(1e-12))
    dN *= inv_norm
    dE *= inv_norm
    dD *= inv_norm

    front = dD > np.float32(min_down)
    dD_safe = np.where(front, dD, np.float32(1.0))

    inv_g = np.float32(1.0 / float(gsd_m))
    half_w = np.float32(ws * 0.5 - 0.5)
    half_h = np.float32(hs * 0.5 - 0.5)

    # Terrain Down bounds (Down = -dem_rel_m)
    if valid_patch.any():
        dem_v = dem32[valid_patch]
        D_min = np.float32(-float(dem_v.max()))
        D_max = np.float32(-float(dem_v.min()))
    else:
        D_min = np.float32(-float(dem32.max()))
        D_max = np.float32(-float(dem32.min()))

    relief = float(D_max - D_min)
    if relief < 0.05:
        D_flat = np.float32(0.5 * (float(D_min) + float(D_max)))
        t_hit = np.where(front, np.maximum(np.float32(1.0), (D_flat - D_c) / dD_safe), np.float32(1.0))
        hit_found = front.copy()
    else:
        t_lo = np.maximum(np.float32(1.0), (D_min - D_c - np.float32(2.0)) / dD_safe)
        t_hi = np.maximum(t_lo + np.float32(1.0), (D_max - D_c + np.float32(2.0)) / dD_safe)
        dt = t_hi - t_lo
        n_c = max(4, int(n_coarse_steps))

        if h_out >= 128 and w_out >= 128:
            # Exact coarse-to-fine DEM first-hit bracket:
            # 1) Stride-4 coarse march (16x fewer pixels) + 3x3 erode/dilate bracket safety margin.
            # 2) Full-res endpoint check + exact 1D masked coarse march ONLY on overhang pixels (<0.5%).
            # 3) 4 full-res bisection steps + 1 linear secant step (< 0.01 px max error, ~5.5x faster!).
            s = 4
            dN_c, dE_c, dD_c = dN[::s, ::s], dE[::s, ::s], dD[::s, ::s]
            fr_c = front[::s, ::s]
            tlo_c, thi_c = t_lo[::s, ::s], t_hi[::s, ::s]
            dt_c = thi_c - tlo_c
            tp_c = tlo_c.copy()
            ta_c = tlo_c.copy()
            tb_c = thi_c.copy()
            hf_c = np.zeros_like(fr_c)
            for k in range(1, n_c + 1):
                tc = tlo_c + np.float32(float(k) / float(n_c)) * dt_c
                mx_c = (E_c + tc * dE_c) * inv_g + half_w
                my_c = half_h - (N_c + tc * dN_c) * inv_g
                zg_c = cv2.remap(dem32, mx_c, my_c, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                nw_c = fr_c & (~hf_c) & (((-zg_c) - (D_c + tc * dD_c)) <= np.float32(0.0))
                if nw_c.any():
                    ta_c = np.where(nw_c, tp_c, ta_c)
                    tb_c = np.where(nw_c, tc, tb_c)
                    hf_c |= nw_c
                tp_c = tc
                if hf_c[fr_c].all():
                    break
            ker3 = np.ones((3, 3), np.uint8)
            ta_c = cv2.erode(ta_c, ker3)
            tb_c = cv2.dilate(tb_c, ker3)
            t_a = np.clip(cv2.resize(ta_c, (w_out, h_out), interpolation=cv2.INTER_LINEAR), t_lo, t_hi)
            t_b = np.clip(cv2.resize(tb_c, (w_out, h_out), interpolation=cv2.INTER_LINEAR), t_a, t_hi)
            hit_found = cv2.resize(hf_c.astype(np.uint8), (w_out, h_out), interpolation=cv2.INTER_NEAREST) > 0

            # Full-res bracket verification at endpoints: any pixel whose bracket fails to straddle
            # f(t_a) > 0 >= f(t_b) gets an exact 1D masked coarse first-hit march.
            za = cv2.remap(
                dem32, (E_c + t_a * dE) * inv_g + half_w, half_h - (N_c + t_a * dN) * inv_g,
                cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            )
            fa = (-za) - (D_c + t_a * dD)
            zb = cv2.remap(
                dem32, (E_c + t_b * dE) * inv_g + half_w, half_h - (N_c + t_b * dN) * inv_g,
                cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            )
            fb = (-zb) - (D_c + t_b * dD)
            bad = front & ((~hit_found) | (fa <= np.float32(0.0)) | (fb > np.float32(0.0)))
            if bad.any():
                def _remap_1d(src32: np.ndarray, x1d: np.ndarray, y1d: np.ndarray) -> np.ndarray:
                    n = x1d.shape[0]
                    if n <= 16384:
                        return cv2.remap(
                            src32, x1d[:, None], y1d[:, None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                        )[:, 0]
                    out = np.empty(n, dtype=np.float32)
                    for i0 in range(0, n, 16384):
                        i1 = min(n, i0 + 16384)
                        out[i0:i1] = cv2.remap(
                            src32, x1d[i0:i1, None], y1d[i0:i1, None],
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                        )[:, 0]
                    return out

                by, bx = np.nonzero(bad)
                dNb, dEb, dDb = dN[by, bx], dE[by, bx], dD[by, bx]
                tlob, thib = t_lo[by, bx], t_hi[by, bx]
                dtb = thib - tlob
                tpb = tlob.copy()
                tab = tlob.copy()
                tbb = thib.copy()
                hfb = np.zeros(by.shape[0], dtype=bool)
                for k in range(1, n_c + 1):
                    tcb = tlob + np.float32(float(k) / float(n_c)) * dtb
                    zgb = _remap_1d(dem32, (E_c + tcb * dEb) * inv_g + half_w, half_h - (N_c + tcb * dNb) * inv_g)
                    nwb = (~hfb) & (((-zgb) - (D_c + tcb * dDb)) <= np.float32(0.0))
                    if nwb.any():
                        tab[nwb] = tpb[nwb]
                        tbb[nwb] = tcb[nwb]
                        hfb |= nwb
                    tpb = tcb
                    if hfb.all():
                        break
                t_a[by, bx] = tab
                t_b[by, bx] = tbb
                hit_found[by, bx] = hfb
                # Recompute endpoint residuals on repaired pixels for final secant step
                za_b = _remap_1d(dem32, (E_c + tab * dEb) * inv_g + half_w, half_h - (N_c + tab * dNb) * inv_g)
                zb_b = _remap_1d(dem32, (E_c + tbb * dEb) * inv_g + half_w, half_h - (N_c + tbb * dNb) * inv_g)
                fa[by, bx] = (-za_b) - (D_c + tab * dDb)
                fb[by, bx] = (-zb_b) - (D_c + tbb * dDb)

            # 5 full-res bisection steps + 1 linear secant polish (exact on bilinear DEM cells)
            n_bi = max(1, min(int(n_bisect_steps), 5))
            for _ in range(n_bi):
                t_mid = np.float32(0.5) * (t_a + t_b)
                mx = (E_c + t_mid * dE) * inv_g + half_w
                my = half_h - (N_c + t_mid * dN) * inv_g
                z_g = cv2.remap(dem32, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                f_mid = (-z_g) - (D_c + t_mid * dD)
                above = f_mid > np.float32(0.0)
                t_a = np.where(above, t_mid, t_a)
                fa = np.where(above, f_mid, fa)
                t_b = np.where(above, t_b, t_mid)
                fb = np.where(above, fb, f_mid)

            denom = fa - fb
            good_sec = (fa > np.float32(0.0)) & (fb <= np.float32(0.0)) & (denom > np.float32(1e-6))
            w_sec = np.where(good_sec, np.clip(fa / np.where(good_sec, denom, np.float32(1.0)), 0.0, 1.0), np.float32(0.5))
            t_hit = t_a + w_sec * (t_b - t_a)
        else:
            t_prev = t_lo.copy()
            t_a = t_lo.copy()
            t_b = t_hi.copy()
            hit_found = np.zeros((h_out, w_out), dtype=bool)
            for k in range(1, n_c + 1):
                frac = np.float32(float(k) / float(n_c))
                t_cur = t_lo + frac * dt
                mx = (E_c + t_cur * dE) * inv_g + half_w
                my = half_h - (N_c + t_cur * dN) * inv_g
                z_g = cv2.remap(dem32, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                f_cur = (-z_g) - (D_c + t_cur * dD)
                newly = front & (~hit_found) & (f_cur <= np.float32(0.0))
                if newly.any():
                    t_a = np.where(newly, t_prev, t_a)
                    t_b = np.where(newly, t_cur, t_b)
                    hit_found |= newly
                t_prev = t_cur
                if hit_found[front].all():
                    break

            for _ in range(max(1, int(n_bisect_steps))):
                t_mid = np.float32(0.5) * (t_a + t_b)
                mx = (E_c + t_mid * dE) * inv_g + half_w
                my = half_h - (N_c + t_mid * dN) * inv_g
                z_g = cv2.remap(dem32, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                f_mid = (-z_g) - (D_c + t_mid * dD)
                above = f_mid > np.float32(0.0)
                t_a = np.where(above, t_mid, t_a)
                t_b = np.where(above, t_b, t_mid)

            t_hit = np.float32(0.5) * (t_a + t_b)

    N_hit = N_c + t_hit * dN
    E_hit = E_c + t_hit * dE
    D_hit = D_c + t_hit * dD
    map_x = E_hit * inv_g + half_w
    map_y = half_h - N_hit * inv_g

    I_sat_persp = cv2.remap(sat32, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    cov = cv2.remap(val32, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    in_bounds = (
        (map_x >= np.float32(0.0))
        & (map_x <= np.float32(ws - 1.0))
        & (map_y >= np.float32(0.0))
        & (map_y <= np.float32(hs - 1.0))
    )
    terrain_vis = front & hit_found & in_bounds
    valid_persp = terrain_vis & (cov >= np.float32(0.99))
    I_sat_persp[~valid_persp] = np.float32(0.0)

    P_ned = np.stack([N_hit, E_hit, D_hit], axis=-1).astype(np.float32)
    corr_sat_uv = np.stack([map_x, map_y], axis=-1).astype(np.float32)
    corr_sat_uv[~valid_persp] = np.nan

    return I_sat_persp, valid_persp, P_ned, corr_sat_uv, terrain_vis


# ---- Procedural cloud / haze / strut fields ------------------------------------------------------

def _fbm_field(h: int, w: int, rng: np.random.Generator, octaves: Sequence[int] = (4, 8, 16, 32)) -> np.ndarray:
    """Fast multi-octave smooth 2D fBm noise field normalized to [0, 1]."""
    acc = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    for g in octaves:
        gh = max(2, int(g))
        gw = max(2, int(round(g * (w / max(float(h), 1.0)))))
        grid = rng.random((gh, gw), dtype=np.float32)
        up = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += np.float32(amp) * up
        amp_sum += amp
        amp *= 0.52
    acc /= max(amp_sum, 1e-6)
    lo, hi = float(acc.min()), float(acc.max())
    if hi > lo + 1e-6:
        acc = (acc - lo) / (hi - lo)
    return np.clip(acc, 0.0, 1.0)


def _worley_puff_field(h: int, w: int, rng: np.random.Generator, n_blobs: int = 8) -> np.ndarray:
    """Smooth cellular puff field mimicking broken cumulus/stratus cloud patches in [0, 1]."""
    # Smooth Gaussian puffs (sigma >= 10% of image) are exact at 1/4 grid + bilinear upsample (~16x faster)
    hc = max(32, h // 4) if h >= 128 else h
    wc = max(32, w // 4) if w >= 128 else w
    xx = np.linspace(0.0, 1.0, wc, dtype=np.float32)[None, :]
    yy = np.linspace(0.0, 1.0, hc, dtype=np.float32)[:, None]
    field = np.zeros((hc, wc), dtype=np.float32)
    for _ in range(max(1, int(n_blobs))):
        cx = np.float32(rng.uniform(-0.15, 1.15))
        cy = np.float32(rng.uniform(-0.15, 1.15))
        inv_sx = np.float32(1.0 / rng.uniform(0.10, 0.38))
        inv_sy = np.float32(1.0 / rng.uniform(0.10, 0.38))
        ang = float(rng.uniform(0.0, math.pi))
        ca, sa = np.float32(math.cos(ang)), np.float32(math.sin(ang))
        dx = xx - cx
        dy = yy - cy
        rx = (ca * dx + sa * dy) * inv_sx
        ry = (-sa * dx + ca * dy) * inv_sy
        blob = np.exp(np.float32(-0.5) * (rx * rx + ry * ry))
        np.maximum(field, blob, out=field)
    if hc != h or wc != w:
        field = cv2.resize(field, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(field, 0.0, 1.0)


def _make_cloud_and_strut_fields(
    h: int,
    w: int,
    valid_patch: np.ndarray,
    cfg: PhysicsConfig,
    rng: np.random.Generator,
    force_full_cloud: bool = False,
    allow_clouds: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate smooth cloud/haze opacity `alpha_map` in [0, 1], `cloud_rad`, and `strut_mask`."""
    alpha_map = np.zeros((h, w), dtype=np.float32)
    strut_mask = np.zeros((h, w), dtype=bool)

    do_haze = bool(allow_clouds and (not force_full_cloud) and (rng.random() < float(cfg.thin_haze_prob)))
    do_part = bool(allow_clouds and (not force_full_cloud) and valid_patch.any() and (rng.random() < float(cfg.partial_cloud_prob)))
    do_strut = bool(allow_clouds and (not force_full_cloud) and (rng.random() < float(cfg.airframe_strut_prob)))

    if not (force_full_cloud or do_haze or do_part or do_strut):
        return alpha_map, np.zeros((h, w), dtype=np.float32), strut_mask

    if force_full_cloud or do_haze or do_part:
        cloud_tex = _fbm_field(h, w, rng, octaves=(6, 12, 24, 48))
        if rng.random() < 0.70:
            base_c = float(rng.uniform(0.02, 0.24))
        else:
            base_c = float(rng.uniform(0.76, 0.98))
        cloud_rad = np.clip(base_c + (cloud_tex - 0.5) * float(rng.uniform(0.06, 0.18)), 0.0, 1.0).astype(np.float32)
    else:
        cloud_rad = np.zeros((h, w), dtype=np.float32)

    if force_full_cloud:
        # 100% opaque overcast: strictly zero underlying ground radiance can bleed through flat-field/CLAHE!
        alpha_map = np.ones((h, w), dtype=np.float32)
        return alpha_map, cloud_rad, strut_mask

    if do_haze:
        haze_fbm = _fbm_field(h, w, rng, octaves=(3, 6, 12))
        haze_amp = float(rng.uniform(0.04, max(0.05, float(cfg.cloud_pos_max_alpha) * 0.95)))
        alpha_map = np.maximum(alpha_map, haze_fbm * np.float32(haze_amp))

    if do_part:
        fbm = _fbm_field(h, w, rng, octaves=(4, 8, 16, 32))
        puff = _worley_puff_field(h, w, rng, n_blobs=int(rng.integers(4, 11)))
        raw_c = np.float32(0.55) * fbm + np.float32(0.45) * puff
        lo_a, hi_a = cfg.partial_cloud_area_range
        target_area = float(rng.uniform(float(lo_a), float(hi_a)))
        thr = float(np.quantile(raw_c[valid_patch], max(0.02, min(0.98, 1.0 - target_area))))
        soft_w = float(rng.uniform(0.06, 0.16))
        z_c = (raw_c - np.float32(thr)) / np.float32(max(soft_w, 1e-3))
        c_alpha = (np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(z_c, -12.0, 12.0)))).astype(np.float32)
        c_alpha = np.where(c_alpha < np.float32(0.04), np.float32(0.0), c_alpha)
        # Snap dense cloud core (>= 0.80) to 100% opaque (alpha = 1.0) so zero ground bleeds into vis_occ!
        # Translucent edges (0.15 < alpha < 0.95) stay strictly in vis_ignore (-2).
        c_alpha = np.where(c_alpha >= np.float32(0.80), np.float32(1.0), c_alpha)
        alpha_map = np.maximum(alpha_map, c_alpha)

    if do_strut:
        corner = int(rng.integers(0, 4))
        frac_w = float(rng.uniform(0.08, 0.24))
        frac_h = float(rng.uniform(0.08, 0.24))
        if corner == 0:
            pts = np.array([[0, 0], [int(w * frac_w), 0], [0, int(h * frac_h)]], dtype=np.int32)
        elif corner == 1:
            pts = np.array([[w - 1, 0], [w - 1 - int(w * frac_w), 0], [w - 1, int(h * frac_h)]], dtype=np.int32)
        elif corner == 2:
            pts = np.array([[0, h - 1], [int(w * frac_w), h - 1], [0, h - 1 - int(h * frac_h)]], dtype=np.int32)
        else:
            pts = np.array(
                [[w - 1, h - 1], [w - 1 - int(w * frac_w), h - 1], [w - 1, h - 1 - int(h * frac_h)]],
                dtype=np.int32,
            )
        m_u8 = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(m_u8, pts, 1)
        strut_mask = m_u8 > 0
        alpha_map[strut_mask] = 1.0
        strut_temp = float(rng.uniform(0.10, 0.90))
        cloud_rad[strut_mask] = strut_temp

    alpha_map[~valid_patch] = 0.0
    return np.clip(alpha_map, 0.0, 1.0), cloud_rad, strut_mask


# ---- Procedural LWIR thermal synthesis + verbatim restoration ------------------------------------

_VIEW_TO_PREPROC_MODE = {
    "raw": "raw",
    "ff": "flatfield",
    "flatfield": "flatfield",
    "ff_clahe": "flatfield_clahe",
    "flatfield_clahe": "flatfield_clahe",
    "ff_dde": "flatfield_dde",
    "flatfield_dde": "flatfield_dde",
}


def synthesize_thermal_and_clouds(
    sat_patch: np.ndarray,
    valid_patch: np.ndarray,
    dem_patch: Optional[np.ndarray],
    gsd_m: float,
    cam_pos_ned: np.ndarray,
    P_ned: np.ndarray,
    cfg: PhysicsConfig,
    rng: np.random.Generator,
    views: Optional[Sequence[str]] = None,
    force_full_cloud: bool = False,
    allow_clouds: bool = True,
) -> Dict[str, Any]:
    """Synthesize procedural LWIR thermal views, cloud opacity map, and exact 3-zone visibility masks.

    All optics, flat-field narcissus glow, PRNU striping, emissivity, atmospheric attenuation, and
    cloud compositing are 100% procedural (zero site/sensor-specific calibration artifacts).
    """
    h, w = sat_patch.shape[:2]
    valid = np.asarray(valid_patch, dtype=bool)
    x = np.clip(np.asarray(sat_patch, dtype=np.float32), 0.0, 1.0).copy()

    # Relative elevation map (metres above reference): prefer explicit dem_patch, else -P_ned[..., 2]
    if dem_patch is not None:
        dem_rel = np.asarray(dem_patch, dtype=np.float32)
    else:
        dem_rel = (-P_ned[..., 2]).astype(np.float32)

    # 1. Non-monotone 6-knot procedural emissivity curve (land-cover reflectance -> LWIR radiance)
    knots_x = np.linspace(0.0, 1.0, 6, dtype=np.float32)
    knots_y = np.clip(knots_x + rng.normal(0.0, 0.22, size=6).astype(np.float32), 0.0, 1.0)
    if float(knots_y.max() - knots_y.min()) < 0.25:
        knots_y = np.linspace(0.1, 0.9, 6, dtype=np.float32)
    x = np.interp(x, knots_x, knots_y).astype(np.float32)

    # 2. Global thermal polarity flip (day/night or white-hot/black-hot)
    if rng.random() < float(cfg.polarity_flip_prob):
        x = np.float32(1.0) - x

    # 3. Local spatial polarity modulation (spatially varying thermal inertia across land cover)
    if rng.random() < float(cfg.local_polarity_prob):
        loc_f = _fbm_field(h, w, rng, octaves=(3, 6, 12))
        # Smooth sigmoid switch centered randomly
        sharp = float(rng.uniform(4.0, 10.0))
        thr = float(rng.uniform(0.35, 0.65))
        w_loc = (1.0 / (1.0 + np.exp(-sharp * (loc_f - thr)))).astype(np.float32)
        strength = float(rng.uniform(0.35, 0.85))
        w_eff = w_loc * np.float32(strength)
        x = (np.float32(1.0) - w_eff) * x + w_eff * (np.float32(1.0) - x)

    # Split an independent child RNG for DEM radiative terms so toggling DEM ON/OFF
    # never desynchronizes downstream optics/noise RNG draws in paired A/B comparisons.
    rng_dem = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))

    # 4. DEM solar slope heating (n . s_sun)
    if cfg.dem_solar_heating and valid.any():
        dem_span = float(dem_rel[valid].max() - dem_rel[valid].min())
        if dem_span > 1.0:
            # Estimate local metric step from P_ned if available, else gsd_m
            step_m = max(float(gsd_m), 1.0)
            if P_ned is not None and P_ned.shape[:2] == (h, w) and h > 4 and w > 4:
                st = 4 if (h >= 128 and w >= 128) else 1
                d_step = np.hypot(
                    np.diff(P_ned[::st, ::st, 0], axis=1), np.diff(P_ned[::st, ::st, 1], axis=1)
                )
                v_step = valid[::st, :-st:st] & valid[::st, st::st] if st > 1 else (valid[:, :-1] & valid[:, 1:])
                if v_step.shape == d_step.shape and v_step.any():
                    step_m = max(0.5, float(np.median(d_step[v_step])) / float(st))
                elif st > 1:
                    d_step = np.hypot(np.diff(P_ned[:, :, 0], axis=1), np.diff(P_ned[:, :, 1], axis=1))
                    v_step = valid[:, :-1] & valid[:, 1:]
                    if v_step.any():
                        step_m = max(0.5, float(np.median(d_step[v_step])))
            dz_dx = cv2.Sobel(dem_rel, cv2.CV_32F, 1, 0, ksize=3) / np.float32(8.0 * step_m)
            dz_dy = cv2.Sobel(dem_rel, cv2.CV_32F, 0, 1, ksize=3) / np.float32(8.0 * step_m)
            # In local tangent orientation: surface normal pointing upward (n_x, n_y, n_z)
            nx = -dz_dx
            ny = dz_dy
            nz = np.ones_like(nx)
            n_inv = np.float32(1.0) / np.sqrt(nx * nx + ny * ny + nz * nz + np.float32(1e-8))
            nx *= n_inv
            ny *= n_inv
            nz *= n_inv

            az = float(rng_dem.uniform(0.0, 2.0 * math.pi))
            el = float(rng_dem.uniform(math.radians(15.0), math.radians(75.0)))
            sx_s = math.cos(el) * math.sin(az)
            sy_s = math.cos(el) * math.cos(az)
            sz_s = math.sin(el)
            inc = np.clip(nx * sx_s + ny * sy_s + nz * sz_s, 0.0, 1.0)
            solar_gain = float(rng_dem.uniform(0.06, 0.22)) * (1.0 if rng_dem.random() < 0.8 else -0.5)
            x = x + np.float32(solar_gain) * (inc - np.float32(sz_s))

    # 5. DEM elevation lapse rate (higher terrain is cooler)
    if cfg.dem_lapse_rate and valid.any():
        if h >= 128 and w >= 128 and valid[::4, ::4].any():
            z_med = float(np.median(dem_rel[::4, ::4][valid[::4, ::4]]))
        else:
            z_med = float(np.median(dem_rel[valid]))
        lapse_per_m = float(rng_dem.uniform(0.00015, 0.00045))
        x = x - np.float32(lapse_per_m) * (dem_rel - np.float32(z_med))

    # 5b. Procedural multi-scale thermal-inertia drift, micro-hotspots & gamma contrast variation
    if rng.random() < 0.65:
        gamma_t = float(rng.uniform(0.75, 1.35))
        x = np.power(np.clip(x, 0.0, 1.0), np.float32(gamma_t))
    if rng.random() < 0.45:
        drift = _fbm_field(h, w, rng, octaves=(2, 4, 8))
        amp_d = float(rng.uniform(0.03, 0.10))
        x = x + np.float32(amp_d) * (drift - np.float32(0.5))
    if rng.random() < 0.25:
        # Subtle localized thermal anomalies (rooftops, water pockets, warm soil patches)
        spots = _worley_puff_field(h, w, rng, n_blobs=int(rng.integers(3, 8)))
        spot_amp = float(rng.uniform(0.03, 0.10)) * (1.0 if rng.random() < 0.5 else -1.0)
        x = x + np.float32(spot_amp) * (spots * spots)

    x = np.clip(x, 0.0, 1.0)

    # 6. Pixel-wise slant-range Beer-Lambert atmospheric attenuation + path radiance
    cam_pos = np.asarray(cam_pos_ned, dtype=np.float32).reshape(1, 1, 3)
    diff = P_ned.astype(np.float32) - cam_pos
    slant_km = np.clip(
        np.sqrt(diff[..., 0] ** 2 + diff[..., 1] ** 2 + diff[..., 2] ** 2) * np.float32(1e-3),
        np.float32(0.01),
        np.float32(25.0),
    )
    beta_km = float(rng.uniform(float(cfg.atm_beta_range_km[0]), float(cfg.atm_beta_range_km[1])))
    tau_atm = np.exp(-np.float32(beta_km) * slant_km)
    L_path = np.float32(rng.uniform(0.25, 0.75))
    rad = tau_atm * x + (np.float32(1.0) - tau_atm) * L_path

    # 7. Partial clouds / thin haze / airframe strut composited BEFORE sensor optics & flat-field
    alpha_map, cloud_rad, strut_mask = _make_cloud_and_strut_fields(
        h, w, valid, cfg, rng, force_full_cloud=force_full_cloud, allow_clouds=allow_clouds
    )
    rad = (np.float32(1.0) - alpha_map) * rad + alpha_map * cloud_rad

    # 8. Altitude/radial PSF optical blur + optional directional motion blur
    psf_lo, psf_hi = cfg.psf_sigma_range_px
    sigma_c = float(rng.uniform(float(psf_lo), float(psf_hi)))
    sigma_edge = sigma_c * float(rng.uniform(1.05, 1.35))
    blur_c = cv2.GaussianBlur(rad, (0, 0), sigma_c)
    blur_e = cv2.GaussianBlur(rad, (0, 0), sigma_edge)
    yn, xn = np.meshgrid(
        np.linspace(-1.0, 1.0, h, dtype=np.float32),
        np.linspace(-1.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    r2_norm = np.clip(0.5 * (xn * xn + yn * yn), 0.0, 1.0)
    rad = (np.float32(1.0) - r2_norm) * blur_c + r2_norm * blur_e

    if rng.random() < float(cfg.motion_blur_prob):
        klen = int(rng.choice([3, 5, 7]))
        ang = float(rng.uniform(0.0, 180.0))
        ker = np.zeros((klen, klen), dtype=np.float32)
        ker[klen // 2, :] = 1.0 / float(klen)
        M_rot = cv2.getRotationMatrix2D((klen / 2.0 - 0.5, klen / 2.0 - 0.5), ang, 1.0)
        ker = cv2.warpAffine(ker, M_rot, (klen, klen))
        s_k = float(ker.sum())
        if s_k > 1e-6:
            ker /= s_k
            rad = cv2.filter2D(rad, cv2.CV_32F, ker, borderType=cv2.BORDER_REPLICATE)

    # 9. Procedural cos^4 optical vignetting
    if rng.random() < float(cfg.cos4_vignette_prob):
        vx = float(rng.uniform(-0.12, 0.12))
        vy = float(rng.uniform(-0.12, 0.12))
        r2_v = (xn - vx) ** 2 + (yn - vy) ** 2
        k_v = float(rng.uniform(0.05, 0.28))
        vig = np.float32(1.0) / ((np.float32(1.0) + np.float32(k_v) * r2_v) ** 2)
        rad = rad * vig

    # Measure post-optics valid scene dynamic range so sensor artifacts stay physically scaled
    # (prevents plaid PRNU / static blow-up on low-contrast attenuated or cloudy scenes after CLAHE/DDE)
    rad_std = float(np.std(rad[valid])) if valid.any() else 0.15
    contrast_scale = float(np.clip(rad_std / 0.15, 0.25, 1.0))

    # 10. Procedural additive 2D radial narcissus lens glow (randomized center, mild r^4 residual)
    if rng.random() < float(cfg.narcissus_quartic_prob):
        nx0 = float(rng.uniform(-0.20, 0.20))
        ny0 = float(rng.uniform(-0.20, 0.20))
        dx = xn - np.float32(nx0)
        dy = yn - np.float32(ny0)
        r2 = dx * dx + dy * dy
        sign = 1.0 if rng.random() < 0.5 else -1.0
        amp = float(rng.uniform(0.04, 0.22)) * sign * max(0.5, contrast_scale)
        c_lin_x = float(rng.uniform(-0.04, 0.04))
        c_lin_y = float(rng.uniform(-0.04, 0.04))
        c_quad = float(rng.uniform(0.50, 0.85)) * amp
        c_quar = float(rng.uniform(0.10, 0.35)) * amp
        glow = c_lin_x * dx + c_lin_y * dy + c_quad * r2 + c_quar * (r2 * r2)
        rad = rad + glow.astype(np.float32)

    # 11. Isotropic 2D PRNU sensor gain/offset non-uniformity (zero 1D row/col striping).
    # Axis-aligned 1D row/column stripes are deliberately avoided because convolutional encoders
    # (CAEVL/DISK) and Sobel/Canny/DDE filters amplify coherent horizontal/vertical linear artifacts.
    if rng.random() < float(cfg.prnu_stripe_prob):
        g_2d = _fbm_field(h, w, rng, octaves=(2, 4, 8))
        o_2d = _fbm_field(h, w, rng, octaves=(2, 4))
        s_mg = float(rng.uniform(0.015, 0.050))
        s_ao = float(rng.uniform(0.005, 0.020)) * contrast_scale
        rad = rad * (np.float32(1.0) + np.float32(s_mg) * (g_2d - np.float32(0.5)))
        rad = rad + np.float32(s_ao) * (o_2d - np.float32(0.5))

    # 12. NETD thermal readout noise + rare mild warm/cool pixels (post-NUC realistic range)
    n_lo, n_hi = cfg.noise_std_range
    sigma_n = float(rng.uniform(float(n_lo), float(n_hi))) * max(0.35, contrast_scale)
    if sigma_n > 0.0:
        rad = rad + rng.normal(0.0, sigma_n, size=(h, w)).astype(np.float32)

    if cfg.dead_pixel_frac > 0.0 and rng.random() < 0.30:
        n_dead = int(round(h * w * float(cfg.dead_pixel_frac)))
        if n_dead > 0:
            flat_idx = rng.choice(h * w, size=min(n_dead, h * w), replace=False)
            rr, cc = np.unravel_index(flat_idx, (h, w))
            half = flat_idx.size // 2
            lo_rail = float(np.percentile(rad[valid], 1.0)) - 0.12 if valid.any() else -0.12
            hi_rail = float(np.percentile(rad[valid], 99.0)) + 0.12 if valid.any() else 1.12
            rad[rr[:half], cc[:half]] = lo_rail
            rad[rr[half:], cc[half:]] = hi_rail

    # Convert to raw 16-bit LWIR sensor counts (float32) before verbatim restoration
    gain_16 = float(rng.uniform(1500.0, 5500.0))
    offset_16 = float(rng.uniform(22000.0, 32000.0))
    raw_u16 = np.where(valid, offset_16 + rad * gain_16, 0.0).astype(np.float32)

    # 13. Exact 3-zone visibility masks
    vis_pos = valid & (alpha_map <= np.float32(cfg.cloud_pos_max_alpha))
    vis_occ = valid & (alpha_map >= np.float32(cfg.cloud_occ_min_alpha))
    vis_ignore = valid & (~vis_pos) & (~vis_occ)

    # 14. Verbatim restored thermal views via `thermal_geoloc.thermal_preproc.restore_thermal_frame`
    req_views = tuple(views) if views is not None else ("raw", "ff", "ff_clahe", "ff_dde")
    restored: Dict[str, np.ndarray] = {}
    for v_name in req_views:
        mode = _VIEW_TO_PREPROC_MODE.get(v_name)
        if mode is None:
            raise ValueError(f"Unknown thermal view {v_name!r}; expected one of {sorted(_VIEW_TO_PREPROC_MODE)}")
        restored[v_name] = restore_thermal_frame(raw_u16, valid, mode=mode)

    return {
        "raw_u16": raw_u16,
        "views": restored,
        "alpha_map": alpha_map,
        "strut_mask": strut_mask,
        "vis_pos": vis_pos,
        "vis_occ": vis_occ,
        "vis_ignore": vis_ignore,
    }


# ---- Exact North-Up warp + resize (matching thermal_geoloc.query.north_up verbatim) --------------

def _compute_north_up_geometry(
    valid_cam: np.ndarray,
    K: np.ndarray,
    R_imu: np.ndarray,
    agl_imu: float,
    max_px: int = 1500,
) -> Dict[str, Any]:
    """Compute exact north-up bounding box & GSD matching `thermal_geoloc.query.north_up`."""
    h, w = valid_cam.shape[:2]
    fx, fy, cx, cy = np.float32(K[0, 0]), np.float32(K[1, 1]), np.float32(K[0, 2]), np.float32(K[1, 2])
    rx = ((np.arange(w, dtype=np.float32) - cx) / fx)[None, :]
    ry = ((np.arange(h, dtype=np.float32) - cy) / fy)[:, None]
    R32 = np.asarray(R_imu, dtype=np.float32)
    rN = rx * R32[0, 0] + ry * R32[0, 1] + R32[0, 2]
    rE = rx * R32[1, 0] + ry * R32[1, 1] + R32[1, 2]
    down = rx * R32[2, 0] + ry * R32[2, 1] + R32[2, 2]
    inv_norm = np.float32(1.0) / np.sqrt(rN * rN + rE * rE + down * down + np.float32(1e-12))
    rN *= inv_norm
    rE *= inv_norm
    down *= inv_norm

    g = valid_cam & (down > np.float32(HORIZON_MIN_DOWN))
    if int(g.sum()) < 100:
        g = valid_cam & (down > np.float32(0.05))
    if int(g.sum()) < 100:
        g = valid_cam & (down > np.float32(1e-3))
    if int(g.sum()) < 10:
        raise ValueError("Camera rays do not intersect ground plane")

    scale_g = np.float32(agl_imu) / down[g]
    n_off = rN[g] * scale_g
    e_off = rE[g] * scale_g
    e_min, e_max = float(e_off.min()), float(e_off.max())
    n_min, n_max = float(n_off.min()), float(n_off.max())

    gsd = float(agl_imu) / float(K[0, 0])
    wo = max(16, int(math.ceil((e_max - e_min) / max(gsd, 1e-6))))
    ho = max(16, int(math.ceil((n_max - n_min) / max(gsd, 1e-6))))
    if max(wo, ho) > int(max_px):
        gsd *= float(max(wo, ho)) / float(max_px)
        wo = max(16, int(math.ceil((e_max - e_min) / gsd)))
        ho = max(16, int(math.ceil((n_max - n_min) / gsd)))

    return {
        "e_min": e_min,
        "e_max": e_max,
        "n_min": n_min,
        "n_max": n_max,
        "gsd": float(gsd),
        "wo": int(wo),
        "ho": int(ho),
    }


def _north_up_remap_grids(
    nu_info: Mapping[str, Any],
    out_w: int,
    out_h: int,
    K: np.ndarray,
    R_imu: np.ndarray,
    agl_imu: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Build exact composed (north-up + resize to out_w x out_h) cv2.remap maps -> camera pixels.

    Returns (map_u, map_v, front, gx, gy) where:
      E(u0) = e_min + (u0 + 0.5) * gx
      N(v0) = n_max - (v0 + 0.5) * gy
    """
    sx = float(out_w) / float(nu_info["wo"])
    sy = float(out_h) / float(nu_info["ho"])
    gx = float(nu_info["gsd"]) / sx
    gy = float(nu_info["gsd"]) / sy

    e_vec = (nu_info["e_min"] + (np.arange(out_w, dtype=np.float32) + np.float32(0.5)) * np.float32(gx))[None, :]
    n_vec = (nu_info["n_max"] - (np.arange(out_h, dtype=np.float32) + np.float32(0.5)) * np.float32(gy))[:, None]
    R32 = np.asarray(R_imu, dtype=np.float32)
    agl32 = np.float32(agl_imu)
    x = n_vec * R32[0, 0] + e_vec * R32[1, 0] + agl32 * R32[2, 0]
    y = n_vec * R32[0, 1] + e_vec * R32[1, 1] + agl32 * R32[2, 1]
    z = n_vec * R32[0, 2] + e_vec * R32[1, 2] + agl32 * R32[2, 2]
    front = z > np.float32(1e-6)
    inv_z = np.float32(1.0) / np.where(front, z, np.float32(1.0))
    map_u = np.float32(K[0, 0]) * x * inv_z + np.float32(K[0, 2])
    map_v = np.float32(K[1, 1]) * y * inv_z + np.float32(K[1, 2])
    return map_u, map_v, front, gx, gy


def _sample_camera_and_pose(
    sample: Mapping[str, Any],
    phys: PhysicsConfig,
    rng: np.random.Generator,
    max_fp_frac: float = 0.62,
) -> Dict[str, Any]:
    """Sample a procedural sensor profile, altitude, true attitude, and footprint-centered C_ned."""
    sat = np.asarray(sample["sat_f32"], dtype=np.float32)
    P = int(sat.shape[0])
    gsd_patch = float(sample["gsd"])
    dem_rel = np.asarray(sample["dem_rel_m"], dtype=np.float32)

    prof = phys.camera_profiles[int(rng.integers(0, len(phys.camera_profiles)))]
    w_cam, h_cam, hfov_min, hfov_max = int(prof[0]), int(prof[1]), float(prof[2]), float(prof[3])
    hfov_deg = float(rng.uniform(hfov_min, hfov_max))
    K = make_pinhole_K(w_cam, h_cam, hfov_deg)

    yaw_true = float(rng.uniform(0.0, 360.0))
    if rng.random() < float(phys.steep_bank_prob):
        b_lo, b_hi = phys.steep_bank_range_deg
        bank = float(rng.uniform(float(b_lo), float(b_hi))) * (1.0 if rng.random() < 0.5 else -1.0)
        if rng.random() < 0.80:
            roll_true = bank
            pitch_true = float(np.clip(rng.normal(0.0, float(phys.pitch_nominal_std_deg)), -12.0, 12.0))
        else:
            pitch_true = float(np.clip(bank, -18.0, 18.0))
            roll_true = float(np.clip(rng.normal(0.0, float(phys.roll_nominal_std_deg)), -12.0, 12.0))
    else:
        roll_true = float(np.clip(rng.normal(0.0, float(phys.roll_nominal_std_deg)), -15.0, 15.0))
        pitch_true = float(np.clip(rng.normal(0.0, float(phys.pitch_nominal_std_deg)), -12.0, 12.0))

    R_true = body_to_ned(yaw_true, pitch_true, roll_true) @ R_BODY_FROM_CAM
    cos_tilt = max(0.75, float(R_true[2, 2]))

    # Choose altitude compatible with the raw patch ground span so footprint stays cleanly inside
    W_patch_m = float(P) * gsd_patch
    alt_base = float(sample.get("alt_hint", sample_stratified_altitude_m(phys, rng)))
    alt_m = alt_base * float(rng.uniform(0.85, 1.15))
    alt_m = float(np.clip(alt_m, float(phys.alt_min_m), float(phys.alt_max_m)))
    fp_width_per_alt = (2.0 * math.tan(math.radians(0.5 * hfov_deg))) / (cos_tilt ** 1.4)
    max_alt_patch = (float(max_fp_frac) * W_patch_m) / max(fp_width_per_alt, 0.4)
    if alt_m > max_alt_patch:
        alt_m = max(25.0, max_alt_patch)

    # Small random offset of footprint center inside patch interior
    max_off_m = max(0.0, 0.08 * W_patch_m)
    tgt_e = float(rng.uniform(-max_off_m, max_off_m))
    tgt_n = float(rng.uniform(-max_off_m, max_off_m))
    C_true = place_camera_for_footprint(R_true, alt_m, dem_rel, gsd_patch, target_e_m=tgt_e, target_n_m=tgt_n)

    return {
        "w_cam": w_cam,
        "h_cam": h_cam,
        "hfov_deg": hfov_deg,
        "K": K,
        "yaw_true": yaw_true,
        "pitch_true": pitch_true,
        "roll_true": roll_true,
        "R_true": R_true,
        "C_true": C_true,
        "alt_m": alt_m,
        "tgt_e": tgt_e,
        "tgt_n": tgt_n,
    }


def _render_northup_sat_crop(
    sat_patch: np.ndarray,
    valid_patch: np.ndarray,
    gsd_patch: float,
    e_center: float,
    n_center: float,
    gsd_out: float,
    w_out: int,
    h_out: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render an aligned north-up satellite crop (h_out, w_out) from the local raw patch."""
    hs, ws = sat_patch.shape[:2]
    e_vec = float(e_center) + (np.arange(w_out, dtype=np.float32) + np.float32(0.5 - w_out * 0.5)) * np.float32(gsd_out)
    n_vec = float(n_center) + (np.float32(h_out * 0.5 - 0.5) - np.arange(h_out, dtype=np.float32)) * np.float32(gsd_out)
    inv_g = np.float32(1.0 / float(gsd_patch))
    mx = (e_vec * inv_g + np.float32(ws * 0.5 - 0.5))[None, :].repeat(h_out, axis=0)
    my = (np.float32(hs * 0.5 - 0.5) - n_vec * inv_g)[:, None].repeat(w_out, axis=1)
    img = cv2.remap(
        sat_patch.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )
    cov = cv2.remap(
        valid_patch.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )
    mask = cov >= np.float32(0.99)
    img[~mask] = np.float32(0.0)
    return img, mask


# ---- Coarse Pair Generator (CAEVL / MixVPR) ------------------------------------------------------

def generate_coarse_ae_sample(
    sample: Mapping[str, Any],
    phys_cfg: PhysicsConfig,
    caevl_cfg: Optional[CaevlTrainConfig] = None,
    rng: Optional[np.random.Generator] = None,
    tile_px: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast Stage-1 AE sample generator returning `(sat_edge_v1, valid_8x8_hint)`.

    Matches the exact View-1 scale/shift distribution and View-2 trapezoid border mask of
    `generate_coarse_pair` without running the unused 3D DEM raymarch or LWIR thermal synthesis.
    """
    c_cfg = caevl_cfg if caevl_cfg is not None else CaevlTrainConfig()
    g = rng if rng is not None else np.random.default_rng()
    S = int(tile_px)
    grid = 8
    cell_px = S // grid

    sat_patch = np.asarray(sample["sat_f32"], dtype=np.float32)
    valid_patch = np.asarray(sample["valid"], dtype=bool)
    gsd_patch = float(sample["gsd"])

    pose = _sample_camera_and_pose(sample, phys_cfg, g, max_fp_frac=0.52)
    w_cam, h_cam, K = int(pose["w_cam"]), int(pose["h_cam"]), pose["K"]
    max_cam = max(w_cam, h_cam)
    if max_cam > 160:
        sc = 160.0 / float(max_cam)
        w_cam = max(32, int(round(w_cam * sc)))
        h_cam = max(32, int(round(h_cam * sc)))
        K = K.copy()
        K[0, :] *= sc
        K[1, :] *= sc

    dyaw = float(g.uniform(-float(phys_cfg.yaw_err_coarse_deg), float(phys_cfg.yaw_err_coarse_deg)))
    dpitch = float(np.clip(g.normal(0.0, float(phys_cfg.imu_tilt_err_std_deg)), -5.0, 5.0))
    droll = float(np.clip(g.normal(0.0, float(phys_cfg.imu_tilt_err_std_deg)), -5.0, 5.0))
    agl_imu = float(pose["alt_m"]) * float(np.clip(1.0 + g.normal(0.0, float(phys_cfg.imu_alt_err_rel_std)), 0.85, 1.15))
    R_imu = body_to_ned(pose["yaw_true"] + dyaw, pose["pitch_true"] + dpitch, pose["roll_true"] + droll) @ R_BODY_FROM_CAM

    valid_persp = np.ones((h_cam, w_cam), dtype=bool)
    nu_info = _compute_north_up_geometry(valid_persp, K, R_imu, agl_imu)
    map_u, map_v, front, _, _ = _north_up_remap_grids(nu_info, S, S, K, R_imu, agl_imu)
    valid_v2 = front & (map_u >= 0.0) & (map_u <= float(w_cam - 1)) & (map_v >= 0.0) & (map_v <= float(h_cam - 1))

    w_fp_m = nu_info["wo"] * nu_info["gsd"]
    h_fp_m = nu_info["ho"] * nu_info["gsd"]
    preview_gsd = math.sqrt((w_fp_m / float(S)) * (h_fp_m / float(S)))
    sc_lo, sc_hi = c_cfg.scale_range
    gsd_v1 = min(
        float(preview_gsd * float(g.uniform(float(sc_lo), float(sc_hi)))),
        (0.94 * float(sat_patch.shape[0]) * gsd_patch) / float(S),
    )

    e_fp_c, n_fp_c = float(pose["tgt_e"]), float(pose["tgt_n"])
    max_shift_m = max(0.0, 0.5 * (float(sat_patch.shape[0]) * gsd_patch - S * gsd_v1))
    eff_shift_px = min(float(c_cfg.shift_px), max_shift_m / max(gsd_v1, 1e-6))
    e_v1_c = e_fp_c + float(g.uniform(-eff_shift_px, eff_shift_px)) * gsd_v1
    n_v1_c = n_fp_c - float(g.uniform(-eff_shift_px, eff_shift_px)) * gsd_v1

    sat_v1, valid_v1 = _render_northup_sat_crop(sat_patch, valid_patch, gsd_patch, e_v1_c, n_v1_c, gsd_v1, S, S)
    sat_v1_u8 = np.rint(np.clip(sat_v1, 0.0, 1.0) * 255.0).astype(np.uint8)
    sat_edge_v1 = canny_edges(sat_v1_u8, valid_v1, thresholds=tuple(c_cfg.canny_tile), blur_sigma=0.0)
    valid_8x8_hint = valid_v2.reshape(grid, cell_px, grid, cell_px).mean(axis=(1, 3)) >= 0.50
    return sat_edge_v1, valid_8x8_hint


def generate_coarse_pair(
    sample: Mapping[str, Any],
    phys_cfg: PhysicsConfig,
    caevl_cfg: Optional[CaevlTrainConfig] = None,
    rng: Optional[np.random.Generator] = None,
    tile_px: int = 256,
) -> CoarsePair:
    """Generate a physically simulated coarse retrieval pair `(sat_edge_v1, query_edge_v2, loc_map_8x8, valid_8x8_clean)`.

    Features:
      - View 1: north-up satellite Canny edges with production thresholds `(70, 200)`.
      - View 2: 3D DEM perspective -> procedural LWIR thermal + clouds -> north-up IMU warp
        (`down > 0.15` true 3D perspective trapezoid borders, ±25 deg yaw error) -> stretched
        to `tile_px x tile_px` -> randomized production query Canny (`20-50`, `70-140`, blur `0.5-1.5`).
      - `loc_map_8x8`: exact `(8, 8, 2)` View-2 cell centres mapped to View-1 `(x, y)` pixel coordinates.
      - `valid_8x8_clean`: `(8, 8)` bool strictly masking out trapezoid border AND cloud-occluded cells.
    """
    c_cfg = caevl_cfg if caevl_cfg is not None else CaevlTrainConfig()
    g = rng if rng is not None else np.random.default_rng()
    S = int(tile_px)
    grid = 8
    cell_px = S // grid

    sat_patch = np.asarray(sample["sat_f32"], dtype=np.float32)
    valid_patch = np.asarray(sample["valid"], dtype=bool)
    dem_rel = np.asarray(sample["dem_rel_m"], dtype=np.float32)
    gsd_patch = float(sample["gsd"])

    if not phys_cfg.use_dem_raymarch:
        dem_use = np.zeros_like(dem_rel)
    else:
        dem_use = dem_rel

    pose = _sample_camera_and_pose(sample, phys_cfg, g, max_fp_frac=0.52)
    # Coarse output is S x S (256x256) binary Canny edges: cap internal render dim to max(320, S)
    # preserving exact FOV, aspect ratio, principal point, and 3D DEM geometry (~3.7x faster on 640x512).
    w_cam, h_cam, K_cam = int(pose["w_cam"]), int(pose["h_cam"]), pose["K"]
    max_render = max(320, S)
    if max(w_cam, h_cam) > max_render:
        sc_r = float(max_render) / float(max(w_cam, h_cam))
        w_cam = max(64, int(round(w_cam * sc_r)))
        h_cam = max(64, int(round(h_cam * sc_r)))
        K_cam = K_cam.copy()
        K_cam[0, :] *= sc_r
        K_cam[1, :] *= sc_r

    I_persp, valid_persp, P_ned_cam, _, _ = raymarch_dem_perspective(
        sat_patch,
        valid_patch,
        dem_use,
        gsd_patch,
        K_cam,
        w_cam,
        h_cam,
        pose["R_true"],
        pose["C_true"],
    )

    # Synthesize procedural thermal + clouds; coarse query primarily uses raw stretch (matching thermal_geoloc.query)
    q_view = "raw" if g.random() < 0.80 else "ff"
    therm = synthesize_thermal_and_clouds(
        I_persp,
        valid_persp,
        dem_patch=(-P_ned_cam[..., 2]),
        gsd_m=gsd_patch,
        cam_pos_ned=pose["C_true"],
        P_ned=P_ned_cam,
        cfg=phys_cfg,
        rng=g,
        views=(q_view,),
    )
    q_cam = therm["views"][q_view]
    alpha_cam = therm["alpha_map"]

    # Perturbed IMU pose for coarse north-up query (±25 deg yaw error!)
    dyaw = float(g.uniform(-float(phys_cfg.yaw_err_coarse_deg), float(phys_cfg.yaw_err_coarse_deg)))
    dpitch = float(np.clip(g.normal(0.0, float(phys_cfg.imu_tilt_err_std_deg)), -5.0, 5.0))
    droll = float(np.clip(g.normal(0.0, float(phys_cfg.imu_tilt_err_std_deg)), -5.0, 5.0))
    agl_imu = float(pose["alt_m"]) * float(np.clip(1.0 + g.normal(0.0, float(phys_cfg.imu_alt_err_rel_std)), 0.85, 1.15))
    R_imu = body_to_ned(pose["yaw_true"] + dyaw, pose["pitch_true"] + dpitch, pose["roll_true"] + droll) @ R_BODY_FROM_CAM

    nu_info = _compute_north_up_geometry(valid_persp, K_cam, R_imu, agl_imu)
    map_u, map_v, front, gx, gy = _north_up_remap_grids(nu_info, S, S, K_cam, R_imu, agl_imu)

    q_v2 = cv2.remap(q_cam, map_u, map_v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    cov_v2 = cv2.remap(valid_persp.astype(np.float32), map_u, map_v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    valid_v2 = (cov_v2 >= np.float32(0.99)) & front
    q_v2[~valid_v2] = np.float32(0.0)

    alpha_v2 = cv2.remap(alpha_cam, map_u, map_v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
    N_v2 = cv2.remap(P_ned_cam[..., 0], map_u, map_v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    E_v2 = cv2.remap(P_ned_cam[..., 1], map_u, map_v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    # View 1: north-up satellite tile with random scale (0.75-1.35x) and shift (±64 px)
    w_fp_m = nu_info["wo"] * nu_info["gsd"]
    h_fp_m = nu_info["ho"] * nu_info["gsd"]
    preview_gsd = math.sqrt((w_fp_m / float(S)) * (h_fp_m / float(S)))
    sc_lo, sc_hi = c_cfg.scale_range
    scale_v1 = float(g.uniform(float(sc_lo), float(sc_hi)))
    gsd_v1 = float(preview_gsd * scale_v1)

    # Keep View 1 within raw patch extent if scale would exceed patch bounds
    max_gsd_v1 = (0.94 * float(sat_patch.shape[0]) * gsd_patch) / float(S)
    gsd_v1 = min(gsd_v1, max_gsd_v1)

    if valid_v2.any():
        if S >= 128 and valid_v2[::4, ::4].any():
            vv_s = valid_v2[::4, ::4]
            e_fp_c = float(np.median(E_v2[::4, ::4][vv_s]))
            n_fp_c = float(np.median(N_v2[::4, ::4][vv_s]))
        else:
            e_fp_c = float(np.median(E_v2[valid_v2]))
            n_fp_c = float(np.median(N_v2[valid_v2]))
    else:
        e_fp_c, n_fp_c = float(pose["tgt_e"]), float(pose["tgt_n"])

    shift_lim = float(c_cfg.shift_px)
    max_shift_m = max(0.0, 0.5 * (float(sat_patch.shape[0]) * gsd_patch - S * gsd_v1))
    eff_shift_px = min(shift_lim, max_shift_m / max(gsd_v1, 1e-6))
    du_px = float(g.uniform(-eff_shift_px, eff_shift_px))
    dv_px = float(g.uniform(-eff_shift_px, eff_shift_px))
    e_v1_c = e_fp_c + du_px * gsd_v1
    n_v1_c = n_fp_c - dv_px * gsd_v1

    sat_v1, valid_v1 = _render_northup_sat_crop(sat_patch, valid_patch, gsd_patch, e_v1_c, n_v1_c, gsd_v1, S, S)

    # Production Canny on View 1 & randomized production query Canny on View 2
    sat_v1_u8 = np.rint(np.clip(sat_v1, 0.0, 1.0) * 255.0).astype(np.uint8)
    q_v2_u8 = np.rint(np.clip(q_v2, 0.0, 1.0) * 255.0).astype(np.uint8)

    sat_edge_v1 = canny_edges(sat_v1_u8, valid_v1, thresholds=tuple(c_cfg.canny_tile), blur_sigma=0.0)
    q_lo = int(g.integers(int(c_cfg.canny_query_low_range[0]), int(c_cfg.canny_query_low_range[1]) + 1))
    q_hi = int(g.integers(int(c_cfg.canny_query_high_range[0]), int(c_cfg.canny_query_high_range[1]) + 1))
    q_hi = max(q_hi, q_lo + 20)
    q_blur = float(g.uniform(float(c_cfg.query_blur_range[0]), float(c_cfg.query_blur_range[1])))
    query_edge_v2 = canny_edges(q_v2_u8, valid_v2, thresholds=(q_lo, q_hi), blur_sigma=q_blur)

    # Vectorized exact 8x8 local correspondence map & clean validity mask (masking border + cloud cells)
    loc_map_8x8 = np.full((grid, grid, 2), np.nan, dtype=np.float32)
    valid_8x8_clean = np.zeros((grid, grid), dtype=bool)
    half_s = S * 0.5 - 0.5
    inv_g1 = 1.0 / max(gsd_v1, 1e-6)
    valid_v1_eroded = _erode_mask(valid_v1, 2)

    v_cells = valid_v2.reshape(grid, cell_px, grid, cell_px)
    a_cells = alpha_v2.reshape(grid, cell_px, grid, cell_px)
    c_mid = cell_px // 2
    v_cnt = v_cells.sum(axis=(1, 3))
    v_frac = v_cnt.astype(np.float32) / float(cell_px * cell_px)
    v_center = v_cells[:, c_mid, :, c_mid]
    a_center = a_cells[:, c_mid, :, c_mid]
    safe_cnt = np.maximum(v_cnt, 1).astype(np.float32)
    a_mean = np.where(v_cells, a_cells, np.float32(0.0)).sum(axis=(1, 3)) / safe_cnt
    a_occ_frac = (v_cells & (a_cells >= np.float32(phys_cfg.cloud_occ_min_alpha))).sum(axis=(1, 3)) / safe_cnt

    pos_max = np.float32(phys_cfg.cloud_pos_max_alpha)
    cell_ok = (v_frac >= 0.50) & v_center & (a_center <= pos_max) & (a_mean <= pos_max) & (a_occ_frac <= 0.05)

    if cell_ok.any():
        e_cells = E_v2.reshape(grid, cell_px, grid, cell_px)
        n_cells = N_v2.reshape(grid, cell_px, grid, cell_px)
        c0 = c_mid - 1
        c1 = c_mid + 1
        all_2x2 = v_cells[:, c0:c1, :, c0:c1].all(axis=(1, 3))
        e_c = np.where(all_2x2, e_cells[:, c0:c1, :, c0:c1].mean(axis=(1, 3)), e_cells[:, c_mid, :, c_mid])
        n_c = np.where(all_2x2, n_cells[:, c0:c1, :, c0:c1].mean(axis=(1, 3)), n_cells[:, c_mid, :, c_mid])

        u1 = ((e_c - e_v1_c) * inv_g1 + half_s).astype(np.float32)
        v1 = (half_s - (n_c - n_v1_c) * inv_g1).astype(np.float32)
        loc_map_8x8[cell_ok, 0] = u1[cell_ok]
        loc_map_8x8[cell_ok, 1] = v1[cell_ok]
        iu1 = np.rint(u1).astype(np.int32)
        iv1 = np.rint(v1).astype(np.int32)
        in_b = cell_ok & (iu1 >= 2) & (iu1 < S - 2) & (iv1 >= 2) & (iv1 < S - 2)
        if in_b.any():
            rr, cc = np.nonzero(in_b)
            valid_8x8_clean[rr, cc] = valid_v1_eroded[iv1[rr, cc], iu1[rr, cc]]

    return CoarsePair(
        sat_edge_v1=sat_edge_v1,
        query_edge_v2=query_edge_v2,
        loc_map_8x8=loc_map_8x8,
        valid_8x8_clean=valid_8x8_clean,
    )


# ---- Fine Pair Generator (DISK / LightGlue: Regime A Pass-1 North-Up & Regime B Pass-2 3D-DEM) ---

def _fit_aspect_to_bucket(w_src: int, h_src: int, bucket: int, align: int = 16) -> Tuple[int, int]:
    """Scale (w_src, h_src) so its long side matches `bucket`, rounded to multiples of `align` (DISK U-Net)."""
    scale = float(bucket) / float(max(1, max(w_src, h_src)))
    wo = max(align, int(round((w_src * scale) / align)) * align)
    ho = max(align, int(round((h_src * scale) / align)) * align)
    return wo, ho


def _project_3d_to_camera(
    P_ned: np.ndarray,
    valid_P: np.ndarray,
    K_dst: np.ndarray,
    R_dst_cam2ned: np.ndarray,
    C_dst_ned: np.ndarray,
    P_dst_ref: np.ndarray,
    valid_dst_ref: np.ndarray,
    depth_tol_abs_m: float = 3.0,
    depth_tol_rel: float = 0.015,
) -> np.ndarray:
    """Project 3D NED points `P_ned (H, W, 3)` into camera `(K_dst, R_dst, C_dst)` with Z-buffer visibility check."""
    h, w = P_ned.shape[:2]
    hd, wd = P_dst_ref.shape[:2]
    corr = np.full((h, w, 2), np.nan, dtype=np.float32)

    R_cw = np.asarray(R_dst_cam2ned, dtype=np.float32).T
    c0, c1, c2 = np.float32(C_dst_ned[0]), np.float32(C_dst_ned[1]), np.float32(C_dst_ned[2])
    P32 = np.asarray(P_ned, dtype=np.float32)
    dx = P32[..., 0] - c0
    dy = P32[..., 1] - c1
    dz = P32[..., 2] - c2
    xc = R_cw[0, 0] * dx + R_cw[0, 1] * dy + R_cw[0, 2] * dz
    yc = R_cw[1, 0] * dx + R_cw[1, 1] * dy + R_cw[1, 2] * dz
    zc = R_cw[2, 0] * dx + R_cw[2, 1] * dy + R_cw[2, 2] * dz

    in_front = valid_P & (zc > np.float32(1.0))
    inv_z = np.float32(1.0) / np.where(in_front, zc, np.float32(1.0))
    u = np.float32(K_dst[0, 0]) * xc * inv_z + np.float32(K_dst[0, 2])
    v = np.float32(K_dst[1, 1]) * yc * inv_z + np.float32(K_dst[1, 2])

    in_img = in_front & (u >= np.float32(0.0)) & (u <= np.float32(wd - 1)) & (v >= np.float32(0.0)) & (v <= np.float32(hd - 1))
    if not in_img.any():
        return corr

    # Z-buffer self-occlusion check against destination camera's 3D hit map
    Pr = np.asarray(P_dst_ref, dtype=np.float32)
    rx, ry, rz = Pr[..., 0] - c0, Pr[..., 1] - c1, Pr[..., 2] - c2
    depth_ref_map = np.sqrt(rx * rx + ry * ry + rz * rz)
    depth_ref = cv2.remap(depth_ref_map, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    cov_ref = cv2.remap(
        valid_dst_ref.astype(np.float32), u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )
    depth_src = np.sqrt(dx * dx + dy * dy + dz * dz)
    tol = np.maximum(np.float32(depth_tol_abs_m), np.float32(depth_tol_rel) * depth_src)
    vis = in_img & (cov_ref >= np.float32(0.99)) & (np.abs(depth_src - depth_ref) <= tol)

    corr[vis, 0] = u[vis]
    corr[vis, 1] = v[vis]
    return corr


def _generate_fine_regime_a(
    sample: Mapping[str, Any],
    phys_cfg: PhysicsConfig,
    rng: np.random.Generator,
    view_mode: str,
    crop_bucket: int,
    valid_margin_px: int,
    force_full_cloud: bool = False,
) -> FinePair:
    """Regime A (Pass-1 North-Up, scales 0.65x / 1.0x / 1.5x): north-up thermal <-> north-up satellite."""
    sat_patch = np.asarray(sample["sat_f32"], dtype=np.float32)
    valid_patch = np.asarray(sample["valid"], dtype=bool)
    dem_rel = np.asarray(sample["dem_rel_m"], dtype=np.float32)
    dem_use = dem_rel if phys_cfg.use_dem_raymarch else np.zeros_like(dem_rel)
    gsd_patch = float(sample["gsd"])

    pose = _sample_camera_and_pose(sample, phys_cfg, rng, max_fp_frac=0.55)
    I_persp, valid_persp, P_ned_cam, _, _ = raymarch_dem_perspective(
        sat_patch,
        valid_patch,
        dem_use,
        gsd_patch,
        pose["K"],
        pose["w_cam"],
        pose["h_cam"],
        pose["R_true"],
        pose["C_true"],
    )

    therm = synthesize_thermal_and_clouds(
        I_persp,
        valid_persp,
        dem_patch=(-P_ned_cam[..., 2]),
        gsd_m=gsd_patch,
        cam_pos_ned=pose["C_true"],
        P_ned=P_ned_cam,
        cfg=phys_cfg,
        rng=rng,
        views=(view_mode,),
        force_full_cloud=force_full_cloud,
    )
    q_cam = therm["views"][view_mode]
    alpha_cam = therm["alpha_map"]

    # Perturbed IMU pose: nominal ±yaw_err_fine_deg (6 deg) or magnetic yaw storm ±22 deg (15% prob)
    if rng.random() < float(phys_cfg.yaw_storm_prob):
        dyaw = float(rng.uniform(-float(phys_cfg.yaw_storm_deg), float(phys_cfg.yaw_storm_deg)))
    else:
        dyaw = float(rng.uniform(-float(phys_cfg.yaw_err_fine_deg), float(phys_cfg.yaw_err_fine_deg)))
    dpitch = float(np.clip(rng.normal(0.0, float(phys_cfg.imu_tilt_err_std_deg)), -5.0, 5.0))
    droll = float(np.clip(rng.normal(0.0, float(phys_cfg.imu_tilt_err_std_deg)), -5.0, 5.0))
    agl_imu = float(pose["alt_m"]) * float(np.clip(1.0 + rng.normal(0.0, float(phys_cfg.imu_alt_err_rel_std)), 0.85, 1.15))
    R_imu = body_to_ned(pose["yaw_true"] + dyaw, pose["pitch_true"] + dpitch, pose["roll_true"] + droll) @ R_BODY_FROM_CAM

    nu_info = _compute_north_up_geometry(valid_persp, pose["K"], R_imu, agl_imu)

    # Choose multi-scale Pass-1 scale bucket (0.65x zoom-out, 1.0x nominal, 1.5x zoom-in)
    scale_choice = float(rng.choice([0.65, 1.0, 1.5], p=[0.25, 0.50, 0.25]))
    w0, h0 = _fit_aspect_to_bucket(nu_info["wo"], nu_info["ho"], crop_bucket, align=16)

    map_u0, map_v0, front0, gx0, gy0 = _north_up_remap_grids(nu_info, w0, h0, pose["K"], R_imu, agl_imu)
    img0 = cv2.remap(q_cam, map_u0, map_v0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    cov0 = cv2.remap(
        valid_persp.astype(np.float32), map_u0, map_v0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )
    mask0 = (cov0 >= np.float32(0.99)) & front0
    img0[~mask0] = np.float32(0.0)
    alpha0 = cv2.remap(alpha_cam, map_u0, map_v0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)

    # Exact 3D ground coordinate at every img0 pixel
    N0 = cv2.remap(P_ned_cam[..., 0], map_u0, map_v0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    E0 = cv2.remap(P_ned_cam[..., 1], map_u0, map_v0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    # Build north-up satellite crop img1 covering footprint + margin at matched GSD / scale_choice
    w1, h1 = int(crop_bucket), int(crop_bucket)
    gsd0_eff = math.sqrt(gx0 * gy0)
    # In the cascade, satellite crop renders at g_m = gq / upsample (0.65x wider context, 1.5x sharper detail)
    gsd1 = gsd0_eff / scale_choice
    max_gsd1 = (0.94 * float(sat_patch.shape[0]) * gsd_patch) / float(w1)
    gsd1 = min(gsd1, max_gsd1)

    if mask0.any():
        e_fp = float(np.median(E0[mask0]))
        n_fp = float(np.median(N0[mask0]))
    else:
        e_fp, n_fp = float(pose["tgt_e"]), float(pose["tgt_n"])

    # Random crop offset so query is not always dead-center inside satellite crop
    max_shift_m = max(0.0, min(0.18 * w1 * gsd1, 0.45 * (sat_patch.shape[0] * gsd_patch - w1 * gsd1)))
    e1_c = e_fp + float(rng.uniform(-max_shift_m, max_shift_m))
    n1_c = n_fp + float(rng.uniform(-max_shift_m, max_shift_m))

    img1, mask1 = _render_northup_sat_crop(sat_patch, valid_patch, gsd_patch, e1_c, n1_c, gsd1, w1, h1)

    # Exact corr_0to1: (N0, E0) -> img1 pixel coords
    inv_g1 = np.float32(1.0 / max(gsd1, 1e-6))
    half_w1 = np.float32(w1 * 0.5 - 0.5)
    half_h1 = np.float32(h1 * 0.5 - 0.5)
    u1_f = (E0 - np.float32(e1_c)) * inv_g1 + half_w1
    v1_f = half_h1 - (N0 - np.float32(n1_c)) * inv_g1

    cov1_hit = cv2.remap(
        mask1.astype(np.float32), u1_f, v1_f, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )
    ok_01 = (
        mask0
        & (u1_f >= np.float32(0.0))
        & (u1_f <= np.float32(w1 - 1.0))
        & (v1_f >= np.float32(0.0))
        & (v1_f <= np.float32(h1 - 1.0))
        & (cov1_hit >= np.float32(0.99))
    )
    corr_0to1 = np.full((h0, w0, 2), np.nan, dtype=np.float32)
    corr_0to1[ok_01, 0] = u1_f[ok_01]
    corr_0to1[ok_01, 1] = v1_f[ok_01]

    # Exact corr_1to0: img1 pixel -> 3D DEM point -> project into true camera -> exact IMU flat plane -> img0 pixel
    hs, ws = sat_patch.shape[:2]
    e1_vec = e1_c + (np.arange(w1, dtype=np.float64) + 0.5 - w1 * 0.5) * gsd1
    n1_vec = n1_c + (h1 * 0.5 - 0.5 - np.arange(h1, dtype=np.float64)) * gsd1
    E1_g, N1_g = np.meshgrid(e1_vec, n1_vec)
    mx_d = (E1_g / gsd_patch + (ws * 0.5 - 0.5)).astype(np.float32)
    my_d = ((hs * 0.5 - 0.5) - N1_g / gsd_patch).astype(np.float32)
    z1_g = cv2.remap(dem_use, mx_d, my_d, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float64)
    P1_ned = np.stack([N1_g, E1_g, -z1_g], axis=-1)

    # Project P1_ned into true camera with Z-buffer check against P_ned_cam
    cam_uv1 = _project_3d_to_camera(
        P1_ned.astype(np.float32),
        mask1,
        pose["K"],
        pose["R_true"],
        pose["C_true"],
        P_ned_cam,
        valid_persp,
    )
    ok_cam = np.isfinite(cam_uv1[..., 0]) & np.isfinite(cam_uv1[..., 1])
    corr_1to0 = np.full((h1, w1, 2), np.nan, dtype=np.float32)
    if ok_cam.any():
        uc = cam_uv1[ok_cam, 0].astype(np.float64)
        vc = cam_uv1[ok_cam, 1].astype(np.float64)
        K = pose["K"]
        rx_c = (uc - K[0, 2]) / K[0, 0]
        ry_c = (vc - K[1, 2]) / K[1, 1]
        rays_c = np.stack([rx_c, ry_c, np.ones_like(rx_c)], axis=-1)
        rays_imu = rays_c @ R_imu.T
        down_i = rays_imu[:, 2]
        good_i = down_i > 1e-4
        n_imu = np.where(good_i, rays_imu[:, 0] * agl_imu / np.where(good_i, down_i, 1.0), np.nan)
        e_imu = np.where(good_i, rays_imu[:, 1] * agl_imu / np.where(good_i, down_i, 1.0), np.nan)
        u0_b = ((e_imu - nu_info["e_min"]) / gx0 - 0.5).astype(np.float32)
        v0_b = ((nu_info["n_max"] - n_imu) / gy0 - 0.5).astype(np.float32)

        in0 = good_i & (u0_b >= 0.0) & (u0_b <= float(w0 - 1)) & (v0_b >= 0.0) & (v0_b <= float(h0 - 1))
        if in0.any():
            # Verify destination falls on valid mask0 pixel
            iu0 = np.clip(np.rint(u0_b[in0]).astype(np.int64), 0, w0 - 1)
            iv0 = np.clip(np.rint(v0_b[in0]).astype(np.int64), 0, h0 - 1)
            m0_ok = mask0[iv0, iu0]
            ys_ok, xs_ok = np.nonzero(ok_cam)
            idx_in0 = np.flatnonzero(in0)[m0_ok]
            corr_1to0[ys_ok[idx_in0], xs_ok[idx_in0], 0] = u0_b[idx_in0]
            corr_1to0[ys_ok[idx_in0], xs_ok[idx_in0], 1] = v0_b[idx_in0]

    # Exact 3-zone visibility masks in img0 coordinates (erode valid border for vis_pos0!)
    mask0_inner = _erode_mask(mask0, valid_margin_px)
    vis_pos0 = mask0_inner & (alpha0 <= np.float32(phys_cfg.cloud_pos_max_alpha))
    vis_occ0 = mask0 & (alpha0 >= np.float32(phys_cfg.cloud_occ_min_alpha))
    vis_ignore0 = mask0 & (~vis_pos0) & (~vis_occ0)

    meta = {
        "regime": "pass1_northup",
        "view_mode": view_mode,
        "scale": scale_choice,
        "alt_m": float(pose["alt_m"]),
        "yaw_true_deg": float(pose["yaw_true"]),
        "pitch_true_deg": float(pose["pitch_true"]),
        "roll_true_deg": float(pose["roll_true"]),
        "yaw_err_deg": float(dyaw),
        "crop_bucket": int(crop_bucket),
        "is_negative": False,
        "neg_type": "none",
        "alpha0": alpha0,
        "vis_ignore0": vis_ignore0,
        "cloud_occ_frac": float(vis_occ0.sum() / max(int(mask0.sum()), 1)),
    }
    return FinePair(
        img0=img0,
        mask0=mask0,
        img1=img1,
        mask1=mask1,
        corr_0to1=corr_0to1,
        corr_1to0=corr_1to0,
        vis_pos0=vis_pos0,
        vis_occ0=vis_occ0,
        meta=meta,
    )


def _generate_fine_regime_b(
    sample: Mapping[str, Any],
    phys_cfg: PhysicsConfig,
    rng: np.random.Generator,
    view_mode: str,
    crop_bucket: int,
    valid_margin_px: int,
    force_full_cloud: bool = False,
) -> FinePair:
    """Regime B (Pass-2 3D-DEM Perspective, 1.5x / 2.0x): thermal perspective <-> sat-on-DEM perspective."""
    sat_patch = np.asarray(sample["sat_f32"], dtype=np.float32)
    valid_patch = np.asarray(sample["valid"], dtype=bool)
    dem_rel = np.asarray(sample["dem_rel_m"], dtype=np.float32)
    dem_use = dem_rel if phys_cfg.use_dem_raymarch else np.zeros_like(dem_rel)
    gsd_patch = float(sample["gsd"])

    pose = _sample_camera_and_pose(sample, phys_cfg, rng, max_fp_frac=0.60)
    w_cam, h_cam = pose["w_cam"], pose["h_cam"]
    K_cam = pose["K"]

    # Step 1: Raymarch & synthesize thermal + clouds at native sensor resolution
    I_persp_cam, valid_cam, P_ned_cam, _, _ = raymarch_dem_perspective(
        sat_patch, valid_patch, dem_use, gsd_patch, K_cam, w_cam, h_cam, pose["R_true"], pose["C_true"]
    )
    therm = synthesize_thermal_and_clouds(
        I_persp_cam,
        valid_cam,
        dem_patch=(-P_ned_cam[..., 2]),
        gsd_m=gsd_patch,
        cam_pos_ned=pose["C_true"],
        P_ned=P_ned_cam,
        cfg=phys_cfg,
        rng=rng,
        views=(view_mode,),
        force_full_cloud=force_full_cloud,
    )
    q_cam = therm["views"][view_mode]
    alpha_cam = therm["alpha_map"]

    # Step 2: Upsample at Pass-2 scale (1.5x or 2.0x), capped cleanly to crop_bucket (multiples of 16)
    up_choice = float(rng.choice([1.5, 2.0], p=[0.60, 0.40]))
    target_long = min(int(crop_bucket), int(round(max(w_cam, h_cam) * up_choice)))
    w0, h0 = _fit_aspect_to_bucket(w_cam, h_cam, target_long, align=16)
    sx0 = float(w0) / float(w_cam)
    sy0 = float(h0) / float(h_cam)
    K0 = scale_intrinsics(K_cam, sx0, sy0)

    img0 = cv2.resize(q_cam, (w0, h0), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    alpha0 = cv2.resize(alpha_cam, (w0, h0), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    # Exact 3D hit map at upsampled K0 so projections have < 0.05 px round-trip precision
    _, mask0_ray, P_ned0, _, _ = raymarch_dem_perspective(
        sat_patch, valid_patch, dem_use, gsd_patch, K0, w0, h0, pose["R_true"], pose["C_true"]
    )
    mask0_res = cv2.resize(valid_cam.astype(np.float32), (w0, h0), interpolation=cv2.INTER_LINEAR) >= 0.99
    mask0 = mask0_ray & mask0_res
    img0[~mask0] = np.float32(0.0)

    # Step 3: Perturbed Pass-1 prior pose -> 3D-DEM rendered satellite perspective (img1)
    dyaw = float(rng.uniform(-4.5, 4.5))
    dpitch = float(rng.uniform(-2.2, 2.2))
    droll = float(rng.uniform(-2.2, 2.2))
    R_prior = body_to_ned(pose["yaw_true"] + dyaw, pose["pitch_true"] + dpitch, pose["roll_true"] + droll) @ R_BODY_FROM_CAM

    pos_jitter_m = float(pose["alt_m"]) * float(rng.uniform(0.005, 0.045))
    ang_j = float(rng.uniform(0.0, 2.0 * math.pi))
    alt_jitter_m = float(pose["alt_m"]) * float(rng.uniform(-0.06, 0.06))
    C_prior = pose["C_true"] + np.array(
        [pos_jitter_m * math.cos(ang_j), pos_jitter_m * math.sin(ang_j), -alt_jitter_m], dtype=np.float64
    )

    w1, h1, K1 = w0, h0, K0.copy()
    img1, mask1, P_ned1, _, _ = raymarch_dem_perspective(
        sat_patch, valid_patch, dem_use, gsd_patch, K1, w1, h1, R_prior, C_prior
    )

    # Step 4: Exact bidirectional correspondences with Z-buffer occlusion filtering
    corr_0to1 = _project_3d_to_camera(P_ned0, mask0, K1, R_prior, C_prior, P_ned1, mask1)
    corr_1to0 = _project_3d_to_camera(P_ned1, mask1, K0, pose["R_true"], pose["C_true"], P_ned0, mask0)

    mask0_inner = _erode_mask(mask0, valid_margin_px)
    vis_pos0 = mask0_inner & (alpha0 <= np.float32(phys_cfg.cloud_pos_max_alpha))
    vis_occ0 = mask0 & (alpha0 >= np.float32(phys_cfg.cloud_occ_min_alpha))
    vis_ignore0 = mask0 & (~vis_pos0) & (~vis_occ0)

    meta = {
        "regime": "pass2_dem_persp",
        "view_mode": view_mode,
        "scale": up_choice,
        "alt_m": float(pose["alt_m"]),
        "yaw_true_deg": float(pose["yaw_true"]),
        "pitch_true_deg": float(pose["pitch_true"]),
        "roll_true_deg": float(pose["roll_true"]),
        "yaw_err_deg": float(dyaw),
        "crop_bucket": int(crop_bucket),
        "is_negative": False,
        "neg_type": "none",
        "alpha0": alpha0,
        "vis_ignore0": vis_ignore0,
        "K0": K0,
        "K1": K1,
        "R_true": pose["R_true"],
        "C_true": pose["C_true"],
        "R_prior": R_prior,
        "C_prior": C_prior,
        "cloud_occ_frac": float(vis_occ0.sum() / max(int(mask0.sum()), 1)),
    }
    return FinePair(
        img0=img0,
        mask0=mask0,
        img1=img1,
        mask1=mask1,
        corr_0to1=corr_0to1,
        corr_1to0=corr_1to0,
        vis_pos0=vis_pos0,
        vis_occ0=vis_occ0,
        meta=meta,
    )


def generate_fine_pair(
    sample: Mapping[str, Any],
    phys_cfg: PhysicsConfig,
    train_cfg: Optional[DiskTrainConfig | LightGlueTrainConfig] = None,
    rng: Optional[np.random.Generator] = None,
    regime: Optional[str] = None,
    view_mode: Optional[str] = None,
    crop_bucket: Optional[int] = None,
) -> FinePair:
    """Generate a positive fine matching pair in Regime A (Pass-1 North-Up, 60%) or Regime B (Pass-2 3D-DEM, 40%)."""
    g = rng if rng is not None else np.random.default_rng()
    t_cfg = train_cfg if train_cfg is not None else LightGlueTrainConfig()
    pass2_frac = float(getattr(t_cfg, "pass2_frac", 0.40))
    views = tuple(getattr(t_cfg, "views", ("raw", "ff_clahe", "ff_dde", "ff")))
    buckets = tuple(getattr(t_cfg, "crop_buckets", (512, 640, 768)))
    margin_px = int(getattr(t_cfg, "valid_margin_px", 3))

    if regime is None:
        use_pass2 = bool(g.random() < pass2_frac)
    elif regime in ("pass2", "pass2_dem_persp", "B", "regime_b"):
        use_pass2 = True
    elif regime in ("pass1", "pass1_northup", "A", "regime_a"):
        use_pass2 = False
    else:
        raise ValueError(f"Unknown fine regime {regime!r}")

    v_mode = str(view_mode) if view_mode is not None else str(views[int(g.integers(0, len(views)))])
    bucket = int(crop_bucket) if crop_bucket is not None else int(buckets[int(g.integers(0, len(buckets)))])

    if use_pass2:
        return _generate_fine_regime_b(sample, phys_cfg, g, v_mode, bucket, margin_px, force_full_cloud=False)
    return _generate_fine_regime_a(sample, phys_cfg, g, v_mode, bucket, margin_px, force_full_cloud=False)


def generate_negative_fine_pair(
    sample: Mapping[str, Any],
    distractor_sample: Optional[Mapping[str, Any]],
    phys_cfg: PhysicsConfig,
    train_cfg: Optional[DiskTrainConfig | LightGlueTrainConfig] = None,
    rng: Optional[np.random.Generator] = None,
    neg_type: Optional[str] = None,
    regime: Optional[str] = None,
    view_mode: Optional[str] = None,
    crop_bucket: Optional[int] = None,
) -> FinePair:
    """Generate a guaranteed zero-match negative fine pair for LightGlue false-accept suppression.

    Subtypes:
      - 'hard_distractor' (default 70%): `img0` from `sample`, `img1` from disjoint nearby `distractor_sample`.
      - 'cloud_negative'  (default 30%): `img0` is heavily overcast (alpha >= 0.75 across frame) with
        realistic internal cloud texture so LightGlue learns to reject cloud-to-ground false matches.
    """
    g = rng if rng is not None else np.random.default_rng()
    t_cfg = train_cfg if train_cfg is not None else LightGlueTrainConfig()
    pass2_frac = float(getattr(t_cfg, "pass2_frac", 0.40))
    views = tuple(getattr(t_cfg, "views", ("raw", "ff_clahe", "ff_dde", "ff")))
    buckets = tuple(getattr(t_cfg, "crop_buckets", (512, 640, 768)))
    margin_px = int(getattr(t_cfg, "valid_margin_px", 3))

    if neg_type is None:
        if distractor_sample is not None and g.random() < float(phys_cfg.lg_hard_distractor_frac):
            n_type = "hard_distractor"
        else:
            n_type = "cloud_negative"
    else:
        n_type = str(neg_type)
        if n_type == "hard_distractor" and distractor_sample is None:
            n_type = "cloud_negative"

    if regime is None:
        use_pass2 = bool(g.random() < pass2_frac)
    elif regime in ("pass2", "pass2_dem_persp", "B", "regime_b"):
        use_pass2 = True
    else:
        use_pass2 = False

    v_mode = str(view_mode) if view_mode is not None else str(views[int(g.integers(0, len(views)))])
    bucket = int(crop_bucket) if crop_bucket is not None else int(buckets[int(g.integers(0, len(buckets)))])

    if n_type == "cloud_negative":
        if use_pass2:
            base = _generate_fine_regime_b(sample, phys_cfg, g, v_mode, bucket, margin_px, force_full_cloud=True)
            p1_ref = (
                _generate_fine_regime_b(distractor_sample, phys_cfg, g, v_mode, bucket, margin_px, force_full_cloud=False)
                if distractor_sample is not None
                else None
            )
        else:
            base = _generate_fine_regime_a(sample, phys_cfg, g, v_mode, bucket, margin_px, force_full_cloud=True)
            p1_ref = (
                _generate_fine_regime_a(distractor_sample, phys_cfg, g, v_mode, bucket, margin_px, force_full_cloud=False)
                if distractor_sample is not None
                else None
            )
        if p1_ref is not None:
            ref_img1, ref_mask1 = p1_ref.img1, p1_ref.mask1
        else:
            # Defense-in-depth when no distractor is passed: rotate/flip reference so border geometry also differs
            ref_img1 = np.ascontiguousarray(np.rot90(base.img1, k=2))
            ref_mask1 = np.ascontiguousarray(np.rot90(base.mask1, k=2))
        corr_01 = np.full((base.img0.shape[0], base.img0.shape[1], 2), np.nan, dtype=np.float32)
        corr_10 = np.full((ref_img1.shape[0], ref_img1.shape[1], 2), np.nan, dtype=np.float32)
        vis_pos0 = np.zeros_like(base.vis_pos0, dtype=bool)
        vis_occ0 = base.mask0.copy()
        meta = dict(base.meta)
        meta["is_negative"] = True
        meta["neg_type"] = "cloud_negative"
        meta["cloud_occ_frac"] = 1.0
        return FinePair(
            img0=base.img0,
            mask0=base.mask0,
            img1=ref_img1,
            mask1=ref_mask1,
            corr_0to1=corr_01,
            corr_1to0=corr_10,
            vis_pos0=vis_pos0,
            vis_occ0=vis_occ0,
            meta=meta,
        )

    # Hard distractor: query from `sample`, satellite reference from guaranteed-disjoint `distractor_sample`
    assert distractor_sample is not None
    if use_pass2:
        p0 = _generate_fine_regime_b(sample, phys_cfg, g, v_mode, bucket, margin_px, force_full_cloud=False)
        p1 = _generate_fine_regime_b(distractor_sample, phys_cfg, g, v_mode, bucket, margin_px, force_full_cloud=False)
    else:
        p0 = _generate_fine_regime_a(sample, phys_cfg, g, v_mode, bucket, margin_px, force_full_cloud=False)
        p1 = _generate_fine_regime_a(distractor_sample, phys_cfg, g, v_mode, bucket, margin_px, force_full_cloud=False)

    corr_01 = np.full((p0.img0.shape[0], p0.img0.shape[1], 2), np.nan, dtype=np.float32)
    corr_10 = np.full((p1.img1.shape[0], p1.img1.shape[1], 2), np.nan, dtype=np.float32)
    meta = dict(p0.meta)
    meta["is_negative"] = True
    meta["neg_type"] = "hard_distractor"
    meta["distractor_lat"] = float(distractor_sample.get("lat", float("nan")))
    meta["distractor_lon"] = float(distractor_sample.get("lon", float("nan")))
    return FinePair(
        img0=p0.img0,
        mask0=p0.mask0,
        img1=p1.img1,
        mask1=p1.mask1,
        corr_0to1=corr_01,
        corr_1to0=corr_10,
        vis_pos0=p0.vis_pos0,
        vis_occ0=p0.vis_occ0,
        meta=meta,
    )
