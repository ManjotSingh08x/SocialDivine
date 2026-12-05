#!/usr/bin/env python3
"""Modular T12 Candidate Improvement Blocks, Generalization Cleanups & Local Speedups over Frozen T11.

Strictly sandboxed inside coarse-retrieval-explore/T12/ (ZERO edits to submission/).
All configuration IDs use neutral numeric labels (C0..C7, OPT-1..OPT-5, GEN-1..GEN-4).

Approved improvement blocks layered cleanly over verbatim frozen T11 (C0):
  B1 (C1) : Scale-adaptive DSMAC template border erosion (removes zero-pad boundary edge cliff; 0 ms).
  B2 (C2) : Symmetric DSMAC rotation/scale sweep (k in {1, 3, 5, 6, 9, 15} templates) with OPT-4 single-buffer FFT.
  B3 (C3) : Shared 0.6 ms Huber 2D flat-field (OPT-2) for DSMAC + CFOG/RIFT rerank (CAEVL stays raw).
  B4 (C4) : Physically flyable-ground median-DEM AGL correction (z_dem < z_uav_asl - 20 m) with datum sanity guards.
  B6 (C5) : Stage 2e polarity-invariant gradient-orientation alignment -> T11 3D DEM Double-Lock (no hardcoded 1.48 px;
            s_cam-scaled bounds, OPT-3 global peak reuse, OPT-5 cached query DISK features).
  B7 (C6) : 3D-DEM dense sub-patch pose polish on accepted answers (OPT-1 shared DEM perspective render,
            parameters scanned cleanly on 4-seed tune100, mandatory rollback guards).
  B11(C7) : Generalization & safety cleanups (GEN-1 s_cam invariance, GEN-2 2.0x polish view carry-over & 5.5 km guard,
            GEN-3 flyable-ground datum guard, GEN-4 scale-adaptive erosion) + OPT-1..5 zero-loss speedups.

Explicitly excluded blocks (rejected in design review):
  - B5 (intra-disc multi-level CAEVL / stratified DSMAC): excluded by default for T12.
  - B8 (unverified patch-consensus rescue bypassing DISK+LG): excluded (FP risk).
  - B9 (unverified #1 DSMAC peak direct ratio): excluded (FP risk).
  - B10 (native-camera Sat-on-DEM Stage 1 replacement): excluded.
  - B11d (fixed hard stage-level deadlines): excluded to preserve Stage-2 flexibility; ablations measure uncapped latency.
"""
from __future__ import annotations

import math
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares

from sd import dsmac as sd_dsmac
from sd import geo
from sd import kernels as sd_kernels
from sd import query as sd_query
from sd import settings
from sd import ttiers
from sd.dem import dem_contains
from sd.pnp_pose import R_BODY_FROM_CAM, body_to_ned, ned_to_ypr_deg
from sd.render_compare_pnp import (
    bilinear_sample_3d,
    render_dem_perspective,
    scale_intrinsics,
    solve_dem_map_pnp,
    wgs84_latlon_to_local,
    wgs84_local_to_latlon,
)
from sd.thermal_preproc import huber_flatfield_2d, restore_thermal_frame


# ---------------------------------------------------------------------------
# Symmetric DSMAC Sweep Grids (k in {1, 3, 5, 6, 9, 15} — ZERO dev-fitted bias)
# ---------------------------------------------------------------------------

SWEEP_GRIDS: Dict[int, List[Tuple[float, float]]] = {
    1:  [(0.0, 1.0)],
    3:  [(-3.0, 1.0), (0.0, 1.0), (3.0, 1.0)],
    5:  [(0.0, 1.0), (-3.0, 1.0), (3.0, 1.0), (0.0, 0.93), (0.0, 1.07)],
    6:  [(y, s) for y in (-3.0, 0.0, 3.0) for s in (0.96, 1.04)],
    9:  [(y, s) for y in (-3.0, 0.0, 3.0) for s in (0.93, 1.0, 1.07)],
    15: [(y, s) for y in (-4.0, -2.0, 0.0, 2.0, 4.0) for s in (0.93, 1.0, 1.07)],
}


# ---------------------------------------------------------------------------
# B1 + GEN-4: Scale-Adaptive Template Border Erosion
# ---------------------------------------------------------------------------

def erode_template_mask(mask: np.ndarray) -> np.ndarray:
    """GEN-4: Scale-adaptive inward erosion of the template validity mask (0 ms).

    Removes the artificial zero-padding brightness cliff along the rotated north-up frame border so
    Sobel gradient correlation only scores real ground edges. Adapts kernel size on tiny extreme-altitude
    templates and falls back cleanly if fewer than 64 valid pixels would remain.
    """
    M = np.asarray(mask, dtype=bool)
    h, w = M.shape[:2]
    mn = min(h, w)
    if mn >= 24:
        ks = 5
    elif mn >= 12:
        ks = 3
    else:
        return M
    er = cv2.erode(np.pad(M, 1).astype(np.uint8), np.ones((ks, ks), np.uint8))[1:-1, 1:-1] > 0
    return er if int(er.sum()) >= 64 else M


def build_sweep_templates(
    T: np.ndarray,
    Vt: np.ndarray,
    pairs: Sequence[Tuple[float, float]],
    erode_border: bool = True,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Generate symmetrically rotated/scaled templates and their shared valid mask."""
    h, w = T.shape[:2]
    c = ((w - 1) * 0.5, (h - 1) * 0.5)
    Ts: List[np.ndarray] = []
    M = np.ones((h, w), dtype=bool)
    for yaw_deg, scale in pairs:
        if abs(yaw_deg) < 1e-9 and abs(scale - 1.0) < 1e-9:
            Ts.append(np.ascontiguousarray(T, dtype=np.float32))
            M &= np.asarray(Vt, dtype=bool)
        else:
            A = cv2.getRotationMatrix2D(c, float(yaw_deg), float(scale))
            Ts.append(cv2.warpAffine(T, A, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0).astype(np.float32))
            M &= cv2.warpAffine(Vt.astype(np.uint8), A, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    if erode_border:
        M = erode_template_mask(M)
    return Ts, M


# ---------------------------------------------------------------------------
# B2 + OPT-4: Single-Buffer In-Place GPU FFT Sweep for DSMAC
# ---------------------------------------------------------------------------

def orient_scores_sweep_opt(
    I: torch.Tensor,
    Vi: torch.Tensor,
    Ts: Sequence[torch.Tensor],
    Vt: torch.Tensor,
    return_best_idx: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """OPT-4 + dsmac_grad: Memory-lean single-buffer in-place GPU FFT orientation correlation across K templates.

    Computes the map gradient FFT (Gi), valid fraction, and local map energy (e_i) ONCE, using the fused
    CUDA `dsmac_grad` (`gauss7` + `sobel_orient`) kernel whenever `I.is_cuda and kernels.enabled('dsmac_grad')`,
    then reuses a single complex64 workspace across all K templates to eliminate allocation churn on Orin NX.
    """
    from sd.handcrafted import next_fast_len

    H, W = I.shape
    h, w = Vt.shape
    shape = (next_fast_len(H), next_fast_len(W))
    oh, ow = H - h + 1, W - w + 1
    M = Vt.float().contiguous()
    n_m = M.sum().clamp_min(1.0)
    Mf = torch.conj(torch.fft.rfft2(M, s=shape))
    Vi_c = Vi.float().contiguous()
    valid_frac = (sd_dsmac._rcorr(Vi_c, Mf, shape)[:oh, :ow] / n_m).contiguous()

    use_grad_kernel = bool(I.is_cuda and sd_kernels.enabled("dsmac_grad"))
    if use_grad_kernel:
        ops = sd_kernels.load()
        g_k = torch.from_numpy(sd_dsmac._GAUSS).to(I)
        g_mode = int(getattr(sd_dsmac, "GRAD_MODE", 0))
        xb = ops.gauss7(I.contiguous(), g_k, g_mode)
        mag2 = ops.sobel_orient(xb, Vi_c, shape[0], shape[1], g_mode, False, 2)[1]
        e_i = sd_dsmac._rcorr(mag2, Mf, shape)[:oh, :ow].clamp_min(1e-8).contiguous()
        del mag2, Mf
        Gi = ops.sobel_orient(xb, Vi_c, shape[0], shape[1], g_mode, False, 1)[0]
        del xb
        Gi = torch.fft.fft2(Gi)
        Gt = None
    else:
        ops = None
        g_k = None
        g_mode = 0
        gx, gy = sd_dsmac._grad(I)
        mag = torch.sqrt(gx * gx + gy * gy) * Vi_c
        ang2 = 2.0 * torch.atan2(gy, gx)
        del gx, gy
        e_i = sd_dsmac._rcorr(mag * mag, Mf, shape)[:oh, :ow].clamp_min(1e-8).contiguous()
        del Mf
        Gi = torch.zeros(shape, dtype=torch.complex64, device=I.device)
        Gi[:H, :W] = torch.polar(mag, ang2)
        del mag, ang2
        Gi = torch.fft.fft2(Gi)
        # Single reusable complex64 workspace tensor for all K templates (OPT-4)
        Gt = torch.empty(shape, dtype=torch.complex64, device=I.device)

    best: Optional[torch.Tensor] = None
    best_idx: Optional[torch.Tensor] = (
        torch.zeros((oh, ow), dtype=torch.int16, device=I.device) if return_best_idx else None
    )

    for ti, T in enumerate(Ts):
        if use_grad_kernel and ops is not None and g_k is not None:
            tb = ops.gauss7(T.contiguous(), g_k, g_mode)
            Gt_k, tmag2, _, _ = ops.sobel_orient(tb, M, shape[0], shape[1], g_mode, False, 3)
            e_t = tmag2.sum().clamp_min(1e-8)
            del tb, tmag2
            Gt_k = torch.fft.fft2(Gt_k)
            Gt_k.imag.neg_()
            Gt_k.mul_(Gi)
            num = torch.fft.ifft2(Gt_k).real[:oh, :ow]
            del Gt_k
        else:
            tx, ty = sd_dsmac._grad(T)
            tmag = torch.sqrt(tx * tx + ty * ty) * M
            e_t = (tmag * tmag).sum().clamp_min(1e-8)
            Gt.zero_()
            Gt[:h, :w] = torch.polar(tmag, 2.0 * torch.atan2(ty, tx))
            del tx, ty, tmag
            Gt = torch.fft.fft2(Gt)
            Gt.imag.neg_()
            Gt.mul_(Gi)
            num = torch.fft.ifft2(Gt).real[:oh, :ow]
        num = num / torch.sqrt(e_t)
        if best is None:
            best = num.contiguous()
        else:
            if return_best_idx and best_idx is not None:
                better = num > best
                best = torch.where(better, num, best)
                best_idx = torch.where(better, torch.full_like(best_idx, ti), best_idx)
            else:
                best = torch.maximum(best, num)

    del Gi, Gt
    score = best / torch.sqrt(e_i)
    return score, valid_frac, best_idx


def run_dsmac_t12(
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
) -> Tuple[List[Tuple[float, float, float]], Dict[str, Any]]:
    """Run DSMAC with B1 (border erosion), B2 (symmetric sweep), OPT-4 (single-buffer FFT), OPT-3 peak export,
    and all DSMAC CUDA kernels (`render_window`, `dsmac_grad`, `dsmac_peaks`) when enabled in `settings.KERNELS`.

    Returns `([(lat, lon, score)], dinfo)` where `dinfo["global_peaks_uav"]` caches deduplicated UAV-frame
    proposals (plus best yaw/scale index) so Stage 2e (OPT-3) NEVER re-renders or re-correlates the 5 km disc!
    """
    t0 = time.perf_counter()
    pairs = SWEEP_GRIDS.get(int(sweep_k), SWEEP_GRIDS[1])
    gsd_c = max(float(g), float(settings.DSMAC_MIN_GSD))
    tile_m = settings.TILE_PX * float(g)
    ce, cn = q_for_dsmac["centre_offset_m"]
    R = settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + tile_m * 0.5

    if max_disc_px is not None and max_disc_px > 0 and len(pairs) > 1:
        gsd_cap = (2.0 * R) / float(max_disc_px)
        gsd_c = max(gsd_c, gsd_cap)

    dev = dsmac_runner.device
    gpu_render = bool(dev.type == "cuda" and sd_kernels.enabled("render") and hasattr(dsmac_runner.maps, "render_gpu"))
    used_render_kernel = False
    t_render_s = 0.0
    t_fft_s = 0.0
    S = vfrac = best_idx = None
    th = tw = S_px = 0
    for attempt in range(2):
        T, Vt = sd_dsmac.template(q_for_dsmac, gsd_c)
        th, tw = T.shape
        S_px = int(math.ceil(2.0 * R / gsd_c)) + max(th, tw)
        img = val = None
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
            to_t = lambda a: (a.to(dev, torch.float32) if torch.is_tensor(a) else torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(dev))  # noqa: E731
            t_f0 = time.perf_counter()
            if not erode_border and len(pairs) == 1:
                S, vfrac = sd_dsmac.orient_scores(to_t(img), to_t(val), to_t(T), to_t(Vt))
                best_idx = None
            else:
                Ts_np, M_np = build_sweep_templates(T, Vt, pairs, erode_border=erode_border)
                S, vfrac, best_idx = orient_scores_sweep_opt(
                    to_t(img), to_t(val), [to_t(x) for x in Ts_np], to_t(M_np), return_best_idx=(len(pairs) > 1)
                )
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t_fft_s = time.perf_counter() - t_f0
            break
        except torch.OutOfMemoryError:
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
    pk = sd_dsmac.peaks(S, ok, 0.5 * tile_m / gsd_c, k)
    if S.is_cuda:
        torch.cuda.synchronize(S.device)
    t_peaks = time.perf_counter() - t_pk0
    if not pk:
        return [], {"dsmac_peaks": 0, "dsmac_gsd": round(gsd_c, 2), "dsmac_px": S_px,
                    "dsmac_render_s": round(t_render_s, 5), "dsmac_fft_s": round(t_fft_s, 5),
                    "dsmac_peaks_s": round(t_peaks, 5), "dsmac_s": round(time.perf_counter() - t0, 4),
                    "used_render_kernel": used_render_kernel}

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
        # OPT-3: Convert footprint peak -> UAV position once so Stage 2e reuses it with ZERO redundant FFT!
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

    ratio = (out[0][2] / max(out[1][2], 1e-6)) if len(out) >= 2 else 0.0
    return out, {
        "dsmac_peaks": len(out),
        "dsmac_gsd": round(gsd_c, 2),
        "dsmac_px": int(S_px),
        "dsmac_sweep_k": int(len(pairs)),
        "dsmac_ratio": round(float(ratio), 4),
        "dsmac_render_s": round(t_render_s, 5),
        "dsmac_fft_s": round(t_fft_s, 5),
        "dsmac_peaks_s": round(t_peaks, 5),
        "dsmac_s": round(time.perf_counter() - t0, 4),
        "used_render_kernel": used_render_kernel,
        "used_grad_kernel": bool(dev.type == "cuda" and sd_kernels.enabled("dsmac_grad")),
        "global_peaks_uav": global_uav[:8],
    }


# ---------------------------------------------------------------------------
# B3 + OPT-2: Single-Pass Huber Flat-Field Caching (Shared by DSMAC, Rerank, Fine)
# ---------------------------------------------------------------------------

def ensure_shared_flatfield(q: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    """OPT-2: Compute huber_flatfield_2d ONCE per frame and build a shared flat-fielded north-up query.

    Saves 3 redundant IRLS flat-field fits (DSMAC/Rerank, ff_clahe, ff_dde, Stage 2e) and returns
    `q_ff` (pure flat-field without CLAHE noise amplification) while keeping `q["image"]` raw for CAEVL!
    """
    if "q_ff" in q:
        return q["q_ff"]
    und = q["und"]
    valid = q["und_valid"]
    K = q["K"]
    R = q.get("R")
    if R is None:
        R = sd_query.body_to_ned(
            sd_query.fnum(meta, "yaw"), sd_query.fnum(meta, "pitch"), sd_query.fnum(meta, "roll")
        ) @ sd_query.R_BODY_FROM_CAM
        q["R"] = R
    if not valid.any():
        q["ff_raw"] = und.astype(np.float32)
        q["ff_norm"] = np.zeros_like(und, dtype=np.float32)
        q["q_ff"] = q
        return q

    ff_raw = huber_flatfield_2d(und, valid)
    lo, hi = np.percentile(ff_raw[valid], (2.0, 98.0))
    ff_norm = np.zeros_like(ff_raw, dtype=np.float32)
    if hi > lo:
        ff_norm[valid] = np.clip((ff_raw[valid] - lo) / (hi - lo), 0.0, 1.0)
    ff_norm[~valid] = 0.0
    q["ff_raw"] = ff_raw
    q["ff_norm"] = ff_norm

    img_f, mask_f, info_f = sd_query.north_up(ff_norm, valid, K, R, float(q["agl"]))
    q_ff = dict(q, image=img_f, valid=mask_f, info=info_f)
    q["q_ff"] = q_ff
    return q_ff


def prepare_modes_fast(q: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """OPT-2 drop-in for ttiers.prepare_modes reusing cached `q['ff_norm']` (bit-identical math!)."""
    K, valid, und = q["K"], q["und_valid"], q["und"]
    if not np.any(valid):
        z = np.zeros_like(und, dtype=np.float32)
        return K, valid, und, {"raw": z, "ff_clahe": z.copy(), "ff_dde": z.copy()}

    raw_n = restore_thermal_frame(und, valid, mode="raw")
    ff_n = q.get("ff_norm")
    if ff_n is None:
        ff_n = restore_thermal_frame(und, valid, mode="flatfield")
        q["ff_norm"] = ff_n

    # Build ff_dde from cached ff_n (verbatim thermal_preproc.py lines 86-93)
    fill = np.where(valid, ff_n, float(np.median(ff_n[valid])))
    base = cv2.bilateralFilter(fill, d=9, sigmaColor=0.12, sigmaSpace=9.0)
    detail = fill - base
    enh = 0.65 * base + 1.65 * detail
    ff_dde = np.zeros_like(ff_n, dtype=np.float32)
    lo2, hi2 = np.percentile(enh[valid], (1.0, 99.0))
    if hi2 > lo2:
        ff_dde[valid] = np.clip((enh[valid] - lo2) / (hi2 - lo2), 0.0, 1.0)
    ff_dde[~valid] = 0.0

    # Build ff_clahe from cached ff_n (verbatim thermal_preproc.py lines 94-97)
    u8 = np.rint(ff_n * 255.0).astype(np.uint8)
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(u8)
    ff_clahe = np.zeros_like(ff_n, dtype=np.float32)
    ff_clahe[valid] = cl[valid].astype(np.float32) / 255.0

    return K, valid, und, {"raw": raw_n, "ff_clahe": ff_clahe, "ff_dde": ff_dde, "ff": ff_n}


# ---------------------------------------------------------------------------
# B4 + GEN-3: Physically Flyable-Ground Median-DEM AGL Datum Correction
# ---------------------------------------------------------------------------

def apply_b4_flyable_dem_agl(
    meta: Dict[str, Any],
    dem: Any,
    lat_sc: float,
    lon_sc: float,
    *,
    grid_n: int = 32,
    min_flyable_clearance_m: float = 20.0,
    min_flyable_frac: float = 0.25,
    min_agl_m: float = 20.0,
    ratio_bounds: Tuple[float, float] = (0.25, 4.0),
    deadband_m: float = 40.0,
) -> Tuple[Dict[str, Any], Optional[float], Dict[str, Any]]:
    """B4 + GEN-3: Fallback & deadband flyable-ground median-DEM AGL datum correction (< 0.5 ms).

    Two-mode behavior preventing harm on flat/rolling sites (like Pokhran) while rescuing true
    mountain/plateau datum jumps or missing takeoff metadata:
      1. Missing/invalid `alt_takeoff_pt_dem`: falls back to the 5 km disc DEM median as
         `takeoff_dem_eff` (preserving `alt_raw` as AGL directly).
      2. Valid `alt_takeoff_pt_dem`: computes `z_uav_asl = takeoff_dem + alt_raw`, filters the
         5 km disc strictly to physically flyable ground (`z_dem < z_uav_asl - 20 m`), and ONLY
         applies the ASL-invariant datum shift when `|z_fly_med - takeoff_dem| > deadband_m`
         (default 40 m). Within the deadband, returns the original metadata untouched.
    """
    alt_raw = float(sd_query.fnum(meta, "alt"))
    raw_to = meta.get("alt_takeoff_pt_dem", "")
    try:
        takeoff_m = float(raw_to) if raw_to not in ("", None) else None
    except (TypeError, ValueError):
        takeoff_m = None
    has_takeoff = takeoff_m is not None and math.isfinite(takeoff_m)

    meta_out = dict(meta)
    if (
        dem is None
        or getattr(dem, "is_flat", False)
        or not dem_contains(dem, float(lat_sc), float(lon_sc))
    ):
        return meta_out, None, {"b4_active": False, "reason": "missing_dem"}

    rad = float(settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M)
    lin = np.linspace(-rad, rad, grid_n, dtype=np.float64)
    eg, ng = np.meshgrid(lin, lin)
    inside = (eg * eg + ng * ng) <= (rad * rad)
    las, los = geo.local_to_latlon(eg[inside], ng[inside], float(lat_sc), float(lon_sc))
    zs_raw = np.asarray(dem.sample(las, los), dtype=np.float64)
    n_disc_total = int(zs_raw.size)
    zs = zs_raw[np.isfinite(zs_raw)]
    if zs.size < max(8, int(min_flyable_frac * n_disc_total)):
        return meta_out, None, {"b4_active": False, "reason": "no_finite_dem"}

    # Mode 1: Missing/invalid alt_takeoff_pt_dem -> fallback to target disc median ground elevation
    if not has_takeoff:
        z_disc_med = float(np.median(zs))
        meta_out["alt_takeoff_pt_dem"] = f"{z_disc_med:.4f}"
        return meta_out, z_disc_med, {
            "b4_active": True,
            "reason": "missing_takeoff_fallback",
            "alt_raw_m": round(alt_raw, 2),
            "takeoff_dem_m": None,
            "z_fly_med_m": round(z_disc_med, 2),
            "agl_eff_m": round(alt_raw, 2),
            "delta_alt_m": 0.0,
        }

    # Mode 2: Valid alt_takeoff_pt_dem -> apply flyable-ground datum shift ONLY outside deadband_m
    z_uav_asl = float(takeoff_m) + alt_raw
    fly = zs[zs < (z_uav_asl - float(min_flyable_clearance_m))]
    if fly.size < max(8, int(min_flyable_frac * n_disc_total)):
        return meta_out, None, {"b4_active": False, "reason": "insufficient_flyable_ground"}

    z_fly_med = float(np.median(fly))
    datum_diff = z_fly_med - float(takeoff_m)
    if abs(datum_diff) <= float(deadband_m):
        return meta_out, None, {
            "b4_active": False,
            "reason": "within_deadband",
            "alt_raw_m": round(alt_raw, 2),
            "takeoff_dem_m": round(float(takeoff_m), 2),
            "z_fly_med_m": round(z_fly_med, 2),
            "datum_diff_m": round(datum_diff, 2),
            "deadband_m": float(deadband_m),
        }

    agl_eff = z_uav_asl - z_fly_med
    ratio = agl_eff / max(alt_raw, 1.0)
    if not math.isfinite(agl_eff) or agl_eff < float(min_agl_m) or not (ratio_bounds[0] <= ratio <= ratio_bounds[1]):
        return meta_out, None, {"b4_active": False, "reason": "sanity_clamp_rejected", "agl_eff": agl_eff}

    meta_out["alt"] = f"{agl_eff:.4f}"
    meta_out["alt_takeoff_pt_dem"] = f"{z_fly_med:.4f}"
    return meta_out, z_fly_med, {
        "b4_active": True,
        "reason": "datum_jump_corrected",
        "alt_raw_m": round(alt_raw, 2),
        "takeoff_dem_m": round(float(takeoff_m), 2),
        "z_uav_asl_m": round(z_uav_asl, 2),
        "z_fly_med_m": round(z_fly_med, 2),
        "datum_diff_m": round(datum_diff, 2),
        "flyable_frac": round(float(fly.size) / float(max(1, n_disc_total)), 3),
        "agl_eff_m": round(agl_eff, 2),
        "delta_alt_m": round(agl_eff - alt_raw, 2),
    }


# ---------------------------------------------------------------------------
# OPT-5 + OPT-1: Cached-Query Pass-2 Render-and-Compare (Returning DEM Render!)
# ---------------------------------------------------------------------------

def run_pass2_cached(
    matcher_obj: Any,
    maps: Any,
    dem: Any,
    view_keys: Sequence[str],
    modes: Dict[str, np.ndarray],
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
    cfg: Any,
    fcache: Dict[str, Any],
    *,
    up_override: Optional[float] = None,
    return_both_unstrat_and_strat: bool = False,
    filter_threshold: float = 0.10,
    max_shift_m: float = 200.0,
    return_render_bundle: bool = False,
    use_qfeat_cache: bool = True,
) -> Any:
    """OPT-5 + OPT-1: Bit-identical drop-in for ttiers.run_pass2_dual_render_compare.

    - OPT-5: Caches extracted subpixel DISK features of the thermal query views by `(view_key, W_r, H_r)`
      inside `fcache['rc_qfeat']`, cutting DISK U-Net calls inside Veto / Double-Lock / Stage 2e / Polish by 3x!
    - OPT-1: Optionally returns the rendered `(I_r, M_r, P_ned, lat_fp, lon_fp, z_fp, K_cal, C_fp, init_R)`
      bundle so B7 (3D-DEM Dense Sub-Patch Polish) reuses it with ZERO redundant GeoTIFF reads!
    """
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

    up = float(cfg.rc_up if up_override is None else up_override)
    max_rpx = int(
        getattr(settings, "T_PASS2_MAX_POLISH_PX", 1152) if up > 1.75
        else getattr(settings, "T_PASS2_MAX_RENDER_PX", 960)
    )
    fov_m = 3.0 * agl_est * math.hypot(w_s * 0.5, h_s * 0.5) / float(K_cal[0, 0])
    g_nat = max(0.30, agl_est / max(float(K_cal[0, 0]), 200.0) / max(1.0, up * 0.85), fov_m / 1800.0)
    cpx = int(min(1800, max(512, round(fov_m / g_nat))))
    sat_c, sat_v = maps.render(float(lat_fp), float(lon_fp), float(g_nat), cpx, cpx)

    def _empty():
        return (None, None, 0.0, agl_expected_m, None) if return_render_bundle else (None, None, 0.0, agl_expected_m)

    if sat_c is None or sat_v.mean() < 0.2:
        return _empty()

    I_r, M_r, P_ned = render_dem_perspective(
        sat_c, sat_v, g_nat, lat_fp, lon_fp, K_cal, w_s, h_s, init_R_cam2ned, C_fp, dem, z_fp,
        up=up, n_iters=5, max_render_px=max_rpx,
    )
    W_r, H_r = I_r.shape[1], I_r.shape[0]
    sx = float(W_r) / float(max(1, w_s))
    sy = float(H_r) / float(max(1, h_s))

    rc_qcache = fcache.setdefault("rc_qfeat", {})
    rc_mcache = fcache.setdefault("rc_qmask", {})
    if (W_r, H_r) not in rc_mcache:
        if (W_r, H_r) != (w_s, h_s):
            rc_mcache[(W_r, H_r)] = cv2.resize(q_valid.astype(np.uint8), (W_r, H_r), interpolation=cv2.INTER_NEAREST) > 0
        else:
            rc_mcache[(W_r, H_r)] = q_valid
    qm_up = rc_mcache[(W_r, H_r)]
    interp = (cv2.INTER_AREA if W_r < w_s else cv2.INTER_LINEAR) if (W_r, H_r) != (w_s, h_s) else None

    s_feat = ttiers.extract_disk_features(matcher_obj, I_r, M_r, subpixel=True)
    if s_feat is None:
        return _empty()

    uv_parts, obj_parts, sc_parts = [], [], []
    for vk in view_keys:
        if use_qfeat_cache:
            ck = (vk, W_r, H_r)
            if ck not in rc_qcache:
                q_im = modes[vk]
                q_up = cv2.resize(q_im, (W_r, H_r), interpolation=interp) if interp is not None else q_im
                rc_qcache[ck] = ttiers.extract_disk_features(matcher_obj, q_up, qm_up, subpixel=True)
            q_feat = rc_qcache[ck]
        else:
            q_im = modes[vk]
            q_up = cv2.resize(q_im, (W_r, H_r), interpolation=interp) if interp is not None else q_im
            q_feat = ttiers.extract_disk_features(matcher_obj, q_up, qm_up, subpixel=True)
        if q_feat is None:
            continue
        mm = ttiers.match_preextracted_disk(matcher_obj, q_feat, s_feat, filter_threshold=filter_threshold)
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
        return _empty()
    uv_rc = np.vstack(uv_parts)
    obj_rc = np.vstack(obj_parts)
    sc_rc = np.concatenate(sc_parts)
    if len(uv_rc) < 15:
        return _empty()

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
    bundle = {
        "I_r": I_r, "M_r": M_r, "P_ned": P_ned,
        "lat_fp": lat_fp, "lon_fp": lon_fp, "z_fp": z_fp,
        "K_cal": K_cal, "C_fp": C_fp, "R_init": init_R_cam2ned,
        "sx": sx, "sy": sy, "W_r": W_r, "H_r": H_r,
    } if return_render_bundle else None

    if return_both_unstrat_and_strat:
        p_unstrat, uv_in_ver = _fit(obj_rc, uv_rc, det_two_step=False)
        occ = ttiers._grid_occupancy_4x4(uv_in_ver, w_s, h_s)
        return (p_unstrat, p_strat, occ, agl_expected_m, bundle) if return_render_bundle else (p_unstrat, p_strat, occ, agl_expected_m)
    occ = ttiers._grid_occupancy_4x4(uv_in_strat, w_s, h_s)
    return (p_strat, p_strat, occ, agl_expected_m, bundle) if return_render_bundle else (p_strat, p_strat, occ, agl_expected_m)


# ---------------------------------------------------------------------------
# B7 + OPT-1 + GEN-1: 3D-DEM Dense Sub-Patch Pose Polish (Rollback-Guarded!)
# ---------------------------------------------------------------------------

def _complex_grad_orient(img: np.ndarray, valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Polarity-invariant doubled-angle complex gradient map (mag * exp(i * 2 * theta)) + mag^2."""
    blur = cv2.GaussianBlur(img.astype(np.float32), (5, 5), 1.0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    v = erode_template_mask(valid)
    mag = np.hypot(gx, gy) * v.astype(np.float32)
    ang2 = 2.0 * np.arctan2(gy, gx)
    cpx = (mag * np.cos(ang2) + 1j * (mag * np.sin(ang2))).astype(np.complex64)
    return cpx, (mag * mag).astype(np.float32)


def _subpixel_peak_2d(S: np.ndarray) -> Tuple[float, float, float]:
    """2D quadratic sub-pixel peak interpolation around the discrete maximum of correlation surface S."""
    h, w = S.shape
    flat = int(np.argmax(S))
    py, px = divmod(flat, w)
    pk = float(S[py, px])
    dx = dy = 0.0
    if 0 < px < w - 1:
        a, b, c = float(S[py, px - 1]), pk, float(S[py, px + 1])
        denom = (a - 2.0 * b + c)
        if abs(denom) > 1e-8:
            dx = max(-0.5, min(0.5, 0.5 * (a - c) / denom))
    if 0 < py < h - 1:
        a, b, c = float(S[py - 1, px]), pk, float(S[py + 1, px])
        denom = (a - 2.0 * b + c)
        if abs(denom) > 1e-8:
            dy = max(-0.5, min(0.5, 0.5 * (a - c) / denom))
    return float(px) + dx, float(py) + dy, pk


def run_b7_dem_patch_polish(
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
) -> Tuple[Any, Dict[str, Any]]:
    """B7: 3D-DEM Dense Sub-Patch Pose Polish with strict rollback guards (GEN-1 + OPT-1).

    Projects the satellite map through the REAL 3D DEM into the camera perspective at `init_pose`
    (or reuses `render_bundle` via OPT-1 with ZERO extra GeoTIFF reads!), divides the overlap into a
    `grid_n x grid_n` resolution-invariant grid of local patches, measures each patch's polarity-invariant
    gradient-orientation sub-pixel shift `(du, dv)`, looks up each shifted point's exact 3D DEM world
    coordinate `P_ned`, and re-solves robust Huber MAP-PnP.

    Mandatory Rollback Guard: returns `init_pose` unchanged if ANY consensus, occupancy, reprojection,
    shift-ceiling, altitude, attitude, or 5.5 km search-disc boundary check fails!
    """
    t0 = time.perf_counter()
    h_s, w_s = q_valid.shape
    s_cam = max(1.0, float(max(w_s, h_s)) / 320.0)

    def _keep(reason: str, extra: Optional[Dict[str, Any]] = None):
        d = {"b7_applied": False, "reason": reason, "b7_s": round(time.perf_counter() - t0, 4)}
        if extra:
            d.update(extra)
        return init_pose, d

    # Determine camera pose to render around
    init_lat = float(init_pose.est_lat)
    init_lon = float(init_pose.est_lon)
    if getattr(init_pose, "used_pnp", False) and math.isfinite(getattr(init_pose, "z_cam_asl_m", float("nan"))):
        R_init = body_to_ned(init_pose.yaw_pnp_deg, init_pose.pitch_pnp_deg, init_pose.roll_pnp_deg) @ R_BODY_FROM_CAM
        z_cam_asl = float(init_pose.z_cam_asl_m)
    else:
        R_init = body_to_ned(yaw_i, pitch_i + cfg.boresight_pitch_deg, roll_i + cfg.boresight_roll_deg) @ R_BODY_FROM_CAM
        z_cam_asl = (float(cfg.takeoff_dem_m) if cfg.takeoff_dem_m is not None else float(dem.sample(init_lat, init_lon))) + float(alt_i)

    # OPT-1: Reuse render_bundle if already rendered near `init_pose`, else render cleanly once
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
    q_up = cv2.resize(q_view.astype(np.float32), (W_r, H_r), interpolation=interp) if interp is not None else q_view.astype(np.float32)
    qm_up = cv2.resize(q_valid.astype(np.uint8), (W_r, H_r), interpolation=cv2.INTER_NEAREST) > 0 if interp is not None else q_valid

    Cq, Eq = _complex_grad_orient(q_up, qm_up)
    Cs, Es = _complex_grad_orient(I_r, M_r)

    # Resolution-invariant patch & search window sizes (GEN-1: scale angular search radius by sx * s_cam)
    pw = max(24, int(round(W_r * float(patch_frac))))
    ph = max(24, int(round(H_r * float(patch_frac))))
    sr = max(6, int(round(float(search_px_base) * sx * s_cam)))
    half_w, half_h = pw // 2, ph // 2

    xs_c = np.linspace(half_w + sr + 2, W_r - half_w - sr - 3, int(grid_n))
    ys_c = np.linspace(half_h + sr + 2, H_r - half_h - sr - 3, int(grid_n))
    if len(xs_c) == 0 or len(ys_c) == 0 or xs_c[0] >= xs_c[-1] or ys_c[0] >= ys_c[-1]:
        return _keep("grid_too_small")

    uv_pts, obj_pts, sc_pts = [], [], []
    n_tried = 0
    for yc in ys_c:
        cy = int(round(yc))
        for xc in xs_c:
            cx = int(round(xc))
            y0, y1 = cy - half_h, cy - half_h + ph
            x0, x1 = cx - half_w, cx - half_w + pw
            sy0, sy1 = y0 - sr, y1 + sr
            sx0, sx1 = x0 - sr, x1 + sr
            if sy0 < 0 or sx0 < 0 or sy1 > H_r or sx1 > W_r:
                continue
            vm_q = qm_up[y0:y1, x0:x1]
            vm_s = M_r[sy0:sy1, sx0:sx1]
            if vm_q.mean() < 0.75 or vm_s.mean() < 0.75:
                continue
            tq = Cq[y0:y1, x0:x1]
            eq_sum = float(Eq[y0:y1, x0:x1].sum())
            if eq_sum < 1e-4:
                continue
            n_tried += 1
            ws = Cs[sy0:sy1, sx0:sx1]
            es_w = Es[sy0:sy1, sx0:sx1]
            # Real+imag cross-correlation = Re(sum(ws * conj(tq))) via OpenCV matchTemplate (ultra-fast SIMD!)
            num = (
                cv2.matchTemplate(ws.real, tq.real, cv2.TM_CCORR)
                + cv2.matchTemplate(ws.imag, tq.imag, cv2.TM_CCORR)
            )
            e_loc = cv2.matchTemplate(es_w, np.ones((ph, pw), dtype=np.float32), cv2.TM_CCORR)
            S_cc = num / np.sqrt(np.maximum(e_loc * eq_sum, 1e-8))
            px_p, py_p, pk = _subpixel_peak_2d(S_cc)
            if pk < float(min_patch_score):
                continue
            # Shift of query patch center (cx, cy) inside satellite rendered view
            du = px_p - float(sr)
            dv = py_p - float(sr)
            # Reject border-saturated search peaks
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
        return _keep("too_few_valid_patches", {"n_tried": n_tried, "n_valid": n_valid})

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
        return _keep(f"pnp_{p_b7.reason}", {"n_valid": n_valid})

    # Mandatory Rollback Guards (L173 + GEN-2)
    occ = ttiers._grid_occupancy_4x4(uv_in, w_s, h_s)
    inl_frac = float(p_b7.n_pnp_inliers) / float(max(1, n_valid))
    shift_m = ttiers.geodesic_m(p_b7.est_lat, p_b7.est_lon, init_lat, init_lon)
    dist_sc = ttiers.geodesic_m(p_b7.est_lat, p_b7.est_lon, lat_sc, lon_sc)
    # p_b7.cam_agl_m is height above footprint z_fp (matching solve_dem_map_pnp & ttiers.py:210)
    agl_exp = (
        max(20.0, float(alt_i) + float(cfg.takeoff_dem_m) - float(z_fp))
        if cfg.takeoff_dem_m is not None
        else max(20.0, float(alt_i))
    )
    alt_tol_m = cfg.verify_alt_abs_tol_m + cfg.verify_alt_rel_tol * float(alt_i)

    if occ < float(min_occ):
        return _keep("low_occ", {"occ": round(occ, 3), "n_valid": n_valid})
    if inl_frac < float(min_inlier_frac):
        return _keep("low_inl_frac", {"inl_frac": round(inl_frac, 3), "n_valid": n_valid})
    if shift_m > max_shift_b7:
        return _keep("shift_exceeded", {"shift_m": round(shift_m, 2), "lim_m": round(max_shift_b7, 2)})
    if dist_sc > float(settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M):
        return _keep("outside_search_disc", {"dist_sc": round(dist_sc, 1)})
    if abs(p_b7.cam_agl_m - agl_exp) > alt_tol_m:
        return _keep("alt_mismatch", {"cam_agl": round(p_b7.cam_agl_m, 1), "agl_exp": round(agl_exp, 1)})

    return p_b7, {
        "b7_applied": True,
        "n_tried": n_tried,
        "n_valid": n_valid,
        "n_inl": int(p_b7.n_pnp_inliers),
        "inl_frac": round(inl_frac, 3),
        "occ": round(occ, 3),
        "reproj_px": round(float(p_b7.reproj_med_px), 3),
        "shift_m": round(shift_m, 2),
        "b7_s": round(time.perf_counter() - t0, 4),
    }


# ---------------------------------------------------------------------------
# B6: Stage 2e Polarity-Invariant Gradient-Orientation Alignment -> 3D Double-Lock
# (OPT-3 global peak reuse, OPT-5 cached RC query features, GEN-1 s_cam scaling!)
# ---------------------------------------------------------------------------

def run_b6_stage2e_orient_rc(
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
    use_qfeat_cache: bool = True,
) -> Optional[Tuple[Dict[str, Any], Any, Optional[Dict[str, Any]]]]:
    """B6: Stage 2e gradient-orientation alignment -> direct 3D DEM Double-Lock (100% 3D verified!).

    - OPT-3: Reuses `global_peaks_uav` computed during coarse DSMAC (ZERO second global disc render/FFT!).
    - GEN-1: Scales ALL reprojection bounds cleanly by `s_cam` (NO hardcoded 1.48 px!).
    - OPT-5: Uses `run_pass2_cached` so thermal query DISK features are extracted once per resolution!
    Returns `(result_dict, final_pnp_obj, render_bundle)` on verified acceptance, else None.
    """
    t0 = time.perf_counter()
    matcher, maps, dem = env["matcher"], env["maps"], env["dem"]
    yaw_i = float(sd_query.fnum(meta, "yaw"))
    pitch_i = float(sd_query.fnum(meta, "pitch"))
    roll_i = float(sd_query.fnum(meta, "roll"))
    alt_i = float(sd_query.fnum(meta, "alt"))
    tile_m = float(settings.TILE_PX * g)

    if "K" not in fcache:
        K, q_val, _, modes = prepare_modes_fast(q)
        fcache.update(K=K, q_val=q_val, modes=modes)
    K, q_val, modes = fcache["K"], fcache["q_val"], fcache["modes"]
    h_s, w_s = q_val.shape
    s_cam = max(1.0, float(max(w_s, h_s)) / 320.0)

    q_ff = ensure_shared_flatfield(q, meta)
    ce, cn = q_ff["centre_offset_m"]
    gsd_c = max(float(g), float(settings.DSMAC_MIN_GSD))
    T_img, Vt = sd_dsmac.template(q_ff, gsd_c)
    th, tw = T_img.shape
    if not Vt.any() or th < 8 or tw < 8:
        return None

    dev = matcher.device if hasattr(matcher, "device") else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    to_t = lambda a: (a.to(dev, torch.float32) if torch.is_tensor(a) else torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(dev))  # noqa: E731
    pairs = SWEEP_GRIDS.get(int(local_sweep_k), SWEEP_GRIDS[1])
    Ts_np, M_np = build_sweep_templates(T_img, Vt, pairs, erode_border=True)
    Ts_t = [to_t(x) for x in Ts_np]
    M_t = to_t(M_np)

    # 1. Local +/-0.75-tile alignment around top coarse candidates (uses render_window + dsmac_grad when enabled!)
    local_props: List[Tuple[float, int, float, float, float]] = []
    win_m = 1.5 * tile_m
    cw_px = max(tw + 16, int(math.ceil(win_m / gsd_c)) + tw)
    ch_px = max(th + 16, int(math.ceil(win_m / gsd_c)) + th)
    gpu_render_b6 = bool(dev.type == "cuda" and sd_kernels.enabled("render") and hasattr(maps, "render_gpu"))
    for idx, (la, lo) in enumerate(cands_latlon[: int(local_k)]):
        sc_img = sc_val = None
        if gpu_render_b6:
            try:
                sc_img, sc_val = maps.render_gpu(float(la), float(lo), gsd_c, cw_px, ch_px, dev)
            except torch.OutOfMemoryError:
                sc_img = sc_val = None
                torch.cuda.empty_cache()
        if sc_img is None:
            sc_img, sc_val = maps.render(float(la), float(lo), gsd_c, cw_px, ch_px)
        if sc_img is None or not bool(sc_val.any()):
            continue
        try:
            S_map, vf, bidx = orient_scores_sweep_opt(to_t(sc_img), to_t(sc_val), Ts_t, M_t, return_best_idx=(len(pairs) > 1))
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

    # 2. OPT-3: Reuse global DSMAC peaks directly (ZERO redundant 5 km disc render/FFT!)
    global_props: List[Tuple[float, int, float, float, float]] = []
    if global_peaks_uav:
        for gp in global_peaks_uav:
            global_props.append((
                float(gp["score"]), -1, float(gp["uav_lat"]), float(gp["uav_lon"]), float(gp.get("yaw_off_deg", 0.0))
            ))

    # Restrict global DSMAC peaks: evaluate ALL top local coarse proposals FIRST,
    # then append at most `max_global_peaks=2` global DSMAC peaks strictly AFTER local proposals!
    local_props.sort(key=lambda x: -x[0])
    global_props.sort(key=lambda x: -x[0])
    min_sep = 0.35 * tile_m
    dedup: List[Tuple[float, int, float, float, float]] = []
    max_global_peaks = 2
    n_local_cap = max(1, int(max_try) - max_global_peaks) if global_props else int(max_try)
    for prop in local_props:
        if all(ttiers.geodesic_m(prop[2], prop[3], d[2], d[3]) > min_sep for d in dedup):
            dedup.append(prop)
            if len(dedup) >= n_local_cap:
                break
    n_glob_added = 0
    for prop in global_props:
        if len(dedup) >= int(max_try) or n_glob_added >= max_global_peaks:
            break
        if all(ttiers.geodesic_m(prop[2], prop[3], d[2], d[3]) > min_sep for d in dedup):
            dedup.append(prop)
            n_glob_added += 1
    # If fewer than max_global_peaks were added, fill remaining slots with extra local proposals
    for prop in local_props:
        if len(dedup) >= int(max_try):
            break
        if all(ttiers.geodesic_m(prop[2], prop[3], d[2], d[3]) > min_sep for d in dedup):
            dedup.append(prop)

    if not dedup:
        return None

    # 3. Verify deduplicated proposals through T11 3D DEM Double-Lock (GEN-1 s_cam-scaled, NO hardcoded 1.48 px!)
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
        z_asl = (float(cfg.takeoff_dem_m) if cfg.takeoff_dem_m is not None else float(dem.sample(ula, ulo))) + float(alt_i)
        R_init = body_to_ned(yaw_i - y_off, pitch_i + cfg.boresight_pitch_deg, roll_i + cfg.boresight_roll_deg) @ R_BODY_FROM_CAM
        p_ver = p_pol = None
        up_used = cfg.rc_up
        bundle_last = None

        for try_up in (cfg.rc_up, 1.0):
            pv_i, pp_i, occ_i, agl_exp_i, bnd = run_pass2_cached(
                matcher, maps, dem, view_keys, modes, q_val, K,
                yaw_i, pitch_i, roll_i, alt_i,
                ula, ulo, R_init, z_asl, cfg, fcache,
                up_override=try_up, return_both_unstrat_and_strat=True,
                filter_threshold=0.05, max_shift_m=max(200.0, float(max_shift_rel_alt) * alt_i),
                return_render_bundle=True,
                use_qfeat_cache=use_qfeat_cache,
            )
            pol_px_ok = bool(pp_i is not None and pp_i.used_pnp and pp_i.reproj_med_px <= max_pol_px)
            # Stricter 3D consensus gate on unranked global DSMAC peaks (idx == -1) to eliminate distant false accepts
            is_global_dsmac = (idx < 0)
            req_inl = max(min_inl_v, 200) if is_global_dsmac else min_inl_v
            req_occ = max(float(cfg.verify_min_grid_occ), 0.4375) if is_global_dsmac else float(cfg.verify_min_grid_occ)
            req_rpx = min(max_rpx_v, float(cfg.verify_max_reproj_px) * s_cam) if is_global_dsmac else max_rpx_v
            ok_i = bool(
                pv_i is not None and pv_i.used_pnp
                and pv_i.n_pnp_inliers >= req_inl
                and pv_i.reproj_med_px <= req_rpx
                and pol_px_ok
                and occ_i >= req_occ
                and abs(pv_i.cam_agl_m - agl_exp_i) <= alt_tol_m
                and _rot_ok(pv_i)
            )
            if ok_i:
                p_ver, p_pol, up_used, bundle_last = pv_i, pp_i, try_up, bnd
                break

        if p_ver is None:
            continue

        p_use = p_pol if (p_pol is not None and p_pol.used_pnp and p_pol.n_pnp_inliers >= 40 and p_pol.reproj_med_px <= rc_max_px) else p_ver
        # 2.0x Polish with GEN-2 (B11c): carry view_keys & yaw-only storm correction into 2.0x Polish!
        pol_views = view_keys if polish_view_carryover else ("raw", "ff_dde")
        if cfg.rc_polish_up > 0.0:
            z_cl = (float(cfg.takeoff_dem_m) if cfg.takeoff_dem_m is not None else float(dem.sample(p_use.est_lat, p_use.est_lon))) + float(alt_i)
            R_pol = R_clean
            if getattr(cfg, "s1_veto_use_p1_rot", False) and p_use is not None and p_use.used_pnp:
                yd = float(getattr(p_use, "yaw_diff_deg", 0.0))
                if 5.0 < yd <= float(max_yaw or 25.0):
                    R_pol = body_to_ned(p_use.yaw_pnp_deg, pitch_i + cfg.boresight_pitch_deg, roll_i + cfg.boresight_roll_deg) @ R_BODY_FROM_CAM
            _, p_clean, _, agl_exp_b, bnd2 = run_pass2_cached(
                matcher, maps, dem, pol_views, modes, q_val, K,
                yaw_i, pitch_i, roll_i, alt_i,
                p_use.est_lat, p_use.est_lon, R_pol, z_cl, cfg, fcache,
                up_override=cfg.rc_polish_up, return_both_unstrat_and_strat=False,
                filter_threshold=0.10, return_render_bundle=True,
                use_qfeat_cache=use_qfeat_cache,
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

        # GEN-2: Final search-disc boundary guard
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
# Unified T12 Sandbox Pipeline Runner (Configuration IDs C0..C7, Uncapped Latency!)
# ---------------------------------------------------------------------------

def set_kernel_mode(enabled: bool) -> Dict[str, Any]:
    """Toggle all proven faster sd.kernels (retrieval, dsmac_peaks, dsmac_grad, render, phasecong) cleanly."""
    en = bool(enabled)
    proven_keys = ("retrieval", "dsmac_peaks", "dsmac_grad", "render", "phasecong")
    if hasattr(settings, "KERNELS") and isinstance(settings.KERNELS, dict):
        for k_name in list(settings.KERNELS.keys()):
            settings.KERNELS[k_name] = False
        for k_name in proven_keys:
            settings.KERNELS[k_name] = en
    else:
        settings.KERNELS = {k_name: en for k_name in proven_keys}
    loaded = False
    arch = None
    err = None
    try:
        arch = sd_kernels.arch_tag()
        if en:
            ops = sd_kernels.load()
            loaded = ops is not None
            err = sd_kernels.error()
    except Exception as e:
        err = repr(e)
    return {
        "requested": en,
        "loaded": loaded,
        "arch": arch,
        "retrieval_active": bool(en and loaded),
        "dsmac_peaks_active": bool(en and loaded),
        "dsmac_grad_active": bool(en and loaded),
        "render_active": bool(en and loaded),
        "phasecong_active": bool(en and loaded),
        "error": err,
    }


def make_config(cfg_id: str, **overrides) -> Dict[str, Any]:
    """Build an explicit T12 / T9 / T9+ / T12+ ablation configuration dictionary (zero person names)."""
    base = {
        "id": cfg_id,
        "base_tier": "t11",
        "use_kernels": False,
        "b1_erode": False,
        "b2_sweep_k": 1,
        "b2_max_disc_px": None,
        "b3_flatfield": False,
        "b4_flyable_dem": False,
        "b4_deadband_m": 40.0,
        "b6_stage2e": False,
        "b6_local_k": 12,
        "b6_max_try": 4,
        "b6_local_sweep_k": 1,
        "b6_min_inl": None,          # None -> uses T11 verify_min_pnp_inliers (170), no arbitrary tighten
        "b6_max_reproj": None,       # None -> uses T11 verify_max_reproj_px * s_cam (1.52 * s_cam, NO hardcoded 1.48!)
        "b7_patch_polish": False,
        "b7_up": 1.5,
        "b7_grid_n": 5,
        "b7_patch_frac": 0.22,
        "b7_search_px": 14.0,
        "b7_min_score": 0.20,
        "b7_min_valid": 12,
        "b7_min_inl_frac": 0.55,
        "b7_max_reproj": 1.8,
        "b7_min_occ": 0.50,
        "b11_polish_view_carryover": False,
        "opt_rc_qfeat_cache": False,
        "opt_share_b7_render": False,
    }
    presets = {
        "C0": {},
        "C1": dict(b1_erode=True),
        "C2_k3":  dict(b1_erode=True, b2_sweep_k=3),
        "C2_k5":  dict(b1_erode=True, b2_sweep_k=5),
        "C2_k6":  dict(b1_erode=True, b2_sweep_k=6),
        "C2_k9":  dict(b1_erode=True, b2_sweep_k=9),
        "C2_k15": dict(b1_erode=True, b2_sweep_k=15),
        "C3": dict(b1_erode=True, b2_sweep_k=9, b3_flatfield=True),
        "C4": dict(b1_erode=True, b2_sweep_k=9, b3_flatfield=True, b4_flyable_dem=True),
        "C5": dict(b1_erode=True, b2_sweep_k=9, b3_flatfield=True, b4_flyable_dem=True, b6_stage2e=True, opt_rc_qfeat_cache=True),
        "C6": dict(b1_erode=True, b2_sweep_k=9, b3_flatfield=True, b4_flyable_dem=True, b6_stage2e=True, b7_patch_polish=True,
                   opt_rc_qfeat_cache=True, opt_share_b7_render=True),
        "C7": dict(b1_erode=True, b2_sweep_k=9, b3_flatfield=True, b4_flyable_dem=True, b4_deadband_m=40.0,
                   b6_stage2e=True, b6_max_try=6, b6_min_inl=170, b6_max_reproj=1.52, b7_patch_polish=False,
                   b11_polish_view_carryover=True, opt_rc_qfeat_cache=True, opt_share_b7_render=False),
        # Speedup-kernel comparison triad/quad (T9 / T9+ / T11 / T11+ / T12 / T12+) — B3 ON, B4 40m deadband, B7 OFF
        "T9":   dict(base_tier="t9",  use_kernels=False, opt_rc_qfeat_cache=False),
        "T9+":  dict(base_tier="t9",  use_kernels=True,  opt_rc_qfeat_cache=True),
        "T11":  dict(base_tier="t11", use_kernels=False, opt_rc_qfeat_cache=False),
        "T11+": dict(base_tier="t11", use_kernels=True,  opt_rc_qfeat_cache=True),
        "T12":  dict(base_tier="t11", use_kernels=False, b1_erode=True, b2_sweep_k=9, b3_flatfield=True,
                     b4_flyable_dem=True, b4_deadband_m=40.0, b6_stage2e=True, b6_max_try=6, b6_min_inl=170,
                     b6_max_reproj=1.52, b7_patch_polish=False, b11_polish_view_carryover=True,
                     opt_rc_qfeat_cache=False, opt_share_b7_render=False),
        "T12+": dict(base_tier="t11", use_kernels=True,  b1_erode=True, b2_sweep_k=9, b3_flatfield=True,
                     b4_flyable_dem=True, b4_deadband_m=40.0, b6_stage2e=True, b6_max_try=6, b6_min_inl=170,
                     b6_max_reproj=1.52, b7_patch_polish=False, b11_polish_view_carryover=True,
                     opt_rc_qfeat_cache=True, opt_share_b7_render=False),
    }
    if cfg_id in presets:
        base.update(presets[cfg_id])
    base.update(overrides)
    return base


def run_coarse_t12(
    loc: Any,
    q: Dict[str, Any],
    meta: Dict[str, Any],
    cfg_t12: Dict[str, Any],
    *,
    pool: int = 128,
    top_k: int = 28,
) -> Tuple[float, List[Tuple[float, float, float]], Dict[str, Any]]:
    """Run T12/T9 coarse stage (CAEVL raw -> DSMAC B1/B2/B3 -> CFOG+RIFT B3) with kernel dispatch & stage timing."""
    t_all = time.perf_counter()
    kstat = set_kernel_mode(bool(cfg_t12.get("use_kernels", False)))
    lat_sc = float(sd_query.fnum(meta, "lat_sc"))
    lon_sc = float(sd_query.fnum(meta, "lon_sc"))

    t0 = time.perf_counter()
    g = min(loc.levels, key=lambda L: abs(math.log(q["preview_gsd"] / L)))
    lats, lons, toks = loc.by_level[g]
    tile_m = settings.TILE_PX * g
    ce, cn = q["centre_offset_m"]
    e, n = geo.approx_offsets_m(lats, lons, lat_sc, lon_sc)
    radius = settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + tile_m * 0.5
    near = np.flatnonzero(e * e + n * n <= radius * radius)
    if near.size == 0:
        return g, [], {"coarse_s": round(time.perf_counter() - t_all, 4), "kernels": kstat}

    t_enc0 = time.perf_counter()
    qt = loc.query_descriptor(q["preview"], q["preview_valid"])
    t_encode = time.perf_counter() - t_enc0

    t_srch0 = time.perf_counter()
    used_ret_kernel = False
    if kstat["retrieval_active"]:
        try:
            from sd.kernels import retrieval as kret
            if kret.usable(toks):
                scores = kret.tile_scores(toks, near, qt)
                picked = near[kret.nms_topk(scores, e[near], n[near], tile_m, pool)]
                used_ret_kernel = True
        except Exception:
            used_ret_kernel = False
    if not used_ret_kernel:
        scores = toks[near].astype(np.float32) @ qt
        from sd.localise import nms_topk
        picked = near[nms_topk(scores, e[near], n[near], tile_m, pool)]
    score_of = dict(zip(near.tolist(), scores.tolist()))
    cands = [(float(lats[i]), float(lons[i]), score_of[int(i)]) for i in picked]
    t_search_nms = time.perf_counter() - t_srch0
    t_caevl = time.perf_counter() - t0

    # B3 + OPT-2: Shared 0.6 ms Huber flat-field for DSMAC & CFOG+RIFT ONLY (CAEVL remains raw!)
    t0 = time.perf_counter()
    q_grad = ensure_shared_flatfield(q, meta) if cfg_t12["b3_flatfield"] else q
    t_ff = time.perf_counter() - t0

    # B1 + B2 + OPT-4: DSMAC full-disc il_16 (auto-uses sd.kernels.dsmac_peaks when use_kernels=True!)
    t0 = time.perf_counter()
    dinfo: Dict[str, Any] = {}
    if loc.dsmac is not None:
        pk, dinfo = run_dsmac_t12(
            loc.dsmac, q_grad, g, lat_sc, lon_sc, settings.DSMAC_INTERLEAVE,
            erode_border=bool(cfg_t12["b1_erode"]),
            sweep_k=int(cfg_t12["b2_sweep_k"]),
            max_disc_px=cfg_t12.get("b2_max_disc_px"),
        )
        if pk:
            pe, pn = geo.approx_offsets_m(np.array([p[0] for p in pk]), np.array([p[1] for p in pk]), lat_sc, lon_sc)
            en, nn = e[near], n[near]
            nearest = [int(np.argmin((en - a) ** 2 + (nn - b) ** 2)) for a, b in zip(pe, pn)]
            pk = [(la, lo, float(scores[j])) for (la, lo, _), j in zip(pk, nearest)]
        cands, _ = sd_dsmac.interleave(cands, pk, settings.DSMAC_INTERLEAVE, tile_m, lat_sc, lon_sc)
        cands = cands[:pool]
    t_dsmac = time.perf_counter() - t0

    # Rerank (CFOG + RIFT, uncapped budget during ablation so true timings are visible!)
    t0 = time.perf_counter()
    rinfo: Dict[str, Any] = {}
    if loc.reranker is not None:
        cands, rinfo = loc.reranker(q_grad, g, cands)
    t_rerank = time.perf_counter() - t0

    return g, cands[:top_k], {
        "caevl_encode_s": round(t_encode, 5),
        "caevl_search_nms_s": round(t_search_nms, 5),
        "caevl_s": round(t_caevl, 4),
        "ff_s": round(t_ff, 4),
        "dsmac_render_s": round(float(dinfo.get("dsmac_render_s", 0.0)), 5),
        "dsmac_fft_s": round(float(dinfo.get("dsmac_fft_s", 0.0)), 5),
        "dsmac_peaks_s": round(float(dinfo.get("dsmac_peaks_s", 0.0)), 5),
        "dsmac_s": round(t_dsmac, 4),
        "rerank_s": round(t_rerank, 4),
        "coarse_s": round(time.perf_counter() - t_all, 4),
        "kernels": dict(kstat, retrieval_used=used_ret_kernel),
        "dsmac_info": dinfo,
        "rerank_info": rinfo,
    }


def run_fine_t12(
    env: Dict[str, Any],
    q: Dict[str, Any],
    meta: Dict[str, Any],
    g: float,
    lat_sc: float,
    lon_sc: float,
    cands_latlon: List[Tuple[float, float]],
    t11_cfg: Any,
    cfg_t12: Dict[str, Any],
    coarse_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run unified single-engine T11 fine cascade + approved B6 (Stage 2e) + B7 (3D-DEM Patch-Polish) + OPTs.

    NO hard deadline budget is passed during ablations so exact uncapped latency is measured cleanly!
    """
    t0 = time.perf_counter()
    fcache: Dict[str, Any] = {}
    # Pre-seed OPT-2 shared flat-field modes when available
    if cfg_t12["b3_flatfield"] or cfg_t12["b6_stage2e"] or cfg_t12["b7_patch_polish"]:
        K, q_val, _, modes = prepare_modes_fast(q)
        yaw_i = float(sd_query.fnum(meta, "yaw"))
        pitch_i = float(sd_query.fnum(meta, "pitch"))
        roll_i = float(sd_query.fnum(meta, "roll"))
        fcache.update(
            K=K, q_val=q_val, modes=modes, R_m=ttiers.body_to_ned_q(yaw_i, pitch_i, roll_i),
            nu={}, qprep={}, qfeat={}, cand_memo={}, s1_crops={}, s2a_sfeat={}, quad_patches={},
        )

    # Optionally activate OPT-5 (cached thermal query DISK features) & GEN-2 (B11c polish view carry-over!)
    orig_pass2 = ttiers.run_pass2_dual_render_compare
    pass2_history: List[Tuple[Any, Optional[Dict[str, Any]]]] = []
    last_verify_vkeys: List[Optional[Tuple[str, ...]]] = [None]

    if cfg_t12.get("opt_rc_qfeat_cache") or cfg_t12.get("b11_polish_view_carryover"):
        def _wrapped_pass2(matcher_obj, maps, dem, q_views, q_valid, K_in, yaw_i, pitch_i, roll_i, alt_i,
                           init_lat, init_lon, init_R, init_z, cfg_in, up_override=None,
                           return_both_unstrat_and_strat=False, filter_threshold=0.10):
            # Map q_views numpy arrays back to cached mode keys in fcache["modes"]
            m_dict = fcache.get("modes", {})
            vkeys = []
            for arr in q_views:
                found = None
                for mk, mv in m_dict.items():
                    if arr is mv:
                        found = mk
                        break
                if found is None:
                    found = f"_anon_{len(m_dict)}"
                    m_dict[found] = arr
                vkeys.append(found)
            # GEN-2 (B11c): Carry ff_clahe verification view into 2.0x Polish for Stage 2a/2c rescues!
            up_eff = float(cfg_in.rc_up if up_override is None else up_override)
            if return_both_unstrat_and_strat:
                last_verify_vkeys[0] = tuple(vkeys)
            elif (
                cfg_t12.get("b11_polish_view_carryover")
                and up_eff > 1.75
                and last_verify_vkeys[0] is not None
                and "ff_clahe" in last_verify_vkeys[0]
                and "ff_clahe" in m_dict
            ):
                vkeys = ["ff_clahe", "ff_dde"] if "ff_dde" in m_dict else list(last_verify_vkeys[0])

            want_bnd = bool(cfg_t12.get("opt_share_b7_render") and cfg_t12.get("b7_patch_polish"))
            res_p = run_pass2_cached(
                matcher_obj, maps, dem, vkeys, m_dict, q_valid, K_in,
                yaw_i, pitch_i, roll_i, alt_i, init_lat, init_lon, init_R, init_z, cfg_in, fcache,
                up_override=up_override, return_both_unstrat_and_strat=return_both_unstrat_and_strat,
                filter_threshold=filter_threshold, return_render_bundle=want_bnd,
                use_qfeat_cache=bool(cfg_t12.get("opt_rc_qfeat_cache", False)),
            )
            if want_bnd:
                pv, pp, occ, agl_e, bnd = res_p
                if pp is not None and pp.used_pnp:
                    pass2_history.append((pp, bnd))
                if pv is not None and pv.used_pnp and pv is not pp:
                    pass2_history.append((pv, bnd))
                return pv, pp, occ, agl_e
            return res_p
        ttiers.run_pass2_dual_render_compare = _wrapped_pass2

    try:
        t_t11_0 = time.perf_counter()
        out = ttiers.run_on_list(env, q, meta, g, lat_sc, lon_sc, cands_latlon, t11_cfg, fcache, budget=None)
        t_t11 = time.perf_counter() - t_t11_0
    finally:
        ttiers.run_pass2_dual_render_compare = orig_pass2

    t_b6 = 0.0
    p_for_b7 = None
    bnd_for_b7 = None
    # OPT-1 exact bundle match: match exact accepted (est_lat, est_lon) from pass2_history (< 0.5 m)
    if out.get("answered") and pass2_history:
        for p_cand, bnd_cand in reversed(pass2_history):
            if ttiers.geodesic_m(p_cand.est_lat, p_cand.est_lon, out["est_lat"], out["est_lon"]) <= 0.5:
                p_for_b7 = p_cand
                bnd_for_b7 = bnd_cand
                break

    # B6: Stage 2e (ONLY when verbatim T11 rejected — 0 ms hit on ~91% of frames!)
    if not out.get("answered") and cfg_t12["b6_stage2e"]:
        t_b6_0 = time.perf_counter()
        g_peaks = ((coarse_info or {}).get("dsmac_info") or {}).get("global_peaks_uav")
        b6_res = run_b6_stage2e_orient_rc(
            env, q, meta, g, lat_sc, lon_sc, cands_latlon, t11_cfg, fcache,
            global_peaks_uav=g_peaks,
            local_k=int(cfg_t12["b6_local_k"]),
            max_try=int(cfg_t12["b6_max_try"]),
            local_sweep_k=int(cfg_t12["b6_local_sweep_k"]),
            min_inl_override=cfg_t12.get("b6_min_inl"),
            max_reproj_override=cfg_t12.get("b6_max_reproj"),
            polish_view_carryover=bool(cfg_t12["b11_polish_view_carryover"]),
            use_qfeat_cache=bool(cfg_t12.get("opt_rc_qfeat_cache", False)),
        )
        t_b6 = time.perf_counter() - t_b6_0
        if b6_res is not None:
            out, p_for_b7, bnd_for_b7 = b6_res

    # B7: 3D-DEM Dense Sub-Patch Pose Polish (ONLY on accepted 3D-verified answers, with rollback guard!)
    t_b7 = 0.0
    b7_info: Dict[str, Any] = {"b7_applied": False}
    if out.get("answered") and cfg_t12["b7_patch_polish"]:
        t_b7_0 = time.perf_counter()
        if "K" not in fcache:
            K, q_val, _, modes = prepare_modes_fast(q)
            fcache.update(K=K, q_val=q_val, modes=modes)
        K, q_val, modes = fcache["K"], fcache["q_val"], fcache["modes"]
        init_pose = p_for_b7 if p_for_b7 is not None else SimpleNamespace(
            used_pnp=False, est_lat=float(out["est_lat"]), est_lon=float(out["est_lon"])
        )
        # Ensure pose coordinates match `out` (in case T11 polish rejected last_p_use)
        if p_for_b7 is not None and ttiers.geodesic_m(p_for_b7.est_lat, p_for_b7.est_lon, out["est_lat"], out["est_lon"]) > 5.0:
            init_pose = SimpleNamespace(used_pnp=False, est_lat=float(out["est_lat"]), est_lon=float(out["est_lon"]))
            bnd_for_b7 = None

        q_view_b7 = modes.get("ff", modes["ff_dde"])
        p_b7, b7_info = run_b7_dem_patch_polish(
            env["maps"], env["dem"], q_view_b7, q_val, K,
            float(sd_query.fnum(meta, "yaw")),
            float(sd_query.fnum(meta, "pitch")),
            float(sd_query.fnum(meta, "roll")),
            float(sd_query.fnum(meta, "alt")),
            lat_sc, lon_sc, init_pose, t11_cfg,
            render_bundle=bnd_for_b7 if cfg_t12.get("opt_share_b7_render") else None,
            up=float(cfg_t12["b7_up"]),
            grid_n=int(cfg_t12["b7_grid_n"]),
            patch_frac=float(cfg_t12["b7_patch_frac"]),
            search_px_base=float(cfg_t12["b7_search_px"]),
            min_patch_score=float(cfg_t12["b7_min_score"]),
            min_valid_patches=int(cfg_t12["b7_min_valid"]),
            min_inlier_frac=float(cfg_t12["b7_min_inl_frac"]),
            max_reproj_base_px=float(cfg_t12["b7_max_reproj"]),
            min_occ=float(cfg_t12["b7_min_occ"]),
        )
        t_b7 = time.perf_counter() - t_b7_0
        if b7_info.get("b7_applied"):
            out["est_lat"] = float(p_b7.est_lat)
            out["est_lon"] = float(p_b7.est_lon)
            out["reproj_px"] = float(p_b7.reproj_med_px)
            out["stage"] = str(out["stage"]) + "+b7"

    out["t11_fine_s"] = round(t_t11, 4)
    out["b6_s"] = round(t_b6, 4)
    out["b7_s"] = round(t_b7, 4)
    out["fine_s"] = round(time.perf_counter() - t0, 4)
    out["b7_info"] = b7_info
    return out
