"""Coarse query preparation, DSMAC sweep, DEM AGL correction, and orientation rescue.

Provides Jetson Orin NX 15W budget-guarded implementations of:
  - Scale-adaptive DSMAC template border erosion.
  - Symmetric yaw/scale DSMAC sweep (k in {1,3,5,6,9,15}) with single-buffer GPU FFT
    and optional native CUDA kernel dispatch (`thermal_geoloc.kernels`).
  - Single-pass 2D Huber flat-field caching shared across DSMAC, CFOG/RIFT reranking,
    and fine-matching views (CAEVL retrieval stays on raw images).
  - Flyable-ground median-DEM AGL datum correction with deadband & missing-takeoff fallback.
  - Stage 2e polarity-invariant gradient-orientation alignment -> 3D Satellite-on-DEM Double-Lock.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from . import dsmac as dsmac_mod
from . import geo, kernels, settings
from .dem import dem_contains
from .pnp_pose import R_BODY_FROM_CAM, body_to_ned
from .query import fnum, north_up
from .render_compare_pnp import wgs84_local_to_latlon
from .thermal_preproc import huber_flatfield_2d, restore_thermal_frame


# ---- Symmetric DSMAC Sweep Grids (k in {1, 3, 5, 6, 9, 15}) -------------------------------------

SWEEP_GRIDS: Dict[int, List[Tuple[float, float]]] = {
    1:  [(0.0, 1.0)],
    3:  [(-3.0, 1.0), (0.0, 1.0), (3.0, 1.0)],
    5:  [(0.0, 1.0), (-3.0, 1.0), (3.0, 1.0), (0.0, 0.93), (0.0, 1.07)],
    6:  [(y, s) for y in (-3.0, 0.0, 3.0) for s in (0.96, 1.04)],
    9:  [(y, s) for y in (-3.0, 0.0, 3.0) for s in (0.93, 1.0, 1.07)],
    15: [(y, s) for y in (-4.0, -2.0, 0.0, 2.0, 4.0) for s in (0.93, 1.0, 1.07)],
}


# ---- Scale-Adaptive Template Border Erosion -----------------------------------------------------

def erode_template_mask(mask: np.ndarray, ks: Optional[int] = None) -> np.ndarray:
    """Scale-adaptive inward erosion of the template validity mask.

    Removes the zero-padding edge cliff along rotated north-up frame borders so Sobel gradient
    orientation correlation scores only real ground edges. ks: explicit kernel size override
    (e.g. 3 for low-altitude frames); None selects 5 for templates >= 24 px else 3.
    """
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape[:2]
    mn = min(h, w)
    if mn < 12:
        return m
    if ks is None:
        ks = 5 if mn >= 24 else 3
    er = cv2.erode(np.pad(m, 1).astype(np.uint8), np.ones((ks, ks), np.uint8))[1:-1, 1:-1] > 0
    return er if int(er.sum()) >= 64 else m


def build_sweep_templates(
    T: np.ndarray,
    Vt: np.ndarray,
    pairs: Sequence[Tuple[float, float]],
    erode_border: bool = True,
    erode_ks: Optional[int] = None,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Generate symmetrically rotated/scaled templates and their shared eroded validity mask."""
    h, w = T.shape[:2]
    c = ((w - 1) * 0.5, (h - 1) * 0.5)
    ts: List[np.ndarray] = []
    m = np.ones((h, w), dtype=bool)
    for yaw_deg, scale in pairs:
        if abs(yaw_deg) < 1e-9 and abs(scale - 1.0) < 1e-9:
            ts.append(np.ascontiguousarray(T, dtype=np.float32))
            m &= np.asarray(Vt, dtype=bool)
        else:
            a_mat = cv2.getRotationMatrix2D(c, float(yaw_deg), float(scale))
            ts.append(cv2.warpAffine(T, a_mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0).astype(np.float32))
            m &= cv2.warpAffine(Vt.astype(np.uint8), a_mat, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    if erode_border:
        m = erode_template_mask(m, erode_ks)
    return ts, m


# ---- Single-Buffer In-Place GPU FFT Sweep for DSMAC ---------------------------------------------

def orient_scores_sweep_opt(
    I: torch.Tensor,
    Vi: torch.Tensor,
    Ts: Sequence[torch.Tensor],
    Vt: torch.Tensor,
    return_best_idx: bool = False,
    cancel: Any = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Memory-lean single-buffer GPU FFT gradient-orientation correlation across K templates."""
    from .handcrafted import next_fast_len

    H, W = I.shape
    h, w = Vt.shape
    shape = (next_fast_len(H), next_fast_len(W))
    oh, ow = H - h + 1, W - w + 1
    if oh <= 0 or ow <= 0 or not Ts:
        raise ValueError(f"invalid DSMAC sweep shapes: image=({H},{W}) tpl=({h},{w}) n_tpl={len(Ts)}")
    M = Vt.float().contiguous()
    n_m = M.sum().clamp_min(1.0)
    Mf = torch.conj(torch.fft.rfft2(M, s=shape))
    Vi_c = Vi.float().contiguous()
    valid_frac = (dsmac_mod._rcorr(Vi_c, Mf, shape)[:oh, :ow] / n_m).contiguous()

    use_grad_kernel = bool(I.is_cuda and kernels.enabled("dsmac_grad"))
    if use_grad_kernel:
        ops = kernels.load()
        g_k = torch.from_numpy(dsmac_mod._GAUSS).to(I)
        g_mode = int(getattr(sd_dsmac, "GRAD_MODE", 0))
        xb = ops.gauss7(I.contiguous(), g_k, g_mode)
        mag2 = ops.sobel_orient(xb, Vi_c, shape[0], shape[1], g_mode, False, 2)[1]
        e_i = dsmac_mod._rcorr(mag2, Mf, shape)[:oh, :ow].clamp_min(1e-8).contiguous()
        del mag2, Mf
        Gi = ops.sobel_orient(xb, Vi_c, shape[0], shape[1], g_mode, False, 1)[0]
        del xb, Vi_c
        Gi = torch.fft.fft2(Gi)
        Gt = None
    else:
        ops = None
        g_k = None
        g_mode = 0
        gx, gy = dsmac_mod._grad(I)
        mag = torch.sqrt(gx * gx + gy * gy) * Vi_c
        del Vi_c
        ang2 = 2.0 * torch.atan2(gy, gx)
        del gx, gy
        e_i = dsmac_mod._rcorr(mag * mag, Mf, shape)[:oh, :ow].clamp_min(1e-8).contiguous()
        del Mf
        Gi = torch.zeros(shape, dtype=torch.complex64, device=I.device)
        Gi[:H, :W] = torch.polar(mag, ang2)
        del mag, ang2
        Gi = torch.fft.fft2(Gi)
        Gt = torch.empty(shape, dtype=torch.complex64, device=I.device)

    best: Optional[torch.Tensor] = None
    best_idx: Optional[torch.Tensor] = (
        torch.zeros((oh, ow), dtype=torch.int16, device=I.device) if return_best_idx else None
    )

    for ti, T in enumerate(Ts):
        if cancel is not None and cancel.is_set():
            del Gi, Gt
            return None, None, None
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
            tx, ty = dsmac_mod._grad(T)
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
                best[better] = num[better]
                best_idx.masked_fill_(better, ti)
                del better
            else:
                torch.maximum(best, num, out=best)

    del Gi, Gt
    score = best / torch.sqrt(e_i)
    return score, valid_frac, best_idx


# ---- Single-Pass Huber Flat-Field Caching -------------------------------------------------------

def ensure_shared_flatfield(q: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    """Compute huber_flatfield_2d once per frame and return a flat-fielded north-up query view.

    Keeps `q["image"]` and `q["preview"]` raw for CAEVL while sharing `q["ff_norm"]` with
    DSMAC, CFOG/RIFT reranking, and `prepare_modes_fast`.
    """
    if "q_ff" in q:
        return q["q_ff"]
    und = q["und"]
    valid = q["und_valid"]
    K = q["K"]
    R = q.get("R")
    if R is None:
        R = body_to_ned(fnum(meta, "yaw"), fnum(meta, "pitch"), fnum(meta, "roll")) @ R_BODY_FROM_CAM
        q["R"] = R
    if not valid.any():
        q["ff_raw"] = und.astype(np.float32)
        q["ff_norm"] = np.zeros_like(und, dtype=np.float32)
        q_ff = dict(q)
        q["q_ff"] = q_ff
        return q_ff

    ff_raw = huber_flatfield_2d(und, valid)
    lo, hi = np.percentile(ff_raw[valid], (2.0, 98.0))
    ff_norm = np.zeros_like(ff_raw, dtype=np.float32)
    if hi > lo:
        ff_norm[valid] = np.clip((ff_raw[valid] - lo) / (hi - lo), 0.0, 1.0)
    ff_norm[~valid] = 0.0
    q["ff_raw"] = ff_raw
    q["ff_norm"] = ff_norm

    img_f, mask_f, info_f = north_up(ff_norm, valid, K, R, float(q["agl"]))
    q_ff = dict(q, image=img_f, valid=mask_f, info=info_f)
    q["q_ff"] = q_ff
    return q_ff


def prepare_modes_fast(q: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Drop-in for cascade.prepare_modes reusing cached `q['ff_norm']`."""
    K, valid, und = q["K"], q["und_valid"], q["und"]
    if not np.any(valid):
        z = np.zeros_like(und, dtype=np.float32)
        return K, valid, und, {"raw": z, "ff_clahe": z.copy(), "ff_dde": z.copy(), "ff": z.copy()}

    raw_n = restore_thermal_frame(und, valid, mode="raw")
    ff_n = q.get("ff_norm")
    if ff_n is None:
        ff_n = restore_thermal_frame(und, valid, mode="flatfield")
        q["ff_norm"] = ff_n

    fill = np.where(valid, ff_n, float(np.median(ff_n[valid])))
    base = cv2.bilateralFilter(fill, d=9, sigmaColor=0.12, sigmaSpace=9.0)
    detail = fill - base
    enh = 0.65 * base + 1.65 * detail
    ff_dde = ff_n.copy()
    lo2, hi2 = np.percentile(enh[valid], (1.0, 99.0))
    if hi2 > lo2:
        ff_dde[valid] = np.clip((enh[valid] - lo2) / (hi2 - lo2), 0.0, 1.0)
    ff_dde[~valid] = 0.0

    u8 = np.rint(ff_n * 255.0).astype(np.uint8)
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(u8)
    ff_clahe = np.zeros_like(ff_n, dtype=np.float32)
    ff_clahe[valid] = cl[valid].astype(np.float32) / 255.0

    return K, valid, und, {"raw": raw_n, "ff_clahe": ff_clahe, "ff_dde": ff_dde, "ff": ff_n}


# ---- Flyable-Ground Median-DEM AGL Datum Correction ---------------------------------------------

def apply_dem_agl_correction(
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
    """Fallback & deadband flyable-ground median-DEM AGL datum correction (< 0.5 ms).

    Preserves the exact ASL-invariant identity `agl_eff + takeoff_dem_eff == z_uav_asl` when active.
    """
    alt_raw = float(fnum(meta, "alt"))
    raw_to = meta.get("alt_takeoff_pt_dem", "")
    try:
        takeoff_m = float(raw_to) if raw_to not in ("", None) else None
    except (TypeError, ValueError):
        takeoff_m = None
    has_takeoff = takeoff_m is not None and math.isfinite(takeoff_m)

    meta_out = dict(meta)
    if dem is None or getattr(dem, "is_flat", False) or not dem_contains(dem, float(lat_sc), float(lon_sc)):
        return meta_out, None, {"active": False, "reason": "missing_dem"}

    rad = float(settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M)
    lin = np.linspace(-rad, rad, grid_n, dtype=np.float64)
    eg, ng = np.meshgrid(lin, lin)
    inside = (eg * eg + ng * ng) <= (rad * rad)
    las, los = geo.local_to_latlon(eg[inside], ng[inside], float(lat_sc), float(lon_sc))
    zs_raw = np.asarray(dem.sample(las, los), dtype=np.float64)
    n_disc_total = int(zs_raw.size)
    zs = zs_raw[np.isfinite(zs_raw)]
    if zs.size < max(8, int(min_flyable_frac * n_disc_total)):
        return meta_out, None, {"active": False, "reason": "no_finite_dem"}

    # Missing/invalid alt_takeoff_pt_dem -> stay datum-free (None) instead of fabricating a fixed
    # disc-median datum that would bias agl_expected_m over valleys/ridges on unseen hilly terrain.
    if not has_takeoff:
        return meta_out, None, {
            "active": False,
            "reason": "missing_takeoff_datum_free",
            "alt_raw_m": round(alt_raw, 2),
            "takeoff_dem_m": None,
            "agl_eff_m": round(alt_raw, 2),
            "delta_alt_m": 0.0,
        }

    # Valid alt_takeoff_pt_dem -> apply flyable-ground shift only outside deadband_m
    z_uav_asl = float(takeoff_m) + alt_raw
    fly = zs[zs < (z_uav_asl - float(min_flyable_clearance_m))]
    if fly.size < max(8, int(min_flyable_frac * n_disc_total)):
        return meta_out, None, {"active": False, "reason": "insufficient_flyable_ground"}

    z_fly_med = float(np.median(fly))
    datum_diff = z_fly_med - float(takeoff_m)
    if abs(datum_diff) <= float(deadband_m):
        return meta_out, None, {
            "active": False,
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
        return meta_out, None, {"active": False, "reason": "sanity_clamp_rejected", "agl_eff": agl_eff}

    meta_out["alt"] = f"{agl_eff:.4f}"
    meta_out["alt_takeoff_pt_dem"] = f"{z_fly_med:.4f}"
    return meta_out, z_fly_med, {
        "active": True,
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


# ---- Stage 2e: Polarity-Invariant Gradient-Orientation Alignment -> 3D Double-Lock --------------

def run_orient_rescue(
    env: Dict[str, Any],
    q: Dict[str, Any],
    meta: Dict[str, Any],
    g: float,
    lat_sc: float,
    lon_sc: float,
    cands_latlon: List[Tuple[float, float]],
    cfg: Any,
    fcache: Dict[str, Any],
    ops: Dict[str, Any],
    *,
    global_peaks_uav: Optional[List[Dict[str, Any]]] = None,
    budget: Any = None,
    mark: Any = None,
) -> Optional[Dict[str, Any]]:
    """Stage 2e gradient-orientation alignment -> direct 3D Sat-on-DEM Double-Lock (Budget-guarded)."""
    from . import cascade

    t0 = time.perf_counter()
    if budget is not None and budget.late("stage2e_orient_rc", "orient_rc"):
        return None

    matcher, maps, dem = env["matcher"], env["maps"], env["dem"]
    yaw_i = float(fnum(meta, "yaw"))
    pitch_i = float(fnum(meta, "pitch"))
    roll_i = float(fnum(meta, "roll"))
    alt_i = float(fnum(meta, "alt"))
    tile_m = float(settings.TILE_PX * g)

    if "K" not in fcache:
        K, q_val, _, modes = prepare_modes_fast(q)
        fcache.update(K=K, q_val=q_val, modes=modes)
    K, q_val, modes = fcache["K"], fcache["q_val"], fcache["modes"]
    h_s, w_s = q_val.shape
    s_cam = max(1.0, float(max(w_s, h_s)) / 320.0)

    local_k = int(getattr(cfg, "orient_rescue_local_k", 12))
    max_try = int(getattr(cfg, "orient_rescue_max_try", 6))
    local_sweep_k = int(getattr(cfg, "orient_rescue_local_sweep_k", 1))
    min_inl_v = int(getattr(cfg, "orient_rescue_min_inl", None) or cfg.verify_min_pnp_inliers)
    max_reproj_base = float(getattr(cfg, "orient_rescue_max_reproj", None) or cfg.verify_max_reproj_px)
    global_min_inl = int(getattr(cfg, "orient_rescue_global_min_inl", 200))
    global_min_occ = float(getattr(cfg, "orient_rescue_global_min_occ", 0.4375))
    max_global_peaks = int(getattr(cfg, "orient_rescue_max_global_peaks", 2))
    polish_view_carryover = bool(getattr(cfg, "polish_view_carryover", False))
    use_qfeat_cache = bool(getattr(cfg, "opt_rc_qfeat_cache", False))
    _msr = getattr(cfg, "pnp_max_shift_rel_alt", None)
    max_shift_rel_alt = 0.25 if _msr is None else float(_msr)

    if max_try <= 0:
        return None

    q_ff = ensure_shared_flatfield(q, meta)
    ce, cn = q_ff["centre_offset_m"]
    gsd_c = max(float(g), float(settings.DSMAC_MIN_GSD))
    T_img, Vt = dsmac_mod.template(q_ff, gsd_c)
    th, tw = T_img.shape
    if not Vt.any() or th < 8 or tw < 8:
        return None

    dev = (
        torch.device(matcher.device)
        if hasattr(matcher, "device")
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    to_t = lambda a: (a.to(dev, torch.float32) if torch.is_tensor(a) else torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(dev))  # noqa: E731
    pairs = SWEEP_GRIDS.get(local_sweep_k, SWEEP_GRIDS[1])
    Ts_np, M_np = build_sweep_templates(T_img, Vt, pairs, erode_border=True)
    Ts_t = [to_t(x) for x in Ts_np]
    M_t = to_t(M_np)

    # 1. Local +/-0.75-tile orientation alignment around top coarse candidates
    t_loc = time.time()
    local_props: List[Tuple[float, int, float, float, float]] = []
    win_m = 1.5 * tile_m
    cw_px = max(tw + 16, int(math.ceil(win_m / gsd_c)) + tw)
    ch_px = max(th + 16, int(math.ceil(win_m / gsd_c)) + th)
    gpu_render_rescue = bool(dev.type == "cuda" and kernels.enabled("render") and hasattr(maps, "render_gpu"))
    cancel_ev = getattr(budget, "cancel", None) if budget is not None else None
    for idx, (la, lo) in enumerate(cands_latlon[:local_k]):
        if budget is not None and budget.late("stage2e_orient_rc:align", "rc"):
            break
        sc_img = sc_val = None
        if gpu_render_rescue:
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
            S_map, vf, bidx = orient_scores_sweep_opt(
                to_t(sc_img), to_t(sc_val), Ts_t, M_t, return_best_idx=(len(pairs) > 1), cancel=cancel_ev
            )
            sc_img = sc_val = None
        except torch.OutOfMemoryError:
            sc_img = sc_val = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        if S_map is None or vf is None:
            break
        ok_m = vf >= dsmac_mod.MIN_VALID
        if not ok_m.any():
            continue
        S_valid = torch.where(ok_m, S_map, torch.full_like(S_map, -1e9))
        flat_i = int(torch.argmax(S_valid).item())
        py, px = divmod(flat_i, S_valid.shape[1])
        pk = float(S_valid[py, px].item())
        if not (pk > 0.0):
            continue
        east_fp = (px + tw * 0.5 - cw_px * 0.5) * gsd_c
        north_fp = (ch_px * 0.5 - (py + th * 0.5)) * gsd_c
        fp_la, fp_lo = wgs84_local_to_latlon(east_fp, north_fp, float(la), float(lo))
        u_la, u_lo = wgs84_local_to_latlon(-ce, -cn, fp_la, fp_lo)
        if cascade.geodesic_m(u_la, u_lo, lat_sc, lon_sc) <= float(settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M):
            y_off = float(pairs[int(bidx[py, px].item())][0]) if bidx is not None else 0.0
            local_props.append((pk, idx, float(u_la), float(u_lo), y_off))
    if mark is not None:
        mark("orient_align", t_loc)

    # 2. Reuse global DSMAC peaks directly (no redundant 5 km disc render/FFT)
    global_props: List[Tuple[float, int, float, float, float]] = []
    if global_peaks_uav:
        for gp in global_peaks_uav:
            global_props.append((
                float(gp["score"]), -1, float(gp["uav_lat"]), float(gp["uav_lon"]), float(gp.get("yaw_off_deg", 0.0))
            ))

    local_props.sort(key=lambda x: -x[0])
    global_props.sort(key=lambda x: -x[0])
    min_sep = 0.35 * tile_m
    dedup: List[Tuple[float, int, float, float, float]] = []
    n_local_cap = max(1, max_try - max_global_peaks) if global_props else max_try
    for prop in local_props:
        if all(cascade.geodesic_m(prop[2], prop[3], d[2], d[3]) > min_sep for d in dedup):
            dedup.append(prop)
            if len(dedup) >= n_local_cap:
                break
    n_glob_added = 0
    for prop in global_props:
        if len(dedup) >= max_try or n_glob_added >= max_global_peaks:
            break
        if all(cascade.geodesic_m(prop[2], prop[3], d[2], d[3]) > min_sep for d in dedup):
            dedup.append(prop)
            n_glob_added += 1
    for prop in local_props:
        if len(dedup) >= max_try:
            break
        if all(cascade.geodesic_m(prop[2], prop[3], d[2], d[3]) > min_sep for d in dedup):
            dedup.append(prop)

    if not dedup:
        return None

    # 3. Verify deduplicated proposals through 3D Sat-on-DEM Double-Lock (resolution-scaled)
    max_rpx_v = max_reproj_base * s_cam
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
    q_views_rescue = [modes[vk] for vk in view_keys]
    R_clean = body_to_ned(yaw_i, pitch_i + cfg.boresight_pitch_deg, roll_i + cfg.boresight_roll_deg) @ R_BODY_FROM_CAM
    qfeat_cache = fcache.setdefault("rc_qfeat", {}) if use_qfeat_cache else None
    qmask_cache = fcache.setdefault("rc_qmask", {}) if use_qfeat_cache else None

    for pk, idx, ula, ulo, y_off in dedup:
        z_asl = (float(cfg.takeoff_dem_m) if cfg.takeoff_dem_m is not None else float(dem.sample(ula, ulo))) + float(alt_i)
        R_init = body_to_ned(yaw_i - y_off, pitch_i + cfg.boresight_pitch_deg, roll_i + cfg.boresight_roll_deg) @ R_BODY_FROM_CAM
        p_ver = p_pol = None

        try_ups = (cfg.rc_up,) if abs(float(cfg.rc_up) - 1.0) < 1e-6 else (cfg.rc_up, 1.0)
        for try_up in try_ups:
            if budget is not None and budget.late("stage2e_orient_rc:verify", "rc"):
                return None
            ops["rc_dual"] = ops.get("rc_dual", 0) + 1
            t_rc = time.time()
            pv_i, pp_i, occ_i, agl_exp_i = cascade.run_pass2_dual_render_compare(
                matcher, maps, dem, q_views_rescue, q_val, K,
                yaw_i, pitch_i, roll_i, alt_i,
                ula, ulo, R_init, z_asl, cfg,
                up_override=try_up, return_both_unstrat_and_strat=True,
                filter_threshold=0.05,
                max_shift_m=max(200.0, max_shift_rel_alt * alt_i),
                view_keys=view_keys,
                qfeat_cache=qfeat_cache,
                qmask_cache=qmask_cache,
            )
            if budget is not None:
                budget.took("rc", time.time() - t_rc)
            if mark is not None:
                mark("orient_rc", t_rc)

            pol_px_ok = bool(pp_i is not None and pp_i.used_pnp and pp_i.reproj_med_px <= max_pol_px)
            is_global_dsmac = idx < 0
            req_inl = max(min_inl_v, global_min_inl) if is_global_dsmac else min_inl_v
            req_occ = max(float(cfg.verify_min_grid_occ), global_min_occ) if is_global_dsmac else float(cfg.verify_min_grid_occ)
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
                p_ver, p_pol = pv_i, pp_i
                break

        if p_ver is None:
            continue

        p_use = p_pol if (p_pol is not None and p_pol.used_pnp and p_pol.n_pnp_inliers >= 40 and p_pol.reproj_med_px <= rc_max_px) else p_ver
        pol_keys = view_keys if polish_view_carryover else ("raw", "ff_dde")
        pol_views = [modes[vk] for vk in pol_keys]
        if cfg.rc_polish_up > 0.0 and (budget is None or not budget.late("stage2e_orient_rc:polish", "rc20")):
            ops["rc_dual_up20"] = ops.get("rc_dual_up20", 0) + 1
            z_cl = (float(cfg.takeoff_dem_m) if cfg.takeoff_dem_m is not None else float(dem.sample(p_use.est_lat, p_use.est_lon))) + float(alt_i)
            R_pol = R_clean
            if getattr(cfg, "s1_veto_use_p1_rot", False) and p_use is not None and p_use.used_pnp:
                yd = float(getattr(p_use, "yaw_diff_deg", 0.0))
                if 5.0 < yd <= float(max_yaw or 25.0):
                    R_pol = body_to_ned(p_use.yaw_pnp_deg, pitch_i + cfg.boresight_pitch_deg, roll_i + cfg.boresight_roll_deg) @ R_BODY_FROM_CAM
            t_pol = time.time()
            _, p_clean, _, agl_exp_b = cascade.run_pass2_dual_render_compare(
                matcher, maps, dem, pol_views, q_val, K,
                yaw_i, pitch_i, roll_i, alt_i,
                p_use.est_lat, p_use.est_lon, R_pol, z_cl, cfg,
                up_override=cfg.rc_polish_up, return_both_unstrat_and_strat=False,
                filter_threshold=0.10,
                view_keys=pol_keys,
                qfeat_cache=qfeat_cache,
                qmask_cache=qmask_cache,
            )
            if budget is not None:
                budget.took("rc20", time.time() - t_pol)
            if mark is not None:
                mark("orient_polish20", t_pol)
            if p_clean is not None and p_clean.used_pnp:
                sh_m = cascade.geodesic_m(p_clean.est_lat, p_clean.est_lon, p_use.est_lat, p_use.est_lon)
                if (
                    p_clean.n_pnp_inliers >= 60
                    and p_clean.reproj_med_px <= rc_max_px
                    and abs(p_clean.cam_agl_m - agl_exp_b) <= alt_tol_m
                    and _rot_ok(p_clean)
                    and sh_m <= (15.0 + 0.05 * float(alt_i))
                ):
                    p_use = p_clean

        if not (cascade.geodesic_m(p_use.est_lat, p_use.est_lon, lat_sc, lon_sc) <= float(settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M)):
            continue

        return {
            "answered": True,
            "stage": "stage2e_orient_rc",
            "cand_idx": int(idx),
            "est_lat": float(p_use.est_lat),
            "est_lon": float(p_use.est_lon),
            "inliers": int(p_ver.n_pnp_inliers),
            "reproj_px": float(p_use.reproj_med_px),
            "used_rc": True,
            "ops": ops,
            "wall_s": time.perf_counter() - t0,
        }

    return None
