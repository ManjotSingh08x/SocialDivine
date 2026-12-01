#!/usr/bin/env python3
"""Single-file Precision, Geometry & DISK Epipolar Diagnostic Experiment (tune-only).

Tests four candidate paths from ~6.3 toward >= 9.0 / 10.0 average points on the
competition [-20, +10] scale without breaking the Jetson Orin NX 15 W latency budget:

  1. geom_refit    - 8-DoF MAGSAC Homography vs 4-DoF Similarity (unweighted, LG-weighted,
                     Huber-IRLS), 6-DoF Affine (unweighted, LG-weighted), and direct 4-DoF
                     MAGSAC on exact snapped s4_512 crops.
  2. refine_crop   - Tight-crop m0.05 re-match at native drone GSD (match_upsample=1.0):
                     nadir-centred (existing refine.py) vs fixed footprint-centred
                     (est_lat/est_lon + centre_offset_m), with optional 4-DoF / 6-DoF refit.
  3. bias_audit    - Read-only physics audit of heading-frame error (dAlong, dCross),
                     homography scale/rotation vs roll/pitch, and Euler order check.
                     Strictly diagnostic: never fits or applies drone-specific calibration.
  4. epipolar_gate - Matcher-independent true-tile funnel on all 175 paired tune frames
                     comparing raw Kornia DISK("depth") vs DISK("epipolar") on rep6,
                     nnprec6, and non-zero true-point MNN frame coverage (mnn_gt12 > 0)
                     overall and per altitude band (especially >= 1,200 m).

Usage:
  python fine_retrieval_v2/precision_and_epipolar_exp.py all \\
      --arm MS_lg_disk_pilot_p67_p100 \\
      --ext fine_retrieval_exp/runs/desc_disk_adapter/ckpt_p67.pt \\
      --lg  fine_retrieval_exp/runs/lg_disk_pilot_p67/ckpt_p100.pt \\
      --thr 120 --tag control_v1_p100
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Reference baselines on 180 tune frames (360 runs, [-20, +10] scale)
# ---------------------------------------------------------------------------
SPLG_PROD_PTS = 2.953       # SP+LG m0.50, t=30 (0.00% wrong)
SPLG_SAME_M_PTS = 3.880     # SP+LG m0.10, t=30 (0.00% wrong)
SPLG_TUNED_PTS = 5.050      # SP+LG m0.05_g0.50, t=12 (0.00% wrong)
ALT_BINS = (0.0, 300.0, 800.0, 1200.0, 99999.0)
ALT_LABELS = ("<300m", "300-800m", "800-1200m", ">=1200m")


# ---------------------------------------------------------------------------
# Pure-NumPy / OpenCV geometric & scoring primitives (unit-testable, zero GPU)
# ---------------------------------------------------------------------------

def wrap_deg(angle_deg: float) -> float:
    """Wrap degrees from [0, 360) or arbitrary range to [-180, 180)."""
    return ((float(angle_deg) + 180.0) % 360.0) - 180.0


def alt_band_label(alt_m: float) -> str:
    if alt_m < 300.0:
        return "<300m"
    if alt_m < 800.0:
        return "300-800m"
    if alt_m < 1200.0:
        return "800-1200m"
    return ">=1200m"


def competition_points(error_m: Optional[float], sigma_m: float) -> float:
    """Exact competition point scale [-20, +10] matching fine_sweep/score.py:points()."""
    if error_m is None or not math.isfinite(error_m):
        return 0.0
    if error_m <= 1.0 * sigma_m:
        return 10.0
    if error_m <= 2.0 * sigma_m:
        return 6.0
    if error_m <= 4.0 * sigma_m:
        return 3.0
    if error_m <= 8.0 * sigma_m:
        return 0.0
    return -20.0


def umeyama_4dof(p0: np.ndarray, p1: np.ndarray, weights: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Closed-form weighted orientation-preserving 2D similarity (4-DoF: s, theta, tx, ty).

    Maps p0 -> p1 with zero projective tilt (h20 = h21 = 0) and guaranteed det(R) > 0.
    Returns 3x3 float64 matrix or None if degenerate.
    """
    p0 = np.asarray(p0, dtype=np.float64).reshape(-1, 2)
    p1 = np.asarray(p1, dtype=np.float64).reshape(-1, 2)
    if len(p0) < 2 or len(p0) != len(p1):
        return None
    if weights is None:
        w = np.ones(len(p0), dtype=np.float64)
    else:
        w = np.clip(np.asarray(weights, dtype=np.float64).reshape(-1), 1e-6, None)
        if len(w) != len(p0):
            return None
    w = w / w.sum()
    mu0 = (w[:, None] * p0).sum(axis=0)
    mu1 = (w[:, None] * p1).sum(axis=0)
    x = p0 - mu0
    y = p1 - mu1
    var0 = float((w * (x[:, 0] ** 2 + x[:, 1] ** 2)).sum())
    if var0 < 1e-12:
        return None
    a = float((w * (x[:, 0] * y[:, 0] + x[:, 1] * y[:, 1])).sum()) / var0
    b = float((w * (x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0])).sum()) / var0
    if not (math.isfinite(a) and math.isfinite(b)) or (a * a + b * b) < 1e-12:
        return None
    tx = float(mu1[0] - (a * mu0[0] - b * mu0[1]))
    ty = float(mu1[1] - (b * mu0[0] + a * mu0[1]))
    return np.array([[a, -b, tx], [b, a, ty], [0.0, 0.0, 1.0]], dtype=np.float64)


def irls_4dof(
    p0: np.ndarray,
    p1: np.ndarray,
    weights: Optional[np.ndarray] = None,
    huber_px: float = 1.5,
    iters: int = 5,
) -> Optional[np.ndarray]:
    """Huber-reweighted 4-DoF similarity refit on MAGSAC inliers."""
    p0 = np.asarray(p0, dtype=np.float64).reshape(-1, 2)
    p1 = np.asarray(p1, dtype=np.float64).reshape(-1, 2)
    if len(p0) < 2:
        return None
    base_w = np.ones(len(p0), dtype=np.float64) if weights is None else np.clip(
        np.asarray(weights, dtype=np.float64).reshape(-1), 1e-6, None
    )
    H = umeyama_4dof(p0, p1, base_w)
    if H is None:
        return None
    for _ in range(iters):
        pred = (p0 @ H[:2, :2].T) + H[:2, 2]
        r = np.linalg.norm(pred - p1, axis=1)
        rw = np.where(r <= huber_px, 1.0, huber_px / np.maximum(r, 1e-6))
        H_next = umeyama_4dof(p0, p1, base_w * rw)
        if H_next is None:
            break
        H = H_next
    return H


def affine_6dof(p0: np.ndarray, p1: np.ndarray, weights: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Weighted 6-DoF affine least-squares fit (zero projective tilt h20 = h21 = 0)."""
    p0 = np.asarray(p0, dtype=np.float64).reshape(-1, 2)
    p1 = np.asarray(p1, dtype=np.float64).reshape(-1, 2)
    if len(p0) < 3 or len(p0) != len(p1):
        return None
    if weights is None:
        w = np.ones(len(p0), dtype=np.float64)
    else:
        w = np.clip(np.asarray(weights, dtype=np.float64).reshape(-1), 1e-6, None)
        if len(w) != len(p0):
            return None
    sw = np.sqrt(w)[:, None]
    X = np.column_stack([p0, np.ones(len(p0), dtype=np.float64)]) * sw
    Y = p1 * sw
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)  # (3, 2)
    if not np.isfinite(coef).all():
        return None
    H = np.eye(3, dtype=np.float64)
    H[:2, :] = coef.T
    det = float(np.linalg.det(H[:2, :2]))
    if det <= 1e-9:
        return None
    return H


def footprint_center_latlon(est_lat: float, est_lon: float, ce_m: float, cn_m: float, geo_mod) -> tuple[float, float]:
    """Shift an estimated UAV nadir (est_lat, est_lon) by footprint centre_offset_m (ce, cn)."""
    lat_f, lon_f = geo_mod.local_to_latlon(float(ce_m), float(cn_m), float(est_lat), float(est_lon))
    return float(lat_f), float(lon_f)


def enforce_tune_only(split: str) -> None:
    """Guardrail: diagnostic experiments must NEVER touch the held-out test split."""
    if split != "tune":
        raise ValueError(f"Diagnostic experiment is strictly tune-only; refused --split {split!r}")


def summarize_errors(errors_m: np.ndarray, sigmas_m: np.ndarray, answered: np.ndarray, base_avg: Optional[float] = None) -> dict:
    """Compute competition [-20, +10] metrics + deltas vs SP+LG and base."""
    pts = np.array([
        competition_points(float(e) if (a and np.isfinite(e)) else None, float(s))
        for e, s, a in zip(errors_m, sigmas_m, answered)
    ], dtype=np.float64)
    avg = float(pts.mean()) if len(pts) else 0.0
    ans_mask = np.asarray(answered, dtype=bool) & np.isfinite(errors_m)
    ans_err = errors_m[ans_mask]
    return {
        "n_runs": int(len(pts)),
        "ans_pct": round(float(ans_mask.mean() * 100.0), 2),
        "avg_pts": round(avg, 3),
        "delta_vs_base": round(avg - base_avg, 3) if base_avg is not None else 0.0,
        "delta_vs_splg_prod": round(avg - SPLG_PROD_PTS, 3),
        "delta_vs_splg_m010": round(avg - SPLG_SAME_M_PTS, 3),
        "delta_vs_splg_tuned": round(avg - SPLG_TUNED_PTS, 3),
        "le1s_pct": round(float((pts == 10.0).mean() * 100.0), 2),
        "le2s_pct": round(float((pts >= 6.0).mean() * 100.0), 2),
        "wrong_pct": round(float((pts < 0.0).mean() * 100.0), 2),
        "med_err_m": round(float(np.median(ans_err)), 2) if len(ans_err) else float("nan"),
        "mean_err_m": round(float(np.mean(ans_err)), 2) if len(ans_err) else float("nan"),
    }


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: dict) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, default=str))


# ---------------------------------------------------------------------------
# Repo environment bootstrap (lazy so pure-Python unit tests need no GPU/data)
# ---------------------------------------------------------------------------

def _load_repo_modules():
    here = Path(__file__).resolve().parent
    cre_root = here.parent
    fre_dir = cre_root / "fine_retrieval_exp"
    for p in (str(fre_dir), str(cre_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import exp  # noqa: E402
    import live  # noqa: E402
    import run as R  # noqa: E402
    import fine_matchers as FM  # noqa: E402
    import milestone_eval as ME  # noqa: E402
    from cre.vendor import geo, query as vquery  # noqa: E402
    from fine_match_candidates import geometry as FMG  # noqa: E402
    return {
        "cre_root": cre_root,
        "v2_dir": here,
        "exp": exp,
        "A": exp.A,
        "MS": exp.MS,
        "SC": exp.MS.SC,
        "live": live,
        "R": R,
        "FM": FM,
        "ME": ME,
        "geo": geo,
        "vquery": vquery,
        "FMG": FMG,
    }


class _RecordingRenderer:
    """Thin wrapper around R.Renderer that records every rendered FM.Crop (including snapped s4_512 lat/lon)."""

    def __init__(self, inner):
        self.inner = inner
        self.crops = []

    def begin_frame(self, ctx, lats, lons, spec):
        self.crops = []
        return self.inner.begin_frame(ctx, lats, lons, spec)

    def __call__(self, lat, lon, spec):
        c = self.inner(lat, lon, spec)
        self.crops.append(c)
        return c


def _dist_m(SC, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    return float(np.asarray(SC.geodesic_m(float(lat1), float(lon1), float(lat2), float(lon2))).reshape(-1)[0])


def _register_arm(mods, args) -> str:
    A, ME = mods["A"], mods["ME"]
    if args.arm not in A.ARMS:
        if not args.ext or not args.lg:
            raise ValueError(f"Arm {args.arm!r} is not registered in A.ARMS; pass --ext and --lg checkpoints.")
        ME.register(args.arm, args.ext, args.lg, subpixel=args.subpixel)
    return args.arm


def _chosen_rows_for_frame(mods, ctx, L, arm: str, margin: str, setting: int, thr: int) -> tuple[dict, np.ndarray, np.ndarray]:
    """Return ({coarse: union_row | None}, est_lat_arr, est_lon_arr) from cached tune npz."""
    A, MS, SC = mods["A"], mods["MS"], mods["SC"]
    fid = str(ctx["frame_id"])
    Z = A.with_threshold(MS.load_npz(A.cache_file("tune", arm, margin, setting, fid)), thr)
    U = len(L["pos"])
    acc = np.zeros(U, dtype=bool)
    inl = np.full(U, -1.0, dtype=np.float64)
    lat = np.full(U, np.nan, dtype=np.float64)
    lon = np.full(U, np.nan, dtype=np.float64)
    acc[Z["rows"]] = Z["accepted"]
    inl[Z["rows"]] = Z["inliers"]
    lat[Z["rows"]] = Z["est_lat"]
    lon[Z["rows"]] = Z["est_lon"]
    chosen = {}
    for c in MS.COARSES:
        sel = SC._select(L, c, MS.OBJ_K)
        j = SC.choose(MS.OBJ_RULE, sel, acc, inl, np.isfinite(lat))
        chosen[c] = None if j is None else int(sel[j])
    return chosen, lat, lon


def _h_to_err(mods, H, quav, g_m, wc, hc, lat_c, lon_c, glat, glon) -> float:
    if H is None:
        return float("nan")
    pos = mods["FM"].nadir_latlon(H, quav, g_m, wc, hc, lat_c, lon_c)
    if pos is None:
        return float("nan")
    return _dist_m(mods["SC"], pos[0], pos[1], glat, glon)


# ---------------------------------------------------------------------------
# Subcommand 1: geom_refit (8-DoF vs 4-DoF vs 6-DoF vs Direct 4-DoF MAGSAC)
# ---------------------------------------------------------------------------

def run_geom_refit(mods, args, out_dir: Path) -> dict:
    import cv2
    import pandas as pd
    import torch

    A, MS, SC, live, R, geo, vquery, FMG = (
        mods["A"], mods["MS"], mods["SC"], mods["live"], mods["R"], mods["geo"], mods["vquery"], mods["FMG"]
    )
    arm = _register_arm(mods, args)
    fr = MS.frames("tune", limit=args.limit)
    inner, sets, _ = A.ARMS[arm]
    st = sets[args.setting]
    m = A.get_matcher(inner, st["kw"])
    ov = A.margins([args.margin])[args.margin]
    p = MS.paths()
    rec_render = _RecordingRenderer(R.Renderer(p["processed_dir"], p["sat_dir"], "s4_512"))

    methods = ["H8_cache", "H8_live", "S4_unw", "S4_lgw", "S4_irls", "A6_unw", "A6_lgw", "R4_magsac"]
    rows = []
    t0 = time.time()
    m.debug = True
    try:
        with live.patched(A.arm_patches(m, st, ov)), torch.inference_mode():
            for ctx, L in fr:
                fid = str(ctx["frame_id"])
                chosen, lat_arr, lon_arr = _chosen_rows_for_frame(mods, ctx, L, arm, args.margin, args.setting, args.thr)
                uniq_rows = sorted({r for r in chosen.values() if r is not None})
                sigma = float(SC.reference_sigma(float(ctx["alt"]), float(ctx["cam_fx"])))
                glat, glon = float(ctx["lat_gt"]), float(ctx["lon_gt"])
                roll_w = wrap_deg(float(ctx["meta"]["roll"]))
                pitch_w = wrap_deg(float(ctx["meta"]["pitch"]))

                if not uniq_rows:
                    for c in MS.COARSES:
                        rec = dict(frame_id=fid, coarse=c, alt=float(ctx["alt"]), band=alt_band_label(float(ctx["alt"])),
                                   sigma=sigma, roll=roll_w, pitch=pitch_w, answered=False)
                        for k in methods:
                            rec[k] = float("nan")
                        rows.append(rec)
                    continue

                q = vquery.prepare(ctx["meta"], ctx["image_path"])
                pos_sub = L["pos"][uniq_rows]
                lats, lons = (np.atleast_1d(x) for x in geo.local_to_latlon(
                    pos_sub[:, 0], pos_sub[:, 1], ctx["lat_sc"], ctx["lon_sc"]
                ))
                # pool=None is mandatory for s4_512 (inline stateful renderer)
                res_list, _, _ = R.process_frame(m, ctx, lats, lons, rec_render, None, 2, [False], None, "single", q)
                g = FMG.match_geometry(q["info"], float(ctx["tile_m"]) / 256.0)
                by_row = {}
                for r_idx, res, crop in zip(uniq_rows, res_list, rec_render.crops):
                    dbg = res.get("debug") or {}
                    p0 = dbg.get("p0")
                    p1 = dbg.get("p1")
                    inl_m = dbg.get("inl")
                    keep = dbg.get("keep")
                    sc_raw = dbg.get("scores")
                    sc_kept = (
                        sc_raw[keep]
                        if (sc_raw is not None and keep is not None and len(sc_raw) == len(keep))
                        else None
                    )
                    wc_c = crop.img.shape[1] if crop.img is not None else g["wc"]
                    hc_c = crop.img.shape[0] if crop.img is not None else g["hc"]
                    e_cache = _dist_m(SC, lat_arr[r_idx], lon_arr[r_idx], glat, glon)
                    e_live = (
                        _dist_m(SC, res["est_lat"], res["est_lon"], glat, glon)
                        if np.isfinite(res["est_lat"])
                        else float("nan")
                    )
                    out_e = {k: float("nan") for k in methods}
                    out_e["H8_cache"] = e_cache
                    out_e["H8_live"] = e_live
                    if p0 is not None and inl_m is not None and int(inl_m.sum()) >= 4:
                        ip0, ip1 = p0[inl_m], p1[inl_m]
                        iw = sc_kept[inl_m] if sc_kept is not None else None
                        out_e["S4_unw"] = _h_to_err(mods, umeyama_4dof(ip0, ip1, None), g["quav"], g["g_m"], wc_c, hc_c, crop.lat, crop.lon, glat, glon)
                        out_e["S4_lgw"] = _h_to_err(mods, umeyama_4dof(ip0, ip1, iw), g["quav"], g["g_m"], wc_c, hc_c, crop.lat, crop.lon, glat, glon)
                        out_e["S4_irls"] = _h_to_err(mods, irls_4dof(ip0, ip1, iw, huber_px=1.5), g["quav"], g["g_m"], wc_c, hc_c, crop.lat, crop.lon, glat, glon)
                        out_e["A6_unw"] = _h_to_err(mods, affine_6dof(ip0, ip1, None), g["quav"], g["g_m"], wc_c, hc_c, crop.lat, crop.lon, glat, glon)
                        out_e["A6_lgw"] = _h_to_err(mods, affine_6dof(ip0, ip1, iw), g["quav"], g["g_m"], wc_c, hc_c, crop.lat, crop.lon, glat, glon)
                        cv2.setRNGSeed(0)
                        M4, _ = cv2.estimateAffinePartial2D(
                            p0, p1, method=cv2.RANSAC,
                            ransacReprojThreshold=3.0, maxIters=5000, confidence=0.9999,
                        )
                        if M4 is not None and np.isfinite(M4).all():
                            H_r4 = np.vstack([M4, [0.0, 0.0, 1.0]])
                            out_e["R4_magsac"] = _h_to_err(mods, H_r4, g["quav"], g["g_m"], wc_c, hc_c, crop.lat, crop.lon, glat, glon)
                    by_row[r_idx] = out_e

                for c, r_idx in chosen.items():
                    if r_idx is None:
                        rec = dict(frame_id=fid, coarse=c, alt=float(ctx["alt"]), band=alt_band_label(float(ctx["alt"])),
                                   sigma=sigma, roll=roll_w, pitch=pitch_w, answered=False)
                        for k in methods:
                            rec[k] = float("nan")
                        rows.append(rec)
                    else:
                        rows.append(dict(frame_id=fid, coarse=c, alt=float(ctx["alt"]), band=alt_band_label(float(ctx["alt"])),
                                         sigma=sigma, roll=roll_w, pitch=pitch_w, answered=True, **by_row[r_idx]))
    finally:
        m.debug = False

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "geom_refit_frames.csv", index=False)

    sig = df["sigma"].to_numpy()
    ans = df["answered"].to_numpy()
    base_summary = summarize_errors(df["H8_cache"].to_numpy(), sig, ans)
    base_avg = base_summary["avg_pts"]

    overall = {}
    for k in methods:
        overall[k] = summarize_errors(df[k].to_numpy(), sig, ans, base_avg=base_avg)

    sanity_diff = abs(overall["H8_live"]["avg_pts"] - overall["H8_cache"]["avg_pts"])
    by_band = {}
    for b in ALT_LABELS:
        sub = df[df["band"] == b]
        if len(sub) == 0:
            continue
        b_base = summarize_errors(sub["H8_live"].to_numpy(), sub["sigma"].to_numpy(), sub["answered"].to_numpy())["avg_pts"]
        by_band[b] = {
            k: summarize_errors(sub[k].to_numpy(), sub["sigma"].to_numpy(), sub["answered"].to_numpy(), base_avg=b_base)
            for k in ("H8_live", "S4_unw", "S4_lgw", "S4_irls", "A6_unw", "A6_lgw", "R4_magsac")
        }

    hi_roll = df[df["answered"] & (df["roll"].abs() >= 8.0)]
    hi_roll_summary = {}
    if len(hi_roll) > 0:
        hr_base = summarize_errors(hi_roll["H8_live"].to_numpy(), hi_roll["sigma"].to_numpy(), hi_roll["answered"].to_numpy())["avg_pts"]
        hi_roll_summary = {
            k: summarize_errors(hi_roll[k].to_numpy(), hi_roll["sigma"].to_numpy(), hi_roll["answered"].to_numpy(), base_avg=hr_base)
            for k in ("H8_live", "S4_unw", "S4_lgw", "S4_irls", "A6_unw", "A6_lgw", "R4_magsac")
        }

    result = {
        "arm": arm,
        "margin": args.margin,
        "setting": args.setting,
        "thr": args.thr,
        "elapsed_s": round(time.time() - t0, 1),
        "sanity_h8_live_minus_cache_pts": round(sanity_diff, 4),
        "sanity_ok": sanity_diff <= 0.02,
        "overall": overall,
        "by_band": by_band,
        "high_roll_ge8deg": hi_roll_summary,
    }
    atomic_write_json(out_dir / "geom_refit.json", result)
    return result


# ---------------------------------------------------------------------------
# Subcommand 2: refine_crop (Nadir-centred vs Footprint-centred m0.05)
# ---------------------------------------------------------------------------

def run_refine_crop(mods, args, out_dir: Path) -> dict:
    import pandas as pd
    import torch

    A, MS, SC, live, R, FM, geo, vquery, FMG = (
        mods["A"], mods["MS"], mods["SC"], mods["live"], mods["R"], mods["FM"], mods["geo"], mods["vquery"], mods["FMG"]
    )
    arm = _register_arm(mods, args)
    fr = MS.frames("tune", limit=args.limit)
    inner, sets, _ = A.ARMS[arm]
    st = sets[args.setting]
    rst = A.St(ov={**st["ov"], "match_upsample": 1.0}, kw=st["kw"], x=st["x"])
    m = A.get_matcher(inner, st["kw"])
    rov = A.margins([args.refine_margin])[args.refine_margin]
    p = MS.paths()
    rec_render = _RecordingRenderer(R.Renderer(p["processed_dir"], p["sat_dir"], "s4_512"))

    def _refit_accepted(res: dict, rthr: int) -> bool:
        fail = int(res["fail"])
        return fail >= 0 and (fail & ~FM.B_INLIERS) == 0 and int(res["inliers"]) >= rthr and np.isfinite(res["est_lat"])

    rows = []
    t0 = time.time()
    m.debug = True
    try:
        with live.patched(A.arm_patches(m, rst, rov)), torch.inference_mode():
            for ctx, L in fr:
                fid = str(ctx["frame_id"])
                chosen, lat_arr, lon_arr = _chosen_rows_for_frame(mods, ctx, L, arm, args.margin, args.setting, args.thr)
                sigma = float(SC.reference_sigma(float(ctx["alt"]), float(ctx["cam_fx"])))
                glat, glon = float(ctx["lat_gt"]), float(ctx["lon_gt"])
                roll_w = wrap_deg(float(ctx["meta"]["roll"]))

                todo = {c: r for c, r in chosen.items() if r is not None}
                if not todo:
                    for c in MS.COARSES:
                        rows.append(dict(
                            frame_id=fid, coarse=c, alt=float(ctx["alt"]), band=alt_band_label(float(ctx["alt"])),
                            sigma=sigma, roll=roll_w, answered=False, base_err=float("nan"),
                            nadir_inliers=0, nadir_fail=-1, nadir_err=float("nan"), nadir_ms=0.0,
                            fp_inliers=0, fp_fail=-1, fp_err=float("nan"), fp_s4w_err=float("nan"),
                            fp_a6w_err=float("nan"), fp_ms=0.0,
                        ))
                    continue

                q = vquery.prepare(ctx["meta"], ctx["image_path"])
                ce, cn = q["centre_offset_m"]
                g = FMG.match_geometry(q["info"], float(ctx["tile_m"]) / 256.0)

                # Build unique refinement crop centres: both nadir-centred and footprint-centred
                uniq_base = sorted({(float(lat_arr[r]), float(lon_arr[r])) for r in todo.values()})
                req_pts = []
                req_meta = []
                for blat, blon in uniq_base:
                    req_pts.append((blat, blon))
                    req_meta.append(("nadir", blat, blon))
                    flat, flon = footprint_center_latlon(blat, blon, ce, cn, geo)
                    req_pts.append((flat, flon))
                    req_meta.append(("footprint", blat, blon))

                lats = np.array([u[0] for u in req_pts], dtype=np.float64)
                lons = np.array([u[1] for u in req_pts], dtype=np.float64)
                res_list, _, _ = R.process_frame(m, ctx, lats, lons, rec_render, None, 2, [False], None, "single", q)

                by_key = {}
                for (mode, blat, blon), res, crop in zip(req_meta, res_list, rec_render.crops):
                    e_h8 = _dist_m(SC, res["est_lat"], res["est_lon"], glat, glon) if np.isfinite(res["est_lat"]) else float("nan")
                    e_s4w = float("nan")
                    e_a6w = float("nan")
                    dbg = res.get("debug") or {}
                    p0, p1, inl_m = dbg.get("p0"), dbg.get("p1"), dbg.get("inl")
                    keep, sc_raw = dbg.get("keep"), dbg.get("scores")
                    sc_kept = sc_raw[keep] if (sc_raw is not None and keep is not None and len(sc_raw) == len(keep)) else None
                    if p0 is not None and inl_m is not None and int(inl_m.sum()) >= 4 and crop.img is not None:
                        ip0, ip1 = p0[inl_m], p1[inl_m]
                        iw = sc_kept[inl_m] if sc_kept is not None else None
                        hc_c, wc_c = crop.img.shape[:2]
                        e_s4w = _h_to_err(mods, umeyama_4dof(ip0, ip1, iw), g["quav"], g["g_m"], wc_c, hc_c, crop.lat, crop.lon, glat, glon)
                        e_a6w = _h_to_err(mods, affine_6dof(ip0, ip1, iw), g["quav"], g["g_m"], wc_c, hc_c, crop.lat, crop.lon, glat, glon)
                    by_key[(mode, blat, blon)] = dict(
                        inliers=int(res["inliers"]),
                        fail=int(res["fail"]),
                        err=e_h8,
                        s4w_err=e_s4w,
                        a6w_err=e_a6w,
                        ms=float(res.get("t_total_ms", float("nan"))),
                    )

                for c in MS.COARSES:
                    r = chosen[c]
                    if r is None:
                        rows.append(dict(
                            frame_id=fid, coarse=c, alt=float(ctx["alt"]), band=alt_band_label(float(ctx["alt"])),
                            sigma=sigma, roll=roll_w, answered=False, base_err=float("nan"),
                            nadir_inliers=0, nadir_fail=-1, nadir_err=float("nan"), nadir_ms=0.0,
                            fp_inliers=0, fp_fail=-1, fp_err=float("nan"), fp_s4w_err=float("nan"),
                            fp_a6w_err=float("nan"), fp_ms=0.0,
                        ))
                        continue
                    blat, blon = float(lat_arr[r]), float(lon_arr[r])
                    b_err = _dist_m(SC, blat, blon, glat, glon)
                    rn = by_key[("nadir", blat, blon)]
                    rf = by_key[("footprint", blat, blon)]
                    rows.append(dict(
                        frame_id=fid, coarse=c, alt=float(ctx["alt"]), band=alt_band_label(float(ctx["alt"])),
                        sigma=sigma, roll=roll_w, answered=True, base_err=b_err,
                        nadir_inliers=rn["inliers"], nadir_fail=rn["fail"], nadir_err=rn["err"], nadir_ms=rn["ms"],
                        fp_inliers=rf["inliers"], fp_fail=rf["fail"], fp_err=rf["err"],
                        fp_s4w_err=rf["s4w_err"], fp_a6w_err=rf["a6w_err"], fp_ms=rf["ms"],
                    ))
    finally:
        m.debug = False

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "refine_crop_frames.csv", index=False)

    sig = df["sigma"].to_numpy()
    ans = df["answered"].to_numpy()
    base_err = df["base_err"].to_numpy()
    base_sum = summarize_errors(base_err, sig, ans)
    base_avg = base_sum["avg_pts"]

    sweep = {}
    for rthr in (30, 60, 80, 100, 120):
        def _apply(prefix: str, err_col: str) -> tuple[np.ndarray, float]:
            out = base_err.copy()
            replaced = 0
            for i in range(len(df)):
                if not ans[i]:
                    continue
                fail = int(df.iloc[i][f"{prefix}_fail"])
                inl = int(df.iloc[i][f"{prefix}_inliers"])
                e_new = float(df.iloc[i][err_col])
                if fail >= 0 and (fail & ~FM.B_INLIERS) == 0 and inl >= rthr and math.isfinite(e_new):
                    out[i] = e_new
                    replaced += 1
            return out, round(100.0 * replaced / max(int(ans.sum()), 1), 1)

        e_nadir, rep_n = _apply("nadir", "nadir_err")
        e_fp, rep_f = _apply("fp", "fp_err")
        e_fp_s4, _ = _apply("fp", "fp_s4w_err")
        e_fp_a6, _ = _apply("fp", "fp_a6w_err")
        sweep[str(rthr)] = {
            "nadir_m005": {**summarize_errors(e_nadir, sig, ans, base_avg=base_avg), "replaced_pct": rep_n},
            "footprint_m005": {**summarize_errors(e_fp, sig, ans, base_avg=base_avg), "replaced_pct": rep_f},
            "footprint_m005_plus_S4_lgw": {**summarize_errors(e_fp_s4, sig, ans, base_avg=base_avg), "replaced_pct": rep_f},
            "footprint_m005_plus_A6_lgw": {**summarize_errors(e_fp_a6, sig, ans, base_avg=base_avg), "replaced_pct": rep_f},
        }

    med_fp_ms = float(df.loc[df["answered"], "fp_ms"].median()) if ans.any() else float("nan")
    result = {
        "arm": arm,
        "margin": args.margin,
        "refine_margin": args.refine_margin,
        "thr": args.thr,
        "elapsed_s": round(time.time() - t0, 1),
        "median_extra_kratos_ms": round(med_fp_ms, 1),
        "base": base_sum,
        "by_refine_thr": sweep,
    }
    atomic_write_json(out_dir / "refine_crop.json", result)
    return result


# ---------------------------------------------------------------------------
# Subcommand 3: bias_audit (Read-only heading-frame & attitude physics audit)
# ---------------------------------------------------------------------------

def run_bias_audit(mods, args, out_dir: Path) -> dict:
    import pandas as pd

    A, MS, SC, vquery = mods["A"], mods["MS"], mods["SC"], mods["vquery"]
    arm = args.arm
    fr = MS.frames("tune", limit=args.limit)

    rows = []
    for ctx, L in fr:
        fid = str(ctx["frame_id"])
        Z = A.with_threshold(MS.load_npz(A.cache_file("tune", arm, args.margin, args.setting, fid)), args.thr)
        U = len(L["pos"])
        acc = np.zeros(U, dtype=bool)
        inl = np.full(U, -1.0)
        lat = np.full(U, np.nan)
        lon = np.full(U, np.nan)
        sc = np.full(U, np.nan)
        rot = np.full(U, np.nan)
        acc[Z["rows"]], inl[Z["rows"]] = Z["accepted"], Z["inliers"]
        lat[Z["rows"]], lon[Z["rows"]] = Z["est_lat"], Z["est_lon"]
        if "scale" in Z:
            sc[Z["rows"]] = Z["scale"]
        if "rot_deg" in Z:
            rot[Z["rows"]] = Z["rot_deg"]
        sel = SC._select(L, "H_heldout", MS.OBJ_K)
        j = SC.choose(MS.OBJ_RULE, sel, acc, inl, np.isfinite(lat))
        if j is None:
            continue
        r = int(sel[j])
        glat, glon = float(ctx["lat_gt"]), float(ctx["lon_gt"])
        dn = (float(lat[r]) - glat) * 111320.0
        de = (float(lon[r]) - glon) * 111320.0 * math.cos(math.radians(glat))
        yaw = float(ctx["meta"]["yaw"])
        pitch = wrap_deg(float(ctx["meta"]["pitch"]))
        roll = wrap_deg(float(ctx["meta"]["roll"]))
        alt = float(ctx["alt"])
        yr = math.radians(yaw)
        dalong = dn * math.cos(yr) + de * math.sin(yr)
        dcross = -dn * math.sin(yr) + de * math.cos(yr)

        # Euler order check: Rz@Ry@Rx vs Rz@Rx@Ry optical axis ground intersection shift
        y_r, p_r, r_r = np.deg2rad([yaw, pitch, roll])
        cy, sy, cp, sp, cr, sr = np.cos(y_r), np.sin(y_r), np.cos(p_r), np.sin(p_r), np.cos(r_r), np.sin(r_r)
        Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
        R1 = Rz @ Ry @ Rx @ vquery.R_BODY_FROM_CAM
        R2 = Rz @ Rx @ Ry @ vquery.R_BODY_FROM_CAM
        v1, v2 = R1[:, 2], R2[:, 2]
        dg = (v2[:2] * alt / v2[2]) - (v1[:2] * alt / v1[2])
        dg_along = float(dg[0] * cy + dg[1] * sy)
        dg_cross = float(-dg[0] * sy + dg[1] * cy)

        rows.append(dict(
            frame_id=fid, band=alt_band_label(alt), alt=alt, yaw=yaw, pitch=pitch, roll=roll,
            de=de, dn=dn, dalong=dalong, dcross=dcross, err_m=math.hypot(de, dn),
            err_euler_alt_m=math.hypot(dalong - dg_along, dcross - dg_cross),
            scale=float(sc[r]), rot_deg=float(rot[r]),
            ang_along_deg=math.degrees(dalong / alt), ang_cross_deg=math.degrees(dcross / alt),
            alt_tan_roll=alt * math.tan(math.radians(roll)),
            alt_tan_pitch=alt * math.tan(math.radians(pitch)),
        ))

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "bias_audit_frames.csv", index=False)

    # Linear regression of rot_deg vs (1, roll, pitch)
    X_rot = np.column_stack([np.ones(len(df)), df["roll"].to_numpy(), df["pitch"].to_numpy()])
    c_rot, *_ = np.linalg.lstsq(X_rot, df["rot_deg"].to_numpy(), rcond=None)
    pred_rot = X_rot @ c_rot
    r2_rot = float(1.0 - np.sum((df["rot_deg"] - pred_rot) ** 2) / max(np.sum((df["rot_deg"] - df["rot_deg"].mean()) ** 2), 1e-12))

    # Linear regression of angular errors (deg) vs (1, pitch, roll)
    ang_fits = {}
    for col in ("ang_along_deg", "ang_cross_deg"):
        Xa = np.column_stack([np.ones(len(df)), df["pitch"].to_numpy(), df["roll"].to_numpy()])
        ca, *_ = np.linalg.lstsq(Xa, df[col].to_numpy(), rcond=None)
        pa = Xa @ ca
        r2a = float(1.0 - np.sum((df[col] - pa) ** 2) / max(np.sum((df[col] - df[col].mean()) ** 2), 1e-12))
        ang_fits[col] = {"intercept_deg": round(float(ca[0]), 3), "slope_pitch": round(float(ca[1]), 4),
                         "slope_roll": round(float(ca[2]), 4), "r2": round(r2a, 3)}

    by_band = {}
    for b in ALT_LABELS:
        sub = df[df["band"] == b]
        if len(sub) == 0:
            continue
        by_band[b] = {
            "n": int(len(sub)),
            "med_err_m": round(float(sub["err_m"].median()), 2),
            "mean_dalong_m": round(float(sub["dalong"].mean()), 2),
            "mean_dcross_m": round(float(sub["dcross"].mean()), 2),
            "med_scale": round(float(sub["scale"].median()), 4),
            "med_rot_deg": round(float(sub["rot_deg"].median()), 2),
        }

    result = {
        "arm": arm,
        "n_answered_H_heldout": int(len(df)),
        "map_frame_mean_m": {"de": round(float(df["de"].mean()), 2), "dn": round(float(df["dn"].mean()), 2)},
        "heading_frame_mean_m": {"dalong": round(float(df["dalong"].mean()), 2), "dcross": round(float(df["dcross"].mean()), 2)},
        "heading_frame_median_m": {"dalong": round(float(df["dalong"].median()), 2), "dcross": round(float(df["dcross"].median()), 2)},
        "homography_scale": {"mean": round(float(df["scale"].mean()), 4), "median": round(float(df["scale"].median()), 4)},
        "homography_rot_deg": {"mean": round(float(df["rot_deg"].mean()), 3), "median": round(float(df["rot_deg"].median()), 3)},
        "correlations": {
            "corr_dcross_alt_tan_roll": round(float(df["dcross"].corr(df["alt_tan_roll"])), 3),
            "corr_dcross_alt": round(float(df["dcross"].corr(df["alt"])), 3),
            "corr_dalong_alt": round(float(df["dalong"].corr(df["alt"])), 3),
            "corr_rot_roll": round(float(df["rot_deg"].corr(df["roll"])), 3),
        },
        "euler_order_check": {
            "current_RzRyRx_med_err_m": round(float(df["err_m"].median()), 2),
            "alt_RzRxRy_med_err_m": round(float(df["err_euler_alt_m"].median()), 2),
        },
        "rot_vs_roll_pitch_fit": {
            "intercept_deg": round(float(c_rot[0]), 3),
            "slope_roll": round(float(c_rot[1]), 4),
            "slope_pitch": round(float(c_rot[2]), 4),
            "r2": round(r2_rot, 3),
        },
        "angular_error_fits": ang_fits,
        "by_band": by_band,
        "note": "Read-only diagnostic only. Never bake drone-instance boresight constants into submission.",
    }
    atomic_write_json(out_dir / "bias_audit.json", result)
    return result


# ---------------------------------------------------------------------------
# Subcommand 4: epipolar_gate (Raw DISK "depth" vs "epipolar" true-tile gate)
# ---------------------------------------------------------------------------

class _RawKorniaDiskExtractor:
    """Standalone raw Kornia DISK wrapper (supports weights='depth' or 'epipolar') without touching train.py/feats.py."""

    def __init__(self, weights_name: str, max_kp: int = 2048, device: str = "cuda"):
        import kornia.feature as KF
        import torch

        self.weights_name = weights_name
        self.max_kp = int(max_kp)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.disk = KF.DISK.from_pretrained(weights_name).to(self.device).eval()

    def kpdesc(self, img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import torch
        import torch.nn.functional as F

        arr = np.asarray(img, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        h, w = arr.shape[:2]
        x = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(0).to(self.device)
        ph = (16 - h % 16) % 16
        pw = (16 - w % 16) % 16
        xp = F.pad(x, (0, pw, 0, ph), mode="constant", value=0.0) if (ph or pw) else x
        with torch.inference_mode():
            feats = self.disk(xp, n=self.max_kp, window_size=5, score_threshold=0.0, pad_if_not_divisible=False)[0]
            kp = feats.keypoints.detach().cpu().numpy().astype(np.float64)
            desc = feats.descriptors.detach().cpu().numpy().astype(np.float64)
        # Drop any keypoints landing in padded region or outside eroded valid mask (same 3 px margin as FreLG)
        in_img = (kp[:, 0] >= 0) & (kp[:, 0] < w) & (kp[:, 1] >= 0) & (kp[:, 1] < h)
        kp, desc = kp[in_img], desc[in_img]
        if len(kp) > 0:
            from fine_match_candidates import geometry as FMG
            keep = FMG.valid_points(kp, mask, 3)
            kp, desc = kp[keep], desc[keep]
        # Ensure L2-normalised descriptors
        if len(desc) > 0:
            norms = np.linalg.norm(desc, axis=1, keepdims=True)
            desc = desc / np.maximum(norms, 1e-12)
        return kp, desc


def run_epipolar_gate(mods, args, out_dir: Path) -> dict:
    import pandas as pd

    A, MS, R, live, geo, vquery, FMG = (
        mods["A"], mods["MS"], mods["R"], mods["live"], mods["geo"], mods["vquery"], mods["FMG"]
    )
    fr = MS.frames("tune", limit=args.limit)
    ov = A.margins([args.margin])[args.margin]
    p = MS.paths()
    render = R.Renderer(p["processed_dir"], p["sat_dir"], "s0")
    render.begin_ms = 0.0  # mandatory when calling s0 renderer outside process_frame

    # Prepare paired true-tile crops once (exact same 175 frames as exp.gate)
    paired = []
    ov_full = {**ov, "match_upsample": 1.0}
    with live.patched(live.override_patches(None, ov_full)):
        for ctx, L in fr:
            tr = A.truth_row(L, MS.matched_rows(L))
            if tr is None:
                continue
            q = vquery.prepare(ctx["meta"], ctx["image_path"])
            g = FMG.match_geometry(q["info"], float(ctx["tile_m"]) / 256.0)
            qimg, qmask = FMG.resize_query(q["image"], q["valid"], g["rw"], g["rh"])
            tl, tn = geo.local_to_latlon(float(L["pos"][tr, 0]), float(L["pos"][tr, 1]), ctx["lat_sc"], ctx["lon_sc"])
            crop = render(tl, tn, {"gsd": g["g_m"], "w": g["wc"], "h": g["hc"]})
            if crop.img is None:
                continue
            gt = A.gt_shift(ctx["lat_gt"], ctx["lon_gt"], crop.lat, crop.lon, g["g_m"], crop.img.shape[1], crop.img.shape[0], g["quav"])
            paired.append((ctx, qimg, qmask, crop, gt, g["quav"]))

    t0 = time.time()
    all_rows = []
    empty_pts = np.zeros((0, 2), dtype=np.float64)
    empty_inl = np.zeros(0, dtype=bool)
    for w_name in ("depth", "epipolar"):
        ext = _RawKorniaDiskExtractor(w_name, max_kp=2048)
        for ctx, qimg, qmask, crop, gt, quav in paired:
            kp0, d0 = ext.kpdesc(qimg, qmask)
            kp1, d1 = ext.kpdesc(crop.img, crop.mask)
            fm = A.funnel_metrics(kp0, d0, kp1, d1, gt, crop.mask, empty_pts, empty_pts, empty_inl, None, quav)
            all_rows.append(dict(
                weights=w_name,
                frame_id=str(ctx["frame_id"]),
                alt=float(ctx["alt"]),
                band=alt_band_label(float(ctx["alt"])),
                n_kp0=fm["n_kp0"],
                n_kp1=fm["n_kp1"],
                n_kp0_vis=fm["n_kp0_vis"],
                rep3=fm["rep3"],
                rep6=fm["rep6"],
                rep6_chance=fm["rep6_chance"],
                nnprec3=fm["nnprec3"],
                nnprec6=fm["nnprec6"],
                n_mnn=fm["n_mnn"],
                mnn_gt12=fm["mnn_gt12"],
                mnn_gt6=fm["mnn_gt6"],
            ))
        del ext

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "epipolar_gate_frames.csv", index=False)

    def _agg(sub: pd.DataFrame) -> dict:
        n = len(sub)
        if n == 0:
            return {}
        nz = int((sub["mnn_gt12"] > 0).sum())
        ge10 = int((sub["mnn_gt12"] >= 10).sum())
        return {
            "n_frames": n,
            "med_n_kp0": round(float(sub["n_kp0"].median()), 1),
            "med_n_kp1": round(float(sub["n_kp1"].median()), 1),
            "med_rep3": round(float(sub["rep3"].median()), 4),
            "med_rep6": round(float(sub["rep6"].median()), 4),
            "med_rep6_excess": round(float((sub["rep6"] - sub["rep6_chance"]).median()), 4),
            "med_nnprec3": round(float(sub["nnprec3"].median()), 4),
            "med_nnprec6": round(float(sub["nnprec6"].median()), 4),
            "med_mnn_gt12": round(float(sub["mnn_gt12"].median()), 1),
            "nonzero_mnn_gt12_cnt": nz,
            "nonzero_mnn_gt12_pct": round(100.0 * nz / n, 1),
            "ge10_mnn_gt12_pct": round(100.0 * ge10 / n, 1),
        }

    overall = {w: _agg(df[df["weights"] == w]) for w in ("depth", "epipolar")}
    by_band = {}
    for b in ALT_LABELS:
        by_band[b] = {w: _agg(df[(df["weights"] == w) & (df["band"] == b)]) for w in ("depth", "epipolar")}

    result = {
        "n_paired_frames": len(paired),
        "margin": args.margin,
        "elapsed_s": round(time.time() - t0, 1),
        "overall": overall,
        "by_band": by_band,
    }
    atomic_write_json(out_dir / "epipolar_gate.json", result)
    return result


# ---------------------------------------------------------------------------
# Clean Markdown report builder
# ---------------------------------------------------------------------------

def render_markdown_summary(results: dict) -> str:
    lines = ["# Precision, Geometry & DISK Epipolar Diagnostic Results (Tune Split, `[-20, +10]` Scale)\n"]

    if "geom_refit" in results:
        gr = results["geom_refit"]
        lines.append("## 1. Geometric Refit (`geom_refit` — Zero-Label, `< 2 ms/cand` on Orin NX)\n")
        lines.append(
            f"- Arm: `{gr['arm']}` (`{gr['margin']}`, `s{gr['setting']}`, `t={gr['thr']}`), "
            f"elapsed `{gr['elapsed_s']}s`, sanity `|H8_live - H8_cache| = {gr['sanity_h8_live_minus_cache_pts']:.4f}` pts (`ok={gr['sanity_ok']}`).\n"
        )
        lines.append("| Method | Avg Pts `[-20,+10]` | Δ vs Base | Δ vs `SP+LG` Prod (`2.953`) | Δ vs `SP+LG` Tuned (`5.050`) | `≤1σ (+10)` | `≤2σ (≥+6)` | Wrong % | Med Err (m) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k, v in gr["overall"].items():
            lines.append(
                f"| `{k}` | **{v['avg_pts']:.3f}** | `{v['delta_vs_base']:+.3f}` | `{v['delta_vs_splg_prod']:+.3f}` | "
                f"`{v['delta_vs_splg_tuned']:+.3f}` | {v['le1s_pct']:.1f}% | {v['le2s_pct']:.1f}% | {v['wrong_pct']:.2f}% | {v['med_err_m']:.2f} |"
            )
        lines.append("\n**High-Roll Subset (`|roll| ≥ 8°`, answered runs):**\n")
        lines.append("| Method | Avg Pts | Δ vs `H8_live` | `≤1σ (+10)` | Med Err (m) | Mean Err (m) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for k, v in gr.get("high_roll_ge8deg", {}).items():
            lines.append(f"| `{k}` | {v['avg_pts']:.3f} | `{v['delta_vs_base']:+.3f}` | {v['le1s_pct']:.1f}% | {v['med_err_m']:.2f} | {v['mean_err_m']:.2f} |")
        lines.append("")

    if "refine_crop" in results:
        rc = results["refine_crop"]
        lines.append(f"## 2. Tight-Crop Refinement (`refine_crop` — `{rc['refine_margin']}`, Drone GSD, `+1` Cand on Answered Frames)\n")
        lines.append(f"- Base `{rc['arm']}`: **`{rc['base']['avg_pts']:.3f}`** pts (`≤1σ = {rc['base']['le1s_pct']:.1f}%`, med err `{rc['base']['med_err_m']:.2f} m`). Median extra Kratos time: `{rc['median_extra_kratos_ms']:.1f} ms/frame`.\n")
        lines.append("| Refine Thr | Variant | Avg Pts `[-20,+10]` | Δ vs Base | Δ vs `SP+LG` Prod | `≤1σ (+10)` | Wrong % | Replaced % | Med Err (m) |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for rthr, variants in rc["by_refine_thr"].items():
            for vname, v in variants.items():
                lines.append(
                    f"| `{rthr}` | `{vname}` | **{v['avg_pts']:.3f}** | `{v['delta_vs_base']:+.3f}` | "
                    f"`{v['delta_vs_splg_prod']:+.3f}` | {v['le1s_pct']:.1f}% | {v['wrong_pct']:.2f}% | {v['replaced_pct']:.1f}% | {v['med_err_m']:.2f} |"
                )
        lines.append("")

    if "bias_audit" in results:
        ba = results["bias_audit"]
        lines.append("## 3. Read-Only Heading-Frame & Physics Audit (`bias_audit` — Diagnostic Only)\n")
        lines.append(
            f"- Answered (`H_heldout`): `{ba['n_answered_H_heldout']}` | Map mean `(dE, dN) = ({ba['map_frame_mean_m']['de']:+.2f}, {ba['map_frame_mean_m']['dn']:+.2f}) m` "
            f"| Heading mean `(dAlong, dCross) = ({ba['heading_frame_mean_m']['dalong']:+.2f}, {ba['heading_frame_mean_m']['dcross']:+.2f}) m`\n"
        )
        lines.append(
            f"- Homography scale med `{ba['homography_scale']['median']:.4f}`, rot med `{ba['homography_rot_deg']['median']:+.2f}°` | "
            f"`corr(dCross, alt*tan(roll)) = {ba['correlations']['corr_dcross_alt_tan_roll']:+.3f}`, `corr(rot, roll) = {ba['correlations']['corr_rot_roll']:+.3f}`\n"
        )
        lines.append(
            f"- Euler order check: `Rz@Ry@Rx` med err `{ba['euler_order_check']['current_RzRyRx_med_err_m']:.2f} m` vs "
            f"`Rz@Rx@Ry` `{ba['euler_order_check']['alt_RzRxRy_med_err_m']:.2f} m`.\n"
        )

    if "epipolar_gate" in results:
        eg = results["epipolar_gate"]
        lines.append(f"## 4. DISK `depth` vs `epipolar` Matcher-Independent True-Tile Gate (`epipolar_gate`, `{eg['n_paired_frames']}` Paired Frames)\n")
        lines.append("| Band | Weights | `n` | Med `rep6` | `rep6` Excess | Med `nnprec6` | Med `mnn_gt12` | **`mnn_gt12 > 0` Frames** | `mnn_gt12 ≥ 10` % |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for w in ("depth", "epipolar"):
            v = eg["overall"][w]
            lines.append(
                f"| **ALL** | `{w}` | {v['n_frames']} | {v['med_rep6']:.4f} | {v['med_rep6_excess']:+.4f} | "
                f"{v['med_nnprec6']:.4f} | {v['med_mnn_gt12']:.1f} | **{v['nonzero_mnn_gt12_cnt']}/{v['n_frames']} ({v['nonzero_mnn_gt12_pct']:.1f}%)** | {v['ge10_mnn_gt12_pct']:.1f}% |"
            )
        for b in ALT_LABELS:
            for w in ("depth", "epipolar"):
                v = eg["by_band"][b].get(w)
                if not v:
                    continue
                lines.append(
                    f"| `{b}` | `{w}` | {v['n_frames']} | {v['med_rep6']:.4f} | {v['med_rep6_excess']:+.4f} | "
                    f"{v['med_nnprec6']:.4f} | {v['med_mnn_gt12']:.1f} | **{v['nonzero_mnn_gt12_cnt']}/{v['n_frames']} ({v['nonzero_mnn_gt12_pct']:.1f}%)** | {v['ge10_mnn_gt12_pct']:.1f}% |"
                )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Precision, Geometry & DISK Epipolar Diagnostic Experiment (tune-only)")
    p.add_argument("mode", choices=("geom_refit", "refine_crop", "bias_audit", "epipolar_gate", "all"))
    p.add_argument("--split", default="tune", help="Strictly 'tune' (test split is blocked).")
    p.add_argument("--arm", default="MS_lg_disk_pilot_p67_p100")
    p.add_argument("--ext", default="fine_retrieval_exp/runs/desc_disk_adapter/ckpt_p67.pt")
    p.add_argument("--lg", default="fine_retrieval_exp/runs/lg_disk_pilot_p67/ckpt_p100.pt")
    p.add_argument("--subpixel", action="store_true")
    p.add_argument("--margin", default="m0.10")
    p.add_argument("--refine-margin", default="m0.05")
    p.add_argument("--setting", type=int, default=0)
    p.add_argument("--thr", type=int, default=120)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--tag", default="control_v1_p100")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    enforce_tune_only(args.split)
    mods = _load_repo_modules()
    out_dir = mods["v2_dir"] / "results" / "precision_exp" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    modes = ("geom_refit", "refine_crop", "bias_audit", "epipolar_gate") if args.mode == "all" else (args.mode,)
    dispatch = {
        "geom_refit": run_geom_refit,
        "refine_crop": run_refine_crop,
        "bias_audit": run_bias_audit,
        "epipolar_gate": run_epipolar_gate,
    }
    for m_name in modes:
        print(f"\n>>> Running {m_name} (tag={args.tag}, arm={args.arm}, thr={args.thr}) ...", flush=True)
        results[m_name] = dispatch[m_name](mods, args, out_dir)

    md = render_markdown_summary(results)
    atomic_write_text(out_dir / "SUMMARY.md", md)
    atomic_write_json(out_dir / "ALL_RESULTS.json", results)
    print("\n" + md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
