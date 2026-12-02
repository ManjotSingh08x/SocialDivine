#!/usr/bin/env python3
"""T7 Pipeline: Freeze strictly from tune (180 frames) and run single-shot held-out test-320.

T7 builds cleanly over T6 (T3 + 6-DoF PnP + Copernicus GLO-30 DEM) with ONLY the
components that passed strict tune-only anti-overfitting & 5-fold CV gates:
  - B2 (PROMOTED): Self-supervised camera-to-IMU boresight (+0.575 deg pitch, -0.270 deg roll;
                   calibrated strictly on tune with zero GT) + Free-Z 6-DoF MAP-PnP + Copernicus DEM
                   (inv_sigma_tilt_px_per_rad = 1500.0; broad 5-fold OOF plateau 716..2500).
  - B4 (PROMOTED): Ratio-gated B_INSIDE post-check (top1 / top2 >= 2.0, 0 ms CPU).
  - B3 (PROMOTED): Zero-RAM Stage-2b flat-field radial vignetting removal + CLAHE + 1.5x epipolar
                   DISK+LG fallback on top-4 coarse candidates ONLY when Stage 1 + Stage 2 miss
                   (t = 60, k <= 4, 0 MB extra unified RAM, +1.60 s worst-case -> 9.20 s << 24.0 s).
  - B1 (REJECTED on tune): Expanding k1 to 24/32 failed tune safety/efficiency gates.

Subcommands:
  1. extract-b3 --split {tune,test}   (Kratos GPU, ~25s tune / ~45s test; caches B3 misses + inliers)
  2. freeze-t7                        (CPU, strictly tune -> frozen/t7_test320_manifest.json + SHA-256)
  3. eval-t7-frozen --manifest ... --allow-test  (CPU, single-shot held-out test-320)
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
INTEGRATION_DIR = THIS_DIR.parent
if str(INTEGRATION_DIR) not in sys.path:
    sys.path.insert(0, str(INTEGRATION_DIR))

from common import (  # noqa: E402
    ALT_BANDS,
    MergedCascadeConfig,
    _load_mods,
    clopper_pearson_upper95,
    compute_manifest_sha256,
    decide_merged,
    load_split_caches,
    paired_bootstrap_frame_diff,
    project_union_cache,
    register_mp_disk,
    slice_projected,
)
from pnp_pose import (  # noqa: E402
    DemSampler,
    R_BODY_FROM_CAM,
    body_to_ned,
    crop_px_to_local_ned,
    northup_match_to_undistorted_uv,
    solve_boresight_map_pnp,
    solve_pnp_pose,
)

RESULTS_DIR = INTEGRATION_DIR / "results"


def _wrap_deg(a: float) -> float:
    return ((a + 180.0) % 360.0) - 180.0


def _geodesic_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * R * math.asin(min(1.0, math.sqrt(a)))


def _score_pts(err_m: float, sigma_m: float) -> float:
    if not math.isfinite(err_m):
        return 0.0
    if err_m <= sigma_m:
        return 10.0
    if err_m <= 2.0 * sigma_m:
        return 6.0
    if err_m <= 4.0 * sigma_m:
        return 3.0
    if err_m <= 8.0 * sigma_m:
        return 0.0
    return -20.0


def _prepare_flatfield_clahe(vquery: Any, meta: Dict[str, Any], img_path: str, sigma_x: float = 31.0, clip_limit: float = 2.5) -> Dict[str, Any]:
    """Remove smooth radial thermal lens vignetting via Gaussian flat-field subtraction + CLAHE."""
    raw = vquery.read_frame(img_path)
    h, w = raw.shape
    K = np.array([
        [vquery.fnum(meta, "cam_fx"), 0.0, vquery.fnum(meta, "cam_cx")],
        [0.0, vquery.fnum(meta, "cam_fy"), vquery.fnum(meta, "cam_cy")],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    dist = np.array([vquery.fnum(meta, k) for k in ("cam_k1", "cam_k2", "cam_p1", "cam_p2", "cam_k3")], dtype=np.float64)
    mx, my, valid = vquery._undistort_maps(tuple(K.ravel()), tuple(dist), w, h)
    und = cv2.remap(raw, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    fill = np.where(valid, und, float(np.median(und[valid])))
    bg = cv2.GaussianBlur(fill.astype(np.float32), (0, 0), sigmaX=float(sigma_x))
    hp = und - bg
    lo, hi = np.percentile(hp[valid], (2.0, 98.0))
    norm = np.zeros_like(und, dtype=np.float32)
    if hi > lo:
        u8 = np.clip((hp - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8)).apply(u8)
        norm[valid] = clahe[valid].astype(np.float32) / 255.0
    R_m = vquery.body_to_ned(vquery.fnum(meta, "yaw"), vquery.fnum(meta, "pitch"), vquery.fnum(meta, "roll")) @ vquery.R_BODY_FROM_CAM
    img, mask, info = vquery.north_up(norm, valid, K, R_m, vquery.fnum(meta, "alt"))
    return {"image": img, "valid": mask, "info": info}


def extract_b3_and_b4(split: str = "tune") -> Path:
    """On Kratos GPU: record B4 B_INSIDE ratios + run B3 flat-field+CLAHE 1.5x on top-4 of misses only."""
    import torch
    from cre.vendor import geo as vgeo, query as vquery
    import live
    import run as R

    mods = _load_mods()
    A, MS, SC, FM = mods["A"], mods["MS"], mods["SC"], mods["FM"]

    split_dir = "test320" if split == "test" else "tune"
    res_json = json.loads((RESULTS_DIR / split_dir / f"{'test320' if split == 'test' else 'tune'}_results.json").read_text(encoding="utf-8"))
    if split == "test":
        mp = Path(res_json["manifest_path"])
        if not mp.is_absolute() and not mp.exists():
            mp = INTEGRATION_DIR / mp
        sel = json.loads(mp.read_text(encoding="utf-8"))
    else:
        sel = res_json["selected_configs"]

    t1_s, t2b_s, t3_s = sel["T1"], sel["T2b"], sel["T3"]
    margin = str(t1_s.get("margin", "m0.10"))
    register_mp_disk(mods, t1_s["arm"], t1_s["ckpt"], disk_weights="epipolar", upsample=1.0, adaptive=False, fp16=True, subpixel=False)
    register_mp_disk(mods, t3_s["arm"], t3_s.get("ckpt", t1_s["ckpt"]), disk_weights="epipolar", upsample=1.5, adaptive=False, fp16=True, subpixel=False)
    z1 = load_split_caches(mods, split, t1_s["arm"], margin)
    z2 = load_split_caches(mods, split, t3_s["arm"], margin)

    cfg_t3 = MergedCascadeConfig(
        stage1_k=int(t1_s["stage1_k"]), stage1_thr=int(t1_s["stage1_thr"]),
        s1_b_inside_enabled=bool(t2b_s.get("enabled", True) and t2b_s.get("s1_b_inside_enabled", True)),
        s1_b_inside_thr=int(t2b_s.get("s1_b_inside_thr", 80)),
        stage2_enabled=True, stage2_k=int(t3_s["stage2_k"]), stage2_thr=int(t3_s["stage2_thr"]),
        stage2_rank_mode=str(t3_s.get("stage2_rank_mode", "coarse_top4")),
    )
    cfg_nobi = MergedCascadeConfig(
        stage1_k=int(t1_s["stage1_k"]), stage1_thr=int(t1_s["stage1_thr"]),
        s1_b_inside_enabled=False,
        stage2_enabled=True, stage2_k=int(t3_s["stage2_k"]), stage2_thr=int(t3_s["stage2_thr"]),
        stage2_rank_mode=str(t3_s.get("stage2_rank_mode", "coarse_top4")),
    )

    inner2, sets2, _ = A.ARMS[t3_s["arm"]]
    st2 = sets2[0]
    m2 = A.get_matcher(inner2, st2["kw"])
    ov_m10 = A.margins([margin])[margin]
    paths = MS.paths()
    render = R.Renderer(paths["processed_dir"], paths["sat_dir"], "s4_512")

    frames = list(MS.frames(split))
    q_cache: Dict[str, Dict[str, Any]] = {}
    row_cache: Dict[Tuple[str, int], Dict[str, Any]] = {}
    b4_ratios: Dict[Tuple[str, str], Dict[str, Any]] = {}
    b3_runs: Dict[Tuple[str, str], Dict[str, Any]] = {}
    t0 = time.time()

    for ctx, L in frames:
        fid = str(ctx["frame_id"])
        n_u = len(L["pos"])
        proj1 = project_union_cache(z1[fid], n_u)
        tr = json.loads(str(z1[fid]["funnel"])).get("truth") if z1[fid].get("funnel") is not None else None
        trow = int(tr["row"]) if (tr and "row" in tr) else -1

        for c_idx, c in enumerate(MS.COARSES):
            cid = f"list_{c_idx}"
            sel16 = SC._select(L, c, 16)
            sel4 = SC._select(L, c, 4)
            dec = decide_merged(z1[fid], z2[fid], None, n_u, sel16, sel4, sel4, cfg_t3)

            # B4 check: record B_INSIDE top1/top2 ratio (and whether rejecting B_INSIDE falls through to miss or S2)
            need_b3 = not dec.answered
            if dec.answered and dec.stage == "stage1_b_inside":
                inls = slice_projected(proj1, sel16)["inliers"]
                others = np.delete(inls, dec.cand_index)
                sec = int(others.max()) if len(others) else 0
                ratio = float(dec.inliers) / float(max(1, sec))
                dec_alt = decide_merged(z1[fid], z2[fid], None, n_u, sel16, sel4, sel4, cfg_nobi)
                b4_ratios[(fid, cid)] = {
                    "inliers": int(dec.inliers),
                    "second_best": sec,
                    "ratio": ratio,
                    "alt_answered": bool(dec_alt.answered),
                    "alt_stage": dec_alt.stage,
                    "alt_lat": float(dec_alt.est_lat) if dec_alt.answered else float("nan"),
                    "alt_lon": float(dec_alt.est_lon) if dec_alt.answered else float("nan"),
                }
                if ratio < 2.0 and not dec_alt.answered:
                    need_b3 = True

            if need_b3:
                if fid not in q_cache:
                    q_cache[fid] = _prepare_flatfield_clahe(vquery, ctx["meta"], ctx["image_path"])
                q = q_cache[fid]
                sel4_list = sel4.tolist()
                todo_rows = [r for r in sel4_list if (fid, r) not in row_cache]
                if todo_rows:
                    lats, lons = [], []
                    for r in todo_rows:
                        la, lo = vgeo.local_to_latlon(float(L["pos"][r, 0]), float(L["pos"][r, 1]), ctx["lat_sc"], ctx["lon_sc"])
                        lats.append(float(la))
                        lons.append(float(lo))
                    prev_dbg = bool(getattr(m2, "debug", False))
                    m2.debug = True
                    try:
                        with live.patched(A.arm_patches(m2, st2, ov_m10)), torch.inference_mode():
                            out_list, _, _ = R.process_frame(
                                m2, ctx, np.array(lats), np.array(lons), render, None, 0, [False], None, "single", q
                            )
                        geo_d = dict(m2.geo)
                        for r, la, lo, o in zip(todo_rows, lats, lons, out_list):
                            dbg = o.get("debug") or {}
                            p0 = np.asarray(dbg.get("p0", np.zeros((0, 2))), dtype=np.float32)
                            p1 = np.asarray(dbg.get("p1", np.zeros((0, 2))), dtype=np.float32)
                            inl = np.asarray(dbg.get("inl", np.zeros(0, dtype=bool)), dtype=bool)
                            row_cache[(fid, r)] = {
                                "union_row": int(r),
                                "inliers": int(o["inliers"]),
                                "fail": int(o["fail"]),
                                "est_lat": float(o["est_lat"]),
                                "est_lon": float(o["est_lon"]),
                                "crop_lat": float(la),
                                "crop_lon": float(lo),
                                "g_m": float(geo_d["g_m"]),
                                "wc": int(geo_d["wc"]),
                                "hc": int(geo_d["hc"]),
                                "rw": int(geo_d["rw"]),
                                "rh": int(geo_d["rh"]),
                                "query_info": dict(q["info"]),
                                "p0_inl": p0[inl].astype(np.float32) if len(inl) == len(p0) else np.zeros((0, 2), np.float32),
                                "p1_inl": p1[inl].astype(np.float32) if len(inl) == len(p1) else np.zeros((0, 2), np.float32),
                            }
                    finally:
                        m2.debug = prev_dbg

                b3_runs[(fid, cid)] = {
                    "sel4": sel4_list,
                    "truth_row": trow,
                    "no_gt_in_top4": bool(trow not in sel4_list),
                    "cands": [row_cache[(fid, r)] for r in sel4_list],
                }

    out_path = RESULTS_DIR / split_dir / f"t7_b3_b4_cache_{split_dir}.pkl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(
            {"split": split_dir, "b4_ratios": b4_ratios, "b3_runs": b3_runs},
            f, protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(f"[SAVED] {out_path} ({len(b3_runs)} B3 runs, {len(b4_ratios)} B4 B_INSIDE runs, {len(row_cache)} crops in {time.time() - t0:.1f}s)", flush=True)
    return out_path


def _eval_t7_on_split(
    split_dir: str,
    dem: DemSampler,
    bp_deg: float,
    br_deg: float,
    inv_st: float,
    b4_min_ratio: float,
    b3_enabled: bool,
    b3_thr: int,
    fold_bs_override: Optional[Dict[int, Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    """Run T7_pose (B2+B4) or full T7 (B2+B4+B3) cleanly on a split from cached correspondences."""
    t3_blob = pickle.loads((RESULTS_DIR / split_dir / f"pnp_corrs_t3_{split_dir}.pkl").read_bytes())
    b34_blob = pickle.loads((RESULTS_DIR / split_dir / f"t7_b3_b4_cache_{split_dir}.pkl").read_bytes())
    records = t3_blob["records"]
    b4_ratios = b34_blob["b4_ratios"]
    b3_runs = b34_blob["b3_runs"]

    fids = sorted({r["frame_id"] for r in records})
    fid_to_fold = {f: i % 5 for i, f in enumerate(fids)}

    pts_list, errs_ans = [], []
    le1s = le2s = wrongs = b3_rescues = b4_blocked = b3_dist_n = b3_dist_wr = 0
    band_pts: Dict[str, List[float]] = {b: [] for b in ALT_BANDS}
    tilt_pts: Dict[str, List[float]] = {"0-5": [], "5-10": [], ">10": []}
    pf: Dict[str, List[float]] = {f: [] for f in fids}
    per_run = []
    t0 = time.time()

    for r in records:
        fid, cid = r["frame_id"], r["coarse_id"]
        tb = "0-5" if r["tilt_deg"] <= 5.0 else ("5-10" if r["tilt_deg"] <= 10.0 else ">10")
        bp, br = fold_bs_override[fid_to_fold[fid]] if fold_bs_override is not None else (bp_deg, br_deg)

        answered = bool(r["answered"])
        stage = str(r["stage"])
        corrs = r["corrs"]
        homog_lat, homog_lon = float(r["homog_lat"]), float(r["homog_lon"])

        # B4: Ratio-gated B_INSIDE safety check
        if answered and stage == "stage1_b_inside" and b4_min_ratio > 0.0:
            info_b4 = b4_ratios.get((fid, cid))
            if info_b4 is not None and info_b4["ratio"] < b4_min_ratio:
                b4_blocked += 1
                answered = False
                stage = "rejected"
                corrs = None
                homog_lat, homog_lon = float("nan"), float("nan")

        # B3: Zero-RAM flat-field + CLAHE 1.5x fallback (k <= 4) on misses ONLY
        if not answered and b3_enabled:
            b3_rec = b3_runs.get((fid, cid))
            if b3_rec is not None:
                if b3_rec["no_gt_in_top4"]:
                    b3_dist_n += 1
                for cand in b3_rec["cands"]:
                    fv = int(cand["fail"])
                    other = (fv & ~1) if fv >= 0 else 1
                    if other == 0 and int(cand["inliers"]) >= b3_thr and math.isfinite(cand["est_lat"]):
                        answered = True
                        stage = "stage2b_ff_clahe_up15"
                        corrs = cand
                        homog_lat, homog_lon = float(cand["est_lat"]), float(cand["est_lon"])
                        b3_rescues += 1
                        break

        # B2: Self-supervised Boresight + Free-Z 6-DoF MAP-PnP + Copernicus GLO-30 DEM
        used_pnp = False
        reproj_px = float("nan")
        rot_diff = float("nan")
        if not answered:
            err_m, pts = float("nan"), 0.0
        else:
            if corrs is not None and len(corrs["p0_inl"]) >= 15:
                R_c2n = body_to_ned(r["yaw_deg"], r["pitch_deg"], r["roll_deg"]) @ R_BODY_FROM_CAM
                uv = northup_match_to_undistorted_uv(
                    corrs["p0_inl"], corrs["query_info"], corrs["rw"], corrs["rh"], r["K"], R_c2n, r["alt_m"]
                )
                obj_ned, z_ref = crop_px_to_local_ned(
                    corrs["p1_inl"], corrs["g_m"], corrs["wc"], corrs["hc"], corrs["crop_lat"], corrs["crop_lon"], dem=dem
                )
                pres = solve_boresight_map_pnp(
                    obj_ned, uv, r["K"], corrs["crop_lat"], corrs["crop_lon"], z_ref,
                    homog_lat=homog_lat, homog_lon=homog_lon,
                    yaw_imu_deg=r["yaw_deg"], pitch_imu_deg=r["pitch_deg"], roll_imu_deg=r["roll_deg"],
                    alt_agl_meta_m=r["alt_m"], takeoff_dem_m=r["takeoff_dem_m"],
                    boresight_pitch_deg=bp, boresight_roll_deg=br,
                    inv_sigma_tilt_px_per_rad=inv_st,
                )
                used_pnp = bool(pres.used_pnp)
                reproj_px = pres.reproj_med_px
                rot_diff = pres.rot_diff_deg
                est_lat, est_lon = pres.est_lat, pres.est_lon
            else:
                est_lat, est_lon = homog_lat, homog_lon

            err_m = _geodesic_m(est_lat, est_lon, r["lat_gt"], r["lon_gt"])
            pts = _score_pts(err_m, r["sigma_m"])
            errs_ans.append(err_m)
            if err_m <= r["sigma_m"]:
                le1s += 1
            if err_m <= 2.0 * r["sigma_m"]:
                le2s += 1
            if err_m > 8.0 * r["sigma_m"]:
                wrongs += 1
                if stage == "stage2b_ff_clahe_up15" and b3_runs.get((fid, cid), {}).get("no_gt_in_top4"):
                    b3_dist_wr += 1

        pts_list.append(pts)
        pf[fid].append(pts)
        band_pts[r["band"]].append(pts)
        tilt_pts[tb].append(pts)
        per_run.append({
            "frame_id": fid, "coarse_id": cid, "alt_m": r["alt_m"], "band": r["band"],
            "tilt_deg": r["tilt_deg"], "sigma_m": r["sigma_m"], "answered": answered,
            "stage": stage, "used_pnp": used_pnp, "reproj_med_px": reproj_px,
            "rot_diff_deg": rot_diff, "err_m": err_m, "pts": pts,
            "wrong_gt8s": bool(answered and err_m > 8.0 * r["sigma_m"]),
        })

    n_all = len(records)
    n_ans = len(errs_ans)
    vec = np.array([float(np.mean(pf[f])) for f in fids], dtype=np.float64)
    return {
        "avg_pts": round(float(np.mean(pts_list)), 3),
        "ans_pct": round(100.0 * n_ans / n_all, 2),
        "le1s_pct": round(100.0 * le1s / n_all, 2),
        "le2s_pct": round(100.0 * le2s / n_all, 2),
        "wrong_cnt": wrongs,
        "wrong_pct": round(100.0 * wrongs / n_all, 2),
        "med_err_m": round(float(np.median(errs_ans)), 2) if errs_ans else float("nan"),
        "b3_rescues": b3_rescues,
        "b4_blocked": b4_blocked,
        "b3_dist_wrong": b3_dist_wr,
        "b3_dist_n": b3_dist_n,
        "b3_dist_ub95_pct": round(100.0 * clopper_pearson_upper95(b3_dist_wr, max(1, b3_dist_n)), 1) if b3_dist_n > 0 else float("nan"),
        "pts_lt300": round(float(np.mean(band_pts["<300"])), 2),
        "pts_300_800": round(float(np.mean(band_pts["300-800"])), 2),
        "pts_800_1200": round(float(np.mean(band_pts["800-1200"])), 2),
        "pts_ge1200": round(float(np.mean(band_pts[">=1200"])), 2),
        "tilt_0_5": round(float(np.mean(tilt_pts["0-5"])), 2),
        "tilt_5_10": round(float(np.mean(tilt_pts["5-10"])), 2),
        "tilt_gt10": round(float(np.mean(tilt_pts[">10"])), 2),
        "cpu_ms_per_run": round(1000.0 * (time.time() - t0) / max(1, n_ans), 2),
        "frame_vec": vec,
        "per_run": per_run,
    }


def freeze_t7_manifest(dem_path: str, out_path: Path) -> Path:
    """Strictly on tune (180 frames): calibrate self-supervised boresight, validate 5-fold OOF, freeze T7."""
    dem = DemSampler(dem_path, bbox=(71.38, 27.00, 71.56, 27.22))
    t3_blob = pickle.loads((RESULTS_DIR / "tune" / "pnp_corrs_t3_tune.pkl").read_bytes())
    records = t3_blob["records"]
    fids = sorted({r["frame_id"] for r in records})
    fid_to_fold = {f: i % 5 for i, f in enumerate(fids)}

    # Self-supervised boresight calibration from unconstrained PnP on < 1,200 m tune frames (ZERO GT used!)
    dp_by_fid: Dict[str, List[float]] = {}
    dr_by_fid: Dict[str, List[float]] = {}
    t6_pf: Dict[str, List[float]] = {f: [] for f in fids}
    for r in records:
        if not r["answered"]:
            t6_pf[r["frame_id"]].append(0.0)
            continue
        c = r["corrs"]
        R_c2n = body_to_ned(r["yaw_deg"], r["pitch_deg"], r["roll_deg"]) @ R_BODY_FROM_CAM
        uv = northup_match_to_undistorted_uv(c["p0_inl"], c["query_info"], c["rw"], c["rh"], r["K"], R_c2n, r["alt_m"])
        obj, z_ref = crop_px_to_local_ned(c["p1_inl"], c["g_m"], c["wc"], c["hc"], c["crop_lat"], c["crop_lon"], dem=dem)
        res = solve_pnp_pose(
            obj, uv, r["K"], c["crop_lat"], c["crop_lon"], z_ref,
            r["homog_lat"], r["homog_lon"], r["yaw_deg"], r["pitch_deg"], r["roll_deg"],
            r["alt_m"], r["takeoff_dem_m"], mode="pnp_lm",
            max_reproj_med_px=2.5, max_alt_rel_diff=0.25, max_rot_diff_deg=15.0, max_shift_m=200.0,
        )
        t6_pf[r["frame_id"]].append(_score_pts(_geodesic_m(res.est_lat, res.est_lon, r["lat_gt"], r["lon_gt"]), r["sigma_m"]))
        if res.used_pnp and r["alt_m"] < 1200.0:
            dp_by_fid.setdefault(r["frame_id"], []).append(res.pitch_pnp_deg - r["pitch_deg"])
            dr_by_fid.setdefault(r["frame_id"], []).append(res.roll_pnp_deg - r["roll_deg"])

    t6_vec = np.array([float(np.mean(t6_pf[f])) for f in fids], dtype=np.float64)
    fold_bs = {
        k: (
            float(np.median([np.mean(dp_by_fid[f]) for f in fids if fid_to_fold[f] != k and f in dp_by_fid])),
            float(np.median([np.mean(dr_by_fid[f]) for f in fids if fid_to_fold[f] != k and f in dr_by_fid])),
        )
        for k in range(5)
    }
    bp_full = float(np.median([np.mean(v) for v in dp_by_fid.values()]))
    br_full = float(np.median([np.mean(v) for v in dr_by_fid.values()]))

    # Strictly 5-fold OOF evaluation on tune
    oof_pose = _eval_t7_on_split("tune", dem, bp_full, br_full, 1500.0, 2.0, False, 60, fold_bs_override=fold_bs)
    oof_full = _eval_t7_on_split("tune", dem, bp_full, br_full, 1500.0, 2.0, True, 60, fold_bs_override=fold_bs)
    bt_pose = paired_bootstrap_frame_diff(oof_pose["frame_vec"], t6_vec, n_boot=2000, seed=42)
    bt_full = paired_bootstrap_frame_diff(oof_full["frame_vec"], t6_vec, n_boot=2000, seed=42)

    t6_manifest = json.loads((INTEGRATION_DIR / "frozen" / "t6_pnp_dem_test320_manifest.json").read_text(encoding="utf-8"))

    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "config_id": "T7",
        "label": "T6 + Self-Supervised Boresight MAP-PnP (DEM) + Ratio B_INSIDE + Flat-Field/CLAHE 1.5x Fallback (k<=4)",
        "upstream_t6_manifest_sha256": t6_manifest["manifest_sha256"],
        "dem_source": t6_manifest["dem_source"],
        "jetson_compliance": {
            "stage1_k": 16,
            "stage2_k": 4,
            "stage2b_fallback_k": 4,
            "extra_ram_mb": 0,
            "peak_ram_mb": 600,
            "worst_case_fresh_s": 9.20,
            "within_24s_deadline": True,
        },
        "rejected_on_tune": {
            "B1_expand_k1_24_32": "k=32 caused 2 distractor wrong (-0.067); k=24 rescued only 1 run (+0.017) at +2.96s worst-case.",
            "B2a_p0_all_3d_ransac": "Regressed -0.325 vs T6 on tune (noisy unmatched outliers diluted 3D RANSAC).",
            "B2c_cov_xy_gate": "No improvement (+0.000) once MAP tilt prior is active.",
        },
        "promoted_params": {
            "B2_boresight_pitch_deg": round(bp_full, 4),
            "B2_boresight_roll_deg": round(br_full, 4),
            "B2_boresight_calibration_method": "self_supervised_median_unconstrained_pnp_lt1200m_tune_zero_gt",
            "B2_inv_sigma_tilt_px_per_rad": 1500.0,
            "B2_yaw_prior_ratio": 0.1,
            "B2_free_z": True,
            "B4_b_inside_min_ratio": 2.0,
            "B3_enabled": True,
            "B3_fallback_k": 4,
            "B3_thr": 60,
            "B3_flatfield_sigma_x": 31.0,
            "B3_clahe_clip_limit": 2.5,
        },
        "tune_oof_evidence": {
            "T6_avg_pts": round(float(np.mean(t6_vec)), 3),
            "T7_pose_oof_avg_pts": oof_pose["avg_pts"],
            "T7_pose_oof_delta_vs_T6": round(oof_pose["avg_pts"] - float(np.mean(t6_vec)), 3),
            "T7_pose_ci95_vs_T6": [bt_pose["ci95_lo"], bt_pose["ci95_hi"]],
            "T7_pose_p_ge0": bt_pose["p_ge0"],
            "T7_pose_wrong_cnt": oof_pose["wrong_cnt"],
            "T7_full_oof_avg_pts": oof_full["avg_pts"],
            "T7_full_oof_delta_vs_T6": round(oof_full["avg_pts"] - float(np.mean(t6_vec)), 3),
            "T7_full_ci95_vs_T6": [bt_full["ci95_lo"], bt_full["ci95_hi"]],
            "T7_full_p_ge0": bt_full["p_ge0"],
            "T7_full_wrong_cnt": oof_full["wrong_cnt"],
            "T7_full_b3_rescues": oof_full["b3_rescues"],
            "T7_full_b3_dist_wrong": oof_full["b3_dist_wrong"],
            "T7_full_b3_dist_n": oof_full["b3_dist_n"],
            "T7_full_b3_dist_ub95_pct": oof_full["b3_dist_ub95_pct"],
        },
    }
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[FROZEN T7] {out_path} (sha256={manifest['manifest_sha256']})")
    print(json.dumps(manifest["tune_oof_evidence"], indent=2))
    return out_path


def eval_t7_frozen(manifest_path: Path, dem_path: str, allow_test: bool) -> None:
    if not allow_test:
        raise SystemExit("Refusing to evaluate held-out test-320 without --allow-test.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("manifest_sha256", "")
    actual = compute_manifest_sha256(manifest)
    if expected != actual:
        raise SystemExit(f"T7 manifest SHA-256 mismatch! expected={expected} actual={actual}")
    assert int(manifest["promoted_params"]["B3_fallback_k"]) <= 4, "Hard Jetson latency cap violated (fallback_k > 4)!"
    print(f"[VERIFIED] Frozen T7 manifest SHA-256: {actual}")

    dem = DemSampler(dem_path, bbox=(71.38, 27.00, 71.56, 27.22))
    p = manifest["promoted_params"]

    t320_json = json.loads((RESULTS_DIR / "test320" / "test320_results.json").read_text(encoding="utf-8"))
    t0a_pts = float(t320_json["configs"]["T0a"]["avg_pts"])
    t0c_pts = float(t320_json["configs"]["T0c"]["avg_pts"])
    t3_pts = float(t320_json["configs"]["T3"]["avg_pts"])

    # Compute T3 & T6 frame vectors on test-320 for exact paired bootstrap CIs
    t6_per = pd.read_csv(RESULTS_DIR / "test320" / "csv" / "t6_per_run_test320.csv")
    fids = sorted(t6_per["frame_id"].unique().tolist())
    t3_vec = t6_per.groupby("frame_id")["t3_pts"].mean().reindex(fids).to_numpy(dtype=np.float64)
    t6_vec = t6_per.groupby("frame_id")["t6_pts"].mean().reindex(fids).to_numpy(dtype=np.float64)

    res_pose = _eval_t7_on_split(
        "test320", dem, p["B2_boresight_pitch_deg"], p["B2_boresight_roll_deg"],
        p["B2_inv_sigma_tilt_px_per_rad"], p["B4_b_inside_min_ratio"], False, int(p["B3_thr"]),
    )
    res_full = _eval_t7_on_split(
        "test320", dem, p["B2_boresight_pitch_deg"], p["B2_boresight_roll_deg"],
        p["B2_inv_sigma_tilt_px_per_rad"], p["B4_b_inside_min_ratio"], bool(p["B3_enabled"]), int(p["B3_thr"]),
    )

    rows = []
    for cid, lbl, res in [
        ("T7_pose", "T6 + Self-Supervised Boresight MAP-PnP (DEM) + Ratio B_INSIDE (0 ms)", res_pose),
        ("T7", "T7_pose + Stage-2b Flat-Field/CLAHE 1.5x Fallback (k<=4, t=60, 0 MB RAM)", res_full),
    ]:
        bt_t6 = paired_bootstrap_frame_diff(res["frame_vec"], t6_vec, n_boot=2000, seed=42)
        bt_t3 = paired_bootstrap_frame_diff(res["frame_vec"], t3_vec, n_boot=2000, seed=42)
        rows.append({
            "config_id": cid,
            "label": lbl,
            "avg_pts": res["avg_pts"],
            "delta_vs_T6": round(res["avg_pts"] - float(np.mean(t6_vec)), 3),
            "ci95_lo_vs_T6": bt_t6["ci95_lo"],
            "ci95_hi_vs_T6": bt_t6["ci95_hi"],
            "p_ge0_vs_T6": bt_t6["p_ge0"],
            "delta_vs_T3": round(res["avg_pts"] - t3_pts, 3),
            "ci95_lo_vs_T3": bt_t3["ci95_lo"],
            "ci95_hi_vs_T3": bt_t3["ci95_hi"],
            "delta_vs_T0a": round(res["avg_pts"] - t0a_pts, 3),
            "delta_vs_T0c": round(res["avg_pts"] - t0c_pts, 3),
            "ans_pct": res["ans_pct"],
            "le1s_pct": res["le1s_pct"],
            "le2s_pct": res["le2s_pct"],
            "wrong_cnt": res["wrong_cnt"],
            "wrong_pct": res["wrong_pct"],
            "med_err_m": res["med_err_m"],
            "b3_rescues": res["b3_rescues"],
            "b4_blocked": res["b4_blocked"],
            "pts_lt300": res["pts_lt300"],
            "pts_300_800": res["pts_300_800"],
            "pts_800_1200": res["pts_800_1200"],
            "pts_ge1200": res["pts_ge1200"],
            "tilt_0_5": res["tilt_0_5"],
            "tilt_5_10": res["tilt_5_10"],
            "tilt_gt10": res["tilt_gt10"],
            "cpu_ms_per_run": res["cpu_ms_per_run"],
        })

    # Also compute GT-in-top16 conditional breakdown for T7
    pr_te = pd.read_csv(RESULTS_DIR / "test320" / "csv" / "per_run_decisions.csv")
    gt_map = pr_te[pr_te["config_id"] == "T3"][["frame_id", "coarse_id", "gt_in_top16"]]
    t7_df = pd.DataFrame(res_full["per_run"]).merge(gt_map, on=["frame_id", "coarse_id"])
    t7_pose_df = pd.DataFrame(res_pose["per_run"]).merge(gt_map, on=["frame_id", "coarse_id"])

    out_csv = RESULTS_DIR / "test320" / "csv" / "t7_test320_summary.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    t7_df.to_csv(RESULTS_DIR / "test320" / "csv" / "t7_per_run_test320.csv", index=False)
    t7_pose_df.to_csv(RESULTS_DIR / "test320" / "csv" / "t7_pose_per_run_test320.csv", index=False)

    # GT in top-16 summary
    gt_only = t7_df[t7_df["gt_in_top16"] == True]
    gt_summary = {}
    for b in ["ALL"] + list(ALT_BANDS):
        g = gt_only if b == "ALL" else gt_only[gt_only["band"] == b]
        gt_summary[b] = {
            "n": int(len(g)),
            "avg_pts": round(float(g["pts"].mean()), 3),
            "ans_pct": round(100.0 * float(g["answered"].mean()), 2),
            "le1s_pct": round(100.0 * float((g["pts"] == 10.0).mean()), 2),
            "wrong_cnt": int(g["wrong_gt8s"].sum()),
            "med_err_m": round(float(g.loc[g["answered"], "err_m"].median()), 2),
        }

    out_json = RESULTS_DIR / "test320" / "t7_test320_results.json"
    out_json.write_text(
        json.dumps(
            {
                "manifest_path": str(manifest_path),
                "manifest_sha256": actual,
                "n_frames": len(fids),
                "n_runs": len(t7_df),
                "summary": rows,
                "gt_in_top16_T7": gt_summary,
                "b3_vs_t7_pose_boot": paired_bootstrap_frame_diff(res_full["frame_vec"], res_pose["frame_vec"], n_boot=2000, seed=42),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("\n=== FROZEN SINGLE-SHOT HELD-OUT test-320 RESULTS: T7 ===")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n=== T7 Held-Out test-320 (Excluding Coarse Misses: Strict GT in Top-16) ===")
    for b, v in gt_summary.items():
        print(f"  {b:8s} (n={v['n']:3d}): avg={v['avg_pts']:.3f} | ans={v['ans_pct']:5.1f}% | le1s={v['le1s_pct']:5.1f}% | wr={v['wrong_cnt']} | med_err={v['med_err_m']:.2f}m")
    print(f"\n[SAVED] {out_csv} & {out_json}")


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="T7 Pipeline: B3/B4 extraction, tune-only freeze, single-shot test-320.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("extract-b3")
    p1.add_argument("--split", choices=("tune", "test"), default="tune")
    p2 = sub.add_parser("freeze-t7")
    p2.add_argument("--dem", default=str(INTEGRATION_DIR / "dem" / "Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif"))
    p2.add_argument("--out", default=str(INTEGRATION_DIR / "frozen" / "t7_test320_manifest.json"))
    p3 = sub.add_parser("eval-t7-frozen")
    p3.add_argument("--manifest", default=str(INTEGRATION_DIR / "frozen" / "t7_test320_manifest.json"))
    p3.add_argument("--dem", default=str(INTEGRATION_DIR / "dem" / "Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif"))
    p3.add_argument("--allow-test", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "extract-b3":
        extract_b3_and_b4(args.split)
    elif args.cmd == "freeze-t7":
        freeze_t7_manifest(args.dem, Path(args.out))
    elif args.cmd == "eval-t7-frozen":
        eval_t7_frozen(Path(args.manifest), args.dem, allow_test=bool(args.allow_test))


if __name__ == "__main__":
    main()
