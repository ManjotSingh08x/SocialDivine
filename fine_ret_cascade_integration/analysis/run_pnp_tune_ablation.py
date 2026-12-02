#!/usr/bin/env python3
"""Extract T3 winning correspondences on the 180-frame tune split and ablate 6-DoF PnP + DEM.

Usage:
  # Step 1 (on Kratos GPU, ~35s for 180 frames):
  python fine_ret_cascade_integration/analysis/run_pnp_tune_ablation.py extract --split tune

  # Step 2 (CPU, ~3s locally or on Kratos):
  python fine_ret_cascade_integration/analysis/run_pnp_tune_ablation.py eval \
      --split tune \
      --dem fine_ret_cascade_integration/dem/Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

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
    compute_manifest_sha256,
    decide_merged,
    load_split_caches,
    paired_bootstrap_frame_diff,
    register_mp_disk,
)
from pnp_pose import (  # noqa: E402
    DemSampler,
    R_BODY_FROM_CAM,
    body_to_ned,
    crop_px_to_local_ned,
    northup_match_to_undistorted_uv,
    solve_pnp_pose,
)

RESULTS_DIR = INTEGRATION_DIR / "results"


def _wrap_deg(a: float) -> float:
    return ((a + 180.0) % 360.0) - 180.0


def extract_t3_corrs(split: str = "tune") -> Path:
    """Run ONLY T3's single winning crop per answered run with debug=True to save verified (p0, p1)."""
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
    t1_s, t2_s, t2b_s, t3_s = sel["T1"], sel["T2"], sel["T2b"], sel["T3"]
    margin = str(t1_s.get("margin", "m0.10"))

    register_mp_disk(
        mods, t1_s["arm"], t1_s["ckpt"],
        disk_weights=t1_s.get("disk_weights", "epipolar"), upsample=1.0,
        adaptive=bool(t1_s["adaptive"]), fp16=bool(t1_s["fp16"]), subpixel=bool(t1_s["subpixel"]),
    )
    register_mp_disk(
        mods, t3_s["arm"], t3_s.get("ckpt", t1_s["ckpt"]),
        disk_weights=t3_s.get("disk_weights", t1_s.get("disk_weights", "epipolar")),
        upsample=float(t3_s.get("upsample", 1.5)),
        adaptive=bool(t3_s.get("adaptive", False)), fp16=bool(t3_s.get("fp16", t1_s["fp16"])), subpixel=False,
    )

    z_t1 = load_split_caches(mods, split, t1_s["arm"], margin)
    z_t3 = load_split_caches(mods, split, t3_s["arm"], margin)

    # Load existing T2 refit cache to match T3's exact final choice
    ref_stages = set(t2_s.get("refine_stages", ["stage1", "stage2_up15", "stage3_xoftr"]))
    ref_thr = int(t2_s.get("refine_thr", 60))
    ref_dir_root = Path(A.OUT) / split / f"{t1_s['arm']}_mp_refine"
    ref_map_all: dict[tuple[str, str], dict[str, Any]] = {}
    if ref_dir_root.exists():
        subpx_tag = f"subpx{int(bool(t2_s.get('refine_subpixel', False)))}"
        for d in sorted(ref_dir_root.iterdir()):
            if not d.is_dir() or subpx_tag not in d.name:
                continue
            for npz_p in d.glob("*.npz"):
                rec = json.loads(str(np.load(npz_p, allow_pickle=True)["rec"]))
                fid = str(rec.get("frame_id", npz_p.stem))
                for c in MS.COARSES:
                    if c in rec and (fid, c) not in ref_map_all:
                        ref_map_all[(fid, c)] = rec[c]

    cfg_t3 = MergedCascadeConfig(
        stage1_k=int(t1_s["stage1_k"]), stage1_thr=int(t1_s["stage1_thr"]),
        s1_b_inside_enabled=bool(t2b_s.get("enabled", False) and t2b_s.get("s1_b_inside_enabled", False)),
        s1_b_inside_thr=int(t2b_s.get("s1_b_inside_thr", 80)),
        s1_low_ratio_enabled=bool(t2b_s.get("enabled", False) and t2b_s.get("s1_low_ratio_enabled", False)),
        s1_low_thr=int(t2b_s.get("s1_low_thr", 40)),
        s1_low_min_ratio=float(t2b_s.get("s1_low_min_ratio", 2.0)),
        stage2_enabled=True, stage2_k=int(t3_s["stage2_k"]), stage2_thr=int(t3_s["stage2_thr"]),
        stage2_rank_mode=str(t3_s.get("stage2_rank_mode", "coarse_top4")),
    )

    # Prepare matchers (s1 = 1.0x for stage1 & 5% refit; s2 = 1.5x for un-refitted stage2)
    inner1, sets1, _ = A.ARMS[t1_s["arm"]]
    st1 = sets1[0]
    m1 = A.get_matcher(inner1, st1["kw"])
    rst1 = A.St(ov={**st1["ov"], "match_upsample": 1.0}, kw=st1["kw"], x=st1["x"])
    ov_m10 = A.margins([margin])[margin]
    ov_m05 = A.margins(["m0.05"])["m0.05"]

    inner2, sets2, _ = A.ARMS[t3_s["arm"]]
    st2 = sets2[0]
    m2 = A.get_matcher(inner2, st2["kw"])

    paths = MS.paths()
    render = R.Renderer(paths["processed_dir"], paths["sat_dir"], "s4_512")

    records: List[Dict[str, Any]] = []
    t0 = time.time()
    frames = list(MS.frames(split))
    for idx, (ctx, L) in enumerate(frames, 1):
        fid = str(ctx["frame_id"])
        meta = ctx["meta"]
        n_union = len(L["pos"])
        alt_m = float(ctx["alt"])
        cam_fx = float(ctx["cam_fx"])
        sigma_m = float(SC.reference_sigma(alt_m, cam_fx))
        band = str(MS.GROUPS[ctx["band"]])
        glat, glon = float(ctx["lat_gt"]), float(ctx["lon_gt"])
        yaw = float(vquery.fnum(meta, "yaw"))
        pitch = _wrap_deg(float(vquery.fnum(meta, "pitch")))
        roll = _wrap_deg(float(vquery.fnum(meta, "roll")))
        takeoff_dem = float(vquery.fnum(meta, "alt_takeoff_pt_dem", 191.0))
        K = np.array([
            [float(vquery.fnum(meta, "cam_fx")), 0.0, float(vquery.fnum(meta, "cam_cx"))],
            [0.0, float(vquery.fnum(meta, "cam_fy")), float(vquery.fnum(meta, "cam_cy"))],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

        # Decide T3 per coarse list
        decisions = {}
        for c_idx, c in enumerate(MS.COARSES):
            dec = decide_merged(
                z_t1.get(fid), z_t3.get(fid), None, n_union,
                SC._select(L, c, cfg_t3.stage1_k), SC._select(L, c, cfg_t3.stage2_k), SC._select(L, c, 4),
                cfg_t3,
            )
            decisions[c] = (c_idx, dec)

        # Prepare north-up query once if any coarse answered
        any_ans = any(dec.answered for _, dec in decisions.values())
        q = vquery.prepare(meta, ctx["image_path"]) if any_ans else None

        # Cache unique (mode, crop_lat, crop_lon) calls per frame
        call_cache: Dict[Tuple[str, float, float], Dict[str, Any]] = {}

        for c, (c_idx, dec) in decisions.items():
            base_rec: Dict[str, Any] = {
                "frame_id": fid,
                "coarse_id": f"list_{c_idx}",
                "alt_m": alt_m,
                "cam_fx": cam_fx,
                "band": band,
                "sigma_m": sigma_m,
                "lat_gt": glat,
                "lon_gt": glon,
                "yaw_deg": yaw,
                "pitch_deg": pitch,
                "roll_deg": roll,
                "tilt_deg": math.hypot(pitch, roll),
                "takeoff_dem_m": takeoff_dem,
                "K": K,
                "answered": bool(dec.answered),
                "stage": dec.stage,
                "inliers_t3": int(dec.inliers),
            }
            if not dec.answered:
                base_rec.update(
                    homog_lat=float("nan"), homog_lon=float("nan"),
                    homog_err_m=float("nan"), homog_pts=0.0, refit_applied=False,
                    corrs=None,
                )
                records.append(base_rec)
                continue

            # Determine exact final T3 crop (refit crop if refit accepted, else winning coarse candidate crop)
            lat_final, lon_final = float(dec.est_lat), float(dec.est_lon)
            refit_applied = False
            if dec.stage in ref_stages:
                rr = ref_map_all.get((fid, c))
                if rr is not None and np.isfinite(rr["lat"]) and np.isfinite(rr["lon"]):
                    other = (int(rr["fail"]) & ~int(FM.B_INLIERS)) if int(rr["fail"]) >= 0 else 1
                    if other == 0 and int(rr["inliers"]) >= ref_thr:
                        lat_final, lon_final = float(rr["lat"]), float(rr["lon"])
                        refit_applied = True

            if refit_applied:
                # 5% tight-crop refit centered at base dec estimate
                crop_mode = "refit_m05"
                crop_lat, crop_lon = float(dec.est_lat), float(dec.est_lon)
            elif dec.stage == "stage2_up15":
                crop_mode = "stage2_m10"
                cl, cn = vgeo.local_to_latlon(float(L["pos"][dec.union_row, 0]), float(L["pos"][dec.union_row, 1]), ctx["lat_sc"], ctx["lon_sc"])
                crop_lat, crop_lon = float(cl), float(cn)
            else:
                crop_mode = "stage1_m10"
                cl, cn = vgeo.local_to_latlon(float(L["pos"][dec.union_row, 0]), float(L["pos"][dec.union_row, 1]), ctx["lat_sc"], ctx["lon_sc"])
                crop_lat, crop_lon = float(cl), float(cn)

            ckey = (crop_mode, round(crop_lat, 7), round(crop_lon, 7))
            if ckey not in call_cache:
                if crop_mode == "refit_m05":
                    m_use, st_use, ov_use = m1, rst1, ov_m05
                elif crop_mode == "stage2_m10":
                    m_use, st_use, ov_use = m2, st2, ov_m10
                else:
                    m_use, st_use, ov_use = m1, st1, ov_m10

                prev_dbg = bool(getattr(m_use, "debug", False))
                m_use.debug = True
                try:
                    with live.patched(A.arm_patches(m_use, st_use, ov_use)), torch.inference_mode():
                        res_list, _, _ = R.process_frame(
                            m_use, ctx, np.array([crop_lat]), np.array([crop_lon]),
                            render, None, 0, [False], None, "single", q,
                        )
                    r0 = res_list[0]
                    dbg = r0.get("debug") or {}
                    p0 = np.asarray(dbg.get("p0", np.zeros((0, 2))), dtype=np.float32)
                    p1 = np.asarray(dbg.get("p1", np.zeros((0, 2))), dtype=np.float32)
                    inl = np.asarray(dbg.get("inl", np.zeros(0, dtype=bool)), dtype=bool)
                    geo_d = dict(m_use.geo)
                    call_cache[ckey] = {
                        "p0_inl": p0[inl].astype(np.float32) if len(inl) == len(p0) else np.zeros((0, 2), np.float32),
                        "p1_inl": p1[inl].astype(np.float32) if len(inl) == len(p1) else np.zeros((0, 2), np.float32),
                        "p0_all": p0.astype(np.float32),
                        "p1_all": p1.astype(np.float32),
                        "n_inl": int(inl.sum()),
                        "re_est_lat": float(r0["est_lat"]),
                        "re_est_lon": float(r0["est_lon"]),
                        "crop_lat": crop_lat,
                        "crop_lon": crop_lon,
                        "g_m": float(geo_d["g_m"]),
                        "wc": int(geo_d["wc"]),
                        "hc": int(geo_d["hc"]),
                        "rw": int(geo_d["rw"]),
                        "rh": int(geo_d["rh"]),
                        "query_info": dict(q["info"]),
                        "crop_mode": crop_mode,
                    }
                finally:
                    m_use.debug = prev_dbg

            err_h = float(np.asarray(SC.geodesic_m(lat_final, lon_final, glat, glon)).reshape(-1)[0])
            pts_h = float(SC.points(err_h, sigma_m))
            base_rec.update(
                homog_lat=lat_final,
                homog_lon=lon_final,
                homog_err_m=err_h,
                homog_pts=pts_h,
                refit_applied=refit_applied,
                corrs=call_cache[ckey],
            )
            records.append(base_rec)

        if idx % 30 == 0 or idx == len(frames):
            print(f"[extract {split}] {idx}/{len(frames)} frames ({time.time() - t0:.1f}s)", flush=True)

    out_path = RESULTS_DIR / split_dir / f"pnp_corrs_t3_{split_dir}.pkl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump({"split": split_dir, "records": records}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[SAVED] {out_path} ({len(records)} runs, {out_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return out_path


def _geodesic_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * R * math.asin(min(1.0, math.sqrt(a)))


def _score_points(err_m: float, sigma_m: float) -> float:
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


def eval_pnp_variants(split: str = "tune", dem_path: Optional[str] = None) -> None:
    split_dir = "test320" if split == "test" else "tune"
    pkl_path = RESULTS_DIR / split_dir / f"pnp_corrs_t3_{split_dir}.pkl"
    if not pkl_path.exists():
        raise SystemExit(f"Missing {pkl_path}. Run `extract --split {split}` on Kratos first.")
    blob = pickle.loads(pkl_path.read_bytes())
    records: List[Dict[str, Any]] = blob["records"]

    dem = DemSampler(dem_path, bbox=(71.38, 27.00, 71.56, 27.22)) if dem_path else None
    if dem is not None:
        print(f"[DEM] Loaded {dem_path}: shape={dem.arr.shape}, elev=[{dem.arr.min():.1f}, {dem.arr.max():.1f}] m")

    variants = [
        ("T3_homog_baseline", None),
        ("PnP_flat_unconstrained", dict(use_dem=False, mode="pnp_lm", max_reproj_med_px=1e9, max_alt_rel_diff=1e9, max_rot_diff_deg=180.0, max_shift_m=1e9)),
        ("PnP_DEM_unconstrained", dict(use_dem=True, mode="pnp_lm", max_reproj_med_px=1e9, max_alt_rel_diff=1e9, max_rot_diff_deg=180.0, max_shift_m=1e9)),
        ("PnP_DEM_gated", dict(use_dem=True, mode="pnp_lm", max_reproj_med_px=2.5, max_alt_rel_diff=0.25, max_rot_diff_deg=15.0, max_shift_m=200.0)),
        ("MAP_PnP_flat_sZ25_sT10", dict(use_dem=False, mode="map_pnp", sigma_z_m=25.0, sigma_tilt_deg=10.0, sigma_yaw_deg=15.0, max_reproj_med_px=2.5, max_alt_rel_diff=0.25, max_rot_diff_deg=15.0, max_shift_m=200.0)),
        ("MAP_PnP_DEM_sZ25_sT10", dict(use_dem=True, mode="map_pnp", sigma_z_m=25.0, sigma_tilt_deg=10.0, sigma_yaw_deg=15.0, max_reproj_med_px=2.5, max_alt_rel_diff=0.25, max_rot_diff_deg=15.0, max_shift_m=200.0)),
        ("MAP_PnP_DEM_sZ10_sT5", dict(use_dem=True, mode="map_pnp", sigma_z_m=10.0, sigma_tilt_deg=5.0, sigma_yaw_deg=10.0, max_reproj_med_px=2.5, max_alt_rel_diff=0.20, max_rot_diff_deg=12.0, max_shift_m=150.0)),
        ("MAP_PnP_DEM_freeTilt_sZ15", dict(use_dem=True, mode="map_pnp", sigma_z_m=15.0, sigma_tilt_deg=0.0, sigma_yaw_deg=0.0, max_reproj_med_px=2.5, max_alt_rel_diff=0.20, max_rot_diff_deg=15.0, max_shift_m=200.0)),
        ("FixedZ_PnP_DEM_5DoF", dict(use_dem=True, mode="fixed_z", sigma_z_m=0.0, sigma_tilt_deg=0.0, sigma_yaw_deg=0.0, max_reproj_med_px=2.5, max_alt_rel_diff=0.50, max_rot_diff_deg=15.0, max_shift_m=200.0)),
        ("FixedZ_PnP_flat_5DoF", dict(use_dem=False, mode="fixed_z", sigma_z_m=0.0, sigma_tilt_deg=0.0, sigma_yaw_deg=0.0, max_reproj_med_px=2.5, max_alt_rel_diff=0.50, max_rot_diff_deg=15.0, max_shift_m=200.0)),
    ]

    # Precompute frame-level baseline points for paired bootstrap
    base_pts_by_fid: Dict[str, List[float]] = {}
    for r in records:
        base_pts_by_fid.setdefault(r["frame_id"], []).append(float(r["homog_pts"]))
    fids_sorted = sorted(base_pts_by_fid.keys())
    base_frame_vec = np.array([float(np.mean(base_pts_by_fid[f])) for f in fids_sorted], dtype=np.float64)

    summary_rows = []
    detail_rows = []

    for vname, vcfg in variants:
        t0 = time.time()
        pts_list = []
        errs_ans = []
        le1s = 0
        le2s = 0
        wrongs = 0
        used_cnt = 0
        reprojs = []
        shifts = []
        rot_diffs = []
        alt_diffs = []
        band_pts: Dict[str, List[float]] = {b: [] for b in ALT_BANDS}
        tilt_pts: Dict[str, List[float]] = {"0-5": [], "5-10": [], ">10": []}
        v_pts_by_fid: Dict[str, List[float]] = {f: [] for f in fids_sorted}

        for r in records:
            fid = r["frame_id"]
            tb = "0-5" if r["tilt_deg"] <= 5.0 else ("5-10" if r["tilt_deg"] <= 10.0 else ">10")
            if not r["answered"] or vcfg is None:
                err_m = float(r["homog_err_m"])
                pts = float(r["homog_pts"])
                used = False
            else:
                c = r["corrs"]
                p0_inl = c["p0_inl"]
                p1_inl = c["p1_inl"]
                R_cam2ned = body_to_ned(r["yaw_deg"], r["pitch_deg"], r["roll_deg"]) @ R_BODY_FROM_CAM
                uv = northup_match_to_undistorted_uv(
                    p0_inl, c["query_info"], c["rw"], c["rh"], r["K"], R_cam2ned, r["alt_m"]
                )
                obj_ned, z_ref = crop_px_to_local_ned(
                    p1_inl, c["g_m"], c["wc"], c["hc"], c["crop_lat"], c["crop_lon"],
                    dem=(dem if vcfg["use_dem"] else None),
                )
                kw = {k: v for k, v in vcfg.items() if k != "use_dem"}
                pres = solve_pnp_pose(
                    obj_ned, uv, r["K"], c["crop_lat"], c["crop_lon"], z_ref,
                    homog_lat=r["homog_lat"], homog_lon=r["homog_lon"],
                    yaw_imu_deg=r["yaw_deg"], pitch_imu_deg=r["pitch_deg"], roll_imu_deg=r["roll_deg"],
                    alt_agl_meta_m=r["alt_m"], takeoff_dem_m=r["takeoff_dem_m"],
                    **kw,
                )
                used = bool(pres.used_pnp)
                if used:
                    used_cnt += 1
                    err_m = _geodesic_m(pres.est_lat, pres.est_lon, r["lat_gt"], r["lon_gt"])
                    reprojs.append(pres.reproj_med_px)
                    shifts.append(pres.shift_vs_homog_m)
                    rot_diffs.append(pres.rot_diff_deg)
                    alt_diffs.append(pres.cam_agl_m - r["alt_m"])
                else:
                    err_m = float(r["homog_err_m"])
                pts = _score_points(err_m, r["sigma_m"])
                if vname == "MAP_PnP_DEM_sZ25_sT10":
                    detail_rows.append({
                        "frame_id": fid, "coarse_id": r["coarse_id"], "alt_m": r["alt_m"],
                        "band": r["band"], "tilt_deg": r["tilt_deg"], "sigma_m": r["sigma_m"],
                        "homog_err_m": r["homog_err_m"], "pnp_err_m": err_m,
                        "homog_pts": r["homog_pts"], "pnp_pts": pts, "used_pnp": used,
                        "reason": pres.reason, "reproj_med_px": pres.reproj_med_px,
                        "shift_m": pres.shift_vs_homog_m, "rot_diff_deg": pres.rot_diff_deg,
                        "cam_agl_pnp": pres.cam_agl_m, "pitch_imu": r["pitch_deg"], "pitch_pnp": pres.pitch_pnp_deg,
                        "roll_imu": r["roll_deg"], "roll_pnp": pres.roll_pnp_deg,
                    })

            pts_list.append(pts)
            v_pts_by_fid[fid].append(pts)
            band_pts[r["band"]].append(pts)
            tilt_pts[tb].append(pts)
            if r["answered"]:
                errs_ans.append(err_m)
                if err_m <= r["sigma_m"]:
                    le1s += 1
                if err_m <= 2.0 * r["sigma_m"]:
                    le2s += 1
                if err_m > 8.0 * r["sigma_m"]:
                    wrongs += 1

        v_frame_vec = np.array([float(np.mean(v_pts_by_fid[f])) for f in fids_sorted], dtype=np.float64)
        boot = paired_bootstrap_frame_diff(v_frame_vec, base_frame_vec, n_boot=2000, seed=42)
        n_all = len(records)
        n_ans = len(errs_ans)
        summary_rows.append({
            "variant": vname,
            "avg_pts": round(float(np.mean(pts_list)), 3),
            "delta_vs_T3": round(float(np.mean(pts_list)) - float(np.mean(base_frame_vec)), 3),
            "ci95_lo": boot["ci95_lo"],
            "ci95_hi": boot["ci95_hi"],
            "p_ge0": boot["p_ge0"],
            "le1s_pct": round(100.0 * le1s / n_all, 2),
            "le2s_pct": round(100.0 * le2s / n_all, 2),
            "wrong_cnt": wrongs,
            "med_err_m": round(float(np.median(errs_ans)), 2),
            "pnp_used_pct": round(100.0 * used_cnt / max(1, n_ans), 1),
            "med_reproj_px": round(float(np.median(reprojs)), 3) if reprojs else float("nan"),
            "med_rot_diff_deg": round(float(np.median(rot_diffs)), 2) if rot_diffs else float("nan"),
            "med_shift_m": round(float(np.median(shifts)), 2) if shifts else float("nan"),
            "pts_lt300": round(float(np.mean(band_pts["<300"])), 2),
            "pts_300_800": round(float(np.mean(band_pts["300-800"])), 2),
            "pts_800_1200": round(float(np.mean(band_pts["800-1200"])), 2),
            "pts_ge1200": round(float(np.mean(band_pts[">=1200"])), 2),
            "tilt_0_5": round(float(np.mean(tilt_pts["0-5"])), 2),
            "tilt_5_10": round(float(np.mean(tilt_pts["5-10"])), 2),
            "tilt_gt10": round(float(np.mean(tilt_pts[">10"])), 2),
            "cpu_ms_per_run": round(1000.0 * (time.time() - t0) / max(1, n_ans), 2),
        })

    sdf = pd.DataFrame(summary_rows)
    out_csv = RESULTS_DIR / split_dir / "csv" / f"pnp_dem_ablation_{split_dir}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    sdf.to_csv(out_csv, index=False)
    if detail_rows:
        pd.DataFrame(detail_rows).to_csv(RESULTS_DIR / split_dir / "csv" / f"pnp_dem_per_run_{split_dir}.csv", index=False)
    print(f"\n=== 6-DoF PnP + Copernicus GLO-30 DEM Ablation on {split_dir} ({len(records)} runs) ===")
    print(sdf.to_string(index=False))
    print(f"\n[SAVED] {out_csv}")


def freeze_t6_manifest(out_path: Path) -> Path:
    """Freeze T6 (T3 + 6-DoF Calibrated PnP + Copernicus GLO-30 DEM) strictly from tune ablation CSV."""
    tune_csv = RESULTS_DIR / "tune" / "csv" / "pnp_dem_ablation_tune.csv"
    if not tune_csv.exists():
        raise SystemExit(f"Missing {tune_csv}. Run `eval --split tune` first.")
    tdf = pd.read_csv(tune_csv).set_index("variant")
    base_manifest_p = INTEGRATION_DIR / "frozen" / "merged_test320_manifest.json"
    base_manifest = json.loads(base_manifest_p.read_text(encoding="utf-8"))

    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "config_id": "T6",
        "label": "T3 + 6-DoF Calibrated PnP + Copernicus GLO-30 DEM (Gated)",
        "upstream_base": "T3",
        "upstream_manifest_sha256": base_manifest["manifest_sha256"],
        "dem_source": "Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif (30m, AWS Open Data, EGM2008)",
        "tune_evidence": {
            "T3_avg_pts": float(tdf.loc["T3_homog_baseline", "avg_pts"]),
            "T6_avg_pts": float(tdf.loc["PnP_DEM_gated", "avg_pts"]),
            "T6_delta_vs_T3": float(tdf.loc["PnP_DEM_gated", "delta_vs_T3"]),
            "T6_ci95_lo": float(tdf.loc["PnP_DEM_gated", "ci95_lo"]),
            "T6_ci95_hi": float(tdf.loc["PnP_DEM_gated", "ci95_hi"]),
            "T6_wrong_cnt": int(tdf.loc["PnP_DEM_gated", "wrong_cnt"]),
            "T6_map_avg_pts": float(tdf.loc["MAP_PnP_DEM_sZ25_sT10", "avg_pts"]),
            "T6_flat_avg_pts": float(tdf.loc["PnP_flat_unconstrained", "avg_pts"]),
        },
        "variants_frozen": {
            "T6": {
                "label": "T3 + 6-DoF PnP + Copernicus GLO-30 DEM (Gated)",
                "use_dem": True,
                "mode": "pnp_lm",
                "ransac_reproj_px": 2.0,
                "max_reproj_med_px": 2.5,
                "max_alt_rel_diff": 0.25,
                "max_rot_diff_deg": 15.0,
                "max_shift_m": 200.0,
                "min_inliers": 15,
            },
            "T6_map": {
                "label": "T3 + Huber MAP-PnP + Copernicus GLO-30 DEM (sZ=25m, sT=10deg)",
                "use_dem": True,
                "mode": "map_pnp",
                "ransac_reproj_px": 2.0,
                "huber_px": 1.0,
                "sigma_z_m": 25.0,
                "sigma_tilt_deg": 10.0,
                "sigma_yaw_deg": 15.0,
                "max_reproj_med_px": 2.5,
                "max_alt_rel_diff": 0.25,
                "max_rot_diff_deg": 15.0,
                "max_shift_m": 200.0,
                "min_inliers": 15,
            },
            "T6_flat": {
                "label": "T3 + 6-DoF PnP Flat (z=0, No DEM, Gated — DEM Ablation Control)",
                "use_dem": False,
                "mode": "pnp_lm",
                "ransac_reproj_px": 2.0,
                "max_reproj_med_px": 2.5,
                "max_alt_rel_diff": 0.25,
                "max_rot_diff_deg": 15.0,
                "max_shift_m": 200.0,
                "min_inliers": 15,
            },
        },
    }
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[FROZEN] {out_path} (sha256={manifest['manifest_sha256']})")
    return out_path


def eval_t6_frozen(manifest_path: Path, dem_path: str, allow_test: bool) -> None:
    """Single-shot held-out test-320 evaluation of frozen T6 (+ T6_map & T6_flat DEM control)."""
    if not allow_test:
        raise SystemExit("Refusing to evaluate held-out test-320 without --allow-test.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("manifest_sha256", "")
    actual = compute_manifest_sha256(manifest)
    if expected != actual:
        raise SystemExit(f"T6 manifest SHA-256 mismatch! expected={expected} actual={actual}")
    print(f"[VERIFIED] Frozen T6 manifest SHA-256: {actual}")

    pkl_path = RESULTS_DIR / "test320" / "pnp_corrs_t3_test320.pkl"
    if not pkl_path.exists():
        raise SystemExit(f"Missing {pkl_path}. Run `extract --split test` on Kratos first.")
    records: List[Dict[str, Any]] = pickle.loads(pkl_path.read_bytes())["records"]
    dem = DemSampler(dem_path, bbox=(71.38, 27.00, 71.56, 27.22))
    print(f"[DEM] Loaded {dem_path}: shape={dem.arr.shape}, elev=[{dem.arr.min():.1f}, {dem.arr.max():.1f}] m")

    # Baseline T0a/T0c scores from test320_results.json for exact deltas
    t320_json = json.loads((RESULTS_DIR / "test320" / "test320_results.json").read_text(encoding="utf-8"))
    t0a_pts = float(t320_json["configs"]["T0a"]["avg_pts"])
    t0c_pts = float(t320_json["configs"]["T0c"]["avg_pts"])

    base_pts_by_fid: Dict[str, List[float]] = {}
    for r in records:
        base_pts_by_fid.setdefault(r["frame_id"], []).append(float(r["homog_pts"]))
    fids_sorted = sorted(base_pts_by_fid.keys())
    base_frame_vec = np.array([float(np.mean(base_pts_by_fid[f])) for f in fids_sorted], dtype=np.float64)

    eval_list: List[Tuple[str, Optional[Dict[str, Any]]]] = [("T3", None)]
    for k in ("T6_flat", "T6", "T6_map"):
        eval_list.append((k, manifest["variants_frozen"][k]))

    summary_rows = []
    t6_per_run = []
    frame_vecs: Dict[str, np.ndarray] = {}

    for vname, vcfg in eval_list:
        t0 = time.time()
        pts_list, errs_ans, reprojs, shifts, rot_diffs = [], [], [], [], []
        le1s = le2s = wrongs = used_cnt = 0
        band_pts: Dict[str, List[float]] = {b: [] for b in ALT_BANDS}
        tilt_pts: Dict[str, List[float]] = {"0-5": [], "5-10": [], ">10": []}
        v_pts_by_fid: Dict[str, List[float]] = {f: [] for f in fids_sorted}

        for r in records:
            fid = r["frame_id"]
            tb = "0-5" if r["tilt_deg"] <= 5.0 else ("5-10" if r["tilt_deg"] <= 10.0 else ">10")
            if not r["answered"] or vcfg is None:
                err_m, pts, used = float(r["homog_err_m"]), float(r["homog_pts"]), False
                pres = None
            else:
                c = r["corrs"]
                R_cam2ned = body_to_ned(r["yaw_deg"], r["pitch_deg"], r["roll_deg"]) @ R_BODY_FROM_CAM
                uv = northup_match_to_undistorted_uv(
                    c["p0_inl"], c["query_info"], c["rw"], c["rh"], r["K"], R_cam2ned, r["alt_m"]
                )
                obj_ned, z_ref = crop_px_to_local_ned(
                    c["p1_inl"], c["g_m"], c["wc"], c["hc"], c["crop_lat"], c["crop_lon"],
                    dem=(dem if vcfg["use_dem"] else None),
                )
                kw = {k: v for k, v in vcfg.items() if k not in ("use_dem", "label")}
                pres = solve_pnp_pose(
                    obj_ned, uv, r["K"], c["crop_lat"], c["crop_lon"], z_ref,
                    homog_lat=r["homog_lat"], homog_lon=r["homog_lon"],
                    yaw_imu_deg=r["yaw_deg"], pitch_imu_deg=r["pitch_deg"], roll_imu_deg=r["roll_deg"],
                    alt_agl_meta_m=r["alt_m"], takeoff_dem_m=r["takeoff_dem_m"],
                    **kw,
                )
                used = bool(pres.used_pnp)
                if used:
                    used_cnt += 1
                    err_m = _geodesic_m(pres.est_lat, pres.est_lon, r["lat_gt"], r["lon_gt"])
                    reprojs.append(pres.reproj_med_px)
                    shifts.append(pres.shift_vs_homog_m)
                    rot_diffs.append(pres.rot_diff_deg)
                else:
                    err_m = float(r["homog_err_m"])
                pts = _score_points(err_m, r["sigma_m"])

            if vname == "T6":
                t6_per_run.append({
                    "frame_id": fid, "coarse_id": r["coarse_id"], "alt_m": r["alt_m"],
                    "band": r["band"], "tilt_deg": r["tilt_deg"], "sigma_m": r["sigma_m"],
                    "answered": r["answered"], "stage": r["stage"],
                    "t3_err_m": r["homog_err_m"], "t6_err_m": err_m,
                    "t3_pts": r["homog_pts"], "t6_pts": pts,
                    "used_pnp": used, "reason": pres.reason if pres else "abstained",
                    "reproj_med_px": pres.reproj_med_px if pres else float("nan"),
                    "shift_m": pres.shift_vs_homog_m if pres else float("nan"),
                    "rot_diff_deg": pres.rot_diff_deg if pres else float("nan"),
                    "cam_agl_pnp": pres.cam_agl_m if pres else float("nan"),
                })

            pts_list.append(pts)
            v_pts_by_fid[fid].append(pts)
            band_pts[r["band"]].append(pts)
            tilt_pts[tb].append(pts)
            if r["answered"]:
                errs_ans.append(err_m)
                if err_m <= r["sigma_m"]:
                    le1s += 1
                if err_m <= 2.0 * r["sigma_m"]:
                    le2s += 1
                if err_m > 8.0 * r["sigma_m"]:
                    wrongs += 1

        v_vec = np.array([float(np.mean(v_pts_by_fid[f])) for f in fids_sorted], dtype=np.float64)
        frame_vecs[vname] = v_vec
        boot = paired_bootstrap_frame_diff(v_vec, base_frame_vec, n_boot=2000, seed=42)
        n_all, n_ans = len(records), len(errs_ans)
        avg = float(np.mean(pts_list))
        summary_rows.append({
            "config_id": vname,
            "label": "T3 Homography Baseline" if vcfg is None else vcfg["label"],
            "avg_pts": round(avg, 3),
            "delta_vs_T3": round(avg - float(np.mean(base_frame_vec)), 3),
            "delta_vs_T0a": round(avg - t0a_pts, 3),
            "delta_vs_T0c": round(avg - t0c_pts, 3),
            "ci95_lo_vs_T3": boot["ci95_lo"],
            "ci95_hi_vs_T3": boot["ci95_hi"],
            "p_ge0_vs_T3": boot["p_ge0"],
            "ans_pct": round(100.0 * n_ans / n_all, 2),
            "le1s_pct": round(100.0 * le1s / n_all, 2),
            "le2s_pct": round(100.0 * le2s / n_all, 2),
            "wrong_cnt": wrongs,
            "wrong_pct": round(100.0 * wrongs / n_all, 2),
            "med_err_m": round(float(np.median(errs_ans)), 2),
            "pnp_used_pct": round(100.0 * used_cnt / max(1, n_ans), 1),
            "med_reproj_px": round(float(np.median(reprojs)), 3) if reprojs else float("nan"),
            "med_rot_diff_deg": round(float(np.median(rot_diffs)), 2) if rot_diffs else float("nan"),
            "pts_lt300": round(float(np.mean(band_pts["<300"])), 2),
            "pts_300_800": round(float(np.mean(band_pts["300-800"])), 2),
            "pts_800_1200": round(float(np.mean(band_pts["800-1200"])), 2),
            "pts_ge1200": round(float(np.mean(band_pts[">=1200"])), 2),
            "tilt_0_5": round(float(np.mean(tilt_pts["0-5"])), 2),
            "tilt_5_10": round(float(np.mean(tilt_pts["5-10"])), 2),
            "tilt_gt10": round(float(np.mean(tilt_pts[">10"])), 2),
            "cpu_ms_per_run": round(1000.0 * (time.time() - t0) / max(1, n_ans), 2),
        })

    # Extra bootstrap: T6 vs T6_flat (pure DEM contribution on held-out test-320!)
    boot_dem = paired_bootstrap_frame_diff(frame_vecs["T6"], frame_vecs["T6_flat"], n_boot=2000, seed=42)

    sdf = pd.DataFrame(summary_rows)
    out_csv = RESULTS_DIR / "test320" / "csv" / "t6_pnp_dem_test320.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    sdf.to_csv(out_csv, index=False)
    pd.DataFrame(t6_per_run).to_csv(RESULTS_DIR / "test320" / "csv" / "t6_per_run_test320.csv", index=False)
    out_json = RESULTS_DIR / "test320" / "t6_pnp_dem_test320.json"
    out_json.write_text(
        json.dumps(
            {
                "manifest_path": str(manifest_path),
                "manifest_sha256": actual,
                "n_frames": len(fids_sorted),
                "n_runs": len(records),
                "summary": summary_rows,
                "boot_T6_vs_T6_flat_DEM_gain": boot_dem,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("\n=== FROZEN HELD-OUT test-320 RESULTS: T6 (6-DoF PnP + Copernicus GLO-30 DEM) ===")
    print(sdf.to_string(index=False))
    print(f"\n[DEM Contribution T6 vs T6_flat on test-320]: {boot_dem['mean']:+.3f} pts, 95% CI [{boot_dem['ci95_lo']:+.3f}, {boot_dem['ci95_hi']:+.3f}], P(>=0)={boot_dem['p_ge0']:.4f}")
    print(f"[SAVED] {out_csv} & {out_json}")


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Extract T3 correspondences, freeze T6, & evaluate 6-DoF PnP + DEM.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("extract")
    p1.add_argument("--split", choices=("tune", "test"), default="tune")
    p2 = sub.add_parser("eval")
    p2.add_argument("--split", choices=("tune", "test"), default="tune")
    p2.add_argument("--dem", default=str(INTEGRATION_DIR / "dem" / "Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif"))
    p3 = sub.add_parser("freeze-t6")
    p3.add_argument("--out", default=str(INTEGRATION_DIR / "frozen" / "t6_pnp_dem_test320_manifest.json"))
    p4 = sub.add_parser("eval-t6-frozen")
    p4.add_argument("--manifest", default=str(INTEGRATION_DIR / "frozen" / "t6_pnp_dem_test320_manifest.json"))
    p4.add_argument("--dem", default=str(INTEGRATION_DIR / "dem" / "Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif"))
    p4.add_argument("--allow-test", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "extract":
        extract_t3_corrs(args.split)
    elif args.cmd == "eval":
        eval_pnp_variants(args.split, args.dem)
    elif args.cmd == "freeze-t6":
        freeze_t6_manifest(Path(args.out))
    elif args.cmd == "eval-t6-frozen":
        eval_t6_frozen(Path(args.manifest), args.dem, allow_test=bool(args.allow_test))


if __name__ == "__main__":
    main()
