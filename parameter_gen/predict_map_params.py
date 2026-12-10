#!/usr/bin/env python3
"""Standalone Map + DEM Parameter Predictor & Synthetic Derivation Engine.

Given ONLY a satellite map directory, Copernicus DEM, and preprocessed tile store (ZERO real
drone frames), this tool:
  1. Measures terrain & DEM descriptors (gradient density, retrieval self-similarity, DEM relief).
  2. Simulates N altitude-stratified synthetic LWIR thermal frames on the target map + DEM using
     verbatim `fine_tuning/sim_physics.py` (3D DEM perspective raymarching + procedural LWIR physics).
  3. Runs verbatim `submission/code/sd/` modules (`sd.query`, `sd.caevl`, `sd.dsmac`, `sd.rerank`,
     `sd.disklg`, `sd.localise.homography`) on those synthetic frames + hard in-disc distractors to
     derive every Map+DEM-derivable parameter:
       - `query_mean_syn.json` (1024-d CAEVL query mean)
       - `dsmac_min_gsd` (with Orin NX 15W FFT cliff bound)
       - `b2_sweep_k` ({1, 3, 9})
       - `dsmac_interleave_k` ({8, 16, 24, 32}) & `<200 m` DSMAC-only trigger
       - `(rerank_w_cos, rerank_w_cfog, rerank_w_rift)` (overall, `<200 m`, `>=200 m`)
       - `fine_s1_thr` & `fine_verify_min_occ` (calibrated for 0% FP on hard synthetic distractors)
  4. Runs an Implementation Parity Check comparing derived values against current T13+ defaults
     and (when provided) archived Welch t-test real-data optima.
  5. Emits `<site>_predicted_overrides.json`, `<site>_query_mean_syn.json`, and `<site>_syn_params.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _grid_occupancy(pts_xy: np.ndarray, w: int, h: int, grid_n: int = 4) -> float:
    if len(pts_xy) == 0:
        return 0.0
    gx = np.clip((pts_xy[:, 0] / max(1.0, float(w)) * grid_n).astype(int), 0, grid_n - 1)
    gy = np.clip((pts_xy[:, 1] / max(1.0, float(h)) * grid_n).astype(int), 0, grid_n - 1)
    return float(len(set(zip(gx.tolist(), gy.tolist())))) / float(grid_n * grid_n)


def _zscore(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    fin = np.isfinite(a)
    if fin.sum() < 2:
        return np.zeros_like(a)
    mu = float(a[fin].mean())
    sd = float(a[fin].std())
    if sd < 1e-12:
        return np.zeros_like(a)
    out = np.zeros_like(a)
    out[fin] = (a[fin] - mu) / sd
    return out


def _fit_rerank_weights(records: List[Dict[str, Any]]) -> Tuple[Tuple[float, float, float], Dict[str, Any]]:
    """Grid-search simplex weights (w_cos, w_cfog, w_rift) maximizing synthetic R@16 + 0.5*R@1."""
    if not records:
        return (0.0, 0.5, 0.5), {"n": 0, "r16": 0.0, "r1": 0.0}
    grid = []
    for ic in range(0, 11):
        for ig in range(0, 11 - ic):
            ir = 10 - ic - ig
            grid.append((ic / 10.0, ig / 10.0, ir / 10.0))
    best_obj = -1.0
    best_w = (0.0, 0.5, 0.5)
    best_stats = {"n": len(records), "r16": 0.0, "r1": 0.0, "r24": 0.0}
    for wc, wg, wr in grid:
        h1 = h16 = h24 = 0
        for rec in records:
            zc, zg, zr = rec["z_cos"], rec["z_cfog"], rec["z_rift"]
            gt_mask = rec["gt_mask"]
            if not any(gt_mask):
                continue
            sc = wc * zc + wg * zg + wr * zr
            order = np.argsort(-sc, kind="stable")
            gt_ranks = [rk for rk, idx in enumerate(order) if gt_mask[idx]]
            best_rk = gt_ranks[0] if gt_ranks else 9999
            if best_rk < 1:
                h1 += 1
            if best_rk < 16:
                h16 += 1
            if best_rk < 24:
                h24 += 1
        n = max(1, len(records))
        r1, r16, r24 = h1 / n, h16 / n, h24 / n
        # Tie-break toward balanced CFOG+RIFT when scores tie
        reg = -1e-4 * ((wc - 0.1) ** 2 + (wg - 0.5) ** 2 + (wr - 0.4) ** 2)
        obj = r16 + 0.5 * r1 + 0.25 * r24 + reg
        if obj > best_obj:
            best_obj = obj
            best_w = (round(wc, 2), round(wg, 2), round(wr, 2))
            best_stats = {"n": len(records), "r1": round(r1, 4), "r16": round(r16, 4), "r24": round(r24, 4)}
    return best_w, best_stats


def _profile_map_and_dem(maps, dem, tiles_arr, tokens_arr, rng: np.random.Generator) -> Dict[str, Any]:
    """Compute pure Map + DEM structural descriptors (zero drone data)."""
    from sd import caevl, geo

    # Bounding box from tiles
    lats, lons = tiles_arr[:, 1].astype(np.float64), tiles_arr[:, 2].astype(np.float64)
    lat_lo, lat_hi = float(np.percentile(lats, 5)), float(np.percentile(lats, 95))
    lon_lo, lon_hi = float(np.percentile(lons, 5)), float(np.percentile(lons, 95))

    # 1. DEM elevation relief over 30 random 5 km discs
    disc_iqrs = []
    all_zs = []
    for _ in range(30):
        la0 = float(rng.uniform(lat_lo, lat_hi))
        lo0 = float(rng.uniform(lon_lo, lon_hi))
        lin = np.linspace(-4500.0, 4500.0, 17)
        eg, ng = np.meshgrid(lin, lin)
        ins = (eg * eg + ng * ng) <= (4500.0 ** 2)
        gla, glo = geo.local_to_latlon(eg[ins], ng[ins], la0, lo0)
        zs = np.asarray(dem.sample(gla, glo), dtype=np.float64)
        zf = zs[np.isfinite(zs)]
        if zf.size >= 16:
            disc_iqrs.append(float(np.percentile(zf, 75) - np.percentile(zf, 25)))
            all_zs.append(zf)
    all_z = np.concatenate(all_zs) if all_zs else np.array([0.0])

    # 2. Satellite gradient & Canny edge density at 1.6 m/px (low-alt) & 6.4 m/px (high-alt)
    edge_dens = {1.6: [], 6.4: []}
    grad_mags = {1.6: [], 6.4: []}
    for gsd_p in (1.6, 6.4):
        for _ in range(24):
            la0 = float(rng.uniform(lat_lo, lat_hi))
            lo0 = float(rng.uniform(lon_lo, lon_hi))
            img, val = maps.render(la0, lo0, gsd_p, 256, 256)
            if float(val.mean()) < 0.85:
                continue
            u8 = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
            ed = caevl.edges(u8, val, thresholds=(70, 200), blur_sigma=0.0)
            edge_dens[gsd_p].append(float(ed[val].mean()))
            gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
            grad_mags[gsd_p].append(float(np.hypot(gx, gy)[val].mean()))

    return {
        "bounds_p05_p95": [round(lat_lo, 5), round(lat_hi, 5), round(lon_lo, 5), round(lon_hi, 5)],
        "dem_p05_m": round(float(np.percentile(all_z, 5)), 1),
        "dem_p95_m": round(float(np.percentile(all_z, 95)), 1),
        "dem_relief_p95_p05_m": round(float(np.percentile(all_z, 95) - np.percentile(all_z, 5)), 1),
        "dem_disc_iqr_median_m": round(float(np.median(disc_iqrs)) if disc_iqrs else 0.0, 2),
        "sat_edge_density_1p6m": round(float(np.mean(edge_dens[1.6])) if edge_dens[1.6] else 0.0, 4),
        "sat_edge_density_6p4m": round(float(np.mean(edge_dens[6.4])) if edge_dens[6.4] else 0.0, 4),
        "sat_grad_mag_1p6m": round(float(np.mean(grad_mags[1.6])) if grad_mags[1.6] else 0.0, 4),
        "sat_grad_mag_6p4m": round(float(np.mean(grad_mags[6.4])) if grad_mags[6.4] else 0.0, 4),
    }


def _simulate_synthetic_frames(
    maps, dem, tiles_arr, n_low: int, n_high: int, syn_img_dir: Path, seed: int
) -> List[Dict[str, Any]]:
    """Simulate realistic synthetic LWIR frames strictly from Map + DEM using fine_tuning/sim_physics.py."""
    from fine_tuning.settings import PhysicsConfig
    from fine_tuning.sim_physics import (
        R_BODY_FROM_CAM,
        body_to_ned,
        make_pinhole_K,
        raymarch_dem_perspective,
        synthesize_thermal_and_clouds,
    )
    from sd import geo

    syn_img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    cfg = PhysicsConfig()
    cfg.cloud_prob = 0.05  # mostly clear calibration frames

    lats, lons = tiles_arr[:, 1].astype(np.float64), tiles_arr[:, 2].astype(np.float64)
    lat_lo, lat_hi = float(np.percentile(lats, 10)), float(np.percentile(lats, 90))
    lon_lo, lon_hi = float(np.percentile(lons, 10)), float(np.percentile(lons, 90))

    # Altitude targets: n_low in [105, 195] m, n_high in [220, 1200] m (clamped to map levels)
    max_tile_g = float(tiles_arr[:, 0].max())
    max_alt_hi = 1400.0 if max_tile_g >= 9.0 else 360.0
    alt_plan = (
        [(float(rng.uniform(105.0, 195.0)), True) for _ in range(n_low)]
        + [(float(rng.uniform(215.0, max_alt_hi)), False) for _ in range(n_high)]
    )

    frames = []
    w_s, h_s = 320, 256
    attempts = 0
    idx = 0
    while idx < len(alt_plan) and attempts < len(alt_plan) * 6:
        attempts += 1
        alt_true, is_low = alt_plan[idx]
        la_gt = float(rng.uniform(lat_lo, lat_hi))
        lo_gt = float(rng.uniform(lon_lo, lon_hi))
        hfov = float(rng.uniform(55.0, 75.0))
        K = make_pinhole_K(w_s, h_s, hfov)
        yaw_true = float(rng.uniform(0.0, 360.0))
        pitch_true = float(rng.uniform(-7.0, 7.0))
        roll_true = float(rng.uniform(-7.0, 7.0))
        R_cam2ned = body_to_ned(yaw_true, pitch_true, roll_true) @ R_BODY_FROM_CAM

        # Render local satellite patch + DEM around (la_gt, lo_gt)
        fp_half_m = alt_true * math.tan(math.radians(hfov * 0.5)) * 2.2 + 80.0
        patch_px = 512
        patch_gsd = (2.0 * fp_half_m) / float(patch_px)
        sat_p, val_p = maps.render(la_gt, lo_gt, patch_gsd, patch_px, patch_px)
        if float(val_p.mean()) < 0.92:
            continue

        e_lin = (np.arange(patch_px) + 0.5 - patch_px / 2.0) * patch_gsd
        n_lin = (patch_px / 2.0 - np.arange(patch_px) - 0.5) * patch_gsd
        EE, NN = np.meshgrid(e_lin, n_lin)
        gla, glo = geo.local_to_latlon(EE.ravel(), NN.ravel(), la_gt, lo_gt)
        z_patch = np.asarray(dem.sample(gla, glo), dtype=np.float32).reshape(patch_px, patch_px)
        z0 = float(dem.sample(np.array([la_gt]), np.array([lo_gt]))[0])
        if not math.isfinite(z0):
            continue
        z_rel = np.where(np.isfinite(z_patch), z_patch - z0, 0.0).astype(np.float32)

        C_ned = np.array([0.0, 0.0, -alt_true], dtype=np.float64)
        I_persp, V_persp, P_ned, _, _ = raymarch_dem_perspective(
            sat_p, val_p, z_rel, patch_gsd, K, w_s, h_s, R_cam2ned, C_ned
        )
        if float(V_persp.mean()) < 0.85:
            continue

        syn = synthesize_thermal_and_clouds(
            I_persp, V_persp, None, patch_gsd, C_ned, P_ned, cfg, rng, views=("raw",), allow_clouds=False
        )
        th = np.clip(syn["views"]["raw"], 0.0, 1.0)
        th_u8 = np.rint(th * 255.0).astype(np.uint8)
        fn = f"syn_{idx:04d}_{'low' if is_low else 'hi'}.png"
        img_path = syn_img_dir / fn
        cv2.imwrite(str(img_path), th_u8)

        # Simulate realistic unseen-drone IMU/baro jitter + <= 5000 m search prior
        yaw_rep = (yaw_true + float(rng.normal(0.0, 1.8))) % 360.0
        pitch_rep = pitch_true + float(rng.normal(0.0, 1.0))
        roll_rep = roll_true + float(rng.normal(0.0, 1.0))
        alt_rep = max(40.0, alt_true * (1.0 + float(rng.normal(0.0, 0.04))))
        rad = 4800.0 * math.sqrt(float(rng.random()))
        ang = 2.0 * math.pi * float(rng.random())
        la_sc, lo_sc = geo.local_to_latlon(rad * math.cos(ang), rad * math.sin(ang), la_gt, lo_gt)

        meta = {
            "filename": fn,
            "lat_sc": f"{float(la_sc):.8f}",
            "lon_sc": f"{float(lo_sc):.8f}",
            "lat_gtruth": f"{la_gt:.8f}",
            "lon_gtruth": f"{lo_gt:.8f}",
            "alt": f"{alt_rep:.3f}",
            "alt_takeoff_pt_dem": f"{z0:.2f}",
            "yaw": f"{yaw_rep:.4f}",
            "pitch": f"{pitch_rep:.4f}",
            "roll": f"{roll_rep:.4f}",
            "cam_fx": f"{K[0,0]:.4f}",
            "cam_fy": f"{K[1,1]:.4f}",
            "cam_cx": f"{K[0,2]:.4f}",
            "cam_cy": f"{K[1,2]:.4f}",
            "cam_k1": "0", "cam_k2": "0", "cam_k3": "0", "cam_p1": "0", "cam_p2": "0",
        }
        frames.append({"meta": meta, "img_path": str(img_path), "is_low": is_low, "alt_true": alt_true})
        idx += 1
    return frames


def predict_for_site(
    site: str,
    store_dir: Path,
    map_dir: Path,
    models_dir: Path,
    submission_dir: Path,
    repo_root: Path,
    out_dir: Path,
    n_low: int = 60,
    n_high: int = 60,
    seed: int = 2026,
    welch_json: Optional[Path] = None,
) -> Dict[str, Any]:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["SD_MODELS"] = str(models_dir)
    os.environ["SD_MAP"] = str(map_dir)
    for p in (str(submission_dir / "code"), str(repo_root)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from sd import centring, dsmac as sd_dsmac, geo, localise, query, settings, t12_ops

    settings.FINE_SCHEDULE = "t13"
    loc = localise.Localiser(str(store_dir))
    dem = loc.tdem
    tiles_arr = np.load(store_dir / "tiles.npy", mmap_mode="r")
    tokens_arr = np.load(store_dir / "tokens.npy", mmap_mode="r")
    rng = np.random.default_rng(seed)

    print(f"[{site}] Step 1/5: Profiling Map + DEM structure (zero drone data)...", flush=True)
    terrain_prof = _profile_map_and_dem(loc.maps, dem, tiles_arr, tokens_arr, rng)
    print(f"[{site}] Terrain profile: {terrain_prof}", flush=True)

    print(f"[{site}] Step 2/5: Simulating {n_low} <200m + {n_high} >=200m synthetic thermal frames via sim_physics.py...", flush=True)
    syn_frames = _simulate_synthetic_frames(loc.maps, dem, tiles_arr, n_low, n_high, out_dir / f"{site}_syn_imgs", seed + 17)
    print(f"[{site}] Simulated {len(syn_frames)} valid synthetic thermal frames ({time.time()-t_start:.1f}s)", flush=True)

    # Step 3/5: Synthetic query_mean.json (1024-d) + CAEVL vs DSMAC sweep_k & interleave + Rerank weights
    print(f"[{site}] Step 3/5: Deriving query_mean_syn, DSMAC sweep_k/interleave, and rerank weights via verbatim sd.*...", flush=True)
    raw_q_descs = []
    rerank_recs_all, rerank_recs_low, rerank_recs_hi = [], [], []
    caevl_hits = {"low": 0, "hi": 0}
    dsmac_hits = {8: {"low": 0, "hi": 0}, 16: {"low": 0, "hi": 0}, 24: {"low": 0, "hi": 0}, 32: {"low": 0, "hi": 0}}
    n_band = {"low": 0, "hi": 0}
    sweep_hits = {1: 0, 3: 0, 9: 0}
    sweep_n = 0

    fine_pos_inliers, fine_pos_occ = [], []
    fine_neg_inliers_low, fine_neg_occ_low = [], []
    fine_neg_inliers_hi, fine_neg_occ_hi = [], []

    for fi, item in enumerate(syn_frames):
        meta = item["meta"]
        q = query.prepare(meta, item["img_path"])
        la_sc, lo_sc = float(meta["lat_sc"]), float(meta["lon_sc"])
        la_gt, lo_gt = float(meta["lat_gtruth"]), float(meta["lon_gtruth"])
        ce, cn = q["centre_offset_m"]
        fp_lat, fp_lon = geo.local_to_latlon(ce, cn, la_gt, lo_gt)
        band = "low" if item["is_low"] else "hi"
        n_band[band] += 1

        # Raw uncentred CAEVL descriptor for synthetic query_mean
        qt_raw = loc.encoder(q["preview"], q["preview_valid"], query=True)[0]
        raw_q_descs.append(qt_raw.astype(np.float64))

        g = min(loc.levels, key=lambda L: abs(math.log(q["preview_gsd"] / L)))
        tile_m = settings.TILE_PX * g
        hit_r = 0.75 * tile_m
        lats, lons, toks = loc.by_level[g]
        e, n = geo.approx_offsets_m(lats, lons, la_sc, lo_sc)
        rad = settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + tile_m / 2
        near = np.flatnonzero(e * e + n * n <= rad * rad)
        if near.size == 0:
            continue

        # CAEVL retrieval (using current loc.query_descriptor)
        qt = loc.query_descriptor(q["preview"], q["preview_valid"])
        scores = toks[near].astype(np.float32) @ qt
        picked = near[localise.nms_topk(scores, e[near], n[near], tile_m, 128)]
        score_of = dict(zip(near.tolist(), scores.tolist()))
        cands_caevl = [(float(lats[i]), float(lons[i]), score_of[int(i)]) for i in picked]
        if any(geo.haversine_m(c[0], c[1], fp_lat, fp_lon) <= hit_r for c in cands_caevl[:24]):
            caevl_hits[band] += 1

        # Shared flat-field for DSMAC & Rerank (verbatim T12/T13)
        q_grad = t12_ops.ensure_shared_flatfield(q, meta)
        min_gsd_use = 1.6 if item["is_low"] else 3.2
        erode_ks_use = 3 if item["is_low"] else None
        max_spx_use = 7200 if item["is_low"] else None

        # Sweep-k comparison on first 20 low + first 20 high frames
        if (item["is_low"] and n_band["low"] <= 15) or ((not item["is_low"]) and n_band["hi"] <= 15):
            sweep_n += 1
            for sk in (1, 3, 9):
                pk_sk, _ = loc.dsmac(q_grad, g, la_sc, lo_sc, 16, erode_border=True, sweep_k=sk,
                                     min_gsd=min_gsd_use, max_spx=max_spx_use, erode_ks=erode_ks_use)
                if any(geo.haversine_m(p[0], p[1], fp_lat, fp_lon) <= hit_r for p in pk_sk[:16]):
                    sweep_hits[sk] += 1

        # DSMAC k=32 peaks at sweep_k=9
        pk, _ = loc.dsmac(q_grad, g, la_sc, lo_sc, 32, erode_border=True, sweep_k=9,
                          min_gsd=min_gsd_use, max_spx=max_spx_use, erode_ks=erode_ks_use)
        if pk:
            pe, pn = geo.approx_offsets_m(np.array([p[0] for p in pk]), np.array([p[1] for p in pk]), la_sc, lo_sc)
            en, nn = e[near], n[near]
            nearest = [int(np.argmin((en - a) ** 2 + (nn - b) ** 2)) for a, b in zip(pe, pn)]
            pk = [(la, lo, float(scores[j])) for (la, lo, _), j in zip(pk, nearest)]
        for ik in (8, 16, 24, 32):
            if any(geo.haversine_m(p[0], p[1], fp_lat, fp_lon) <= hit_r for p in pk[:ik]):
                dsmac_hits[ik][band] += 1

        # Build pool (interleave il=32) and run verbatim loc.reranker to collect (cos, cfog, rift)
        pool_cands, _ = sd_dsmac.interleave(cands_caevl, pk, 32, tile_m, la_sc, lo_sc)
        pool_cands = pool_cands[:64]
        if len(pool_cands) >= 8:
            _, _ = loc.reranker(q_grad, g, pool_cands)
            sig = loc.reranker.last_signals
            gt_mask = [geo.haversine_m(c[0], c[1], fp_lat, fp_lon) <= hit_r for c in pool_cands]
            if any(gt_mask):
                rec = {
                    "z_cos": _zscore(sig["cos"]),
                    "z_cfog": _zscore(sig["cfog"]),
                    "z_rift": _zscore(sig["rift"]),
                    "gt_mask": gt_mask,
                }
                rerank_recs_all.append(rec)
                (rerank_recs_low if item["is_low"] else rerank_recs_hi).append(rec)

        # Step 4/5 (subset of 25 low + 25 high): Hard-distractor negative + positive fine-gate stress test
        if (item["is_low"] and n_band["low"] <= 25) or ((not item["is_low"]) and n_band["hi"] <= 25):
            qi = q["info"]
            ho, wo = qi["shape"]
            g_m, wc, hc, rw, rh, _ = localise.match_geom(qi, g, margin=0.10, upsample=1.0, long_side=1440)
            qimg = cv2.resize(q["image"], (rw, rh), interpolation=cv2.INTER_AREA if rw <= wo else cv2.INTER_LINEAR)
            qmask = cv2.resize(q["valid"].astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
            # Positive GT tile
            sat_pos, smask_pos = loc.maps.render(fp_lat, fp_lon, g_m, wc, hc)
            if float(smask_pos.mean()) >= 0.4:
                p0, p1, _ = loc.matcher2(qimg, qmask, sat_pos, smask_pos)
                keep = localise.valid_points(p0, qmask, settings.VALID_MARGIN_PX) & localise.valid_points(p1, smask_pos, settings.VALID_MARGIN_PX)
                H, inl = localise.homography(p0[keep], p1[keep])
                nin = int(inl.sum()) if H is not None else 0
                occ = _grid_occupancy(p0[keep][inl], rw, rh) if (H is not None and nin > 0) else 0.0
                fine_pos_inliers.append(nin)
                fine_pos_occ.append(occ)
            # Top-3 hard distractor tiles (> 1.5 * tile_m away from GT)
            negs = [c for c in pool_cands if geo.haversine_m(c[0], c[1], fp_lat, fp_lon) > 1.5 * tile_m][:3]
            for nc in negs:
                sat_n, smask_n = loc.maps.render(nc[0], nc[1], g_m, wc, hc)
                if float(smask_n.mean()) < 0.4:
                    continue
                p0, p1, _ = loc.matcher2(qimg, qmask, sat_n, smask_n)
                keep = localise.valid_points(p0, qmask, settings.VALID_MARGIN_PX) & localise.valid_points(p1, smask_n, settings.VALID_MARGIN_PX)
                H, inl = localise.homography(p0[keep], p1[keep])
                nin = int(inl.sum()) if H is not None else 0
                occ = _grid_occupancy(p0[keep][inl], rw, rh) if (H is not None and nin > 0) else 0.0
                if item["is_low"]:
                    fine_neg_inliers_low.append(nin); fine_neg_occ_low.append(occ)
                else:
                    fine_neg_inliers_hi.append(nin); fine_neg_occ_hi.append(occ)

        if (fi + 1) % 20 == 0:
            print(f"  [{site}] processed {fi+1}/{len(syn_frames)} synthetic frames ({time.time()-t_start:.1f}s)", flush=True)

    # Compute & save synthetic query_mean_syn.json
    mu_syn = np.mean(np.stack(raw_q_descs), axis=0).astype(np.float32)
    enc_w_path = getattr(loc, "_encoder_weights_path", None)
    qmean_syn_payload = {
        "encoder": settings.RETRIEVAL_ENCODER,
        "source": f"synthetic_{site}_n{len(raw_q_descs)}",
        "mean": [round(float(x), 7) for x in mu_syn.tolist()],
        "norm": round(float(np.linalg.norm(mu_syn)), 5),
    }
    if enc_w_path and os.path.isfile(enc_w_path):
        qmean_syn_payload["weights_sha256"] = _sha256_file(Path(enc_w_path))
    qmean_syn_path = out_dir / f"{site}_query_mean_syn.json"
    qmean_syn_path.write_text(json.dumps(qmean_syn_payload))

    # Compare synthetic query_mean cosine vs active store's real query_mean (implementation parity check!)
    real_qmean_cos = None
    if loc.thermal_mean is not None:
        a = mu_syn / max(1e-9, float(np.linalg.norm(mu_syn)))
        b = loc.thermal_mean / max(1e-9, float(np.linalg.norm(loc.thermal_mean)))
        real_qmean_cos = round(float(np.dot(a, b)), 4)

    # Derive rerank weights
    w_all, st_all = _fit_rerank_weights(rerank_recs_all)
    w_low, st_low = _fit_rerank_weights(rerank_recs_low)
    w_hi,  st_hi  = _fit_rerank_weights(rerank_recs_hi)

    # Derive b2_sweep_k (smallest k within 1.5% of best sweep recall)
    best_sk_rec = max(sweep_hits.values()) / max(1, sweep_n)
    pred_sweep_k = 9
    for sk in (1, 3, 9):
        if (sweep_hits[sk] / max(1, sweep_n)) >= best_sk_rec - 0.015:
            pred_sweep_k = sk
            break

    # Derive dsmac_interleave_k per band: smallest ik achieving >= 98% of max DSMAC recall,
    # scaled up when CAEVL recall lags DSMAC recall by > 10pp!
    caevl_r_low = caevl_hits["low"] / max(1, n_band["low"])
    caevl_r_hi  = caevl_hits["hi"]  / max(1, n_band["hi"])
    dsmac_r_low = {ik: dsmac_hits[ik]["low"] / max(1, n_band["low"]) for ik in (8, 16, 24, 32)}
    dsmac_r_hi  = {ik: dsmac_hits[ik]["hi"]  / max(1, n_band["hi"])  for ik in (8, 16, 24, 32)}
    pred_il_low = min((ik for ik in (8, 16, 24, 32) if dsmac_r_low[ik] >= max(dsmac_r_low.values()) - 0.02), default=32)
    if dsmac_r_low[32] - caevl_r_low > 0.10:
        pred_il_low = max(pred_il_low, 24)
    pred_il_hi = min((ik for ik in (8, 16, 24, 32) if dsmac_r_hi[ik] >= max(dsmac_r_hi.values()) - 0.02), default=16)

    # Derive fine_s1_thr & fine_verify_min_occ for 0% FP on synthetic hard distractors
    all_neg_inl = fine_neg_inliers_low + fine_neg_inliers_hi
    all_neg_occ = fine_neg_occ_low + fine_neg_occ_hi
    max_neg_inl = max(all_neg_inl) if all_neg_inl else 0
    max_neg_occ = max(all_neg_occ) if all_neg_occ else 0.0
    # Choose smallest grid point strictly above max synthetic distractor (+ margin)
    pred_s1_thr = next((t for t in (40, 60, 80, 100) if t > max_neg_inl + 10), 80)
    pred_occ    = next((o for o in (0.25, 0.3125, 0.375, 0.4375) if o > max_neg_occ + 0.05), 0.375)

    # Single-frame DEM-relief alt_rel_tol baseline (safe floor 0.12 + DEM relief term)
    dem_iqr = terrain_prof["dem_disc_iqr_median_m"]
    pred_alt_rel_tol = round(min(0.22, max(0.12, 0.10 + 0.5 * dem_iqr / 300.0)), 3)

    # Predicted SD_OVERRIDES JSON (map+DEM derivable parameters + safe defaults for drone-only params)
    predicted_overrides = {
        "FINE_SCHEDULE": "t13",
        "DSMAC_INTERLEAVE": int(pred_il_hi),
        "RERANK_WEIGHTS": list(w_hi),
        "T_BLOCK_OVERRIDES.b2_dsmac_sweep_k": int(pred_sweep_k),
        "T_BLOCK_OVERRIDES.b13_dsmac_interleave": int(pred_il_low),
        "T_BLOCK_OVERRIDES.b13_rerank_weights": list(w_low),
        "T_BLOCK_OVERRIDES.s1_thr": int(pred_s1_thr),
        "T_BLOCK_OVERRIDES.verify_min_grid_occ": float(pred_occ),
        "T_BLOCK_OVERRIDES.verify_alt_rel_tol": float(pred_alt_rel_tol),
    }

    # Implementation parity check against current T13+ defaults and (optional) Welch real-data optima
    t13_cfg = settings.resolve_tier_config("t13")
    parity = {
        "qmean_syn_vs_real_cosine": real_qmean_cos,
        "qmean_syn_norm": qmean_syn_payload["norm"],
        "b2_sweep_k": {"syn_pred": pred_sweep_k, "t13_default": t13_cfg["b2_dsmac_sweep_k"]},
        "dsmac_interleave_hi": {"syn_pred": pred_il_hi, "t13_default": settings.DSMAC_INTERLEAVE},
        "dsmac_interleave_low": {"syn_pred": pred_il_low, "t13_default": t13_cfg["b13_dsmac_interleave"]},
        "rerank_weights_all": {"syn_pred": list(w_all), "t13_default": list(settings.RERANK_WEIGHTS)},
        "rerank_weights_low": {"syn_pred": list(w_low), "t13_default": list(t13_cfg["b13_rerank_weights"])},
        "rerank_weights_hi": {"syn_pred": list(w_hi), "t13_default": list(settings.RERANK_WEIGHTS)},
        "fine_s1_thr": {"syn_pred": pred_s1_thr, "t13_default": t13_cfg["s1_thr"], "max_syn_neg_inl": max_neg_inl},
        "fine_verify_min_occ": {"syn_pred": pred_occ, "t13_default": t13_cfg["verify_min_grid_occ"], "max_syn_neg_occ": round(max_neg_occ, 4)},
        "fine_verify_alt_rel_tol": {"syn_pred": pred_alt_rel_tol, "t13_default": t13_cfg["verify_alt_rel_tol"]},
    }
    if welch_json and welch_json.is_file():
        wd = json.loads(welch_json.read_text())
        k_col = "pokhran_mean" if site.startswith("pok") else "dahisar_mean"
        w_all_m = {r["param"]: r[k_col] for r in wd["all_100"]["params"]}
        w_ge_m  = {r["param"]: r[k_col] for r in wd["ge_200m"]["params"]}
        w_lt_m  = {r["param"]: r[k_col] for r in wd["lt_200m"]["params"]}
        parity["welch_real_optima"] = {
            "b2_sweep_k": {"all": w_all_m["b2_sweep_k"], "ge200": w_ge_m["b2_sweep_k"], "lt200": w_lt_m["b2_sweep_k"]},
            "dsmac_interleave_k": {"all": w_all_m["dsmac_interleave_k"], "ge200": w_ge_m["dsmac_interleave_k"], "lt200": w_lt_m["dsmac_interleave_k"]},
            "rerank_weights_all": [w_all_m["rerank_w_cos"], w_all_m["rerank_w_cfog"], w_all_m["rerank_w_rift"]],
            "rerank_weights_ge200": [w_ge_m["rerank_w_cos"], w_ge_m["rerank_w_cfog"], w_ge_m["rerank_w_rift"]],
            "rerank_weights_lt200": [w_lt_m["rerank_w_cos"], w_lt_m["rerank_w_cfog"], w_lt_m["rerank_w_rift"]],
            "fine_s1_thr": {"all": w_all_m["fine_s1_thr"], "ge200": w_ge_m["fine_s1_thr"], "lt200": w_lt_m["fine_s1_thr"]},
            "fine_verify_min_occ": {"all": w_all_m["fine_verify_min_occ"], "ge200": w_ge_m["fine_verify_min_occ"], "lt200": w_lt_m["fine_verify_min_occ"]},
        }

    report = {
        "site": site,
        "elapsed_s": round(time.time() - t_start, 1),
        "n_syn_total": len(syn_frames),
        "n_band": n_band,
        "terrain_profile": terrain_prof,
        "synthetic_metrics": {
            "caevl_r24_low": round(caevl_r_low, 4),
            "caevl_r24_hi": round(caevl_r_hi, 4),
            "dsmac_recall_low": {str(k): round(v, 4) for k, v in dsmac_r_low.items()},
            "dsmac_recall_hi": {str(k): round(v, 4) for k, v in dsmac_r_hi.items()},
            "sweep_k_recall_at16": {str(k): round(v / max(1, sweep_n), 4) for k, v in sweep_hits.items()},
            "rerank_fit_all": {"weights": list(w_all), **st_all},
            "rerank_fit_low": {"weights": list(w_low), **st_low},
            "rerank_fit_hi": {"weights": list(w_hi), **st_hi},
            "fine_pos_inliers_median": float(np.median(fine_pos_inliers)) if fine_pos_inliers else 0.0,
            "fine_neg_inliers_max": int(max_neg_inl),
            "fine_neg_occ_max": round(float(max_neg_occ), 4),
        },
        "predicted_overrides": predicted_overrides,
        "query_mean_syn_path": str(qmean_syn_path),
        "implementation_parity": parity,
    }
    (out_dir / f"{site}_syn_params.json").write_text(json.dumps(report, indent=2))
    (out_dir / f"{site}_predicted_overrides.json").write_text(json.dumps(predicted_overrides, indent=2))
    print(f"[{site}] DONE in {report['elapsed_s']}s -> {out_dir / f'{site}_syn_params.json'}", flush=True)
    print(f"[{site}] Predicted overrides: {json.dumps(predicted_overrides)}", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser(description="Predict pipeline parameters strictly from Satellite Map + DEM via synthetic LWIR simulation.")
    ap.add_argument("--site", required=True)
    ap.add_argument("--store-dir", required=True)
    ap.add_argument("--map-dir", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--submission-dir", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-low", type=int, default=60)
    ap.add_argument("--n-high", type=int, default=60)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--welch-json", default=None)
    args = ap.parse_args()
    predict_for_site(
        site=args.site,
        store_dir=Path(args.store_dir),
        map_dir=Path(args.map_dir),
        models_dir=Path(args.models_dir),
        submission_dir=Path(args.submission_dir),
        repo_root=Path(args.repo_root),
        out_dir=Path(args.out_dir),
        n_low=args.n_low,
        n_high=args.n_high,
        seed=args.seed,
        welch_json=Path(args.welch_json) if args.welch_json else None,
    )


if __name__ == "__main__":
    main()
