#!/usr/bin/env python3
"""Canonical T8 / T9 / T10 Tune Benchmark, Distractor Stress Test, Manifest Freeze & Single-Shot test-320 Runner.

Usage:
  1. python3 analysis/run_t8_t9_t10_pipeline.py --eval-tune
       Runs T8, T9, and T10 on 180-frame tune (360 runs/tier) + 100-run hard distractor stress test,
       and saves JSON + per-run CSVs to results/tune/.
  2. python3 analysis/run_t8_t9_t10_pipeline.py --freeze
       Freezes frozen/t8_t9_t10_test320_manifest.json strictly from tune (SHA-256 of manifest,
       checkpoint, and all tracked source files).
  3. python3 analysis/run_t8_t9_t10_pipeline.py --eval-test320 --allow-test
       Verifies manifest & file SHA-256s, refuses overwrite if already evaluated (single-shot lock),
       evaluates T8, T9, and T10 once on held-out test-320 (640 runs/tier), computes paired bootstrap
       95% CIs vs T6 and T7, and exports results/test320/t8_t9_t10_test320_summary.json & per-run CSVs.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
INTEGRATION_DIR = THIS_DIR.parent
REPO_ROOT = INTEGRATION_DIR.parent
for _p in (str(INTEGRATION_DIR), str(THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cascade_v2_engine import (  # noqa: E402
    CascadeV2Config,
    CascadeV2Runner,
    EXPECTED_CKPT_REL,
    calibrated_orin_nx_15w_s,
    coarse_orin_nx_15w_s,
    config_t8,
    config_t9,
    config_t10,
    geodesic_m,
    resolve_verified_ckpt,
)
from common import (  # noqa: E402
    ALT_BANDS,
    _load_mods,
    clopper_pearson_upper95,
    paired_bootstrap_frame_diff,
)
from pnp_pose import DemSampler  # noqa: E402

MANIFEST_PATH = INTEGRATION_DIR / "frozen" / "t8_t9_t10_test320_manifest.json"
TUNE_SUMMARY_PATH = INTEGRATION_DIR / "results" / "tune" / "t8_t9_t10_tune_summary.json"
TEST_SUMMARY_PATH = INTEGRATION_DIR / "results" / "test320" / "t8_t9_t10_test320_summary.json"

TRACKED_FILES = [
    "fine_ret_cascade_integration/thermal_preproc.py",
    "fine_ret_cascade_integration/render_compare_pnp.py",
    "fine_ret_cascade_integration/cascade_v2_engine.py",
    "fine_ret_cascade_integration/pnp_pose.py",
    "fine_ret_cascade_integration/common.py",
    "fine_ret_cascade_integration/analysis/run_t8_t9_t10_pipeline.py",
]

# Reproducible 5-fold OOF & full-tune self-supervised Pokhran calibration (ZERO GT, computed on tune)
T10_POKHRAN_CALIB = {
    "method": "datum_free_pass2_ray_dem_1.5x_subpixel_2step_pnp_zero_gt_zero_alt_cut",
    "focal_scale_full": 0.9758,
    "boresight_pitch_full": 0.525,
    "boresight_roll_full": -0.212,
    "focal_scale_oof_folds": {"0": 0.9759, "1": 0.9759, "2": 0.9754, "3": 0.9764, "4": 0.9754},
    "boresight_oof_folds": {
        "0": [0.518, -0.237],
        "1": [0.482, -0.195],
        "2": [0.508, -0.200],
        "3": [0.509, -0.216],
        "4": [0.566, -0.201],
    },
}


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_obj(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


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


def _load_baseline_frame_vec(csv_path: Path, fk: str, pk: str) -> Optional[Tuple[Dict[str, float], float, int]]:
    if not csv_path.exists():
        return None
    by_f: Dict[str, List[float]] = {}
    all_pts: List[float] = []
    wr = 0
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            p = float(r[pk])
            by_f.setdefault(str(r[fk]), []).append(p)
            all_pts.append(p)
            if p < 0:
                wr += 1
    return {k: float(np.mean(v)) for k, v in by_f.items()}, float(np.mean(all_pts)), wr


def _init_runtime():
    mods = _load_mods()
    A, MS, SC, vgeo = mods["A"], mods["MS"], mods["SC"], mods["geo"]
    from cre.vendor.mapsrc import MapSet
    import geometry as G
    import fmc_settings as S

    dem_p = INTEGRATION_DIR / "dem" / "Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif"
    assert dem_p.exists(), f"Missing Copernicus DEM: {dem_p}"
    dem = DemSampler(dem_p, bbox=None)

    paths = MS.paths()
    with open(Path(paths["processed_dir"]) / "map_index.json") as f:
        maps = MapSet.from_index(json.load(f), paths["sat_dir"], paths["processed_dir"])

    ckpt_p, ckpt_sha = resolve_verified_ckpt(REPO_ROOT)
    matcher = A.get_matcher(
        f"fre|disk|official|{ckpt_p}",
        {"adaptive": False, "max_kp": 2048, "fp16": True, "subpixel": False, "disk_weights": "epipolar"},
    )
    runner = CascadeV2Runner(matcher, maps, dem, mods, G, S)
    return runner, mods, ckpt_sha


def _summarize_tier(
    tier: str,
    rows: List[Dict[str, Any]],
    ref_t6: Optional[Dict[str, float]] = None,
    ref_t7: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    pts = np.asarray([r["pts"] for r in rows], np.float64)
    ans = np.asarray([r["answered"] for r in rows], bool)
    errs = np.asarray([r["err_m"] for r in rows], np.float64)
    wr = int(sum(1 for r in rows if r["wr"]))
    jf = [float(r["jt_fine_s"]) for r in rows]
    je = [float(r["jt_e2e_s"]) for r in rows]
    stages: Dict[str, int] = {}
    for r in rows:
        stages[r["stage"]] = stages.get(r["stage"], 0) + 1
    by_band = {
        b: float(np.mean([r["pts"] for r in rows if r["band"] == b]))
        for b in ALT_BANDS
    }
    no_gt_rows = [r for r in rows if r["no_gt"]]
    no_gt_wr = sum(1 for r in no_gt_rows if r["wr"])
    out: Dict[str, Any] = {
        "tier": tier,
        "n_runs": len(rows),
        "avg_pts": float(pts.mean()),
        "wrong_cnt": wr,
        "wrong_pct": 100.0 * wr / len(rows),
        "answered_cnt": int(ans.sum()),
        "answered_pct": 100.0 * float(ans.mean()),
        "p10_cnt": int((pts == 10.0).sum()),
        "p10_pct": 100.0 * float((pts == 10.0).mean()),
        "p6_cnt": int((pts == 6.0).sum()),
        "p3_cnt": int((pts == 3.0).sum()),
        "p0_ans_cnt": int(((pts == 0.0) & ans).sum()),
        "med_err_m": float(np.nanmedian(errs[ans])) if ans.any() else float("nan"),
        "by_band": by_band,
        "stages": stages,
        "jetson_fine_mean_s": float(np.mean(jf)),
        "jetson_fine_p95_s": float(np.percentile(jf, 95)),
        "jetson_fine_max_s": float(np.max(jf)),
        "jetson_e2e_mean_s": float(np.mean(je)),
        "jetson_e2e_p95_s": float(np.percentile(je, 95)),
        "jetson_e2e_max_s": float(np.max(je)),
        "no_gt_cnt": len(no_gt_rows),
        "no_gt_wrong_cnt": no_gt_wr,
    }
    fids = sorted({r["fid"] for r in rows})
    fvec = np.array([float(np.mean([r["pts"] for r in rows if r["fid"] == f])) for f in fids])
    if ref_t6 is not None and all(f in ref_t6 for f in fids):
        r6 = np.array([ref_t6[f] for f in fids])
        out["bootstrap_vs_t6"] = paired_bootstrap_frame_diff(fvec, r6, n_boot=2000, seed=42)
    if ref_t7 is not None and all(f in ref_t7 for f in fids):
        r7 = np.array([ref_t7[f] for f in fids])
        out["bootstrap_vs_t7"] = paired_bootstrap_frame_diff(fvec, r7, n_boot=2000, seed=42)

    print(f"\n================ {tier} ================", flush=True)
    print(f"  Avg Points : {out['avg_pts']:.4f} / 10.000 | Answered: {out['answered_cnt']}/{out['n_runs']} ({out['answered_pct']:.1f}%) | Wrong: {wr}/{out['n_runs']} ({out['wrong_pct']:.2f}%)", flush=True)
    print(f"  Breakdown  : +10={out['p10_cnt']} ({out['p10_pct']:.1f}%) +6={out['p6_cnt']} +3={out['p3_cnt']} 0(ans)={out['p0_ans_cnt']} -20={wr} | MedErr={out['med_err_m']:.2f}m", flush=True)
    print(f"  By Band    : " + "  ".join(f"{b}={by_band[b]:.3f}" for b in ALT_BANDS), flush=True)
    print(f"  Stages     : {stages}", flush=True)
    print(f"  Orin Fine  : mean={out['jetson_fine_mean_s']:.2f}s  p95={out['jetson_fine_p95_s']:.2f}s  max={out['jetson_fine_max_s']:.2f}s", flush=True)
    print(f"  Orin E2E   : mean={out['jetson_e2e_mean_s']:.2f}s  p95={out['jetson_e2e_p95_s']:.2f}s  max={out['jetson_e2e_max_s']:.2f}s", flush=True)
    if "bootstrap_vs_t6" in out:
        b6 = out["bootstrap_vs_t6"]
        print(f"  vs T6      : delta={b6['mean']:+.3f}  95% CI=[{b6['ci95_lo']:+.3f}, {b6['ci95_hi']:+.3f}]  P(>=0)={b6['p_ge0']*100:.2f}%", flush=True)
    if "bootstrap_vs_t7" in out:
        b7 = out["bootstrap_vs_t7"]
        print(f"  vs T7      : delta={b7['mean']:+.3f}  95% CI=[{b7['ci95_lo']:+.3f}, {b7['ci95_hi']:+.3f}]  P(>=0)={b7['p_ge0']*100:.2f}%", flush=True)
    return out


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "fid", "lid", "band", "alt", "sig", "answered", "stage", "cand_idx",
        "est_lat", "est_lon", "err_m", "pts", "wr", "no_gt", "inliers", "reproj_px",
        "jt_fine_s", "jt_coarse_s", "jt_e2e_s", "wall_s",
    ]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in cols})


def _eval_split(
    split: str,
    runner: CascadeV2Runner,
    mods: Dict[str, Any],
    tier_cfgs_fn,
    csv_dir: Path,
    ref_t6: Optional[Dict[str, float]] = None,
    ref_t7: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    MS, SC, vgeo = mods["MS"], mods["SC"], mods["geo"]
    frames = list(MS.frames(split))
    fids_sorted = sorted(str(ctx["frame_id"]) for ctx, _ in frames)
    fid_to_fold = {f: i % 5 for i, f in enumerate(fids_sorted)}

    results_by_tier: Dict[str, List[Dict[str, Any]]] = {"T8": [], "T9": [], "T10": []}
    t0 = time.time()

    for fi, (ctx, L) in enumerate(frames):
        fid = str(ctx["frame_id"])
        fold = fid_to_fold[fid]
        alt_m = float(ctx["alt"])
        sig = float(SC.reference_sigma(alt_m, float(ctx["cam_fx"])))
        glat, glon = float(ctx["lat_gt"]), float(ctx["lon_gt"])
        band = MS.GROUPS[ctx["band"]]
        tile_m = float(ctx["tile_m"])
        fcache: Dict[str, Any] = {}  # Safely shared across T8/T9/T10 (cand_memo stores only north-up matches!)

        # True footprint center from coarse meta if available, else camera GT
        tla, tlo = glat, glon
        if "lat_fp" in ctx and "lon_fp" in ctx:
            tla, tlo = float(ctx["lat_fp"]), float(ctx["lon_fp"])

        list_pairs = []
        for ci, c in enumerate(MS.COARSES):
            s24 = SC._select(L, c, 24)
            las, los = vgeo.local_to_latlon(L["pos"][s24, 0], L["pos"][s24, 1], ctx["lat_sc"], ctx["lon_sc"])
            n_pool_est = min(128, int(len(L["pos"])))
            list_pairs.append((f"list_{ci}", [(float(la), float(lo)) for la, lo in zip(las, los)], n_pool_est))

        cfgs = tier_cfgs_fn(fold)
        for tier in ("T8", "T9", "T10"):
            cfg = cfgs[tier]
            max_k = cfg.s2b_k_tail_max if cfg.s2b_enabled else cfg.s1_k
            for lid, cands, n_pool in list_pairs:
                no_gt = all(
                    min(geodesic_m(la, lo, tla, tlo), geodesic_m(la, lo, glat, glon)) > 0.75 * tile_m
                    for la, lo in cands[:max_k]
                )
                out = runner.run_on_list(ctx, cands, cfg, fcache)
                err = geodesic_m(out["est_lat"], out["est_lon"], glat, glon) if out["answered"] else float("nan")
                pts = _score_pts(err, sig) if out["answered"] else 0.0
                jt_fine = calibrated_orin_nx_15w_s(out["ops"])
                jt_coarse = coarse_orin_nx_15w_s(alt_m, n_pool=n_pool, use_dsmac=True)
                results_by_tier[tier].append({
                    "fid": fid, "lid": lid, "band": band, "alt": alt_m, "sig": sig,
                    "answered": out["answered"], "stage": out["stage"], "cand_idx": out["cand_idx"],
                    "est_lat": out["est_lat"], "est_lon": out["est_lon"],
                    "err_m": err, "pts": pts, "wr": bool(pts < 0), "no_gt": no_gt,
                    "inliers": out["inliers"], "reproj_px": out["reproj_px"],
                    "jt_fine_s": jt_fine, "jt_coarse_s": jt_coarse,
                    "jt_e2e_s": jt_fine + jt_coarse, "wall_s": out["wall_s"],
                })
        if (fi + 1) % 40 == 0 or (fi + 1) == len(frames):
            print(f"  [{split}] {fi + 1}/{len(frames)} frames ({time.time() - t0:.1f}s) | " +
                  "  ".join(f"{t}={np.mean([r['pts'] for r in results_by_tier[t]]):.3f}({sum(r['wr'] for r in results_by_tier[t])}w)" for t in ("T8", "T9", "T10")),
                  flush=True)

    summaries: Dict[str, Any] = {}
    for tier in ("T8", "T9", "T10"):
        _write_csv(csv_dir / f"{tier.lower()}_per_run_{split}.csv", results_by_tier[tier])
        summaries[tier] = _summarize_tier(tier, results_by_tier[tier], ref_t6=ref_t6, ref_t7=ref_t7)
    return summaries


def _run_distractor_stress_tune(
    runner: CascadeV2Runner, mods: Dict[str, Any], n_runs: int = 100
) -> Dict[str, Any]:
    """Refilled hard distractor stress test on tune (all candidates > 1.5*tile_m from true location)."""
    MS, SC, vgeo = mods["MS"], mods["SC"], mods["geo"]
    frames = list(MS.frames("tune"))
    fids_sorted = sorted(str(ctx["frame_id"]) for ctx, _ in frames)
    fid_to_fold = {f: i % 5 for i, f in enumerate(fids_sorted)}

    # Build deterministic 100-run stratified pool across tune frames
    by_band: Dict[str, List[Tuple[Any, Any, int]]] = {}
    for ctx, L in frames:
        b = MS.GROUPS[ctx["band"]]
        for ci in range(len(MS.COARSES)):
            by_band.setdefault(b, []).append((ctx, L, ci))
    rng = np.random.default_rng(12345)
    selected: List[Tuple[Any, Any, int]] = []
    # Prefer unique frames first across bands (25 per band where available)
    seen_fids = set()
    for b in ALT_BANDS:
        pool = by_band.get(b, [])
        order = rng.permutation(len(pool))
        cnt = 0
        for idx in order:
            ctx, L, ci = pool[int(idx)]
            fid = str(ctx["frame_id"])
            if fid not in seen_fids:
                selected.append((ctx, L, ci))
                seen_fids.add(fid)
                cnt += 1
                if cnt >= 25:
                    break
    if len(selected) < n_runs:
        all_items = [x for b in ALT_BANDS for x in by_band.get(b, [])]
        for idx in rng.permutation(len(all_items)):
            item = all_items[int(idx)]
            if (str(item[0]["frame_id"]), item[2]) not in {(str(s[0]["frame_id"]), s[2]) for s in selected}:
                selected.append(item)
                if len(selected) >= n_runs:
                    break
    selected = selected[:n_runs]

    out_summary: Dict[str, Any] = {}
    res_by_tier: Dict[str, List[Dict[str, Any]]] = {"T8": [], "T9": [], "T10": []}
    t0 = time.time()
    for si, (ctx, L, ci) in enumerate(selected):
        fid = str(ctx["frame_id"])
        fold = fid_to_fold[fid]
        alt_m = float(ctx["alt"])
        tile_m = float(ctx["tile_m"])
        glat, glon = float(ctx["lat_gt"]), float(ctx["lon_gt"])
        c = MS.COARSES[ci]
        s_all = SC._select(L, c, min(128, len(L["pos"])))
        las, los = vgeo.local_to_latlon(L["pos"][s_all, 0], L["pos"][s_all, 1], ctx["lat_sc"], ctx["lon_sc"])
        far_cands = [
            (float(la), float(lo))
            for la, lo in zip(las, los)
            if geodesic_m(float(la), float(lo), glat, glon) > 1.5 * tile_m
        ][:22]
        fcache: Dict[str, Any] = {}
        fs = float(T10_POKHRAN_CALIB["focal_scale_oof_folds"][str(fold)])
        bp, br = T10_POKHRAN_CALIB["boresight_oof_folds"][str(fold)]
        cfgs = {"T8": config_t8(), "T9": config_t9(), "T10": config_t10(bp, br, fs)}
        for tier in ("T8", "T9", "T10"):
            out = runner.run_on_list(ctx, far_cands, cfgs[tier], fcache)
            res_by_tier[tier].append({
                "fid": fid, "answered": out["answered"], "stage": out["stage"],
                "inliers": out["inliers"], "reproj_px": out["reproj_px"],
                "n_cands": len(far_cands),
                "jt_fine_s": calibrated_orin_nx_15w_s(out["ops"]),
            })
        if (si + 1) % 25 == 0:
            print(f"  [distractor-100] {si + 1}/{len(selected)} ({time.time() - t0:.1f}s) | " +
                  "  ".join(f"{t}_fp={sum(r['answered'] for r in res_by_tier[t])}" for t in ("T8", "T9", "T10")),
                  flush=True)

    for tier in ("T8", "T9", "T10"):
        rs = res_by_tier[tier]
        fp = sum(1 for r in rs if r["answered"])
        ufids = {}
        for r in rs:
            ufids[r["fid"]] = ufids.get(r["fid"], False) or bool(r["answered"])
        fp_u = sum(1 for v in ufids.values() if v)
        out_summary[tier] = {
            "n_runs": len(rs),
            "fp": fp,
            "ub95_pct": 100.0 * clopper_pearson_upper95(fp, len(rs)),
            "n_unique_frames": len(ufids),
            "fp_unique_frames": fp_u,
            "ub95_unique_pct": 100.0 * clopper_pearson_upper95(fp_u, len(ufids)),
            "min_cands": int(min(r["n_cands"] for r in rs)),
            "med_cands": float(np.median([r["n_cands"] for r in rs])),
            "jetson_fine_mean_s": float(np.mean([r["jt_fine_s"] for r in rs])),
            "jetson_fine_p95_s": float(np.percentile([r["jt_fine_s"] for r in rs], 95)),
            "jetson_fine_max_s": float(np.max([r["jt_fine_s"] for r in rs])),
            "fp_details": [r for r in rs if r["answered"]],
        }
        print(f"  [DISTRACTOR {tier}] {fp}/{len(rs)} FP (UB95<={out_summary[tier]['ub95_pct']:.2f}%) | "
              f"unique={fp_u}/{len(ufids)} | Fine max={out_summary[tier]['jetson_fine_max_s']:.2f}s", flush=True)
    return out_summary


def cmd_eval_tune() -> None:
    runner, mods, ckpt_sha = _init_runtime()

    def _tune_cfgs(fold: int) -> Dict[str, CascadeV2Config]:
        fs = float(T10_POKHRAN_CALIB["focal_scale_oof_folds"][str(fold)])
        bp, br = T10_POKHRAN_CALIB["boresight_oof_folds"][str(fold)]
        return {"T8": config_t8(), "T9": config_t9(), "T10": config_t10(bp, br, fs)}

    csv_dir = INTEGRATION_DIR / "results" / "tune" / "csv"
    tune_tiers = _eval_split("tune", runner, mods, _tune_cfgs, csv_dir)
    dist = _run_distractor_stress_tune(runner, mods, n_runs=100)

    payload = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ckpt_sha256": ckpt_sha,
        "tiers": tune_tiers,
        "distractor_stress_100": dist,
    }
    TUNE_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    TUNE_SUMMARY_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n[SAVED] {TUNE_SUMMARY_PATH}", flush=True)


def cmd_freeze() -> None:
    assert TUNE_SUMMARY_PATH.exists(), f"Run --eval-tune first! Missing {TUNE_SUMMARY_PATH}"
    tune_blob = json.loads(TUNE_SUMMARY_PATH.read_text())
    _, ckpt_sha = resolve_verified_ckpt(REPO_ROOT)

    c8 = config_t8()
    c9 = config_t9()
    c10 = config_t10(
        boresight_pitch_deg=float(T10_POKHRAN_CALIB["boresight_pitch_full"]),
        boresight_roll_deg=float(T10_POKHRAN_CALIB["boresight_roll_full"]),
        focal_scale=float(T10_POKHRAN_CALIB["focal_scale_full"]),
    )
    file_hashes = {rel: _sha256_file(REPO_ROOT / rel) for rel in TRACKED_FILES}
    payload = {
        "schema_version": "t8_t9_t10_canonical_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "anti_leakage_attestation": (
            "T8 and T9 use ZERO Pokhran boresight/focal_scale hardcodes and ZERO test-320 inspection. "
            "T10 freezes full-tune self-supervised Pokhran calibration (ZERO GT) + full Lab-V9 config strictly from tune."
        ),
        "model_spec": {
            "primary_matcher": "ONE single Epipolar DISK + 9-layer LightGlue (fp16, 49 MB VRAM, 0 MB extra weights)",
            "ckpt_rel": EXPECTED_CKPT_REL,
            "ckpt_sha256": ckpt_sha,
            "coarse_lists": "Untouched OrigCoarse (H_heldout + I_heldout)",
            "retraining_or_finetuning": False,
            "altitude_conditioned_thresholds": False,
        },
        "t10_pokhran_calibration": T10_POKHRAN_CALIB,
        "frozen_configs": {
            "T8": dataclasses.asdict(c8),
            "T9": dataclasses.asdict(c9),
            "T10": dataclasses.asdict(c10),
        },
        "tune_verification_summary": tune_blob,
        "tracked_file_sha256": file_hashes,
    }
    manifest = {**payload, "manifest_sha256": _sha256_obj(payload)}
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[FROZEN] {MANIFEST_PATH}")
    print(f"  manifest_sha256 = {manifest['manifest_sha256']}")
    print(f"  ckpt_sha256     = {ckpt_sha}")


def cmd_eval_test320(allow_test: bool) -> None:
    if not allow_test:
        raise SystemExit("Refusing to evaluate held-out test-320 without --allow-test flag.")
    if TEST_SUMMARY_PATH.exists():
        raise SystemExit(f"Single-shot lock: {TEST_SUMMARY_PATH} already exists! Refusing to re-run.")
    assert MANIFEST_PATH.exists(), f"Missing frozen manifest: {MANIFEST_PATH}"
    manifest = json.loads(MANIFEST_PATH.read_text())
    expected_sha = manifest["manifest_sha256"]
    payload = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    assert _sha256_obj(payload) == expected_sha, "Manifest SHA-256 mismatch!"
    _, ckpt_sha = resolve_verified_ckpt(REPO_ROOT)
    assert ckpt_sha == manifest["model_spec"]["ckpt_sha256"], "Checkpoint SHA-256 mismatch!"
    for rel, sha_exp in manifest["tracked_file_sha256"].items():
        assert _sha256_file(REPO_ROOT / rel) == sha_exp, f"Source file tampered after freeze: {rel}"
    print(f"[VERIFIED] Manifest, checkpoint & all {len(manifest['tracked_file_sha256'])} source files match SHA-256: {expected_sha[:16]}...", flush=True)

    runner, mods, _ = _init_runtime()
    fc = manifest["frozen_configs"]
    frozen_cfgs = {t: CascadeV2Config(**fc[t]) for t in ("T8", "T9", "T10")}

    t6_ref = _load_baseline_frame_vec(INTEGRATION_DIR / "results" / "test320" / "csv" / "t6_per_run_test320.csv", "frame_id", "t6_pts")
    t7_ref = _load_baseline_frame_vec(INTEGRATION_DIR / "results" / "test320" / "csv" / "t7_per_run_test320.csv", "frame_id", "pts")

    csv_dir = INTEGRATION_DIR / "results" / "test320" / "csv"
    test_tiers = _eval_split(
        "test", runner, mods, lambda _fold: frozen_cfgs, csv_dir,
        ref_t6=t6_ref[0] if t6_ref else None,
        ref_t7=t7_ref[0] if t7_ref else None,
    )

    out_blob = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_path": str(MANIFEST_PATH.relative_to(REPO_ROOT)),
        "manifest_sha256": expected_sha,
        "ref_t6_avg_pts": t6_ref[1] if t6_ref else None,
        "ref_t6_wrong_cnt": t6_ref[2] if t6_ref else None,
        "ref_t7_avg_pts": t7_ref[1] if t7_ref else None,
        "ref_t7_wrong_cnt": t7_ref[2] if t7_ref else None,
        "tiers": test_tiers,
    }
    TEST_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEST_SUMMARY_PATH.write_text(json.dumps(out_blob, indent=2) + "\n")
    print(f"\n[SAVED SINGLE-SHOT TEST-320] {TEST_SUMMARY_PATH}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-tune", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--eval-test320", action="store_true")
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()
    if args.eval_tune:
        cmd_eval_tune()
    if args.freeze:
        cmd_freeze()
    if args.eval_test320:
        cmd_eval_test320(allow_test=args.allow_test)


if __name__ == "__main__":
    main()
