#!/usr/bin/env python3
"""Run ablations A1-A7 strictly on the 180-frame tuning split (360 runs).

Outputs:
  fine_ret_cascade_integration/results/tune/ablations_tune.json
  fine_ret_cascade_integration/results/tune/funnels/*.csv
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
INTEGRATION_DIR = THIS_DIR.parent
if str(INTEGRATION_DIR) not in sys.path:
    sys.path.insert(0, str(INTEGRATION_DIR))

from common import (  # noqa: E402
    ALL_THRS,
    ALT_BANDS,
    FRE_DIR,
    REPO_ROOT,
    MergedCascadeConfig,
    _funnel_from_cache,
    _load_mods,
    atomic_write_json,
    compute_inlier_top4_rows_by_fid,
    decide_merged,
    ensure_arm_cached,
    ensure_custom_rows_matcher_cached,
    ensure_subset_matcher_cached,
    eval_cv5,
    eval_distractor_stress,
    evaluate_cascade_on_split,
    file_sha256,
    half_tile_sep_m,
    load_split_caches,
    project_union_cache,
    rank_candidates_by_s1_inliers,
    register_mp_disk,
    run_nadir_refine_for_winners,
    select_stage1_postcheck,
    slice_projected,
    strip_private,
    sweep_stage1_thresholds,
)

RESULTS_TUNE_DIR = INTEGRATION_DIR / "results" / "tune"
FUNNELS_DIR = RESULTS_TUNE_DIR / "funnels"
OUT_JSON = RESULTS_TUNE_DIR / "ablations_tune.json"

EPIP_RUN_DIR = FRE_DIR / "runs" / "lg_disk_epipolar_v1"
XOFTR_CKPT_DEFAULT = REPO_ROOT / "refdata" / "jetson_models" / "xoftr" / "weights_xoftr_640.ckpt"

REFINE_THRS = (30, 60, 80, 100)
B_INSIDE_THRS = (80, 100, 120)
LOW_RATIO_THRS = (35, 40, 50)
LOW_RATIO_MINS = (1.8, 2.0, 2.5)
STAGE2_DEPLOY_KS = (2, 4)
STAGE2_DIAG_KS = (8, 16)
STAGE2_THRS = (60, 80, 100, 120)
XOFTR_THRS = (25, 30, 35)
XOFTR_RATIOS = (1.3, 1.4, 1.5)
ALIKED_THRS = (30, 40, 60, 80)
ALIKED_RATIOS = (1.3, 1.4, 1.5)


def _pick_stage1_threshold(sweep: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
    """Pick safe threshold (wrong_pct <= 0.5), preferring 0.00% wrong on a flat plateau (thr +/- 20)."""
    by_thr = sweep["by_thr"]
    safe = [t for t in ALL_THRS if by_thr[str(t)]["wrong_pct"] <= 0.5]
    if not safe:
        best_t = max(ALL_THRS, key=lambda t: by_thr[str(t)]["avg_pts"])
        return int(best_t), by_thr[str(best_t)]

    def plateau_support(t: int) -> int:
        pts_t = by_thr[str(t)]["avg_pts"]
        cnt = 0
        for nb in ALL_THRS:
            if nb != t and abs(nb - t) <= 20:
                b = by_thr[str(nb)]
                if b["wrong_pct"] <= 0.5 and abs(b["avg_pts"] - pts_t) <= 0.05:
                    cnt += 1
        return cnt

    # Prefer highest safe score; within 0.02 pts prefer 0 wrong, then flat plateau, then higher thr
    max_pts = max(by_thr[str(t)]["avg_pts"] for t in safe)
    near_top = [t for t in safe if by_thr[str(t)]["avg_pts"] >= max_pts - 0.02]
    zero_near = [t for t in near_top if by_thr[str(t)]["wrong_cnt"] == 0]
    pool = zero_near if zero_near else near_top
    best_t = max(
        pool,
        key=lambda t: (
            by_thr[str(t)]["avg_pts"],
            plateau_support(t),
            t,
        ),
    )
    return int(best_t), by_thr[str(best_t)]


def _build_stage3_records_and_cv_frames(
    mods,
    split: str,
    z1_map: Mapping[str, Mapping[str, Any]],
    z2_map: Optional[Mapping[str, Mapping[str, Any]]],
    z3_map: Mapping[str, Mapping[str, Any]],
    base_cfg: MergedCascadeConfig,
    ref_map: Optional[Mapping[tuple[str, str], Mapping[str, Any]]],
    refine_thr: int,
    refine_stages: Sequence[str],
    extra_stage3_map: Optional[Mapping[str, Mapping[str, Any]]] = None,
    extra_stage3_cfg: Optional[MergedCascadeConfig] = None,
    k_cap: int = 4,
    rank_mode: str = "coarse_top4",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build distractor stress-test records and 5-fold frame-level CV inputs for Stage-3 evaluation.

    Supports both `rank_mode='coarse_top4'` (coarse rank) and `rank_mode='inlier_top4'`
    (descending Stage-1 inliers, tie-broken by coarse rank).
    """
    MS, SC, FM = mods["MS"], mods["SC"], mods["FM"]
    ref_set = set(refine_stages)
    stress_records: list[dict[str, Any]] = []
    frame_runs: list[dict[str, Any]] = []

    for ctx, L in MS.frames(split):
        fid = str(ctx["frame_id"])
        sigma = float(SC.reference_sigma(float(ctx["alt"]), float(ctx["cam_fx"])))
        glat, glon = float(ctx["lat_gt"]), float(ctx["lon_gt"])
        n_union = len(L["pos"])

        z1 = z1_map.get(fid)
        z2 = z2_map.get(fid) if z2_map is not None else None
        z3 = z3_map.get(fid)
        if z3 is None:
            continue
        proj_z1 = project_union_cache(z1, n_union) if z1 is not None else None
        proj_z3 = project_union_cache(z3, n_union)

        truth_row: Optional[int] = None
        if z1 is not None and z1.get("funnel") is not None:
            tr = json.loads(str(z1["funnel"])).get("truth")
            if tr is not None and "row" in tr:
                truth_row = int(tr["row"])

        def _make_err_fn(glat_=glat, glon_=glon):
            return lambda la, lo: float(np.asarray(SC.geodesic_m(la, lo, glat_, glon_)).reshape(-1)[0])

        def _make_pts_fn(glat_=glat, glon_=glon, sig_=sigma):
            def _fn(la: float, lo: float) -> tuple[float, bool]:
                em = float(np.asarray(SC.geodesic_m(la, lo, glat_, glon_)).reshape(-1)[0])
                return float(SC.points(em, sig_)), bool(em > 8.0 * sig_)
            return _fn

        err_fn = _make_err_fn()
        pts_fn = _make_pts_fn()
        runs_for_frame: list[dict[str, Any]] = []

        z_extra = extra_stage3_map.get(fid) if extra_stage3_map is not None else None

        for c in MS.COARSES:
            sel1 = SC._select(L, c, base_cfg.stage1_k)
            sel2 = SC._select(L, c, base_cfg.stage2_k)
            sel_ex = SC._select(L, c, extra_stage3_cfg.stage3_k) if extra_stage3_cfg is not None else SC._select(L, c, k_cap)
            if rank_mode == "inlier_top4" and proj_z1 is not None:
                sub1 = slice_projected(proj_z1, sel1)
                sel4 = rank_candidates_by_s1_inliers(sub1, sel1, k_out=k_cap)
            else:
                sel4 = SC._select(L, c, k_cap)

            if extra_stage3_cfg is not None:
                dec = decide_merged(z1, z2, z_extra, n_union, sel1, sel2, sel_ex, extra_stage3_cfg)
            else:
                dec = decide_merged(z1, z2, None, n_union, sel1, sel2, sel4, base_cfg)

            if dec.answered:
                lat_u, lon_u = dec.est_lat, dec.est_lon
                if ref_map is not None and dec.stage in ref_set:
                    r = ref_map.get((fid, c))
                    if r is not None and np.isfinite(r["lat"]) and np.isfinite(r["lon"]):
                        other = (int(r["fail"]) & ~int(FM.B_INLIERS)) if int(r["fail"]) >= 0 else 1
                        if other == 0 and int(r["inliers"]) >= int(refine_thr):
                            lat_u, lon_u = float(r["lat"]), float(r["lon"])
                base_pts, base_wrong = pts_fn(lat_u, lon_u)
            else:
                base_pts, base_wrong = 0.0, False

            ht_m = half_tile_sep_m(float(ctx["alt"]), float(ctx["cam_fx"]))
            stress_records.append(
                {
                    "frame_id": fid,
                    "coarse": c,
                    "sel4": sel4.tolist(),
                    "truth_row": truth_row,
                    "proj_z3": proj_z3,
                    "sigma_m": sigma,
                    "half_tile_m": ht_m,
                    "err_fn": err_fn,
                }
            )
            runs_for_frame.append(
                {
                    "coarse": c,
                    "base_answered": dec.answered,
                    "base_pts": base_pts,
                    "base_wrong": base_wrong,
                    "sel4": sel4.tolist(),
                    "proj_z3": proj_z3,
                    "half_tile_m": ht_m,
                    "pts_fn": pts_fn,
                }
            )

        frame_runs.append({"frame_id": fid, "runs": runs_for_frame})

    return stress_records, frame_runs


def _evaluate_stage3_grid(
    mods,
    split: str,
    z1_map: Mapping[str, Mapping[str, Any]],
    z2_map: Optional[Mapping[str, Mapping[str, Any]]],
    z3_map: Mapping[str, Mapping[str, Any]],
    base_cfg: MergedCascadeConfig,
    base_eval: Mapping[str, Any],
    *,
    s1_adaptive: bool,
    ref_map: Optional[Mapping[tuple[str, str], Mapping[str, Any]]],
    refine_thr: int,
    refine_stages: Sequence[str],
    stage3_kind: str,
    mode: str,
    thr_grid: Sequence[int],
    ratio_grid: Sequence[float],
    stress_records: Sequence[Mapping[str, Any]],
    cv_frame_runs: Sequence[Mapping[str, Any]],
    k_cap: int = 4,
    rank_mode: str = "coarse_top4",
    spatial_dedup: bool = False,
    extra_upstream_pts: Optional[Mapping[tuple[str, str], tuple[bool, float, bool]]] = None,
) -> dict[str, Any]:
    """Run grid sweep + distractor stress test (with 95% UB) + 5-fold CV + promotion gate for a Stage-3 fallback."""
    base_pts = float(base_eval["avg_pts"])
    base_wr = int(base_eval["wrong_cnt"])

    ratios_eff = (0.0,) if mode == "first_accepted" else tuple(float(r) for r in ratio_grid)
    grid: dict[str, dict[str, Any]] = {}
    stress_by_key: dict[str, dict[str, Any]] = {}

    for t in thr_grid:
        for mr in ratios_eff:
            key = f"t{t}" if mode == "first_accepted" else f"t{t}_r{mr:.1f}"
            st = eval_distractor_stress(
                stress_records, thr=int(t), min_ratio=float(mr), k_cap=k_cap, mode=mode, spatial_dedup=spatial_dedup
            )
            stress_by_key[key] = st

            if extra_upstream_pts is None:
                cfg3 = MergedCascadeConfig(
                    stage1_k=base_cfg.stage1_k,
                    stage1_thr=base_cfg.stage1_thr,
                    s1_b_inside_enabled=base_cfg.s1_b_inside_enabled,
                    s1_b_inside_thr=base_cfg.s1_b_inside_thr,
                    s1_low_ratio_enabled=base_cfg.s1_low_ratio_enabled,
                    s1_low_thr=base_cfg.s1_low_thr,
                    s1_low_min_ratio=base_cfg.s1_low_min_ratio,
                    stage2_enabled=base_cfg.stage2_enabled,
                    stage2_k=base_cfg.stage2_k,
                    stage2_thr=base_cfg.stage2_thr,
                    stage2_rank_mode=base_cfg.stage2_rank_mode,
                    stage3_enabled=True,
                    stage3_k=k_cap,
                    stage3_thr=int(t),
                    stage3_min_ratio=float(mr),
                    stage3_mode=mode,
                    stage3_rank_mode=rank_mode,
                    stage3_ratio_spatial_dedup=bool(spatial_dedup),
                )
                ev = evaluate_cascade_on_split(
                    mods, split, z1_map, z2_map, z3_map, cfg3,
                    s1_adaptive=s1_adaptive, ref_map=ref_map, refine_thr=refine_thr,
                    refine_stages=refine_stages, stage3_kind=stage3_kind,
                )
                ev_clean = strip_private(ev)
                ev_clean["delta_vs_base"] = round(float(ev_clean["avg_pts"]) - base_pts, 3)
                ev_clean["new_wrong"] = int(ev_clean["wrong_cnt"]) - base_wr
            else:
                # 4th-stage evaluation (ALIKED atop XoFTR misses) directly from cv_frame_runs
                from common import select_stage1, select_stage2_xoftr, slice_projected

                pts_l, ans_l, wr_l, s3_res = [], [], [], 0
                for fr in cv_frame_runs:
                    for run in fr["runs"]:
                        if run["base_answered"]:
                            pts_l.append(float(run["base_pts"]))
                            ans_l.append(True)
                            wr_l.append(int(bool(run["base_wrong"])))
                        else:
                            sel4 = list(run["sel4"])[:k_cap]
                            sub = slice_projected(run["proj_z3"], sel4)
                            dec = (
                                select_stage1(sub, k_cap=len(sel4), thr=int(t))
                                if mode == "first_accepted"
                                else select_stage2_xoftr(
                                    sub, k_cap=len(sel4), thr=int(t), min_ratio=float(mr),
                                    min_sep_m=(float(run.get("half_tile_m", 0.0)) if spatial_dedup else 0.0),
                                )
                            )
                            if dec is None:
                                pts_l.append(0.0); ans_l.append(False); wr_l.append(0)
                            else:
                                p, w = run["pts_fn"](dec.est_lat, dec.est_lon)
                                pts_l.append(float(p)); ans_l.append(True); wr_l.append(int(bool(w)))
                                s3_res += 1
                avg_p = round(float(np.mean(pts_l)), 3) if pts_l else 0.0
                wr_c = int(sum(wr_l))
                ev_clean = {
                    "n_runs": len(pts_l),
                    "avg_pts": avg_p,
                    "ans_pct": round(100.0 * float(np.mean(ans_l)), 2) if ans_l else 0.0,
                    "wrong_cnt": wr_c,
                    "wrong_pct": round(100.0 * wr_c / max(1, len(pts_l)), 2),
                    "rescues": s3_res,
                    "delta_vs_base": round(avg_p - base_pts, 3),
                    "new_wrong": wr_c - base_wr,
                }

            ev_clean["distractor_any_accept"] = int(st["distractor_any_accept"])
            ev_clean["distractor_wrong_accept"] = int(st["distractor_wrong_accept"])
            ev_clean["distractor_wrong_ub95_pct"] = float(st["distractor_wrong_ub95_pct"])
            ev_clean["distractor_any_ub95_pct"] = float(st["distractor_any_ub95_pct"])
            ev_clean["n_no_gt_in_top4"] = int(st["n_no_gt_in_top4"])
            ev_clean["spatial_dedup"] = bool(spatial_dedup)
            grid[key] = ev_clean

    cv5 = eval_cv5(
        cv_frame_runs, thr_grid=thr_grid, ratio_grid=ratios_eff, k_cap=k_cap, mode=mode, spatial_dedup=spatial_dedup
    )

    # Check neighbor stability + zero-wrong distractor gate
    def _is_valid_cell(ti: int, ri: int) -> bool:
        t, mr = thr_grid[ti], ratios_eff[ri]
        key = f"t{t}" if mode == "first_accepted" else f"t{t}_r{mr:.1f}"
        g = grid[key]
        return (
            g["delta_vs_base"] > 0.0
            and g["new_wrong"] <= 0
            and g["distractor_wrong_accept"] == 0
        )

    eligible: list[tuple[float, float, int, str, int, float]] = []
    for ti, t in enumerate(thr_grid):
        for ri, mr in enumerate(ratios_eff):
            if not _is_valid_cell(ti, ri):
                continue
            has_neighbor = False
            for dti, dri in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nti, nri = ti + dti, ri + dri
                if 0 <= nti < len(thr_grid) and 0 <= nri < len(ratios_eff):
                    if _is_valid_cell(nti, nri):
                        has_neighbor = True
                        break
            if has_neighbor:
                key = f"t{t}" if mode == "first_accepted" else f"t{t}_r{mr:.1f}"
                eligible.append((float(grid[key]["avg_pts"]), float(mr), int(t), key, int(t), float(mr)))

    promoted = bool(eligible and cv5["passes_cv_gate"])
    if eligible:
        _, _, _, best_key, best_t, best_mr = max(eligible)
    else:
        # Pick best diagnostic cell (highest avg_pts among zero-new-wrong, else overall)
        all_keys = list(grid.keys())
        zw = [k for k in all_keys if grid[k]["new_wrong"] <= 0 and grid[k]["distractor_wrong_accept"] == 0]
        pool = zw if zw else all_keys
        best_key = max(pool, key=lambda k: grid[k]["avg_pts"])
        # Parse best_t, best_mr
        if mode == "first_accepted":
            best_t, best_mr = int(best_key[1:]), 0.0
        else:
            p_t, p_r = best_key.split("_r")
            best_t, best_mr = int(p_t[1:]), float(p_r)

    best_stress = stress_by_key[best_key]
    return {
        "mode": mode,
        "rank_mode": rank_mode,
        "spatial_dedup": bool(spatial_dedup),
        "k_cap": int(k_cap),
        "promoted": promoted,
        "selected_key": best_key,
        "selected_thr": int(best_t),
        "selected_min_ratio": float(best_mr),
        "selected_summary": grid[best_key],
        "cv5": cv5,
        "grid": grid,
        "selected_stress": best_stress,
        "promotion_checks": {
            "has_neighbor_stable_zero_wrong_cell": bool(eligible),
            "passes_cv5_gate": bool(cv5["passes_cv_gate"]),
            "distractor_wrong_accept_zero": bool(best_stress["distractor_wrong_accept"] == 0),
        },
    }


def main() -> None:
    t_start = time.time()
    RESULTS_TUNE_DIR.mkdir(parents=True, exist_ok=True)
    FUNNELS_DIR.mkdir(parents=True, exist_ok=True)

    mods = _load_mods()
    split = "tune"
    margin = "m0.10"

    print("=== Fine Retrieval Cascade Integration: Ablations A1-A7 (180-frame tune split) ===", flush=True)

    # ------------------------------------------------------------------
    # A1: Verify Spoctic's 67% > 100% claim, fp32 parity (k=32), k=16 sweep
    # ------------------------------------------------------------------
    print("\n--- [A1] Checkpoint SHA-256 dedup, fp32 parity & 67% vs 100% verification ---", flush=True)
    ckpt_files = {
        "p67": EPIP_RUN_DIR / "ckpt_p67.pt",
        "p100": EPIP_RUN_DIR / "ckpt_p100.pt",
        "best": EPIP_RUN_DIR / "best.pt",
    }
    ckpt_hashes: dict[str, dict[str, Any]] = {}
    for tag, p in ckpt_files.items():
        if not p.exists():
            raise SystemExit(f"Missing required epipolar checkpoint: {p}")
        ckpt_hashes[tag] = {"path": str(p), "sha256": file_sha256(p), "size_bytes": p.stat().st_size}
    best_is_distinct = (
        ckpt_hashes["best"]["sha256"] not in {ckpt_hashes["p67"]["sha256"], ckpt_hashes["p100"]["sha256"]}
    )
    print(f"  p67  sha256={ckpt_hashes['p67']['sha256'][:12]}", flush=True)
    print(f"  p100 sha256={ckpt_hashes['p100']['sha256'][:12]}", flush=True)
    print(f"  best sha256={ckpt_hashes['best']['sha256'][:12]} (distinct={best_is_distinct})", flush=True)

    # Register & cache p67 fp32 (parity check + fp16 parity reference)
    register_mp_disk(mods, "MP_epip_p67_fp32", str(ckpt_files["p67"]), adaptive=True, fp16=False, subpixel=False)
    ensure_arm_cached(mods, "MP_epip_p67_fp32", split, margin)
    z_p67_fp32 = load_split_caches(mods, split, "MP_epip_p67_fp32", margin)

    # Strict k=32 fp32 parity check against Spoctic's MS_lg_disk_epipolar_v1_p67.json (6.553 at t=80)
    ev_p67_k32_t80 = strip_private(
        evaluate_cascade_on_split(
            mods, split, z_p67_fp32, None, None,
            MergedCascadeConfig(stage1_k=32, stage1_thr=80), s1_adaptive=True,
        )
    )
    parity_diff = abs(float(ev_p67_k32_t80["avg_pts"]) - 6.553)
    print(f"  [A1 parity] p67 fp32 k=32 t=80 avg_pts={ev_p67_k32_t80['avg_pts']:.3f} vs ref 6.553 (|diff|={parity_diff:.3f})", flush=True)
    if parity_diff > 0.025:
        raise RuntimeError(f"A1 fp32 parity check FAILED: |{ev_p67_k32_t80['avg_pts']} - 6.553| = {parity_diff:.3f} > 0.025")

    # Register & cache p67 fp16, p100 fp16, and best fp16 (if distinct)
    a1_arms: dict[str, str] = {
        "p67_fp32": "MP_epip_p67_fp32",
        "p67_fp16": register_mp_disk(mods, "MP_epip_p67_fp16", str(ckpt_files["p67"]), adaptive=True, fp16=True),
        "p100_fp16": register_mp_disk(mods, "MP_epip_p100_fp16", str(ckpt_files["p100"]), adaptive=True, fp16=True),
    }
    if best_is_distinct:
        a1_arms["best_fp16"] = register_mp_disk(mods, "MP_epip_best_fp16", str(ckpt_files["best"]), adaptive=True, fp16=True)

    a1_caches: dict[str, dict[str, Any]] = {"p67_fp32": z_p67_fp32}
    for k, arm in a1_arms.items():
        if k not in a1_caches:
            ensure_arm_cached(mods, arm, split, margin)
            a1_caches[k] = load_split_caches(mods, split, arm, margin)

    a1_sweeps: dict[str, Any] = {}
    a1_funnels: dict[str, Any] = {}
    for k, arm in a1_arms.items():
        a1_sweeps[k] = sweep_stage1_thresholds(mods, split, a1_caches[k], k_cap=16, s1_adaptive=True)
        a1_funnels[k] = _funnel_from_cache(mods, arm, split, margin, 0, FUNNELS_DIR / f"{arm}_tune_funnel.csv")
        pt_t, pt_sum = _pick_stage1_threshold(a1_sweeps[k])
        print(
            f"  [A1 {k}] k=16 safe_thr={pt_t} avg_pts={pt_sum['avg_pts']:.3f} wrong={pt_sum['wrong_pct']:.2f}% "
            f"zw={a1_sweeps[k]['zero_wrong_summary']['avg_pts']:.3f}@t{a1_sweeps[k]['zero_wrong_thr']} "
            f"inl_gt12>0={a1_funnels[k]['nonzero_cnt']}/{a1_funnels[k]['n_paired']} ({a1_funnels[k]['nonzero_pct']}%)",
            flush=True,
        )

    p67_s = a1_sweeps["p67_fp16"]["safe_summary"]
    p100_s = a1_sweeps["p100_fp16"]["safe_summary"]
    p67_minus_p100_adapt_on = {
        "safe_avg_pts_delta": round(p67_s["avg_pts"] - p100_s["avg_pts"], 3),
        "zero_wrong_avg_pts_delta": round(
            a1_sweeps["p67_fp16"]["zero_wrong_summary"]["avg_pts"] - a1_sweeps["p100_fp16"]["zero_wrong_summary"]["avg_pts"], 3
        ),
        "by_band_delta": {
            b: round(p67_s["by_band"].get(b, 0.0) - p100_s["by_band"].get(b, 0.0), 2) for b in ALT_BANDS
        },
        "inl_gt12_nonzero_pct_delta": round(
            a1_funnels["p67_fp16"]["nonzero_pct"] - a1_funnels["p100_fp16"]["nonzero_pct"], 1
        ),
    }

    # ------------------------------------------------------------------
    # A2: LightGlue early exit (adaptive=True vs False) & fp16 parity on BOTH p67 and p100
    # ------------------------------------------------------------------
    print("\n--- [A2] Full 9-layer LightGlue (adaptive=False) & fp16 parity across p67 & p100 ---", flush=True)
    fp16_parity_delta = round(
        a1_sweeps["p67_fp16"]["safe_summary"]["avg_pts"] - a1_sweeps["p67_fp32"]["safe_summary"]["avg_pts"], 3
    )
    adopt_fp16 = abs(fp16_parity_delta) <= 0.025
    print(f"  [A2 fp16 parity] p67 fp16 - fp32 = {fp16_parity_delta:+.3f} (adopt_fp16={adopt_fp16})", flush=True)

    a2_arms: dict[str, str] = {
        "p67_s3_fp16": register_mp_disk(mods, "MP_epip_p67_s3_fp16", str(ckpt_files["p67"]), adaptive=False, fp16=True),
        "p100_s3_fp16": register_mp_disk(mods, "MP_epip_p100_s3_fp16", str(ckpt_files["p100"]), adaptive=False, fp16=True),
    }
    if best_is_distinct:
        a2_arms["best_s3_fp16"] = register_mp_disk(mods, "MP_epip_best_s3_fp16", str(ckpt_files["best"]), adaptive=False, fp16=True)

    a2_caches: dict[str, dict[str, Any]] = {}
    a2_sweeps: dict[str, Any] = {}
    a2_funnels: dict[str, Any] = {}
    for k, arm in a2_arms.items():
        ensure_arm_cached(mods, arm, split, margin)
        a2_caches[k] = load_split_caches(mods, split, arm, margin)
        a2_sweeps[k] = sweep_stage1_thresholds(mods, split, a2_caches[k], k_cap=16, s1_adaptive=False)
        a2_funnels[k] = _funnel_from_cache(mods, arm, split, margin, 0, FUNNELS_DIR / f"{arm}_tune_funnel.csv")
        pt_t, pt_sum = _pick_stage1_threshold(a2_sweeps[k])
        print(
            f"  [A2 {k}] k=16 safe_thr={pt_t} avg_pts={pt_sum['avg_pts']:.3f} wrong={pt_sum['wrong_pct']:.2f}% "
            f"zw={a2_sweeps[k]['zero_wrong_summary']['avg_pts']:.3f}@t{a2_sweeps[k]['zero_wrong_thr']} "
            f"inl_gt12>0={a2_funnels[k]['nonzero_cnt']}/{a2_funnels[k]['n_paired']} ({a2_funnels[k]['nonzero_pct']}%)",
            flush=True,
        )

    p67_s3_s = a2_sweeps["p67_s3_fp16"]["safe_summary"]
    p100_s3_s = a2_sweeps["p100_s3_fp16"]["safe_summary"]
    p67_minus_p100_adapt_off = {
        "safe_avg_pts_delta": round(p67_s3_s["avg_pts"] - p100_s3_s["avg_pts"], 3),
        "zero_wrong_avg_pts_delta": round(
            a2_sweeps["p67_s3_fp16"]["zero_wrong_summary"]["avg_pts"]
            - a2_sweeps["p100_s3_fp16"]["zero_wrong_summary"]["avg_pts"],
            3,
        ),
        "by_band_delta": {
            b: round(p67_s3_s["by_band"].get(b, 0.0) - p100_s3_s["by_band"].get(b, 0.0), 2) for b in ALT_BANDS
        },
        "inl_gt12_nonzero_pct_delta": round(
            a2_funnels["p67_s3_fp16"]["nonzero_pct"] - a2_funnels["p100_s3_fp16"]["nonzero_pct"], 1
        ),
    }

    # Combine candidates from A1 & A2 to choose winning (ckpt_tag, adaptive, arm, thr) with honest precision tags
    cand_tags = ["p67", "p100"] + (["best"] if best_is_distinct else [])
    a12_candidates: list[dict[str, Any]] = []
    for tag in cand_tags:
        on_key = f"{tag}_fp16"
        off_key = f"{tag}_s3_fp16"
        t_on, s_on = _pick_stage1_threshold(a1_sweeps[on_key])
        t_off, s_off = _pick_stage1_threshold(a2_sweeps[off_key])
        a12_candidates.append(
            {
                "ckpt_tag": tag,
                "ckpt_path": str(ckpt_files[tag]),
                "adaptive": True,
                "fp16": True,
                "arm": a1_arms[on_key],
                "thr": t_on,
                "summary": s_on,
                "funnel": a1_funnels[on_key],
                "cache_key": ("a1", on_key),
            }
        )
        a12_candidates.append(
            {
                "ckpt_tag": tag,
                "ckpt_path": str(ckpt_files[tag]),
                "adaptive": False,
                "fp16": True,
                "arm": a2_arms[off_key],
                "thr": t_off,
                "summary": s_off,
                "funnel": a2_funnels[off_key],
                "cache_key": ("a2", off_key),
            }
        )

    # Choose best checkpoint first, then apply A2 rule on adaptive=False vs adaptive=True
    best_by_ckpt: dict[str, dict[str, Any]] = {}
    for tag in cand_tags:
        c_on = next(c for c in a12_candidates if c["ckpt_tag"] == tag and c["adaptive"])
        c_off = next(c for c in a12_candidates if c["ckpt_tag"] == tag and not c["adaptive"])
        # Adopt adaptive=False if it improves or matches safe score and verified true-point inlier coverage without increasing wrong answers
        adopt_off = (
            c_off["summary"]["avg_pts"] >= c_on["summary"]["avg_pts"]
            and c_off["funnel"]["nonzero_cnt"] >= c_on["funnel"]["nonzero_cnt"]
            and c_off["summary"]["wrong_cnt"] <= c_on["summary"]["wrong_cnt"]
        )
        best_by_ckpt[tag] = c_off if adopt_off else c_on

    a12_winner = max(
        best_by_ckpt.values(),
        key=lambda c: (c["summary"]["avg_pts"], c["summary"]["wrong_cnt"] == 0, c["funnel"]["nonzero_cnt"]),
    )

    # Honest fp32 verification on the actual A1/A2 winner whenever p67 fp16 differed by > 0.025 from fp32
    win_fp32_check: dict[str, Any] = {}
    if not adopt_fp16:
        win_fp32_arm = register_mp_disk(
            mods, f"MP_epip_{a12_winner['ckpt_tag']}_{'s3_' if not a12_winner['adaptive'] else ''}fp32",
            a12_winner["ckpt_path"], adaptive=a12_winner["adaptive"], fp16=False, subpixel=False,
        )
        ensure_arm_cached(mods, win_fp32_arm, split, margin)
        z_win_fp32 = load_split_caches(mods, split, win_fp32_arm, margin)
        sw_win_fp32 = sweep_stage1_thresholds(mods, split, z_win_fp32, k_cap=16, s1_adaptive=a12_winner["adaptive"])
        fn_win_fp32 = _funnel_from_cache(mods, win_fp32_arm, split, margin, 0, FUNNELS_DIR / f"{win_fp32_arm}_tune_funnel.csv")
        t_fp32, s_fp32 = _pick_stage1_threshold(sw_win_fp32)
        delta_fp32 = round(float(s_fp32["avg_pts"]) - float(a12_winner["summary"]["avg_pts"]), 3)
        use_fp32_win = (delta_fp32 > 0.025) and (s_fp32["wrong_cnt"] <= a12_winner["summary"]["wrong_cnt"])
        win_fp32_check = {
            "arm": win_fp32_arm, "thr": t_fp32, "summary": s_fp32, "funnel": fn_win_fp32,
            "fp32_minus_fp16": delta_fp32, "adopt_fp32": use_fp32_win,
        }
        print(
            f"  [A2 winner fp32 check] {win_fp32_arm} thr={t_fp32} avg_pts={s_fp32['avg_pts']:.3f} "
            f"(fp32-fp16={delta_fp32:+.3f}, wrong={s_fp32['wrong_cnt']}, adopt_fp32={use_fp32_win})",
            flush=True,
        )
        if use_fp32_win:
            a2_caches["win_fp32"] = z_win_fp32
            a12_winner = {
                **a12_winner,
                "fp16": False,
                "arm": win_fp32_arm,
                "thr": t_fp32,
                "summary": s_fp32,
                "funnel": fn_win_fp32,
                "cache_key": ("a2", "win_fp32"),
            }

    print(
        f"  [A1/A2 winner] ckpt={a12_winner['ckpt_tag']} adaptive={a12_winner['adaptive']} fp16={a12_winner['fp16']} "
        f"arm={a12_winner['arm']} thr={a12_winner['thr']} avg_pts={a12_winner['summary']['avg_pts']:.3f} "
        f"wrong={a12_winner['summary']['wrong_pct']:.2f}%",
        flush=True,
    )

    # ------------------------------------------------------------------
    # A3: Sub-pixel keypoint localization on A1/A2 winner
    # ------------------------------------------------------------------
    print("\n--- [A3] Sub-pixel keypoint localization on A1/A2 winner ---", flush=True)
    subpx_arm_name = f"MP_epip_win_subpx_{'fp16' if a12_winner['fp16'] else 'fp32'}"
    subpx_arm = register_mp_disk(
        mods,
        subpx_arm_name,
        a12_winner["ckpt_path"],
        adaptive=a12_winner["adaptive"],
        fp16=a12_winner["fp16"],
        subpixel=True,
    )
    ensure_arm_cached(mods, subpx_arm, split, margin)
    z_subpx = load_split_caches(mods, split, subpx_arm, margin)
    a3_sweep = sweep_stage1_thresholds(mods, split, z_subpx, k_cap=16, s1_adaptive=a12_winner["adaptive"])
    a3_funnel = _funnel_from_cache(mods, subpx_arm, split, margin, 0, FUNNELS_DIR / f"{subpx_arm}_tune_funnel.csv")
    subpx_thr, subpx_sum = _pick_stage1_threshold(a3_sweep)

    adopt_subpx = (
        subpx_sum["wrong_cnt"] <= a12_winner["summary"]["wrong_cnt"]
        and (
            subpx_sum["avg_pts"] > a12_winner["summary"]["avg_pts"]
            or (
                subpx_sum["avg_pts"] >= a12_winner["summary"]["avg_pts"]
                and subpx_sum["le1s_pct"] > a12_winner["summary"]["le1s_pct"]
            )
        )
    )
    print(
        f"  [A3 subpixel=True] thr={subpx_thr} avg_pts={subpx_sum['avg_pts']:.3f} le1s={subpx_sum['le1s_pct']:.2f}% "
        f"wrong={subpx_sum['wrong_pct']:.2f}% (adopt_subpx={adopt_subpx})",
        flush=True,
    )

    if adopt_subpx:
        t1_arm = subpx_arm
        t1_thr = subpx_thr
        t1_subpixel = True
        z_t1 = z_subpx
    else:
        t1_arm = a12_winner["arm"]
        t1_thr = a12_winner["thr"]
        t1_subpixel = False
        src, ck = a12_winner["cache_key"]
        z_t1 = a1_caches[ck] if src == "a1" else a2_caches[ck]

    t1_spec = {
        "arm": t1_arm,
        "ckpt_tag": a12_winner["ckpt_tag"],
        "ckpt": a12_winner["ckpt_path"],
        "ckpt_sha256": file_sha256(a12_winner["ckpt_path"]),
        "disk_weights": "epipolar",
        "margin": margin,
        "adaptive": bool(a12_winner["adaptive"]),
        "subpixel": bool(t1_subpixel),
        "fp16": bool(a12_winner["fp16"]),
        "max_kp": 2048,
        "stage1_k": 16,
        "stage1_thr": int(t1_thr),
    }
    cfg_t1 = MergedCascadeConfig(stage1_k=16, stage1_thr=int(t1_thr))
    ev_t1_full = evaluate_cascade_on_split(mods, split, z_t1, None, None, cfg_t1, s1_adaptive=t1_spec["adaptive"])
    ev_t1 = strip_private(ev_t1_full)
    print(f"  [T1 locked on tune] arm={t1_arm} thr={t1_thr} avg_pts={ev_t1['avg_pts']:.3f} wrong={ev_t1['wrong_pct']:.2f}%", flush=True)

    # ------------------------------------------------------------------
    # A4: Tight-crop nadir precision refinement (5% padding, subpixel False/True)
    # ------------------------------------------------------------------
    print("\n--- [A4] Tight-crop 5% nadir precision refinement on T1 winners ---", flush=True)
    a4_ref_maps: dict[bool, dict[tuple[str, str], dict[str, Any]]] = {}
    a4_grid: dict[str, dict[str, Any]] = {}
    for spx in (False, True):
        rmap = run_nadir_refine_for_winners(
            mods, split, f"{t1_arm}_t{t1_thr}_s1", t1_arm, ev_t1_full["_winners"], rmargin="m0.05", subpixel=spx
        )
        a4_ref_maps[spx] = rmap
        for rt in REFINE_THRS:
            ev = strip_private(
                evaluate_cascade_on_split(
                    mods, split, z_t1, None, None, cfg_t1,
                    s1_adaptive=t1_spec["adaptive"], ref_map=rmap, refine_thr=rt, refine_stages=("stage1",),
                )
            )
            ev["delta_vs_t1"] = round(ev["avg_pts"] - ev_t1["avg_pts"], 3)
            ev["new_wrong"] = int(ev["wrong_cnt"]) - int(ev_t1["wrong_cnt"])
            key = f"subpx{int(spx)}_rt{rt}"
            a4_grid[key] = ev
            print(
                f"  [A4 {key}] avg_pts={ev['avg_pts']:.3f} (delta={ev['delta_vs_t1']:+.3f}) "
                f"le1s={ev['le1s_pct']:.2f}% wrong={ev['wrong_cnt']} replaced={ev['ref_replaced_pct']:.1f}%",
                flush=True,
            )

    # Promote T2 iff at least two adjacent refine_thr values yield delta > 0 with 0 new wrong
    a4_eligible: list[tuple[float, int, bool, int]] = []
    for spx in (False, True):
        ok_idx = [
            i for i, rt in enumerate(REFINE_THRS)
            if a4_grid[f"subpx{int(spx)}_rt{rt}"]["delta_vs_t1"] > 0.0
            and a4_grid[f"subpx{int(spx)}_rt{rt}"]["new_wrong"] <= 0
        ]
        adj_ok = [i for i in ok_idx if (i - 1 in ok_idx) or (i + 1 in ok_idx)]
        for i in adj_ok:
            rt = REFINE_THRS[i]
            ev = a4_grid[f"subpx{int(spx)}_rt{rt}"]
            a4_eligible.append((float(ev["avg_pts"]), -abs(rt - 60), not spx, rt))

    if a4_eligible:
        _, _, not_spx, best_rt = max(a4_eligible)
        t2_enabled = True
        t2_subpx = not not_spx
        t2_ref_thr = int(best_rt)
        t2_ref_map = a4_ref_maps[t2_subpx]
        ev_t2 = a4_grid[f"subpx{int(t2_subpx)}_rt{t2_ref_thr}"]
    else:
        t2_enabled = False
        t2_subpx = False
        t2_ref_thr = 60
        t2_ref_map = None
        ev_t2 = ev_t1

    t2_spec = {
        "enabled": bool(t2_enabled),
        "refine_margin": "m0.05",
        "refine_thr": int(t2_ref_thr),
        "refine_subpixel": bool(t2_subpx),
        "refine_stages": ["stage1"],
    }
    print(
        f"  [A4 decision] promoted={t2_enabled} subpixel={t2_subpx} refine_thr={t2_ref_thr} "
        f"avg_pts={ev_t2['avg_pts']:.3f} (vs T1 {ev_t1['avg_pts']:.3f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # A4b: Zero-cost Stage-1 pure-logic post-check (0 ms GPU, 0 MB VRAM) -> T2b
    #      1) B_INSIDE rescue (fail == 8 & inliers >= b_inside_thr)
    #      2) Ratio-gated lower threshold over k=16 Stage-1 results (t_low, r_low)
    # ------------------------------------------------------------------
    print("\n--- [A4b] Zero-cost Stage-1 pure-logic post-check (B_INSIDE + low-thr ratio, 0 ms) ---", flush=True)
    a4b_b_inside_grid: dict[str, dict[str, Any]] = {}
    for bthr in B_INSIDE_THRS:
        cfg_bi = MergedCascadeConfig(
            stage1_k=16, stage1_thr=int(t1_thr),
            s1_b_inside_enabled=True, s1_b_inside_thr=int(bthr), s1_low_ratio_enabled=False,
        )
        ev = strip_private(
            evaluate_cascade_on_split(
                mods, split, z_t1, None, None, cfg_bi,
                s1_adaptive=t1_spec["adaptive"], ref_map=t2_ref_map, refine_thr=t2_ref_thr, refine_stages=("stage1",),
            )
        )
        ev["delta_vs_t2"] = round(ev["avg_pts"] - float(ev_t2["avg_pts"]), 3)
        ev["new_wrong"] = int(ev["wrong_cnt"]) - int(ev_t2["wrong_cnt"])
        ev["rescues"] = int(ev["stage_counts"].get("stage1_b_inside", 0))
        a4b_b_inside_grid[f"bi{bthr}"] = ev
        print(
            f"  [A4b B_INSIDE>={bthr}] avg_pts={ev['avg_pts']:.3f} (delta={ev['delta_vs_t2']:+.3f}) "
            f"rescues={ev['rescues']} wrong={ev['wrong_cnt']}",
            flush=True,
        )

    # Select B_INSIDE rescue if neighbor-stable (or >=2 adjacent thresholds) with delta > 0 & 0 new wrong
    bi_ok_idx = [
        i for i, bthr in enumerate(B_INSIDE_THRS)
        if a4b_b_inside_grid[f"bi{bthr}"]["delta_vs_t2"] > 0.0
        and a4b_b_inside_grid[f"bi{bthr}"]["new_wrong"] <= 0
    ]
    bi_adj = [i for i in bi_ok_idx if (i - 1 in bi_ok_idx) or (i + 1 in bi_ok_idx)]
    if bi_adj:
        best_bi_i = max(bi_adj, key=lambda i: (a4b_b_inside_grid[f"bi{B_INSIDE_THRS[i]}"]["avg_pts"], -abs(B_INSIDE_THRS[i] - 100), B_INSIDE_THRS[i]))
        b_inside_promoted = True
        b_inside_thr_sel = int(B_INSIDE_THRS[best_bi_i])
    else:
        b_inside_promoted = False
        b_inside_thr_sel = 100

    # Sweep low-threshold ratio gate alone & with B_INSIDE, plus deterministic 5-fold frame-level CV
    a4b_low_ratio_grid: dict[str, dict[str, Any]] = {}
    a4b_joint_grid: dict[str, dict[str, Any]] = {}
    for lt in LOW_RATIO_THRS:
        for lr in LOW_RATIO_MINS:
            key = f"t{lt}_r{lr:.1f}"
            cfg_lr = MergedCascadeConfig(
                stage1_k=16, stage1_thr=int(t1_thr),
                s1_b_inside_enabled=False, s1_low_ratio_enabled=True, s1_low_thr=int(lt), s1_low_min_ratio=float(lr),
            )
            ev_lr = strip_private(
                evaluate_cascade_on_split(
                    mods, split, z_t1, None, None, cfg_lr,
                    s1_adaptive=t1_spec["adaptive"], ref_map=t2_ref_map, refine_thr=t2_ref_thr, refine_stages=("stage1",),
                )
            )
            ev_lr["delta_vs_t2"] = round(ev_lr["avg_pts"] - float(ev_t2["avg_pts"]), 3)
            ev_lr["new_wrong"] = int(ev_lr["wrong_cnt"]) - int(ev_t2["wrong_cnt"])
            ev_lr["rescues"] = int(ev_lr["stage_counts"].get("stage1_low_ratio", 0))
            a4b_low_ratio_grid[key] = ev_lr

            cfg_j = MergedCascadeConfig(
                stage1_k=16, stage1_thr=int(t1_thr),
                s1_b_inside_enabled=b_inside_promoted, s1_b_inside_thr=b_inside_thr_sel,
                s1_low_ratio_enabled=True, s1_low_thr=int(lt), s1_low_min_ratio=float(lr),
            )
            ev_j = strip_private(
                evaluate_cascade_on_split(
                    mods, split, z_t1, None, None, cfg_j,
                    s1_adaptive=t1_spec["adaptive"], ref_map=t2_ref_map, refine_thr=t2_ref_thr, refine_stages=("stage1",),
                )
            )
            ev_j["delta_vs_t2"] = round(ev_j["avg_pts"] - float(ev_t2["avg_pts"]), 3)
            ev_j["new_wrong"] = int(ev_j["wrong_cnt"]) - int(ev_t2["wrong_cnt"])
            ev_j["rescues_bi"] = int(ev_j["stage_counts"].get("stage1_b_inside", 0))
            ev_j["rescues_lr"] = int(ev_j["stage_counts"].get("stage1_low_ratio", 0))
            a4b_joint_grid[key] = ev_j
            print(
                f"  [A4b low_ratio {key}] alone={ev_lr['avg_pts']:.3f} ({ev_lr['delta_vs_t2']:+.3f}, res={ev_lr['rescues']}, wr={ev_lr['wrong_cnt']}) | "
                f"joint={ev_j['avg_pts']:.3f} ({ev_j['delta_vs_t2']:+.3f}, bi={ev_j['rescues_bi']}, lr={ev_j['rescues_lr']}, wr={ev_j['wrong_cnt']})",
                flush=True,
            )

    # 5-fold frame-level CV for low_ratio over k=16 Stage-1 results (reusing eval_cv5 with k_cap=16!)
    cfg_t2_bi_base = MergedCascadeConfig(
        stage1_k=16, stage1_thr=int(t1_thr),
        s1_b_inside_enabled=b_inside_promoted, s1_b_inside_thr=b_inside_thr_sel,
    )
    _, cv_frames_a4b = _build_stage3_records_and_cv_frames(
        mods, split, z_t1, None, z_t1, cfg_t2_bi_base, t2_ref_map, t2_ref_thr, ("stage1",), k_cap=16, rank_mode="coarse_top4"
    )
    a4b_low_cv5 = eval_cv5(cv_frames_a4b, thr_grid=LOW_RATIO_THRS, ratio_grid=LOW_RATIO_MINS, k_cap=16, mode="ratio_gated")

    def _lr_ok(ti: int, ri: int) -> bool:
        g = a4b_low_ratio_grid[f"t{LOW_RATIO_THRS[ti]}_r{LOW_RATIO_MINS[ri]:.1f}"]
        return g["delta_vs_t2"] > 0.0 and g["new_wrong"] <= 0

    lr_elig: list[tuple[float, float, int, int, float]] = []
    for ti, lt in enumerate(LOW_RATIO_THRS):
        for ri, lr in enumerate(LOW_RATIO_MINS):
            if not _lr_ok(ti, ri):
                continue
            has_nb = any(
                0 <= ti + dt < len(LOW_RATIO_THRS) and 0 <= ri + dr < len(LOW_RATIO_MINS) and _lr_ok(ti + dt, ri + dr)
                for dt, dr in ((-1, 0), (1, 0), (0, -1), (0, 1))
            )
            if has_nb:
                g = a4b_joint_grid[f"t{lt}_r{lr:.1f}"]
                if g["new_wrong"] <= 0:
                    lr_elig.append((float(g["avg_pts"]), -abs(lr - 2.0), -abs(lt - 40), int(lt), float(lr)))

    if lr_elig and a4b_low_cv5["passes_cv_gate"]:
        _, _, _, low_thr_sel, low_min_ratio_sel = max(lr_elig)
        low_ratio_promoted = True
    else:
        low_ratio_promoted = False
        low_thr_sel = 40
        low_min_ratio_sel = 2.0

    t2b_enabled = bool(b_inside_promoted or low_ratio_promoted)
    t2b_spec = {
        "enabled": t2b_enabled,
        "s1_b_inside_enabled": bool(b_inside_promoted),
        "s1_b_inside_thr": int(b_inside_thr_sel),
        "s1_low_ratio_enabled": bool(low_ratio_promoted),
        "s1_low_thr": int(low_thr_sel),
        "s1_low_min_ratio": float(low_min_ratio_sel),
    }
    cfg_t2b_base = MergedCascadeConfig(
        stage1_k=16, stage1_thr=int(t1_thr),
        s1_b_inside_enabled=t2b_spec["s1_b_inside_enabled"],
        s1_b_inside_thr=t2b_spec["s1_b_inside_thr"],
        s1_low_ratio_enabled=t2b_spec["s1_low_ratio_enabled"],
        s1_low_thr=t2b_spec["s1_low_thr"],
        s1_low_min_ratio=t2b_spec["s1_low_min_ratio"],
    )
    ev_t2b_full = evaluate_cascade_on_split(
        mods, split, z_t1, None, None, cfg_t2b_base,
        s1_adaptive=t1_spec["adaptive"], ref_map=t2_ref_map, refine_thr=t2_ref_thr, refine_stages=("stage1",),
    )
    ev_t2b = strip_private(ev_t2b_full)
    # Check if tight-crop 5% refinement also improves T2b post-check rescues
    a4b_ref_check: dict[str, Any] = {}
    if t2_enabled and t2b_enabled:
        pc_w = {k: v for k, v in ev_t2b_full["_winners"].items() if ev_t2b_full["_winner_stages"].get(k) in ("stage1_b_inside", "stage1_low_ratio")}
        if pc_w:
            rmap_pc = run_nadir_refine_for_winners(
                mods, split, f"{t1_arm}_t{t1_thr}_t2b_pc", t1_arm, pc_w, rmargin="m0.05", subpixel=t2_subpx
            )
            merged_t2b_rmap = {**(t2_ref_map or {}), **rmap_pc}
            ev_t2b_ref = strip_private(
                evaluate_cascade_on_split(
                    mods, split, z_t1, None, None, cfg_t2b_base,
                    s1_adaptive=t1_spec["adaptive"], ref_map=merged_t2b_rmap, refine_thr=t2_ref_thr,
                    refine_stages=("stage1", "stage1_b_inside", "stage1_low_ratio"),
                )
            )
            d_pc_ref = round(ev_t2b_ref["avg_pts"] - ev_t2b["avg_pts"], 3)
            nw_pc_ref = int(ev_t2b_ref["wrong_cnt"]) - int(ev_t2b["wrong_cnt"])
            a4b_ref_check = {"n_postcheck_winners": len(pc_w), "delta": d_pc_ref, "new_wrong": nw_pc_ref, "adopt": bool(d_pc_ref > 0.0 and nw_pc_ref <= 0)}
            if a4b_ref_check["adopt"]:
                t2_ref_map = merged_t2b_rmap
                t2_spec["refine_stages"] = ["stage1", "stage1_b_inside", "stage1_low_ratio"]
                ev_t2b = ev_t2b_ref
    active_ref_stages = tuple(t2_spec["refine_stages"])
    print(
        f"  [A4b decision] promoted={t2b_enabled} (b_inside={b_inside_promoted}@{b_inside_thr_sel}, "
        f"low_ratio={low_ratio_promoted}@t{low_thr_sel}_r{low_min_ratio_sel:.1f}, cv5_oof_delta={a4b_low_cv5['oof_delta']:+.3f}) "
        f"avg_pts={ev_t2b['avg_pts']:.3f} (vs T2 {ev_t2['avg_pts']:.3f}, wrong={ev_t2b['wrong_cnt']})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # A5: Zero-RAM same-model 1.5x fallback (decoupled from depth + distractor stress + 5-fold CV)
    # ------------------------------------------------------------------
    print("\n--- [A5] Same-model 1.5x fallback (decoupled 1.5x vs 9-layer + distractor test + 5-fold CV, k2<=4) ---", flush=True)
    # Always evaluate 1.5x at adaptive=False; if T1 is adaptive=True, ALSO run a pure 1.5x-only arm at T1's adaptive=True
    # and include the already-cached 1.0x adaptive=False arm from A2 for an exact 2x2 decomposition!
    a5_variants: dict[str, dict[str, Any]] = {}
    if t1_spec["adaptive"]:
        up15_same_arm = register_mp_disk(
            mods, "MP_epip_win_up15_sameadapt_fp16", t1_spec["ckpt"],
            upsample=1.5, adaptive=True, fp16=t1_spec["fp16"], subpixel=t1_spec["subpixel"],
        )
        ensure_arm_cached(mods, up15_same_arm, split, margin)
        a5_variants["up15_sameadapt"] = {
            "arm": up15_same_arm, "upsample": 1.5, "adaptive": True,
            "z": load_split_caches(mods, split, up15_same_arm, margin),
            "funnel": _funnel_from_cache(mods, up15_same_arm, split, margin, 0, FUNNELS_DIR / f"{up15_same_arm}_tune_funnel.csv"),
        }
        # Already-cached 1.0x full-9-layer arm from A2 (0 extra GPU cost) isolates depth alone!
        s3_a2_key = f"{t1_spec['ckpt_tag']}_s3_fp16"
        if s3_a2_key in a2_caches:
            a5_variants["up10_s3_depth_only"] = {
                "arm": a2_arms[s3_a2_key], "upsample": 1.0, "adaptive": False,
                "z": a2_caches[s3_a2_key], "funnel": a2_funnels[s3_a2_key],
            }

    up15_s3_arm = register_mp_disk(
        mods, f"MP_epip_win_up15_s3_{'fp16' if t1_spec['fp16'] else 'fp32'}", t1_spec["ckpt"],
        upsample=1.5, adaptive=False, fp16=t1_spec["fp16"], subpixel=t1_spec["subpixel"],
    )
    ensure_arm_cached(mods, up15_s3_arm, split, margin)
    a5_variants["up15_s3"] = {
        "arm": up15_s3_arm, "upsample": 1.5, "adaptive": False,
        "z": load_split_caches(mods, split, up15_s3_arm, margin),
        "funnel": _funnel_from_cache(mods, up15_s3_arm, split, margin, 0, FUNNELS_DIR / f"{up15_s3_arm}_tune_funnel.csv"),
    }

    a5_deploy_grid: dict[str, dict[str, Any]] = {}
    a5_deploy_cv5: dict[str, dict[str, Any]] = {}
    a5_diag_grid: dict[str, dict[str, Any]] = {}

    for vname, vinfo in a5_variants.items():
        zv = vinfo["z"]
        for rmode in ("coarse_top4", "inlier_top4"):
            for k2 in STAGE2_DEPLOY_KS:
                # Exact same distractor stress test + 5-fold frame-level CV as A6/A7!
                st_rec_s2, cv_fr_s2 = _build_stage3_records_and_cv_frames(
                    mods, split, z_t1, None, zv, cfg_t2b_base, t2_ref_map, t2_ref_thr, active_ref_stages,
                    k_cap=int(k2), rank_mode=rmode,
                )
                cv5_s2 = eval_cv5(cv_fr_s2, thr_grid=STAGE2_THRS, ratio_grid=(0.0,), k_cap=int(k2), mode="first_accepted")
                cv_key = f"{vname}_{rmode}_k{k2}"
                a5_deploy_cv5[cv_key] = cv5_s2

                for t2 in STAGE2_THRS:
                    st_s2 = eval_distractor_stress(st_rec_s2, thr=int(t2), min_ratio=0.0, k_cap=int(k2), mode="first_accepted")
                    cfg2 = MergedCascadeConfig(
                        stage1_k=16, stage1_thr=int(t1_thr),
                        s1_b_inside_enabled=t2b_spec["s1_b_inside_enabled"], s1_b_inside_thr=t2b_spec["s1_b_inside_thr"],
                        s1_low_ratio_enabled=t2b_spec["s1_low_ratio_enabled"], s1_low_thr=t2b_spec["s1_low_thr"], s1_low_min_ratio=t2b_spec["s1_low_min_ratio"],
                        stage2_enabled=True, stage2_k=int(k2), stage2_thr=int(t2), stage2_rank_mode=rmode,
                    )
                    ev = strip_private(
                        evaluate_cascade_on_split(
                            mods, split, z_t1, zv, None, cfg2,
                            s1_adaptive=t1_spec["adaptive"], ref_map=t2_ref_map,
                            refine_thr=t2_ref_thr, refine_stages=active_ref_stages,
                        )
                    )
                    ev["variant"] = vname
                    ev["arm"] = vinfo["arm"]
                    ev["upsample"] = float(vinfo["upsample"])
                    ev["adaptive"] = bool(vinfo["adaptive"])
                    ev["delta_vs_base"] = round(ev["avg_pts"] - float(ev_t2b["avg_pts"]), 3)
                    ev["delta_vs_t2"] = round(ev["avg_pts"] - float(ev_t2["avg_pts"]), 3)
                    ev["new_wrong"] = int(ev["wrong_cnt"]) - int(ev_t2b["wrong_cnt"])
                    ev["s2_rescues"] = int(ev["stage_counts"].get("stage2_up15", 0))
                    ev["rank_mode"] = rmode
                    ev["distractor_any_accept"] = int(st_s2["distractor_any_accept"])
                    ev["distractor_wrong_accept"] = int(st_s2["distractor_wrong_accept"])
                    ev["distractor_wrong_ub95_pct"] = float(st_s2["distractor_wrong_ub95_pct"])
                    ev["n_no_gt_in_top_k2"] = int(st_s2["n_no_gt_in_top4"])
                    ev["cv5_oof_delta"] = float(cv5_s2["oof_delta"])
                    ev["cv5_oof_new_wrong"] = int(cv5_s2["oof_new_wrong"])
                    ev["cv5_passes"] = bool(cv5_s2["passes_cv_gate"])
                    ev["diagnostic_only"] = False
                    key = f"{vname}_{rmode}_k{k2}_t{t2}"
                    a5_deploy_grid[key] = ev
                    if k2 == 4 and t2 in (60, 80, 100):
                        print(
                            f"  [A5 DEPLOY {key}] pts={ev['avg_pts']:.3f} ({ev['delta_vs_base']:+.3f}) "
                            f"res={ev['s2_rescues']} wr={ev['wrong_cnt']} "
                            f"dist_wr={ev['distractor_wrong_accept']}/{ev['n_no_gt_in_top_k2']} (UB95<={ev['distractor_wrong_ub95_pct']:.1f}%) "
                            f"cv5={ev['cv5_oof_delta']:+.3f} (pass={ev['cv5_passes']})",
                            flush=True,
                        )

    # Diagnostic k2 in {8, 16} on primary up15_s3 (cross-checking rogue_b3.log; never eligible for promotion)
    z_up15_s3 = a5_variants["up15_s3"]["z"]
    for k2 in STAGE2_DIAG_KS:
        for t2 in STAGE2_THRS:
            cfg2 = MergedCascadeConfig(
                stage1_k=16, stage1_thr=int(t1_thr),
                s1_b_inside_enabled=t2b_spec["s1_b_inside_enabled"], s1_b_inside_thr=t2b_spec["s1_b_inside_thr"],
                s1_low_ratio_enabled=t2b_spec["s1_low_ratio_enabled"], s1_low_thr=t2b_spec["s1_low_thr"], s1_low_min_ratio=t2b_spec["s1_low_min_ratio"],
                stage2_enabled=True, stage2_k=int(k2), stage2_thr=int(t2), stage2_rank_mode="coarse_top4",
            )
            ev = strip_private(
                evaluate_cascade_on_split(
                    mods, split, z_t1, z_up15_s3, None, cfg2,
                    s1_adaptive=t1_spec["adaptive"], ref_map=t2_ref_map,
                    refine_thr=t2_ref_thr, refine_stages=active_ref_stages,
                )
            )
            ev["delta_vs_base"] = round(ev["avg_pts"] - float(ev_t2b["avg_pts"]), 3)
            ev["delta_vs_t2"] = round(ev["avg_pts"] - float(ev_t2["avg_pts"]), 3)
            ev["new_wrong"] = int(ev["wrong_cnt"]) - int(ev_t2b["wrong_cnt"])
            ev["s2_rescues"] = int(ev["stage_counts"].get("stage2_up15", 0))
            ev["rank_mode"] = "coarse_top4"
            ev["diagnostic_only"] = True
            key = f"k{k2}_t{t2}"
            a5_diag_grid[key] = ev
            print(
                f"  [A5 DIAG   {key}] avg_pts={ev['avg_pts']:.3f} (delta={ev['delta_vs_base']:+.3f}) "
                f"rescues={ev['s2_rescues']} wrong={ev['wrong_cnt']} worst_s={ev['jetson']['worst_case_fresh_s']:.2f}s",
                flush=True,
            )

    # Strict 4-gate promotion rule for A5 (identical rigor to A6/A7):
    # (1) distractor_wrong_accept == 0, (2) >=2 adjacent t2 with delta > 0 & new_wrong <= 0,
    # (3) 5-fold CV passes (oof_delta > 0 & oof_new_wrong <= 0), (4) Orin NX worst_case < 10.0s (k2 <= 4)
    a5_eligible: list[tuple[float, int, int, int, int, str, str]] = []
    for vname in a5_variants:
        for rmode in ("coarse_top4", "inlier_top4"):
            for k2 in STAGE2_DEPLOY_KS:
                if not a5_deploy_cv5[f"{vname}_{rmode}_k{k2}"]["passes_cv_gate"]:
                    continue
                ok_idx = [
                    i for i, t2 in enumerate(STAGE2_THRS)
                    if a5_deploy_grid[f"{vname}_{rmode}_k{k2}_t{t2}"]["delta_vs_base"] > 0.0
                    and a5_deploy_grid[f"{vname}_{rmode}_k{k2}_t{t2}"]["new_wrong"] <= 0
                    and a5_deploy_grid[f"{vname}_{rmode}_k{k2}_t{t2}"]["distractor_wrong_accept"] == 0
                    and float(a5_deploy_grid[f"{vname}_{rmode}_k{k2}_t{t2}"]["jetson"]["worst_case_fresh_s"]) < 10.0
                ]
                adj_ok = [i for i in ok_idx if (i - 1 in ok_idx) or (i + 1 in ok_idx)]
                for i in adj_ok:
                    t2 = STAGE2_THRS[i]
                    ev = a5_deploy_grid[f"{vname}_{rmode}_k{k2}_t{t2}"]
                    # Tie-break: prefer same_adapt (simpler/faster), then inlier_top4, then smaller k2, then higher t2
                    a5_eligible.append((
                        float(ev["avg_pts"]), int(vname == "up15_sameadapt"), int(rmode == "inlier_top4"),
                        -int(k2), int(t2), vname, rmode,
                    ))

    if a5_eligible:
        _, _, _, neg_k2, best_t2, best_vname, best_s2_rmode = max(a5_eligible)
        t3_enabled = True
        t3_k2 = int(-neg_k2)
        t3_thr = int(best_t2)
        t3_rmode = best_s2_rmode
        t3_vname = best_vname
        ev_t3 = a5_deploy_grid[f"{t3_vname}_{t3_rmode}_k{t3_k2}_t{t3_thr}"]
        z_up15 = a5_variants[t3_vname]["z"]
    else:
        t3_enabled = False
        t3_k2 = 4
        t3_thr = 80
        t3_rmode = "inlier_top4"
        t3_vname = "up15_sameadapt" if "up15_sameadapt" in a5_variants else "up15_s3"
        ev_t3 = ev_t2b
        z_up15 = a5_variants[t3_vname]["z"]

    t3_spec = {
        "enabled": bool(t3_enabled),
        "variant": t3_vname,
        "arm": str(a5_variants[t3_vname]["arm"]),
        "match_upsample": float(a5_variants[t3_vname]["upsample"]),
        "adaptive": bool(a5_variants[t3_vname]["adaptive"]),
        "stage2_k": int(t3_k2),
        "stage2_thr": int(t3_thr),
        "stage2_rank_mode": t3_rmode,
    }
    print(
        f"  [A5 decision] promoted={t3_enabled} variant={t3_vname} rank_mode={t3_rmode} k2={t3_k2} t2={t3_thr} "
        f"avg_pts={ev_t3['avg_pts']:.3f} (vs T2b {ev_t2b['avg_pts']:.3f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # A6: Bug-fixed top-4 XoFTR fallback (coarse_top4 vs inlier_top4 x standard vs half-tile spatial dedup)
    # ------------------------------------------------------------------
    print("\n--- [A6] Bug-fixed top-4 XoFTR fallback (coarse/inlier x standard/half-tile spatial dedup, T5 & T4) ---", flush=True)
    xoftr_ckpt = Path(os.environ.get("SD_XOFTR_CKPT", str(XOFTR_CKPT_DEFAULT)))
    if not xoftr_ckpt.exists():
        raise SystemExit(f"Missing XoFTR checkpoint: {xoftr_ckpt}")
    xoftr_sha = file_sha256(xoftr_ckpt)
    ensure_subset_matcher_cached(mods, "MP_xoftr_m010", "xoftr", {}, split, margin, top_k_union=4)
    inlier_top4_rows = compute_inlier_top4_rows_by_fid(mods, split, z_t1, stage1_k=16, k_out=4)
    ensure_custom_rows_matcher_cached(
        mods, "MP_xoftr_inlier4_m010", "xoftr", {}, split, margin, inlier_top4_rows, seed_cache_arm="MP_xoftr_m010"
    )
    z_xoftr_by_mode = {
        "coarse_top4": ("MP_xoftr_m010", load_split_caches(mods, split, "MP_xoftr_m010", margin)),
        "inlier_top4": ("MP_xoftr_inlier4_m010", load_split_caches(mods, split, "MP_xoftr_inlier4_m010", margin)),
    }

    # T5 branch: T2b + XoFTR (strictly skipping Stage 2 1.5x) — compare rank_mode x spatial_dedup
    a6_t5_by_arm: dict[str, dict[str, Any]] = {}
    for rmode, (xarm, zx) in z_xoftr_by_mode.items():
        st_t5, cv_t5 = _build_stage3_records_and_cv_frames(
            mods, split, z_t1, None, zx, cfg_t2b_base, t2_ref_map, t2_ref_thr, active_ref_stages, k_cap=4, rank_mode=rmode
        )
        for sdedup in (False, True):
            akey = f"{rmode}_dedup{int(sdedup)}"
            res = _evaluate_stage3_grid(
                mods, split, z_t1, None, zx, cfg_t2b_base, ev_t2b,
                s1_adaptive=t1_spec["adaptive"], ref_map=t2_ref_map, refine_thr=t2_ref_thr,
                refine_stages=active_ref_stages, stage3_kind="xoftr", mode="ratio_gated",
                thr_grid=XOFTR_THRS, ratio_grid=XOFTR_RATIOS,
                stress_records=st_t5, cv_frame_runs=cv_t5, k_cap=4, rank_mode=rmode, spatial_dedup=sdedup,
            )
            res["arm"] = xarm
            a6_t5_by_arm[akey] = res
            ss = res["selected_stress"]
            print(
                f"  [A6 T5 {akey}] promoted={res['promoted']} sel={res['selected_key']} "
                f"avg_pts={res['selected_summary']['avg_pts']:.3f} ({res['selected_summary']['delta_vs_base']:+.3f}) "
                f"dist_wr={ss['distractor_wrong_accept']}/{ss['n_no_gt_in_top4']} (UB95<={ss['distractor_wrong_ub95_pct']:.1f}%) "
                f"cv5={res['cv5']['oof_delta']:+.3f} (wr={res['cv5']['oof_new_wrong']})",
                flush=True,
            )

    t5_prom_arms = [ak for ak, obj in a6_t5_by_arm.items() if obj["promoted"]]
    t5_win_akey = max(
        t5_prom_arms if t5_prom_arms else list(a6_t5_by_arm.keys()),
        key=lambda ak: (
            float(a6_t5_by_arm[ak]["selected_summary"]["avg_pts"]),
            int(a6_t5_by_arm[ak]["rank_mode"] == "inlier_top4"),
            int(not a6_t5_by_arm[ak]["spatial_dedup"]),
        ),
    )
    a6_t5 = a6_t5_by_arm[t5_win_akey]
    t5_win_mode = str(a6_t5["rank_mode"])
    a6_t5_out = {**a6_t5, "by_arm": a6_t5_by_arm, "winning_arm_key": t5_win_akey, "winning_rank_mode": t5_win_mode}

    # T4 branch: T3 + XoFTR (only eligible if T3 promoted)
    a6_t4_by_arm: dict[str, dict[str, Any]] = {}
    if t3_enabled:
        cfg_t3_base = MergedCascadeConfig(
            stage1_k=16, stage1_thr=int(t1_thr),
            s1_b_inside_enabled=t2b_spec["s1_b_inside_enabled"], s1_b_inside_thr=t2b_spec["s1_b_inside_thr"],
            s1_low_ratio_enabled=t2b_spec["s1_low_ratio_enabled"], s1_low_thr=t2b_spec["s1_low_thr"], s1_low_min_ratio=t2b_spec["s1_low_min_ratio"],
            stage2_enabled=True, stage2_k=t3_k2, stage2_thr=t3_thr, stage2_rank_mode=t3_rmode,
        )
        for rmode, (xarm, zx) in z_xoftr_by_mode.items():
            st_t4, cv_t4 = _build_stage3_records_and_cv_frames(
                mods, split, z_t1, z_up15, zx, cfg_t3_base, t2_ref_map, t2_ref_thr, active_ref_stages, k_cap=4, rank_mode=rmode
            )
            for sdedup in (False, True):
                akey = f"{rmode}_dedup{int(sdedup)}"
                res = _evaluate_stage3_grid(
                    mods, split, z_t1, z_up15, zx, cfg_t3_base, ev_t3,
                    s1_adaptive=t1_spec["adaptive"], ref_map=t2_ref_map, refine_thr=t2_ref_thr,
                    refine_stages=active_ref_stages, stage3_kind="xoftr", mode="ratio_gated",
                    thr_grid=XOFTR_THRS, ratio_grid=XOFTR_RATIOS,
                    stress_records=st_t4, cv_frame_runs=cv_t4, k_cap=4, rank_mode=rmode, spatial_dedup=sdedup,
                )
                res["arm"] = xarm
                a6_t4_by_arm[akey] = res
                ss = res["selected_stress"]
                print(
                    f"  [A6 T4 {akey}] promoted={res['promoted']} sel={res['selected_key']} "
                    f"avg_pts={res['selected_summary']['avg_pts']:.3f} ({res['selected_summary']['delta_vs_base']:+.3f}) "
                    f"dist_wr={ss['distractor_wrong_accept']}/{ss['n_no_gt_in_top4']} (UB95<={ss['distractor_wrong_ub95_pct']:.1f}%) "
                    f"cv5={res['cv5']['oof_delta']:+.3f}",
                    flush=True,
                )
        t4_prom_arms = [ak for ak, obj in a6_t4_by_arm.items() if obj["promoted"]]
        t4_win_akey = max(
            t4_prom_arms if t4_prom_arms else list(a6_t4_by_arm.keys()),
            key=lambda ak: (
                float(a6_t4_by_arm[ak]["selected_summary"]["avg_pts"]),
                int(a6_t4_by_arm[ak]["rank_mode"] == "inlier_top4"),
                int(not a6_t4_by_arm[ak]["spatial_dedup"]),
            ),
        )
        t4_win_mode = str(a6_t4_by_arm[t4_win_akey]["rank_mode"])
        a6_t4 = {**a6_t4_by_arm[t4_win_akey], "by_arm": a6_t4_by_arm, "winning_arm_key": t4_win_akey, "winning_rank_mode": t4_win_mode}
    else:
        t4_win_mode = t5_win_mode
        a6_t4 = {
            "promoted": False,
            "skipped_reason": "T3 (Stage-2 1.5x at k2<=4) did not pass A5 promotion; T4 disabled per branching rule.",
        }
        print("  [A6 T4 (T3+XoFTR)] skipped promotion because T3 did not pass A5.", flush=True)

    t5_spec = {
        "enabled": bool(a6_t5["promoted"]),
        "arm": str(a6_t5["arm"]),
        "rank_mode": t5_win_mode,
        "ratio_spatial_dedup": bool(a6_t5["spatial_dedup"]),
        "xoftr_ckpt": str(xoftr_ckpt),
        "xoftr_ckpt_sha256": xoftr_sha,
        "fallback_k": 4,
        "fallback_thr": int(a6_t5["selected_thr"]),
        "fallback_min_ratio": float(a6_t5["selected_min_ratio"]),
    }
    t4_spec = {
        "enabled": bool(t3_enabled and a6_t4.get("promoted", False)),
        "arm": str(a6_t4.get("arm", t5_spec["arm"])),
        "rank_mode": t4_win_mode,
        "ratio_spatial_dedup": bool(a6_t4.get("spatial_dedup", t5_spec["ratio_spatial_dedup"])),
        "xoftr_ckpt": str(xoftr_ckpt),
        "xoftr_ckpt_sha256": xoftr_sha,
        "fallback_k": 4,
        "fallback_thr": int(a6_t4.get("selected_thr", t5_spec["fallback_thr"])),
        "fallback_min_ratio": float(a6_t4.get("selected_min_ratio", t5_spec["fallback_min_ratio"])),
    }

    # A4 downstream check: does tight-crop 5% refinement help Stage-2 / Stage-3 rescued winners?
    downstream_refine_check: dict[str, Any] = {}
    if t2_enabled and (t3_enabled or t5_spec["enabled"]):
        use_t4 = bool(t3_enabled and t4_spec["enabled"])
        zx_best = z_xoftr_by_mode[t4_spec["rank_mode"] if use_t4 else t5_spec["rank_mode"]][1]
        best_fb_cfg = MergedCascadeConfig(
            stage1_k=16, stage1_thr=int(t1_thr),
            s1_b_inside_enabled=t2b_spec["s1_b_inside_enabled"], s1_b_inside_thr=t2b_spec["s1_b_inside_thr"],
            s1_low_ratio_enabled=t2b_spec["s1_low_ratio_enabled"], s1_low_thr=t2b_spec["s1_low_thr"], s1_low_min_ratio=t2b_spec["s1_low_min_ratio"],
            stage2_enabled=t3_enabled, stage2_k=t3_k2, stage2_thr=t3_thr, stage2_rank_mode=t3_rmode,
            stage3_enabled=t4_spec["enabled"] if t3_enabled else t5_spec["enabled"],
            stage3_k=4,
            stage3_thr=t4_spec["fallback_thr"] if use_t4 else t5_spec["fallback_thr"],
            stage3_min_ratio=t4_spec["fallback_min_ratio"] if use_t4 else t5_spec["fallback_min_ratio"],
            stage3_rank_mode=t4_spec["rank_mode"] if use_t4 else t5_spec["rank_mode"],
            stage3_ratio_spatial_dedup=bool(t4_spec["ratio_spatial_dedup"] if use_t4 else t5_spec["ratio_spatial_dedup"]),
        )
        ev_fb_base = evaluate_cascade_on_split(
            mods, split, z_t1, z_up15 if t3_enabled else None, zx_best, best_fb_cfg,
            s1_adaptive=t1_spec["adaptive"], ref_map=t2_ref_map, refine_thr=t2_ref_thr, refine_stages=active_ref_stages,
        )
        fb_only_winners = {
            k: v for k, v in ev_fb_base["_winners"].items() if ev_fb_base["_winner_stages"].get(k) not in set(active_ref_stages)
        }
        if fb_only_winners:
            rmap_fb = run_nadir_refine_for_winners(
                mods, split, f"{t1_arm}_fb_s23", t1_arm, fb_only_winners, rmargin="m0.05", subpixel=t2_subpx
            )
            merged_rmap = {**(t2_ref_map or {}), **rmap_fb}
            new_ref_stages = list(dict.fromkeys(list(active_ref_stages) + ["stage2_up15", "stage3_xoftr"]))
            ev_fb_all_ref = strip_private(
                evaluate_cascade_on_split(
                    mods, split, z_t1, z_up15 if t3_enabled else None, zx_best, best_fb_cfg,
                    s1_adaptive=t1_spec["adaptive"], ref_map=merged_rmap, refine_thr=t2_ref_thr,
                    refine_stages=new_ref_stages,
                )
            )
            delta_ds = round(ev_fb_all_ref["avg_pts"] - ev_fb_base["avg_pts"], 3)
            new_wr_ds = int(ev_fb_all_ref["wrong_cnt"]) - int(ev_fb_base["wrong_cnt"])
            downstream_refine_check = {
                "n_fallback_winners": len(fb_only_winners),
                "base_avg_pts": ev_fb_base["avg_pts"],
                "with_downstream_refit_avg_pts": ev_fb_all_ref["avg_pts"],
                "delta": delta_ds,
                "new_wrong": new_wr_ds,
                "adopt_downstream_refine": bool(delta_ds > 0.0 and new_wr_ds <= 0),
            }
            if downstream_refine_check["adopt_downstream_refine"]:
                t2_spec["refine_stages"] = new_ref_stages
            print(
                f"  [A4 downstream refine check] n={len(fb_only_winners)} delta={delta_ds:+.3f} "
                f"new_wr={new_wr_ds} adopt={downstream_refine_check['adopt_downstream_refine']}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # A7: Official ALIKED top-4 fallback (coarse_top4 & inlier_top4; first_accepted & ratio_gated)
    # ------------------------------------------------------------------
    print("\n--- [A7] Official ALIKED top-4 fallback (coarse_top4 vs inlier_top4, m0.10, fp16) ---", flush=True)
    aliked_kw = {"adaptive": True, "max_kp": 2048, "fp16": True}
    ensure_subset_matcher_cached(mods, "MP_aliked_m010", "fre|aliked|official|official", aliked_kw, split, margin, top_k_union=4)
    ensure_custom_rows_matcher_cached(
        mods, "MP_aliked_inlier4_m010", "fre|aliked|official|official", aliked_kw, split, margin,
        inlier_top4_rows, seed_cache_arm="MP_aliked_m010",
    )
    z_aliked_by_mode = {
        "coarse_top4": ("MP_aliked_m010", load_split_caches(mods, split, "MP_aliked_m010", margin)),
        "inlier_top4": ("MP_aliked_inlier4_m010", load_split_caches(mods, split, "MP_aliked_inlier4_m010", margin)),
    }

    # A7a: Standalone atop T2b (both coarse_top4 & inlier_top4, both first_accepted & ratio_gated)
    a7_t2_by_mode: dict[str, dict[str, Any]] = {}
    for rmode, (aarm, za) in z_aliked_by_mode.items():
        st_a7, cv_a7 = _build_stage3_records_and_cv_frames(
            mods, split, z_t1, None, za, cfg_t2b_base, t2_ref_map, t2_ref_thr, active_ref_stages, k_cap=4, rank_mode=rmode
        )
        res_fa = _evaluate_stage3_grid(
            mods, split, z_t1, None, za, cfg_t2b_base, ev_t2b,
            s1_adaptive=t1_spec["adaptive"], ref_map=t2_ref_map, refine_thr=t2_ref_thr,
            refine_stages=active_ref_stages, stage3_kind="aliked", mode="first_accepted",
            thr_grid=ALIKED_THRS, ratio_grid=(0.0,),
            stress_records=st_a7, cv_frame_runs=cv_a7, k_cap=4, rank_mode=rmode,
        )
        res_fa["arm"] = aarm
        res_rg = _evaluate_stage3_grid(
            mods, split, z_t1, None, za, cfg_t2b_base, ev_t2b,
            s1_adaptive=t1_spec["adaptive"], ref_map=t2_ref_map, refine_thr=t2_ref_thr,
            refine_stages=active_ref_stages, stage3_kind="aliked", mode="ratio_gated",
            thr_grid=ALIKED_THRS, ratio_grid=ALIKED_RATIOS,
            stress_records=st_a7, cv_frame_runs=cv_a7, k_cap=4, rank_mode=rmode,
        )
        res_rg["arm"] = aarm
        a7_t2_by_mode[rmode] = {"first_accepted": res_fa, "ratio_gated": res_rg}
        print(
            f"  [A7 atop T2b {rmode}] fa: prom={res_fa['promoted']} pts={res_fa['selected_summary']['avg_pts']:.3f} cv={res_fa['cv5']['oof_delta']:+.3f} | "
            f"rg: prom={res_rg['promoted']} pts={res_rg['selected_summary']['avg_pts']:.3f} cv={res_rg['cv5']['oof_delta']:+.3f}",
            flush=True,
        )

    # Pick best A7 atop T2b across rank modes for headline summary
    a7_t2_first = max((a7_t2_by_mode[rm]["first_accepted"] for rm in ("coarse_top4", "inlier_top4")),
                      key=lambda o: (o["promoted"], float(o["selected_summary"]["avg_pts"]), o["rank_mode"] == "inlier_top4"))
    a7_t2_ratio = max((a7_t2_by_mode[rm]["ratio_gated"] for rm in ("coarse_top4", "inlier_top4")),
                      key=lambda o: (o["promoted"], float(o["selected_summary"]["avg_pts"]), o["rank_mode"] == "inlier_top4"))

    # A7b: On remaining misses after winning XoFTR cascade (T4 or T5, using inlier_top4)
    a7_after_xoftr: dict[str, Any] = {}
    best_xoftr_id: Optional[str] = None
    if t4_spec["enabled"]:
        best_xoftr_id = "T4"
        ex_cfg = MergedCascadeConfig(
            stage1_k=16, stage1_thr=int(t1_thr),
            s1_b_inside_enabled=t2b_spec["s1_b_inside_enabled"], s1_b_inside_thr=t2b_spec["s1_b_inside_thr"],
            s1_low_ratio_enabled=t2b_spec["s1_low_ratio_enabled"], s1_low_thr=t2b_spec["s1_low_thr"], s1_low_min_ratio=t2b_spec["s1_low_min_ratio"],
            stage2_enabled=True, stage2_k=t3_k2, stage2_thr=t3_thr, stage2_rank_mode=t3_rmode,
            stage3_enabled=True, stage3_k=4,
            stage3_thr=t4_spec["fallback_thr"], stage3_min_ratio=t4_spec["fallback_min_ratio"],
            stage3_rank_mode=t4_spec["rank_mode"], stage3_ratio_spatial_dedup=bool(t4_spec["ratio_spatial_dedup"]),
        )
        ex_eval = a6_t4["selected_summary"]
        zx_ex = z_xoftr_by_mode[t4_spec["rank_mode"]][1]
    elif t5_spec["enabled"]:
        best_xoftr_id = "T5"
        ex_cfg = MergedCascadeConfig(
            stage1_k=16, stage1_thr=int(t1_thr),
            s1_b_inside_enabled=t2b_spec["s1_b_inside_enabled"], s1_b_inside_thr=t2b_spec["s1_b_inside_thr"],
            s1_low_ratio_enabled=t2b_spec["s1_low_ratio_enabled"], s1_low_thr=t2b_spec["s1_low_thr"], s1_low_min_ratio=t2b_spec["s1_low_min_ratio"],
            stage2_enabled=False,
            stage3_enabled=True, stage3_k=4,
            stage3_thr=t5_spec["fallback_thr"], stage3_min_ratio=t5_spec["fallback_min_ratio"],
            stage3_rank_mode=t5_spec["rank_mode"], stage3_ratio_spatial_dedup=bool(t5_spec["ratio_spatial_dedup"]),
        )
        ex_eval = a6_t5["selected_summary"]
        zx_ex = z_xoftr_by_mode[t5_spec["rank_mode"]][1]
    else:
        ex_cfg = None
        ex_eval = None
        zx_ex = None

    if best_xoftr_id is not None and ex_cfg is not None and ex_eval is not None and zx_ex is not None:
        za_in = z_aliked_by_mode["inlier_top4"][1]
        stress_a7_ex, cv_a7_ex = _build_stage3_records_and_cv_frames(
            mods, split, z_t1, z_up15 if best_xoftr_id == "T4" else None, za_in,
            cfg_t2b_base, t2_ref_map, t2_ref_thr, active_ref_stages,
            extra_stage3_map=zx_ex, extra_stage3_cfg=ex_cfg, k_cap=4, rank_mode="inlier_top4",
        )
        a7_after_xoftr = {
            "base_id": best_xoftr_id,
            "first_accepted": _evaluate_stage3_grid(
                mods, split, z_t1, z_up15 if best_xoftr_id == "T4" else None, za_in,
                cfg_t2b_base, ex_eval, s1_adaptive=t1_spec["adaptive"], ref_map=t2_ref_map,
                refine_thr=t2_ref_thr, refine_stages=active_ref_stages, stage3_kind="aliked",
                mode="first_accepted", thr_grid=ALIKED_THRS, ratio_grid=(0.0,),
                stress_records=stress_a7_ex, cv_frame_runs=cv_a7_ex, k_cap=4, rank_mode="inlier_top4", extra_upstream_pts={},
            ),
            "ratio_gated": _evaluate_stage3_grid(
                mods, split, z_t1, z_up15 if best_xoftr_id == "T4" else None, za_in,
                cfg_t2b_base, ex_eval, s1_adaptive=t1_spec["adaptive"], ref_map=t2_ref_map,
                refine_thr=t2_ref_thr, refine_stages=active_ref_stages, stage3_kind="aliked",
                mode="ratio_gated", thr_grid=ALIKED_THRS, ratio_grid=ALIKED_RATIOS,
                stress_records=stress_a7_ex, cv_frame_runs=cv_a7_ex, k_cap=4, rank_mode="inlier_top4", extra_upstream_pts={},
            ),
        }
        a7_after_xoftr["first_accepted"]["arm"] = "MP_aliked_inlier4_m010"
        a7_after_xoftr["ratio_gated"]["arm"] = "MP_aliked_inlier4_m010"

    # Decide optional T6_aliked promotion: must pass all A7 gates AND strictly beat best of T2b/T3/T5/T4
    best_existing_pts = max(
        float(ev_t2b["avg_pts"]),
        float(ev_t3["avg_pts"]) if t3_enabled else -999.0,
        float(a6_t5["selected_summary"]["avg_pts"]) if t5_spec["enabled"] else -999.0,
        float(a6_t4["selected_summary"]["avg_pts"]) if t4_spec["enabled"] else -999.0,
    )
    t6_cands: list[tuple[float, str, str, dict[str, Any]]] = []
    for mkey, obj in (("first_accepted", a7_t2_first), ("ratio_gated", a7_t2_ratio)):
        if obj["promoted"] and float(obj["selected_summary"]["avg_pts"]) > best_existing_pts:
            t6_cands.append((float(obj["selected_summary"]["avg_pts"]), "T2b", mkey, obj))
    if best_xoftr_id and a7_after_xoftr:
        for mkey in ("first_accepted", "ratio_gated"):
            obj = a7_after_xoftr[mkey]
            if obj["promoted"] and float(obj["selected_summary"]["avg_pts"]) > best_existing_pts:
                t6_cands.append((float(obj["selected_summary"]["avg_pts"]), best_xoftr_id, mkey, obj))

    if t6_cands:
        _, t6_base, t6_mode, t6_obj = max(t6_cands, key=lambda x: x[0])
        t6_spec = {
            "enabled": True,
            "base_id": t6_base,
            "selection_mode": t6_mode,
            "rank_mode": str(t6_obj.get("rank_mode", "inlier_top4")),
            "arm": str(t6_obj.get("arm", "MP_aliked_inlier4_m010")),
            "fallback_k": 4,
            "fallback_thr": int(t6_obj["selected_thr"]),
            "fallback_min_ratio": float(t6_obj["selected_min_ratio"]),
        }
    else:
        best_a7_diag = max((a7_t2_ratio, a7_t2_first), key=lambda o: float(o["selected_summary"]["avg_pts"]))
        t6_spec = {
            "enabled": False,
            "base_id": "T2b",
            "selection_mode": best_a7_diag["mode"],
            "rank_mode": str(best_a7_diag.get("rank_mode", "inlier_top4")),
            "arm": str(best_a7_diag.get("arm", "MP_aliked_inlier4_m010")),
            "fallback_k": 4,
            "fallback_thr": int(best_a7_diag["selected_thr"]),
            "fallback_min_ratio": float(best_a7_diag["selected_min_ratio"]),
        }
    print(f"  [A7 T6_aliked decision] promoted={t6_spec['enabled']} base={t6_spec['base_id']} mode={t6_spec['selection_mode']} rank={t6_spec['rank_mode']}", flush=True)

    payload = {
        "split": split,
        "margin": margin,
        "elapsed_s": round(time.time() - t_start, 1),
        "A1": {
            "checkpoints": ckpt_hashes,
            "best_is_distinct": best_is_distinct,
            "p67_fp32_k32_t80_parity": ev_p67_k32_t80,
            "p67_fp32_k32_t80_abs_diff_vs_6_553": round(parity_diff, 4),
            "sweeps_k16": a1_sweeps,
            "funnels": a1_funnels,
            "p67_minus_p100_adapt_on": p67_minus_p100_adapt_on,
        },
        "A2": {
            "fp16_vs_fp32_p67_delta": fp16_parity_delta,
            "adopt_fp16": adopt_fp16,
            "winner_fp32_check": win_fp32_check,
            "sweeps_k16": a2_sweeps,
            "funnels": a2_funnels,
            "p67_minus_p100_adapt_off": p67_minus_p100_adapt_off,
            "winner": {k: v for k, v in a12_winner.items() if k != "cache_key"},
        },
        "A3": {
            "subpixel_arm": subpx_arm,
            "sweep_k16": a3_sweep,
            "funnel": a3_funnel,
            "selected_thr": subpx_thr,
            "selected_summary": subpx_sum,
            "adopt_subpixel": adopt_subpx,
        },
        "A4": {
            "t1_base": ev_t1,
            "grid": a4_grid,
            "promoted": t2_enabled,
            "selected": t2_spec,
            "downstream_refine_check": downstream_refine_check,
        },
        "A4b": {
            "t2_base": ev_t2,
            "b_inside_grid": a4b_b_inside_grid,
            "low_ratio_grid": a4b_low_ratio_grid,
            "joint_grid": a4b_joint_grid,
            "low_ratio_cv5": a4b_low_cv5,
            "postcheck_refine_check": a4b_ref_check,
            "promoted": t2b_enabled,
            "selected": t2b_spec,
            "selected_summary": ev_t2b,
        },
        "A5": {
            "variants": {
                vn: {"arm": vi["arm"], "upsample": vi["upsample"], "adaptive": vi["adaptive"], "funnel": vi["funnel"]}
                for vn, vi in a5_variants.items()
            },
            "deploy_cv5": a5_deploy_cv5,
            "deploy_grid_k_le_4": a5_deploy_grid,
            "diagnostic_grid_k_8_16": a5_diag_grid,
            "promoted": t3_enabled,
            "selected": t3_spec,
        },
        "A6": {
            "xoftr_arms": {"coarse_top4": "MP_xoftr_m010", "inlier_top4": "MP_xoftr_inlier4_m010"},
            "xoftr_ckpt": str(xoftr_ckpt),
            "xoftr_ckpt_sha256": xoftr_sha,
            "T5_t2_plus_xoftr": a6_t5_out,
            "T4_t3_plus_xoftr": a6_t4,
        },
        "A7": {
            "aliked_arms": {"coarse_top4": "MP_aliked_m010", "inlier_top4": "MP_aliked_inlier4_m010"},
            "atop_T2b_by_rank_mode": a7_t2_by_mode,
            "atop_T2_first_accepted": a7_t2_first,
            "atop_T2_ratio_gated": a7_t2_ratio,
            "after_xoftr": a7_after_xoftr,
            "selected": t6_spec,
        },
        "selected_configs": {
            "T1": t1_spec,
            "T2": t2_spec,
            "T2b": t2b_spec,
            "T3": t3_spec,
            "T4": t4_spec,
            "T5": t5_spec,
            "T6_aliked": t6_spec,
        },
    }
    atomic_write_json(OUT_JSON, payload)
    print(f"\n[DONE] Saved {OUT_JSON} in {payload['elapsed_s']}s.", flush=True)


if __name__ == "__main__":
    main()
