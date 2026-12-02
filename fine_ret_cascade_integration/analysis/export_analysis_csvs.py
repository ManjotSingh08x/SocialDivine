#!/usr/bin/env python3
"""Export flat, portable summary & forensic CSVs for tune (180 frames) and test-320 (320 frames).

Writes gitignored CSVs to `fine_ret_cascade_integration/results/{tune,test320}/csv/`:
  1. config_summary.csv       - 1 row per config (T0a..T6_aliked) with scores, deltas, bands, Jetson latency/RAM
  2. per_run_decisions.csv    - 1 row per (config, frame_id, coarse) with IMU/tilt, GT rank, err_m, failure_category
  3. top16_candidates.csv     - 1 row per (frame_id, coarse, rank 0..15) for dynamic single-frame forensics
  4. ablation_sweeps.csv      - Tidy A1-A7 + A4b ablation sweeps with 95% Clopper-Pearson UBs & 5-fold CV (tune)
  5. paired_bootstrap_ci.csv  - Frame-level paired bootstrap 95% CIs
  6. true_tile_funnel_all.csv - Concatenated true-tile repeatability/descriptor/inlier funnel across arms
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
INTEGRATION_DIR = THIS_DIR.parent
if str(INTEGRATION_DIR) not in sys.path:
    sys.path.insert(0, str(INTEGRATION_DIR))

from common import (  # noqa: E402
    ALT_BANDS,
    JETSON_COARSE_MS,
    JETSON_DISK_ADAPT_MS,
    JETSON_DISK_NOADAPT_MS,
    JETSON_DISK_UP15_NOADAPT_MS,
    JETSON_QPREP_QFEAT_MS,
    JETSON_XOFTR_FRESH_MS,
    MergedCascadeConfig,
    _load_mods,
    decide_merged,
    half_tile_sep_m,
    load_split_caches,
    project_union_cache,
    rank_candidates_by_s1_inliers,
    register_mp_disk,
    run_nadir_refine_for_winners,
    slice_projected,
)

RESULTS_DIR = INTEGRATION_DIR / "results"

FAIL_BITS = (
    (1, "B_INLIERS"),
    (2, "B_SCALE"),
    (4, "B_ROT"),
    (8, "B_INSIDE"),
    (16, "B_PRIOR"),
)


def decode_fail_flags(fail_val: int) -> str:
    fv = int(fail_val)
    if fv < 0:
        return f"UNCACHED_OR_NOFIT({fv})"
    if fv == 0:
        return "PASS"
    flags = [name for bit, name in FAIL_BITS if (fv & bit)]
    return "|".join(flags) if flags else f"FLAG({fv})"


def classify_failure_category(
    *,
    answered: bool,
    err_m: float,
    sigma_m: float,
    gt_in_top16: bool,
    s1_truth_inliers: int,
    inl_gt12: float,
    rep6: float,
    rep6_chance: float,
) -> str:
    """Mutually exclusive 7-bucket diagnostic classification for every evaluation run."""
    if answered and math.isfinite(err_m):
        if err_m <= sigma_m:
            return "resolved_le1s"
        if err_m > 8.0 * sigma_m:
            return "severe_wrong_gt8s"
        return "resolved_precision_gap"

    if not gt_in_top16:
        return "coarse_miss_gt_out_of_top16"
    if (math.isfinite(inl_gt12) and inl_gt12 >= 30.0) or s1_truth_inliers >= 40:
        return "gate_killed_true_match"
    if math.isfinite(rep6) and math.isfinite(rep6_chance) and rep6 <= rep6_chance:
        return "detector_repeatability_failure"
    return "descriptor_matching_failure"


def _meta_float(meta: Mapping[str, Any], *keys: str) -> float:
    for k in keys:
        if k in meta and meta[k] not in (None, ""):
            try:
                return float(meta[k])
            except (TypeError, ValueError):
                pass
    return float("nan")


def _wrap_signed_deg(angle_deg: float) -> float:
    if not math.isfinite(angle_deg):
        return float("nan")
    return ((angle_deg + 180.0) % 360.0) - 180.0


def _export_config_summary(split_name: str, res_json: Mapping[str, Any], out_csv: Path) -> None:
    cfgs = res_json.get("configs", {})
    t0a = float(cfgs.get("T0a", {}).get("avg_pts", 0.0))
    t0c = float(cfgs.get("T0c", {}).get("avg_pts", 0.0))
    rows = []
    for cid, ev in cfgs.items():
        bb = ev.get("by_band", {})
        j = ev.get("jetson", {})
        sc = ev.get("stage_counts", {})
        rows.append(
            {
                "split": split_name,
                "config_id": cid,
                "label": ev.get("label", cid),
                "enabled": ev.get("enabled", True),
                "n_frames": ev.get("n_frames", 0),
                "n_runs": ev.get("n_runs", 0),
                "avg_pts": ev.get("avg_pts", 0.0),
                "delta_vs_T0a": round(float(ev.get("avg_pts", 0.0)) - t0a, 3),
                "delta_vs_T0c": round(float(ev.get("avg_pts", 0.0)) - t0c, 3),
                "ans_pct": ev.get("ans_pct", 0.0),
                "le1s_pct": ev.get("le1s_pct", 0.0),
                "le2s_pct": ev.get("le2s_pct", 0.0),
                "wrong_cnt": ev.get("wrong_cnt", 0),
                "wrong_pct": ev.get("wrong_pct", 0.0),
                "med_err_m": ev.get("med_err_m", float("nan")),
                "pts_lt300": bb.get("<300", float("nan")),
                "pts_300_800": bb.get("300-800", float("nan")),
                "pts_800_1200": bb.get("800-1200", float("nan")),
                "pts_ge1200": bb.get(">=1200", float("nan")),
                "cnt_stage1": sc.get("stage1", 0),
                "cnt_stage1_b_inside": sc.get("stage1_b_inside", 0),
                "cnt_stage1_low_ratio": sc.get("stage1_low_ratio", 0),
                "cnt_stage2_up15": sc.get("stage2_up15", 0),
                "cnt_stage3": sc.get("stage3_xoftr", sc.get("stage3_aliked", 0)),
                "cnt_rejected": sc.get("rejected", 0),
                "ref_replaced_pct": ev.get("ref_replaced_pct", 0.0),
                "jetson_mean_s": j.get("amortized_mean_s", float("nan")),
                "jetson_p95_s": j.get("amortized_p95_s", float("nan")),
                "jetson_worst_fresh_s": j.get("worst_case_fresh_s", float("nan")),
                "jetson_worst_reuse_s": j.get("worst_case_reuse_crops_s", float("nan")),
                "weights_mb": j.get("weights_mb", float("nan")),
                "peak_ram_mb": j.get("peak_ram_mb", float("nan")),
                "within_24s_deadline": j.get("within_24s_deadline", True),
            }
        )
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def _export_bootstrap_csv(split_name: str, res_json: Mapping[str, Any], out_csv: Path) -> None:
    rows = []
    for pair, b in res_json.get("paired_bootstrap_95ci", {}).items():
        a_lbl, b_lbl = pair.split("_vs_")
        rows.append(
            {
                "split": split_name,
                "pair": pair,
                "config_a": a_lbl,
                "config_b": b_lbl,
                "mean_diff": b["mean"],
                "ci95_lo": b["ci95_lo"],
                "ci95_hi": b["ci95_hi"],
                "p_ge0": b["p_ge0"],
                "n_boot": 2000,
                "seed": 42,
            }
        )
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def _export_ablation_sweeps_csv(abl: Mapping[str, Any], out_csv: Path) -> None:
    rows: list[dict[str, Any]] = []
    # A1 & A2 threshold sweeps
    for ab_id, block in (("A1", abl["A1"]["sweeps_k16"]), ("A2", abl["A2"]["sweeps_k16"])):
        for variant, sw in block.items():
            for thr_s, g in sw["by_thr"].items():
                rows.append(
                    {
                        "ablation_id": ab_id, "variant": variant, "rank_mode": "coarse_top16",
                        "spatial_dedup": False, "k_cap": 16, "thr": int(thr_s), "min_ratio": 0.0,
                        "avg_pts": g["avg_pts"], "delta_vs_base": float("nan"), "rescues": 0,
                        "wrong_cnt": g["wrong_cnt"], "wrong_pct": g["wrong_pct"],
                        "distractor_wrong": float("nan"), "distractor_any": float("nan"),
                        "distractor_n": float("nan"), "distractor_wrong_ub95_pct": float("nan"),
                        "cv5_oof_avg_pts": float("nan"), "cv5_oof_delta": float("nan"),
                        "cv5_oof_new_wrong": float("nan"), "cv5_passes": None,
                        "jetson_worst_s": g["jetson"]["worst_case_fresh_s"], "promoted": None,
                    }
                )
    # A3 subpixel sweep
    for thr_s, g in abl["A3"]["sweep_k16"]["by_thr"].items():
        rows.append(
            {
                "ablation_id": "A3", "variant": abl["A3"]["subpixel_arm"], "rank_mode": "coarse_top16",
                "spatial_dedup": False, "k_cap": 16, "thr": int(thr_s), "min_ratio": 0.0,
                "avg_pts": g["avg_pts"], "delta_vs_base": float("nan"), "rescues": 0,
                "wrong_cnt": g["wrong_cnt"], "wrong_pct": g["wrong_pct"],
                "distractor_wrong": float("nan"), "distractor_any": float("nan"),
                "distractor_n": float("nan"), "distractor_wrong_ub95_pct": float("nan"),
                "cv5_oof_avg_pts": float("nan"), "cv5_oof_delta": float("nan"),
                "cv5_oof_new_wrong": float("nan"), "cv5_passes": None,
                "jetson_worst_s": g["jetson"]["worst_case_fresh_s"], "promoted": abl["A3"]["adopt_subpixel"],
            }
        )
    # A4 refine grid
    for k, g in abl["A4"]["grid"].items():
        spx_s, rt_s = k.split("_rt")
        rows.append(
            {
                "ablation_id": "A4", "variant": spx_s, "rank_mode": "nadir_m005",
                "spatial_dedup": False, "k_cap": 1, "thr": int(rt_s), "min_ratio": 0.0,
                "avg_pts": g["avg_pts"], "delta_vs_base": g["delta_vs_t1"], "rescues": 0,
                "wrong_cnt": g["wrong_cnt"], "wrong_pct": g["wrong_pct"],
                "distractor_wrong": float("nan"), "distractor_any": float("nan"),
                "distractor_n": float("nan"), "distractor_wrong_ub95_pct": float("nan"),
                "cv5_oof_avg_pts": float("nan"), "cv5_oof_delta": float("nan"),
                "cv5_oof_new_wrong": float("nan"), "cv5_passes": None,
                "jetson_worst_s": g["jetson"]["worst_case_fresh_s"], "promoted": abl["A4"]["promoted"],
            }
        )
    # A4b post-check grid
    if "A4b" in abl:
        a4b = abl["A4b"]
        for k, g in a4b["b_inside_grid"].items():
            rows.append(
                {
                    "ablation_id": "A4b", "variant": "B_INSIDE_only", "rank_mode": "stage1_k16",
                    "spatial_dedup": False, "k_cap": 16, "thr": int(k[2:]), "min_ratio": 0.0,
                    "avg_pts": g["avg_pts"], "delta_vs_base": g["delta_vs_t2"], "rescues": g["rescues"],
                    "wrong_cnt": g["wrong_cnt"], "wrong_pct": g["wrong_pct"],
                    "distractor_wrong": float("nan"), "distractor_any": float("nan"),
                    "distractor_n": float("nan"), "distractor_wrong_ub95_pct": float("nan"),
                    "cv5_oof_avg_pts": float("nan"), "cv5_oof_delta": float("nan"),
                    "cv5_oof_new_wrong": float("nan"), "cv5_passes": None,
                    "jetson_worst_s": g["jetson"]["worst_case_fresh_s"], "promoted": a4b["selected"]["s1_b_inside_enabled"],
                }
            )
        for grp_name, grp in (("low_ratio_only", a4b["low_ratio_grid"]), ("joint_b_inside_low_ratio", a4b["joint_grid"])):
            for k, g in grp.items():
                pt, pr = k.split("_r")
                rows.append(
                    {
                        "ablation_id": "A4b", "variant": grp_name, "rank_mode": "stage1_k16",
                        "spatial_dedup": False, "k_cap": 16, "thr": int(pt[1:]), "min_ratio": float(pr),
                        "avg_pts": g["avg_pts"], "delta_vs_base": g["delta_vs_t2"],
                        "rescues": g.get("rescues", g.get("rescues_bi", 0) + g.get("rescues_lr", 0)),
                        "wrong_cnt": g["wrong_cnt"], "wrong_pct": g["wrong_pct"],
                        "distractor_wrong": float("nan"), "distractor_any": float("nan"),
                        "distractor_n": float("nan"), "distractor_wrong_ub95_pct": float("nan"),
                        "cv5_oof_avg_pts": a4b["low_ratio_cv5"]["oof_avg_pts"],
                        "cv5_oof_delta": a4b["low_ratio_cv5"]["oof_delta"],
                        "cv5_oof_new_wrong": a4b["low_ratio_cv5"]["oof_new_wrong"],
                        "cv5_passes": a4b["low_ratio_cv5"]["passes_cv_gate"],
                        "jetson_worst_s": g["jetson"]["worst_case_fresh_s"], "promoted": a4b["selected"]["s1_low_ratio_enabled"],
                    }
                )
    # A5 deploy & diagnostic grids
    for k, g in abl["A5"]["deploy_grid_k_le_4"].items():
        # key: <variant>_<rank_mode>_k<k2>_t<t2>
        parts = k.rsplit("_k", 1)
        k2_s, t2_s = parts[1].split("_t")
        rows.append(
            {
                "ablation_id": "A5", "variant": g.get("variant", "up15_s3"),
                "rank_mode": g.get("rank_mode", "coarse_top4"), "spatial_dedup": False,
                "k_cap": int(k2_s), "thr": int(t2_s), "min_ratio": 0.0,
                "avg_pts": g["avg_pts"], "delta_vs_base": g.get("delta_vs_base", g.get("delta_vs_t2")),
                "rescues": g["s2_rescues"], "wrong_cnt": g["wrong_cnt"], "wrong_pct": g["wrong_pct"],
                "distractor_wrong": g.get("distractor_wrong_accept", float("nan")),
                "distractor_any": g.get("distractor_any_accept", float("nan")),
                "distractor_n": g.get("n_no_gt_in_top_k2", float("nan")),
                "distractor_wrong_ub95_pct": g.get("distractor_wrong_ub95_pct", float("nan")),
                "cv5_oof_avg_pts": float("nan"), "cv5_oof_delta": g.get("cv5_oof_delta", float("nan")),
                "cv5_oof_new_wrong": g.get("cv5_oof_new_wrong", float("nan")),
                "cv5_passes": g.get("cv5_passes"), "jetson_worst_s": g["jetson"]["worst_case_fresh_s"],
                "promoted": abl["A5"]["promoted"],
            }
        )
    for k, g in abl["A5"]["diagnostic_grid_k_8_16"].items():
        k2_s, t2_s = k[1:].split("_t")
        rows.append(
            {
                "ablation_id": "A5_diag", "variant": "up15_s3_diag", "rank_mode": "coarse_top4",
                "spatial_dedup": False, "k_cap": int(k2_s), "thr": int(t2_s), "min_ratio": 0.0,
                "avg_pts": g["avg_pts"], "delta_vs_base": g.get("delta_vs_base", g.get("delta_vs_t2")),
                "rescues": g["s2_rescues"], "wrong_cnt": g["wrong_cnt"], "wrong_pct": g["wrong_pct"],
                "distractor_wrong": float("nan"), "distractor_any": float("nan"),
                "distractor_n": float("nan"), "distractor_wrong_ub95_pct": float("nan"),
                "cv5_oof_avg_pts": float("nan"), "cv5_oof_delta": float("nan"),
                "cv5_oof_new_wrong": float("nan"), "cv5_passes": None,
                "jetson_worst_s": g["jetson"]["worst_case_fresh_s"], "promoted": False,
            }
        )
    # A6 & A7 grids
    def _add_s3_block(ab_id: str, label: str, obj: Mapping[str, Any]) -> None:
        cv = obj.get("cv5", {})
        for k, g in obj.get("grid", {}).items():
            if "_r" in k:
                pt, pr = k.split("_r")
                thr_v, mr_v = int(pt[1:]), float(pr)
            else:
                thr_v, mr_v = int(k[1:]), 0.0
            sc = g.get("stage_counts", {})
            rows.append(
                {
                    "ablation_id": ab_id, "variant": label,
                    "rank_mode": obj.get("rank_mode", "coarse_top4"),
                    "spatial_dedup": bool(obj.get("spatial_dedup", False)),
                    "k_cap": int(obj.get("k_cap", 4)), "thr": thr_v, "min_ratio": mr_v,
                    "avg_pts": g["avg_pts"], "delta_vs_base": g["delta_vs_base"],
                    "rescues": sc.get("stage3_xoftr", sc.get("stage3_aliked", g.get("rescues", 0))),
                    "wrong_cnt": g["wrong_cnt"], "wrong_pct": g["wrong_pct"],
                    "distractor_wrong": g.get("distractor_wrong_accept", float("nan")),
                    "distractor_any": g.get("distractor_any_accept", float("nan")),
                    "distractor_n": g.get("n_no_gt_in_top4", float("nan")),
                    "distractor_wrong_ub95_pct": g.get("distractor_wrong_ub95_pct", float("nan")),
                    "cv5_oof_avg_pts": cv.get("oof_avg_pts", float("nan")),
                    "cv5_oof_delta": cv.get("oof_delta", float("nan")),
                    "cv5_oof_new_wrong": cv.get("oof_new_wrong", float("nan")),
                    "cv5_passes": cv.get("passes_cv_gate"),
                    "jetson_worst_s": g.get("jetson", {}).get("worst_case_fresh_s", float("nan")),
                    "promoted": obj.get("promoted"),
                }
            )

    for branch, blk in (("T5_xoftr", abl["A6"]["T5_t2_plus_xoftr"]), ("T4_xoftr", abl["A6"].get("T4_t3_plus_xoftr", {}))):
        if "by_arm" in blk:
            for ak, obj in blk["by_arm"].items():
                _add_s3_block("A6", f"{branch}_{ak}", obj)
        elif "grid" in blk:
            _add_s3_block("A6", branch, blk)
    for rm, sub in abl["A7"].get("atop_T2b_by_rank_mode", {}).items():
        for mode_k, obj in sub.items():
            _add_s3_block("A7", f"aliked_T2b_{rm}_{mode_k}", obj)
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def _export_funnels_concat(funnels_dir: Path, split_name: str, out_csv: Path) -> pd.DataFrame:
    dfs = []
    if funnels_dir.exists():
        for fp in sorted(funnels_dir.glob("*.csv")):
            df = pd.read_csv(fp)
            if not df.empty:
                df.insert(0, "split", split_name)
                df.insert(1, "funnel_file", fp.name)
                dfs.append(df)
    cat = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    cat.to_csv(out_csv, index=False)
    return cat


def export_split(split: str) -> None:
    split_dir_name = "test320" if split == "test" else "tune"
    sdir = RESULTS_DIR / split_dir_name
    csv_dir = sdir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    res_path = sdir / ("test320_results.json" if split == "test" else "tune_results.json")
    if not res_path.exists():
        raise SystemExit(f"Missing {res_path}. Run tune or test320-frozen first.")
    res_json = json.loads(res_path.read_text(encoding="utf-8"))

    # 1. config_summary.csv & 2. paired_bootstrap_ci.csv
    _export_config_summary(split_dir_name, res_json, csv_dir / "config_summary.csv")
    _export_bootstrap_csv(split_dir_name, res_json, csv_dir / "paired_bootstrap_ci.csv")

    # 3. ablation_sweeps.csv (tune split)
    abl_path = RESULTS_DIR / "tune" / "ablations_tune.json"
    if split == "tune" and abl_path.exists():
        _export_ablation_sweeps_csv(json.loads(abl_path.read_text(encoding="utf-8")), csv_dir / "ablation_sweeps.csv")

    # 4. true_tile_funnel_all.csv
    funnel_df = _export_funnels_concat(sdir / "funnels", split_dir_name, csv_dir / "true_tile_funnel_all.csv")

    # 5. per_run_decisions.csv & 6. top16_candidates.csv (reconstructed cleanly from cached .npz + manifest/sel)
    mods = _load_mods()
    MS, SC, FM = mods["MS"], mods["SC"], mods["FM"]
    if split == "test":
        mp = Path(res_json["manifest_path"])
        if not mp.is_absolute() and not mp.exists():
            mp = INTEGRATION_DIR / mp
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        sel = manifest
        t0_list = manifest["T0_baselines"]
    else:
        sel = res_json["selected_configs"]
        t0_list = [
            {"id": "T0a", "arm": "A0", "margin": "m0.50", "setting": 0, "thr": 30},
            {"id": "T0b", "arm": "A0", "margin": "m0.10", "setting": 0, "thr": 30},
            {"id": "T0c", "arm": "F_disk", "margin": "m0.10", "setting": 0, "thr": 20},
        ]

    t1_s = sel["T1"]
    t2_s = sel["T2"]
    t2b_s = sel.get("T2b", {"enabled": False})
    t3_s = sel["T3"]
    t4_s = sel["T4"]
    t5_s = sel["T5"]
    margin = str(t1_s.get("margin", "m0.10"))

    register_mp_disk(
        mods, t1_s["arm"], t1_s["ckpt"],
        disk_weights=t1_s.get("disk_weights", "epipolar"), upsample=1.0,
        adaptive=bool(t1_s["adaptive"]), fp16=bool(t1_s["fp16"]), subpixel=bool(t1_s["subpixel"]),
    )
    z_t1 = load_split_caches(mods, split, t1_s["arm"], margin)
    z_t3 = load_split_caches(mods, split, t3_s["arm"], margin) if (split == "tune" or t3_s.get("enabled")) else None
    z_xoftr = load_split_caches(mods, split, str(t5_s.get("arm", "MP_xoftr_m010")), margin) if (split == "tune" or t5_s.get("enabled") or t4_s.get("enabled")) else None
    t0_caches = {b["id"]: load_split_caches(mods, split, b["arm"], b["margin"], int(b["setting"])) for b in t0_list}

    # Build per-arm true-tile funnel lookup by (arm, frame_id)
    funnel_by_arm: dict[str, dict[str, dict[str, Any]]] = {}
    if not funnel_df.empty:
        for _, r in funnel_df.iterrows():
            arm_k = str(r["arm"])
            funnel_by_arm.setdefault(arm_k, {})[str(r["frame_id"])] = r.to_dict()
    t1_funnel_by_fid = funnel_by_arm.get(t1_s["arm"], {})
    if not t1_funnel_by_fid and not funnel_df.empty:
        sub_f = funnel_df[funnel_df["funnel_file"].str.contains("T1_")]
        for _, r in sub_f.iterrows():
            t1_funnel_by_fid[str(r["frame_id"])] = r.to_dict()

    # Load existing cached refit maps (0 GPU cost — already cached on disk during tune / test320)
    ref_stages = tuple(t2_s.get("refine_stages", ["stage1"]))
    ref_thr = int(t2_s.get("refine_thr", 60))
    ref_dir_root = Path(mods["A"].OUT) / split / f"{t1_s['arm']}_mp_refine"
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

    t2b_kw = dict(
        s1_b_inside_enabled=bool(t2b_s.get("enabled", False) and t2b_s.get("s1_b_inside_enabled", False)),
        s1_b_inside_thr=int(t2b_s.get("s1_b_inside_thr", 100)),
        s1_low_ratio_enabled=bool(t2b_s.get("enabled", False) and t2b_s.get("s1_low_ratio_enabled", False)),
        s1_low_thr=int(t2b_s.get("s1_low_thr", 40)),
        s1_low_min_ratio=float(t2b_s.get("s1_low_min_ratio", 2.0)),
    )

    eval_specs: list[tuple[str, str, Any, Any, Any, MergedCascadeConfig, bool, bool, Sequence[str]]] = []
    for b in t0_list:
        eval_specs.append((b["id"], str(b["arm"]), t0_caches[b["id"]], None, None, MergedCascadeConfig(stage1_k=16, stage1_thr=int(b["thr"])), True, False, ()))
    cfg_t1 = MergedCascadeConfig(stage1_k=int(t1_s["stage1_k"]), stage1_thr=int(t1_s["stage1_thr"]))
    eval_specs.append(("T1", str(t1_s["arm"]), z_t1, None, None, cfg_t1, bool(t1_s["adaptive"]), False, ()))
    if t2_s.get("enabled", False):
        eval_specs.append(("T2", str(t1_s["arm"]), z_t1, None, None, cfg_t1, bool(t1_s["adaptive"]), True, ("stage1",)))
    if t2b_s.get("enabled", False):
        cfg_t2b = MergedCascadeConfig(stage1_k=int(t1_s["stage1_k"]), stage1_thr=int(t1_s["stage1_thr"]), **t2b_kw)
        eval_specs.append(("T2b", str(t1_s["arm"]), z_t1, None, None, cfg_t2b, bool(t1_s["adaptive"]), bool(t2_s.get("enabled")), ref_stages))
    if (split == "tune" or t3_s.get("enabled", False)) and z_t3 is not None:
        cfg_t3 = MergedCascadeConfig(
            stage1_k=int(t1_s["stage1_k"]), stage1_thr=int(t1_s["stage1_thr"]), **t2b_kw,
            stage2_enabled=True, stage2_k=int(t3_s["stage2_k"]), stage2_thr=int(t3_s["stage2_thr"]),
            stage2_rank_mode=str(t3_s.get("stage2_rank_mode", "coarse_top4")),
        )
        eval_specs.append(("T3", str(t1_s["arm"]), z_t1, z_t3, None, cfg_t3, bool(t1_s["adaptive"]), bool(t2_s.get("enabled")), ref_stages))
    if (split == "tune" or t5_s.get("enabled", False)) and z_xoftr is not None:
        cfg_t5 = MergedCascadeConfig(
            stage1_k=int(t1_s["stage1_k"]), stage1_thr=int(t1_s["stage1_thr"]), **t2b_kw,
            stage2_enabled=False, stage3_enabled=True, stage3_k=int(t5_s["fallback_k"]),
            stage3_thr=int(t5_s["fallback_thr"]), stage3_min_ratio=float(t5_s["fallback_min_ratio"]),
            stage3_rank_mode=str(t5_s.get("rank_mode", "coarse_top4")),
            stage3_ratio_spatial_dedup=bool(t5_s.get("ratio_spatial_dedup", False)),
        )
        eval_specs.append(("T5", str(t1_s["arm"]), z_t1, None, z_xoftr, cfg_t5, bool(t1_s["adaptive"]), bool(t2_s.get("enabled")), ref_stages))
    if (split == "tune" or t4_s.get("enabled", False)) and z_t3 is not None and z_xoftr is not None:
        cfg_t4 = MergedCascadeConfig(
            stage1_k=int(t1_s["stage1_k"]), stage1_thr=int(t1_s["stage1_thr"]), **t2b_kw,
            stage2_enabled=True, stage2_k=int(t3_s["stage2_k"]), stage2_thr=int(t3_s["stage2_thr"]),
            stage2_rank_mode=str(t3_s.get("stage2_rank_mode", "coarse_top4")),
            stage3_enabled=True, stage3_k=int(t4_s["fallback_k"]),
            stage3_thr=int(t4_s["fallback_thr"]), stage3_min_ratio=float(t4_s["fallback_min_ratio"]),
            stage3_rank_mode=str(t4_s.get("rank_mode", "coarse_top4")),
            stage3_ratio_spatial_dedup=bool(t4_s.get("ratio_spatial_dedup", False)),
        )
        eval_specs.append(("T4", str(t1_s["arm"]), z_t1, z_t3, z_xoftr, cfg_t4, bool(t1_s["adaptive"]), bool(t2_s.get("enabled")), ref_stages))

    per_run_rows: list[dict[str, Any]] = []
    top16_rows: list[dict[str, Any]] = []
    t_fixed = (JETSON_COARSE_MS + JETSON_QPREP_QFEAT_MS) / 1000.0

    for ctx, L in MS.frames(split):
        fid = str(ctx["frame_id"])
        meta = ctx.get("meta", {})
        alt_m = float(ctx["alt"])
        cam_fx = float(ctx["cam_fx"])
        band = str(MS.GROUPS[ctx["band"]])
        sigma_m = float(SC.reference_sigma(alt_m, cam_fx))
        ht_m = half_tile_sep_m(alt_m, cam_fx)
        glat, glon = float(ctx["lat_gt"]), float(ctx["lon_gt"])
        yaw = _meta_float(meta, "yaw", "Yaw", "gimbal_yaw", "heading")
        pitch = _wrap_signed_deg(_meta_float(meta, "pitch", "Pitch", "gimbal_pitch"))
        roll = _wrap_signed_deg(_meta_float(meta, "roll", "Roll", "gimbal_roll"))
        tilt = math.hypot(pitch, roll) if (math.isfinite(pitch) and math.isfinite(roll)) else float("nan")
        img_name = Path(str(ctx.get("image_path", ""))).name
        n_union = len(L["pos"])

        z1_f = z_t1.get(fid)
        z2_f = z_t3.get(fid) if z_t3 is not None else None
        z3_f = z_xoftr.get(fid) if z_xoftr is not None else None
        proj1 = project_union_cache(z1_f, n_union)
        proj2 = project_union_cache(z2_f, n_union) if z2_f is not None else None
        proj3 = project_union_cache(z3_f, n_union) if z3_f is not None else None

        truth_row = -1
        if z1_f is not None and z1_f.get("funnel") is not None:
            tr = json.loads(str(z1_f["funnel"])).get("truth")
            if tr is not None and "row" in tr:
                truth_row = int(tr["row"])

        for c_idx, c in enumerate(MS.COARSES):
            sel16 = SC._select(L, c, 16)
            sel4_c = SC._select(L, c, 4)
            sub1_16 = slice_projected(proj1, sel16)
            sel4_in = rank_candidates_by_s1_inliers(sub1_16, sel16, k_out=4)

            sel16_list = sel16.tolist()
            gt_rank = sel16_list.index(truth_row) if truth_row in sel16_list else -1
            gt_in_16 = gt_rank >= 0
            gt_in_4c = truth_row in sel4_c.tolist()
            gt_in_4i = truth_row in sel4_in.tolist()

            # Top-16 candidate detail rows for dynamic inspect_frame()
            for rnk, urow in enumerate(sel16_list):
                top16_rows.append(
                    {
                        "split": split_dir_name,
                        "frame_id": fid,
                        "coarse_id": f"list_{c_idx}",
                        "rank": rnk,
                        "union_row": int(urow),
                        "is_gt": bool(urow == truth_row),
                        "s1_inliers": int(proj1["inliers"][urow]),
                        "s1_fail": int(proj1["fail"][urow]),
                        "s1_fail_flags": decode_fail_flags(int(proj1["fail"][urow])),
                        "s2_inliers": int(proj2["inliers"][urow]) if proj2 is not None else -1,
                        "s2_fail": int(proj2["fail"][urow]) if proj2 is not None else -1,
                        "s3_inliers": int(proj3["inliers"][urow]) if proj3 is not None else -1,
                        "s3_fail": int(proj3["fail"][urow]) if proj3 is not None else -1,
                    }
                )

            # Per-config decision rows (each config uses its own Stage-1 cache & funnel!)
            for cid, arm_s1, z1m, z2m, z3m, cfg, s1_ad, use_ref, rstages in eval_specs:
                z1_cfg = z1m.get(fid)
                proj_cfg = proj1 if z1m is z_t1 else project_union_cache(z1_cfg, n_union)
                s1_tr_inl = int(proj_cfg["inliers"][truth_row]) if 0 <= truth_row < n_union else 0
                s1_tr_fail = int(proj_cfg["fail"][truth_row]) if 0 <= truth_row < n_union else -1
                tf = funnel_by_arm.get(arm_s1, t1_funnel_by_fid).get(fid, {})
                rep6 = float(tf.get("rep6", float("nan")))
                rep6_ch = float(tf.get("rep6_chance", float("nan")))
                nnprec6 = float(tf.get("nnprec6", float("nan")))
                inl_gt12 = float(tf.get("inl_gt12", float("nan")))
                h_err_px = float(tf.get("h_err_px", float("nan")))

                dec = decide_merged(
                    z1_cfg, z2m.get(fid) if z2m else None, z3m.get(fid) if z3m else None,
                    n_union, sel16, SC._select(L, c, cfg.stage2_k), SC._select(L, c, cfg.stage3_k),
                    cfg, min_sep_m=(ht_m if cfg.stage3_ratio_spatial_dedup else 0.0),
                )
                t_s1 = (JETSON_DISK_ADAPT_MS if s1_ad else JETSON_DISK_NOADAPT_MS) / 1000.0
                est_t = t_fixed + dec.n_s1_eval * t_s1 + dec.n_s2_eval * (JETSON_DISK_UP15_NOADAPT_MS / 1000.0) + dec.n_s3_eval * (JETSON_XOFTR_FRESH_MS / 1000.0)

                refit_applied = False
                if not dec.answered:
                    err_raw, err_fin, err_sig, pts, wr = float("nan"), float("nan"), float("nan"), 0.0, False
                else:
                    err_raw = float(np.asarray(SC.geodesic_m(dec.est_lat, dec.est_lon, glat, glon)).reshape(-1)[0])
                    lat_u, lon_u = dec.est_lat, dec.est_lon
                    if use_ref and dec.stage in set(rstages):
                        est_t += t_s1
                        rr = ref_map_all.get((fid, c))
                        if rr is not None and np.isfinite(rr["lat"]) and np.isfinite(rr["lon"]):
                            other = (int(rr["fail"]) & ~int(FM.B_INLIERS)) if int(rr["fail"]) >= 0 else 1
                            if other == 0 and int(rr["inliers"]) >= ref_thr:
                                lat_u, lon_u = float(rr["lat"]), float(rr["lon"])
                                refit_applied = True
                    err_fin = float(np.asarray(SC.geodesic_m(lat_u, lon_u, glat, glon)).reshape(-1)[0])
                    err_sig = err_fin / max(sigma_m, 1e-6)
                    pts = float(SC.points(err_fin, sigma_m))
                    wr = bool(err_fin > 8.0 * sigma_m)

                fcat = classify_failure_category(
                    answered=dec.answered, err_m=err_fin, sigma_m=sigma_m,
                    gt_in_top16=gt_in_16, s1_truth_inliers=s1_tr_inl,
                    inl_gt12=inl_gt12, rep6=rep6, rep6_chance=rep6_ch,
                )
                per_run_rows.append(
                    {
                        "split": split_dir_name,
                        "config_id": cid,
                        "frame_id": fid,
                        "image_name": img_name,
                        "coarse_id": f"list_{c_idx}",
                        "alt_m": round(alt_m, 1),
                        "band": band,
                        "cam_fx": round(cam_fx, 2),
                        "yaw_deg": round(yaw, 2) if math.isfinite(yaw) else float("nan"),
                        "pitch_deg": round(pitch, 2) if math.isfinite(pitch) else float("nan"),
                        "roll_deg": round(roll, 2) if math.isfinite(roll) else float("nan"),
                        "tilt_deg": round(tilt, 2) if math.isfinite(tilt) else float("nan"),
                        "sigma_m": round(sigma_m, 2),
                        "truth_row": truth_row,
                        "gt_coarse_rank": gt_rank,
                        "gt_in_top16": gt_in_16,
                        "gt_in_top4_coarse": gt_in_4c,
                        "gt_in_top4_inlier": gt_in_4i,
                        "answered": dec.answered,
                        "stage": dec.stage,
                        "cand_index": dec.cand_index,
                        "union_row": dec.union_row,
                        "inliers": dec.inliers,
                        "s1_truth_inliers": s1_tr_inl,
                        "s1_truth_fail": s1_tr_fail,
                        "s1_truth_fail_flags": decode_fail_flags(s1_tr_fail),
                        "top1_top2_ratio": round(dec.top1_top2_ratio, 3) if math.isfinite(dec.top1_top2_ratio) else float("nan"),
                        "refit_applied": refit_applied,
                        "err_m_raw": round(err_raw, 2) if math.isfinite(err_raw) else float("nan"),
                        "err_m_final": round(err_fin, 2) if math.isfinite(err_fin) else float("nan"),
                        "err_sigma": round(err_sig, 3) if math.isfinite(err_sig) else float("nan"),
                        "points": pts,
                        "wrong_gt8s": wr,
                        "n_s1_eval": dec.n_s1_eval,
                        "n_s2_eval": dec.n_s2_eval,
                        "n_s3_eval": dec.n_s3_eval,
                        "est_jetson_s": round(est_t, 3),
                        "rep6": round(rep6, 4) if math.isfinite(rep6) else float("nan"),
                        "rep6_chance": round(rep6_ch, 4) if math.isfinite(rep6_ch) else float("nan"),
                        "nnprec6": round(nnprec6, 4) if math.isfinite(nnprec6) else float("nan"),
                        "inl_gt12": round(inl_gt12, 1) if math.isfinite(inl_gt12) else float("nan"),
                        "h_err_px": round(h_err_px, 2) if math.isfinite(h_err_px) else float("nan"),
                        "failure_category": fcat,
                    }
                )

    pd.DataFrame(per_run_rows).to_csv(csv_dir / "per_run_decisions.csv", index=False)
    pd.DataFrame(top16_rows).to_csv(csv_dir / "top16_candidates.csv", index=False)
    print(f"[EXPORTED] {split_dir_name} CSVs written to {csv_dir} ({len(per_run_rows)} run rows, {len(top16_rows)} top-16 rows)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Export portable summary & forensic CSVs.")
    p.add_argument("--split", choices=("tune", "test", "both"), default="tune")
    args = p.parse_args()
    if args.split in ("tune", "both"):
        export_split("tune")
    if args.split in ("test", "both"):
        export_split("test")


if __name__ == "__main__":
    main()
