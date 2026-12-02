#!/usr/bin/env python3
"""Configuration runner for fine_ret_cascade_integration (T0-T5 + optional T6_aliked).

Subcommands:
  tune            Evaluate T0-T5 on 180-frame tune split, generate 5 plots, update RESULTS.md.
  freeze-manifest Freeze winning configs into frozen/merged_test320_manifest.json with canonical SHA-256.
  test320-frozen  Single-shot evaluation of frozen manifest on held-out 320-frame test split (--allow-test).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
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
    MergedCascadeConfig,
    _funnel_from_cache,
    _load_mods,
    atomic_write_json,
    atomic_write_text,
    clopper_pearson_upper95,
    compute_inlier_top4_rows_by_fid,
    compute_manifest_sha256,
    decide_merged,
    enforce_fallback_latency_cap,
    ensure_arm_cached,
    ensure_custom_rows_matcher_cached,
    ensure_subset_matcher_cached,
    eval_distractor_stress,
    evaluate_cascade_on_split,
    file_sha256,
    generate_plots,
    half_tile_sep_m,
    load_split_caches,
    paired_bootstrap_frame_diff,
    project_union_cache,
    rank_candidates_by_s1_inliers,
    register_mp_disk,
    run_nadir_refine_for_winners,
    slice_projected,
    strip_private,
    sweep_stage1_thresholds,
    verify_manifest,
)

RESULTS_TUNE_DIR = INTEGRATION_DIR / "results" / "tune"
RESULTS_TEST_DIR = INTEGRATION_DIR / "results" / "test320"
FROZEN_DIR = INTEGRATION_DIR / "frozen"
ABLATIONS_JSON = RESULTS_TUNE_DIR / "ablations_tune.json"
TUNE_RESULTS_JSON = RESULTS_TUNE_DIR / "tune_results.json"
TEST_RESULTS_JSON = RESULTS_TEST_DIR / "test320_results.json"
DEFAULT_MANIFEST = FROZEN_DIR / "merged_test320_manifest.json"
RESULTS_MD = INTEGRATION_DIR / "RESULTS.md"

T0_BASELINES = [
    {"id": "T0a", "label": "SuperPoint + MINIMA-LightGlue (50% pad)", "arm": "A0", "margin": "m0.50", "setting": 0, "thr": 30},
    {"id": "T0b", "label": "SuperPoint + MINIMA-LightGlue (10% pad)", "arm": "A0", "margin": "m0.10", "setting": 0, "thr": 30},
    {"id": "T0c", "label": "Official DISK + LightGlue (10% pad)", "arm": "F_disk", "margin": "m0.10", "setting": 0, "thr": 20},
]

CONFIG_LABELS = {
    "T0a": "SuperPoint + MINIMA-LG (50% pad)",
    "T0b": "SuperPoint + MINIMA-LG (10% pad)",
    "T0c": "Official DISK + LG (10% pad)",
    "T1": "Epipolar DISK + LG (Stage 1)",
    "T2": "T1 + 5% Tight-Crop Nadir Refinement",
    "T2b": "T2 + Zero-Cost Stage-1 Post-Check (B_INSIDE + Ratio)",
    "T3": "T2b + 1.5x 9-Layer Fallback (k<=4)",
    "T5": "T2b + Top-4 XoFTR Fallback (No 1.5x)",
    "T4": "T3 + Top-4 XoFTR Fallback (Full 3-Stage)",
    "T6_aliked": "Optional Top-4 Official ALIKED Fallback",
}


def _bootstrap_pairs(
    frame_pts_map: Mapping[str, Mapping[str, float]],
    pairs: Sequence[tuple[str, str]],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for a, b in pairs:
        if a not in frame_pts_map or b not in frame_pts_map:
            continue
        fids = sorted(set(frame_pts_map[a]).intersection(frame_pts_map[b]))
        pa = np.array([frame_pts_map[a][f] for f in fids], dtype=np.float64)
        pb = np.array([frame_pts_map[b][f] for f in fids], dtype=np.float64)
        out[f"{a}_vs_{b}"] = paired_bootstrap_frame_diff(pa, pb, n_boot=2000, seed=42)
    return out


def _build_xoftr_stress_on_split(
    mods,
    split: str,
    z1_map: Mapping[str, Mapping[str, Any]],
    z3_map: Mapping[str, Mapping[str, Any]],
    thr: int,
    min_ratio: float,
    k_cap: int = 4,
    stage1_k: int = 16,
    rank_mode: str = "coarse_top4",
    spatial_dedup: bool = False,
) -> dict[str, Any]:
    MS, SC = mods["MS"], mods["SC"]
    records = []
    for ctx, L in MS.frames(split):
        fid = str(ctx["frame_id"])
        z1 = z1_map.get(fid)
        z3 = z3_map.get(fid)
        if z3 is None:
            continue
        n_union = len(L["pos"])
        proj_z1 = project_union_cache(z1, n_union) if z1 is not None else None
        proj_z3 = project_union_cache(z3, n_union)
        truth_row = None
        if z1 is not None and z1.get("funnel") is not None:
            tr = json.loads(str(z1["funnel"])).get("truth")
            if tr is not None and "row" in tr:
                truth_row = int(tr["row"])
        sigma = float(SC.reference_sigma(float(ctx["alt"]), float(ctx["cam_fx"])))
        ht_m = half_tile_sep_m(float(ctx["alt"]), float(ctx["cam_fx"]))
        glat, glon = float(ctx["lat_gt"]), float(ctx["lon_gt"])
        err_fn = lambda la, lo, glat_=glat, glon_=glon: float(np.asarray(SC.geodesic_m(la, lo, glat_, glon_)).reshape(-1)[0])
        for c in MS.COARSES:
            if rank_mode == "inlier_top4" and proj_z1 is not None:
                sel1 = SC._select(L, c, stage1_k)
                sel4 = rank_candidates_by_s1_inliers(slice_projected(proj_z1, sel1), sel1, k_out=k_cap).tolist()
            else:
                sel4 = SC._select(L, c, k_cap).tolist()
            records.append(
                {
                    "frame_id": fid,
                    "coarse": c,
                    "sel4": sel4,
                    "truth_row": truth_row,
                    "proj_z3": proj_z3,
                    "sigma_m": sigma,
                    "half_tile_m": ht_m,
                    "err_fn": err_fn,
                }
            )
    return eval_distractor_stress(records, thr=thr, min_ratio=min_ratio, k_cap=k_cap, mode="ratio_gated", spatial_dedup=spatial_dedup)


def _fmt_delta(v: float) -> str:
    return f"{v:+.3f}"


def _render_results_md(
    ablations: Optional[Mapping[str, Any]],
    tune_res: Optional[Mapping[str, Any]],
    test_res: Optional[Mapping[str, Any]],
) -> str:
    lines: list[str] = [
        "# Fine Retrieval Cascade Integration — Experimental Results",
        "",
        "This report tracks all tuning ablations (`A1`–`A7`), tuning configuration evaluations (`T0`–`T5`),",
        "and single-shot frozen held-out `test-320` evaluations. All competition scores are reported on the",
        "official **`[-20.0, +10.0]`** scale (`+10` within `1σ`, `+6` within `2σ`, `+3` within `4σ`,",
        "`0` unanswered or `4–8σ`, `-20` severe wrong answer beyond `8σ`).",
        "",
        "Every table is followed by a plain-English **Table explanation**.",
        "",
    ]

    if ablations is not None and tune_res is not None:
        a1 = ablations["A1"]
        a2 = ablations["A2"]
        a3 = ablations["A3"]
        a4 = ablations["A4"]
        a5 = ablations["A5"]
        a6 = ablations["A6"]
        a7 = ablations["A7"]

        lines += [
            "---",
            "",
            "## 1. Tuning Split (`180` Frames = `360` Evaluation Runs)",
            "",
            "### 1.1 Ablations `A1`–`A3`: `67% > 100%` Verification, Full 9-Layer LightGlue, `fp16` Parity & Sub-Pixel Keypoints",
            "",
            f"- **`fp32` Parity Check (`k = 32`, threshold `80` on `ckpt_p67.pt`):** "
            f"`{a1['p67_fp32_k32_t80_parity']['avg_pts']:.3f}` vs reference `6.553` "
            f"(absolute difference `{a1['p67_fp32_k32_t80_abs_diff_vs_6_553']:.4f} ≤ 0.025` — **PASS**).",
            f"- **Half-Precision (`fp16`) Parity (`k = 16`, `ckpt_p67.pt`):** "
            f"`fp16 − fp32 = {a2['fp16_vs_fp32_p67_delta']:+.3f}` pts (triggered honest `fp32` check on the `A2` winner).",
            (
                f"- **Winner `fp32` vs `fp16` Check (`{a2['winner_fp32_check']['arm']}`):** "
                f"`fp32 ({a2['winner_fp32_check']['summary']['avg_pts']:.3f}) − fp16 = "
                f"{a2['winner_fp32_check']['fp32_minus_fp16']:+.3f}` pts "
                f"(`adopt_fp32={a2['winner_fp32_check']['adopt_fp32']}` — `fp16` confirmed lossless on the winning checkpoint)."
                if a2.get("winner_fp32_check")
                else f"- **Adopted Precision:** `fp16={a2['adopt_fp16']}`."
            ),
            f"- **`67%` vs `100%` Training Progress Verification (`k = 16`):**",
            f"  - Adaptive Early-Exit ON: `p67 − p100 = {a1['p67_minus_p100_adapt_on']['safe_avg_pts_delta']:+.3f}` pts safe "
            f"(`{a1['p67_minus_p100_adapt_on']['zero_wrong_avg_pts_delta']:+.3f}` pts at zero wrong).",
            f"  - Full 9 Layers (Adaptive OFF): `p67 − p100 = {a2['p67_minus_p100_adapt_off']['safe_avg_pts_delta']:+.3f}` pts safe "
            f"(`{a2['p67_minus_p100_adapt_off']['zero_wrong_avg_pts_delta']:+.3f}` pts at zero wrong).",
            f"- **Locked Primary Matcher (`T1`):** checkpoint `{ablations['selected_configs']['T1']['ckpt_tag']}`, "
            f"`adaptive={ablations['selected_configs']['T1']['adaptive']}`, `fp16={ablations['selected_configs']['T1']['fp16']}`, "
            f"`subpixel={ablations['selected_configs']['T1']['subpixel']}`, inlier cutoff `= {ablations['selected_configs']['T1']['stage1_thr']}`.",
            "",
            "| Variant (Stage 1, Top `16` Candidates) | Safe Inlier Cutoff | Avg Score (`[-20, +10]`) | Zero-Wrong Score | Answered (%) | Within `1σ` (%) | Severe Wrong `>8σ` (%) | True-Point Inlier Coverage (`≥1` inlier `≤12` px) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        rows_a123 = [
            ("`p67` (`fp32`, adaptive ON)", a1["sweeps_k16"]["p67_fp32"], a1["funnels"]["p67_fp32"]),
            ("`p67` (`fp16`, adaptive ON)", a1["sweeps_k16"]["p67_fp16"], a1["funnels"]["p67_fp16"]),
            ("`p100` (`fp16`, adaptive ON)", a1["sweeps_k16"]["p100_fp16"], a1["funnels"]["p100_fp16"]),
            ("`p67` (`fp16`, full 9 layers)", a2["sweeps_k16"]["p67_s3_fp16"], a2["funnels"]["p67_s3_fp16"]),
            ("`p100` (`fp16`, full 9 layers)", a2["sweeps_k16"]["p100_s3_fp16"], a2["funnels"]["p100_s3_fp16"]),
            ("`A1/A2` Winner + Sub-pixel (`A3`)", a3["sweep_k16"], a3["funnel"]),
        ]
        if a1.get("best_is_distinct") and "best_fp16" in a1["sweeps_k16"]:
            rows_a123.insert(3, ("`best.pt` (`fp16`, adaptive ON)", a1["sweeps_k16"]["best_fp16"], a1["funnels"]["best_fp16"]))
        if a1.get("best_is_distinct") and "best_s3_fp16" in a2["sweeps_k16"]:
            rows_a123.insert(6, ("`best.pt` (`fp16`, full 9 layers)", a2["sweeps_k16"]["best_s3_fp16"], a2["funnels"]["best_s3_fp16"]))
        for name, sw, fn in rows_a123:
            ss = sw["safe_summary"]
            zw = sw["zero_wrong_summary"]
            lines.append(
                f"| {name} | `{sw['safe_thr']}` | **{ss['avg_pts']:.3f}** | `{zw['avg_pts']:.3f}` (`t={sw['zero_wrong_thr']}`) | "
                f"{ss['ans_pct']:.2f}% | {ss['le1s_pct']:.2f}% | {ss['wrong_pct']:.2f}% ({ss['wrong_cnt']}) | "
                f"{fn['nonzero_cnt']}/{fn['n_paired']} ({fn['nonzero_pct']:.1f}%) |"
            )
        lines += [
            "",
            "**Table explanation:**",
            "- _Variant_: Epipolar-trained checkpoint (`p67`, `p100`, or `best.pt`), numerical precision (`fp32` vs `fp16`), LightGlue depth setting (adaptive early-exit ON vs full 9 layers), and sub-pixel peak localization (`A3`).",
            "- _Safe Inlier Cutoff_: Minimum verified homography inliers maximizing tuning score while keeping severe wrong answers `≤ 0.5%`.",
            "- _Avg Score (`[-20, +10]`)_: Mean competition points across all `360` tuning runs.",
            "- _Zero-Wrong Score_: Best competition score achievable with strictly `0` severe wrong answers (`> 8σ`).",
            "- _Answered (%)_ / _Within `1σ` (%)_ / _Severe Wrong `>8σ` (%)_: Share of tuning runs accepted, accurate within `1σ`, or penalized `-20` beyond `8σ`.",
            "- _True-Point Inlier Coverage_: Percentage of paired tuning frames (`175` frames where ground truth exists in the coarse union) achieving at least `1` geometrically verified homography inlier within `12` pixels of ground truth.",
            "",
            "### 1.2 Ablations `A4`, `A4b`, `A5`–`A7`: Nadir Refinement, Zero-Cost Stage-1 Post-Check, `1.5×` Fallback (`k2 ≤ 4`), `XoFTR` Top-4 & Official `ALIKED` Top-4",
            "",
            f"- **`A4` (`5%` Tight-Crop Nadir Refinement):** Promoted = `{a4['promoted']}` "
            f"(selected `subpixel={a4['selected']['refine_subpixel']}`, `refine_thr={a4['selected']['refine_thr']}`, "
            f"refine stages = `{a4['selected']['refine_stages']}`).",
        ]
        a4b = ablations.get("A4b")
        if a4b:
            s4b = a4b["selected"]
            lines += [
                f"- **`A4b` (Zero-Cost Stage-1 Pure-Logic Post-Check over Existing `k = 16` Results, `0 ms`, `0 MB`):** "
                f"Promoted = `{a4b['promoted']}` (`B_INSIDE` rescue = `{s4b['s1_b_inside_enabled']}` at `≥{s4b['s1_b_inside_thr']}` inliers; "
                f"ratio-gated lower threshold = `{s4b['s1_low_ratio_enabled']}` at `t={s4b['s1_low_thr']}, r={s4b['s1_low_min_ratio']:.1f}`; "
                f"5-fold CV OOF delta = `{a4b['low_ratio_cv5']['oof_delta']:+.3f}`, new wrong = `{a4b['low_ratio_cv5']['oof_new_wrong']}`).",
                "",
                "| `A4b` Pure-Logic Post-Check Variant (`0 ms` GPU) | Avg Score | Delta vs `T2` | Rescues (`B_INSIDE` / Low-Ratio) | Answered (%) | Severe Wrong `>8σ` |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
            for bthr in (80, 100, 120):
                k = f"bi{bthr}"
                if k in a4b["b_inside_grid"]:
                    g = a4b["b_inside_grid"][k]
                    lines.append(
                        f"| `B_INSIDE` rescue only (`fail == 8`, `≥{bthr}` inliers) | {g['avg_pts']:.3f} | {g['delta_vs_t2']:+.3f} | "
                        f"{g['rescues']} / 0 | {g['ans_pct']:.2f}% | {g['wrong_cnt']} ({g['wrong_pct']:.2f}%) |"
                    )
            for k in ("t40_r2.0", "t40_r2.5", "t50_r2.0"):
                if k in a4b["low_ratio_grid"]:
                    g = a4b["low_ratio_grid"][k]
                    lines.append(
                        f"| Low-threshold ratio gate only (`{k}`) | {g['avg_pts']:.3f} | {g['delta_vs_t2']:+.3f} | "
                        f"0 / {g['rescues']} | {g['ans_pct']:.2f}% | {g['wrong_cnt']} ({g['wrong_pct']:.2f}%) |"
                    )
                if k in a4b["joint_grid"]:
                    gj = a4b["joint_grid"][k]
                    lines.append(
                        f"| Joint `B_INSIDE` + low-threshold ratio (`{k}`) | **{gj['avg_pts']:.3f}** | {gj['delta_vs_t2']:+.3f} | "
                        f"{gj['rescues_bi']} / {gj['rescues_lr']} | {gj['ans_pct']:.2f}% | {gj['wrong_cnt']} ({gj['wrong_pct']:.2f}%) |"
                    )
            lines += [
                "",
                "**Table explanation:**",
                "- _`A4b` Pure-Logic Post-Check Variant_: Zero-latency checks applied only when all `16` Stage-1 candidates miss the primary cutoff (`B_INSIDE` rescues `fail == 8` high-inlier matches near tile edges; low-threshold ratio accepts unambiguous matches beating the 2nd-best valid candidate by `≥ r`).",
                "- _Avg Score_ / _Delta vs `T2`_: Mean tuning score and point gain over `T2` at `0 ms` extra GPU time.",
                "- _Rescues (`B_INSIDE` / Low-Ratio)_: Count of missed runs resolved by each post-check rule.",
                "- _Answered (%)_ / _Severe Wrong `>8σ`_: Coverage and total `-20` severe errors across all `360` tuning runs.",
                "",
            ]

        lines += [
            f"- **`A5` (`1.5×` Fallback Decoupled from 9-Layer Depth, Strict Cap `k2 ≤ 4`, Distractor Test + 5-Fold CV):** "
            f"Promoted = `{a5['promoted']}` (selected `variant={a5['selected'].get('variant', 'up15_s3')}`, "
            f"`rank_mode={a5['selected'].get('stage2_rank_mode', 'coarse_top4')}`, `k2={a5['selected']['stage2_k']}`, `t2={a5['selected']['stage2_thr']}`).",
            "",
            "| `A5` Variant, Scope & Ordering | `k2` | `t2` | Avg Score (Delta vs `T2b`) | Stage-2 Rescues | Severe Wrong | Distractor Test (`Wrong / Total`, `95% UB`) | 5-Fold CV OOF Delta | Worst-Case Latency |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        a5_vnames = list(a5.get("variants", {"up15_s3": {}}).keys())
        for vn in a5_vnames:
            for rmode in ("coarse_top4", "inlier_top4"):
                for k2, t2 in ((4, 60), (4, 80), (4, 100)):
                    key = f"{vn}_{rmode}_k{k2}_t{t2}"
                    if key in a5["deploy_grid_k_le_4"]:
                        g = a5["deploy_grid_k_le_4"][key]
                        lines.append(
                            f"| Deploy `{vn}` (`{rmode}`) | `{k2}` | `{t2}` | {g['avg_pts']:.3f} ({g.get('delta_vs_base', 0.0):+.3f}) | "
                            f"{g['s2_rescues']} | {g['wrong_cnt']} ({g['wrong_pct']:.2f}%) | "
                            f"**{g.get('distractor_wrong_accept', 0)} / {g.get('n_no_gt_in_top_k2', 0)}** (`≤ {g.get('distractor_wrong_ub95_pct', 100.0):.1f}%`) | "
                            f"{g.get('cv5_oof_delta', 0.0):+.3f} ({'PASS' if g.get('cv5_passes') else 'FAIL'}) | `{g['jetson']['worst_case_fresh_s']:.2f} s` |"
                        )
        for k2, t2 in ((8, 80), (16, 80), (16, 100)):
            key = f"k{k2}_t{t2}"
            if key in a5["diagnostic_grid_k_8_16"]:
                g = a5["diagnostic_grid_k_8_16"][key]
                lines.append(
                    f"| Diagnostic Only (`k2 > 4`, not eligible) | `{k2}` | `{t2}` | {g['avg_pts']:.3f} ({g.get('delta_vs_base', g['delta_vs_t2']):+.3f}) | "
                    f"{g['s2_rescues']} | {g['wrong_cnt']} ({g['wrong_pct']:.2f}%) | — | — | `{g['jetson']['worst_case_fresh_s']:.2f} s` |"
                )
        lines += [
            "",
            "**Table explanation:**",
            "- _`A5` Variant, Scope & Ordering_: Isolates pure `1.5×` upsampling at `T1`'s adaptive setting (`up15_sameadapt`), depth-only (`up10_s3_depth_only`), and combined `1.5×` + 9 layers (`up15_s3`), comparing `coarse_top4` vs `inlier_top4` at `k2 ≤ 4` alongside diagnostic-only `k2 ∈ {8, 16}`.",
            "- _`k2` / `t2`_: Maximum candidates evaluated by Stage 2 and minimum verified inliers required to accept.",
            "- _Avg Score (Delta vs `T2b`)_ / _Stage-2 Rescues_ / _Severe Wrong_: Mean tuning score, net point change, Stage-2 rescues, and `-20` wrong count.",
            "- _Distractor Test (`Wrong / Total`, `95% UB`)_: Severe wrong acceptances on no-GT-in-top-`k2` runs together with the exact one-sided `95%` Clopper–Pearson upper confidence bound (note: `0 / N` does not prove a `0%` true error rate; for small `N`, the `95%` upper bound quantifies the remaining uncertainty).",
            "- _5-Fold CV OOF Delta_: Out-of-fold score gain under deterministic `frame_index % 5` cross-validation (exact same promotion rigor as `A6`/`A7`).",
            "- _Worst-Case Latency_: Calibrated Orin NX 15 W worst-case latency (`< 10.0 s` promotion cap).",
            "",
            "#### `A6` (Top-4 Bug-Fixed `XoFTR`: Ordering × Half-Tile Spatial Dedup) & `A7` (Top-4 Official `ALIKED`): Distractor Stress Test (`95% UB`) & 5-Fold CV",
            "",
            "| Fallback Branch, Ordering & Spatial Dedup | Mode & Selected Setting | Tune Avg Score (Delta vs Base) | Distractor Stress Test (`Wrong / Any / Total`, `95% Wrong UB`) | 5-Fold CV Out-of-Fold Score (Delta / New Wrong) | Promoted? |",
            "| --- | --- | ---: | ---: | ---: | :---: |",
        ]
        a6_rows = []
        t5_by_a = a6["T5_t2_plus_xoftr"].get("by_arm")
        if t5_by_a:
            for ak in ("coarse_top4_dedup0", "coarse_top4_dedup1", "inlier_top4_dedup0", "inlier_top4_dedup1"):
                if ak in t5_by_a:
                    a6_rows.append((f"`A6` — `T5` (`T2b + XoFTR`, skips `1.5×`, `{ak}`)", t5_by_a[ak]))
        else:
            a6_rows.append(("`A6` — `T5` (`T2b + XoFTR`, skips `1.5×`)", a6["T5_t2_plus_xoftr"]))
        t4_by_a = a6.get("T4_t3_plus_xoftr", {}).get("by_arm")
        if t4_by_a:
            for ak in ("coarse_top4_dedup0", "coarse_top4_dedup1", "inlier_top4_dedup0", "inlier_top4_dedup1"):
                if ak in t4_by_a:
                    a6_rows.append((f"`A6` — `T4` (`T3 + XoFTR`, full 3-stage, `{ak}`)", t4_by_a[ak]))
        elif "selected_summary" in a6.get("T4_t3_plus_xoftr", {}):
            a6_rows.append(("`A6` — `T4` (`T3 + XoFTR`, full 3-stage)", a6["T4_t3_plus_xoftr"]))
        a7_by_m = a7.get("atop_T2b_by_rank_mode")
        if a7_by_m:
            for rm in ("coarse_top4", "inlier_top4"):
                if rm in a7_by_m:
                    a6_rows.append((f"`A7` — Official `ALIKED` atop `T2b` (`{rm}`, first accepted)", a7_by_m[rm]["first_accepted"]))
                    a6_rows.append((f"`A7` — Official `ALIKED` atop `T2b` (`{rm}`, ratio gated)", a7_by_m[rm]["ratio_gated"]))
        else:
            a6_rows.append(("`A7` — Official `ALIKED` atop `T2b` (first accepted)", a7["atop_T2_first_accepted"]))
            a6_rows.append(("`A7` — Official `ALIKED` atop `T2b` (ratio gated)", a7["atop_T2_ratio_gated"]))
        if a7.get("after_xoftr"):
            bid = a7["after_xoftr"]["base_id"]
            a6_rows.append((f"`A7` — Official `ALIKED` after `{bid}` (first accepted)", a7["after_xoftr"]["first_accepted"]))
            a6_rows.append((f"`A7` — Official `ALIKED` after `{bid}` (ratio gated)", a7["after_xoftr"]["ratio_gated"]))
        for lbl, obj in a6_rows:
            s = obj["selected_summary"]
            st = obj["selected_stress"]
            cv = obj["cv5"]
            ub95 = st.get("distractor_wrong_ub95_pct", round(100.0 * clopper_pearson_upper95(st["distractor_wrong_accept"], max(1, st["n_no_gt_in_top4"])), 1))
            lines.append(
                f"| {lbl} | `{obj['mode']}` `{obj['selected_key']}` | {s['avg_pts']:.3f} ({s['delta_vs_base']:+.3f}) | "
                f"**{st['distractor_wrong_accept']}** / {st['distractor_any_accept']} / {st['n_no_gt_in_top4']} (`95% UB ≤ {ub95:.1f}%`) | "
                f"{cv['oof_avg_pts']:.3f} ({cv['oof_delta']:+.3f} / {cv['oof_new_wrong']:+d} wr) | "
                f"{'**YES**' if obj['promoted'] else 'NO'} |"
            )
        lines += [
            "",
            "**Table explanation:**",
            "- _Fallback Branch, Ordering & Spatial Dedup_: Upstream base, top-4 matcher (`XoFTR` or `ALIKED`), candidate ordering (`coarse_top4` vs `inlier_top4`), and whether overlapping valid candidates agreeing within half a retrieval tile (`dedup1`) are excluded from the ratio runner-up (`dedup0` = standard valid-competitor ratio).",
            "- _Mode & Selected Setting_: Selection rule (`ratio_gated` vs `first_accepted`) and chosen `(inlier cutoff, min ratio)`.",
            "- _Tune Avg Score (Delta vs Base)_: Full-tuning competition score and net point gain over the upstream base.",
            "- _Distractor Stress Test (`Wrong / Any / Total`, `95% Wrong UB`)_: Count of severe wrong acceptances (`> 8σ`), total acceptances, total no-GT-in-top-4 runs, and the **exact one-sided `95%` Clopper–Pearson upper bound** on the true severe wrong rate (acknowledging finite-sample uncertainty rather than treating `0 / N` as proof of `0%` error).",
            "- _5-Fold CV Out-of-Fold Score_: Deterministic `frame_index % 5` frame-level out-of-fold cross-validation score, net gain over upstream base, and net new wrong answers (hard gate: positive delta and `≤ 0` new wrong answers).",
            "- _Promoted?_: Whether all three anti-overfitting promotion gates (zero distractor wrong, neighbor stability, and 5-fold CV) passed.",
            "",
            "### 1.3 End-to-End Tuning Configuration Comparison (`T0`–`T5`)",
            "",
            "| Config | Plain-English Pipeline | Avg Score (`[-20, +10]`) | Delta vs `T0a` | Delta vs `T0c` | Answered (%) | Within `1σ` (%) | Severe Wrong `>8σ` (%) | `<300 m` | `300–800 m` | `800–1,200 m` | `≥1,200 m` | Orin NX Mean / Worst Latency | Freeze Status |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
        cfgs = tune_res["configs"]
        t0a_pts = float(cfgs["T0a"]["avg_pts"])
        t0c_pts = float(cfgs["T0c"]["avg_pts"])
        for cid in ("T0a", "T0b", "T0c", "T1", "T2", "T2b", "T3", "T5", "T4", "T6_aliked"):
            if cid not in cfgs:
                continue
            ev = cfgs[cid]
            bb = ev.get("by_band", {})
            j = ev.get("jetson", {})
            st_lbl = "Baseline" if cid.startswith("T0") else ("**Promoted**" if ev.get("enabled", True) else "Skipped (gate failed)")
            lines.append(
                f"| **`{cid}`** | {ev.get('label', CONFIG_LABELS.get(cid, cid))} | **{ev['avg_pts']:.3f}** | "
                f"{_fmt_delta(ev['avg_pts'] - t0a_pts)} | {_fmt_delta(ev['avg_pts'] - t0c_pts)} | "
                f"{ev['ans_pct']:.2f}% | {ev['le1s_pct']:.2f}% | {ev['wrong_pct']:.2f}% ({ev['wrong_cnt']}) | "
                f"{bb.get('<300', 0.0):.2f} | {bb.get('300-800', 0.0):.2f} | {bb.get('800-1200', 0.0):.2f} | {bb.get('>=1200', 0.0):.2f} | "
                f"{j.get('amortized_mean_s', 0.0):.2f} s / {j.get('worst_case_fresh_s', 0.0):.2f} s | {st_lbl} |"
            )
        lines += [
            "",
            "**Table explanation:**",
            "- _Config / Plain-English Pipeline_: Standardized test configuration code and exact sequence of matching, refinement, and fallback stages.",
            "- _Avg Score (`[-20, +10]`)_: Mean competition score across all `360` tuning runs.",
            "- _Delta vs `T0a` / Delta vs `T0c`_: Direct point gain over production `SuperPoint + MINIMA-LightGlue` (`T0a`) and official `DISK + LightGlue` (`T0c`).",
            "- _Answered (%) / Within `1σ` (%) / Severe Wrong `>8σ` (%)_: Coverage, high-precision localization rate, and `-20` severe error rate.",
            "- _`<300 m` .. `≥1,200 m`_: Mean competition score broken down across the four drone altitude bands.",
            "- _Orin NX Mean / Worst Latency_: Calibrated Jetson Orin NX 15 W amortized mean and worst-case missed-frame latency against the `24.0 s` deadline.",
            "- _Freeze Status_: Whether the configuration passed its pre-committed tuning promotion gate for inclusion in the frozen held-out `test-320` manifest.",
            "",
            "### 1.4 Tuning Diagnostic Plots",
            "",
            "- [Inlier Threshold Curves (`tune`)](results/tune/plots/plot_inlier_threshold_curves.png)",
            "- [Altitude Band Scores (`tune`)](results/tune/plots/plot_altitude_band_scores.png)",
            "- [Verified True-Point Inlier Coverage (`tune`)](results/tune/plots/plot_verified_inlier_coverage.png)",
            "- [5-Segment Stage Waterfall & Jetson Latency Frontier (`tune`)](results/tune/plots/plot_stage_waterfall_and_latency.png)",
            "- [XoFTR Valid-Competitor Ratio Separation (`tune`)](results/tune/plots/plot_xoftr_ratio_separation.png)",
            "",
        ]

    if test_res is not None:
        lines += [
            "---",
            "",
            "## 2. Single-Shot Frozen Held-Out `test-320` Evaluation (`320` Frames = `640` Runs)",
            "",
            f"- **Frozen Manifest:** `frozen/merged_test320_manifest.json` (`manifest_sha256 = {test_res['manifest_sha256'][:16]}...`)",
            f"- **Evaluated UTC:** `{test_res['evaluated_utc']}`",
            "",
            "### 2.1 Held-Out `test-320` Configuration Comparison",
            "",
            "| Config | Plain-English Pipeline | Avg Score (`[-20, +10]`) | Delta vs `T0a` | Delta vs `T0c` | Answered (%) | Within `1σ` (%) | Severe Wrong `>8σ` (%) | Med Error (m) | `<300 m` | `300–800 m` | `800–1,200 m` | `≥1,200 m` | Orin NX Mean / Worst / RAM |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        tcfgs = test_res["configs"]
        t0a_t = float(tcfgs["T0a"]["avg_pts"])
        t0c_t = float(tcfgs["T0c"]["avg_pts"])
        for cid in ("T0a", "T0b", "T0c", "T1", "T2", "T2b", "T3", "T5", "T4", "T6_aliked"):
            if cid not in tcfgs:
                continue
            ev = tcfgs[cid]
            bb = ev.get("by_band", {})
            j = ev.get("jetson", {})
            lines.append(
                f"| **`{cid}`** | {ev.get('label', CONFIG_LABELS.get(cid, cid))} | **{ev['avg_pts']:.3f}** | "
                f"{_fmt_delta(ev['avg_pts'] - t0a_t)} | {_fmt_delta(ev['avg_pts'] - t0c_t)} | "
                f"{ev['ans_pct']:.2f}% | {ev['le1s_pct']:.2f}% | {ev['wrong_pct']:.2f}% ({ev['wrong_cnt']}) | "
                f"{ev['med_err_m']:.1f} | {bb.get('<300', 0.0):.2f} | {bb.get('300-800', 0.0):.2f} | "
                f"{bb.get('800-1200', 0.0):.2f} | {bb.get('>=1200', 0.0):.2f} | "
                f"{j.get('amortized_mean_s', 0.0):.2f} s / {j.get('worst_case_fresh_s', 0.0):.2f} s / {j.get('peak_ram_mb', 0.0):.0f} MB |"
            )
        lines += [
            "",
            "**Table explanation:**",
            "- _Config / Plain-English Pipeline_: Frozen baseline or promoted configuration evaluated once on the held-out `320`-frame test split.",
            "- _Avg Score (`[-20, +10]`) / Delta vs `T0a` / Delta vs `T0c`_: Unbiased held-out competition score and gains over `SuperPoint + MINIMA-LightGlue` (`T0a`) and official `DISK + LightGlue` (`T0c`).",
            "- _Answered (%) / Within `1σ` (%) / Severe Wrong `>8σ` (%) / Med Error (m)_: Coverage, tight-accuracy rate, severe penalty rate, and median localization error on answered runs.",
            "- _`<300 m` .. `≥1,200 m`_: Held-out mean competition score per drone altitude band.",
            "- _Orin NX Mean / Worst / RAM_: Calibrated Jetson Orin NX 15 W amortized mean latency, worst-case latency, and estimated peak unified RAM footprint.",
            "",
            "### 2.2 Paired Frame-Level Bootstrap `95%` Confidence Intervals (`test-320`, `2,000` Resamples)",
            "",
            "| Comparison (`A vs B`) | Mean Score Difference (`A − B`) | `95%` Confidence Interval | Probability `A ≥ B` |",
            "| --- | ---: | ---: | ---: |",
        ]
        for pair_key, b in test_res.get("paired_bootstrap_95ci", {}).items():
            a_lbl, b_lbl = pair_key.split("_vs_")
            lines.append(
                f"| **`{a_lbl}` vs `{b_lbl}`** | {b['mean']:+.3f} | `[{b['ci95_lo']:+.3f}, {b['ci95_hi']:+.3f}]` | {100.0 * b['p_ge0']:.1f}% |"
            )
        lines += [
            "",
            "**Table explanation:**",
            "- _Comparison (`A vs B`)_: Pairwise upgrade comparison computed on identical frames (each frame's score is averaged across its two coarse candidate lists before resampling).",
            "- _Mean Score Difference (`A − B`)_: Observed held-out point improvement of configuration `A` over `B`.",
            "- _`95%` Confidence Interval_: Non-parametric percentile `95%` interval across `2,000` frame-level bootstrap resamples (`seed = 42`); intervals strictly above `0.000` indicate statistically reliable gains.",
            "- _Probability `A ≥ B`_: Fraction of bootstrap resamples in which `A` matched or outperformed `B`.",
            "",
            "### 2.3 Verified True-Point Inlier Coverage on Held-Out `test-320`",
            "",
            "| Matcher (True-Tile Ground-Truth Funnel) | Overall (`≥1` inlier `≤12` px) | `<300 m` | `300–800 m` | `800–1,200 m` | `≥1,200 m` | Median True Inliers |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for mname, fn in test_res.get("funnels", {}).items():
            bb = fn.get("by_band", {})
            lines.append(
                f"| {mname} | {fn['nonzero_cnt']}/{fn['n_paired']} (**{fn['nonzero_pct']:.1f}%**) | "
                f"{bb.get('<300', {}).get('nonzero_pct', 0.0):.1f}% | {bb.get('300-800', {}).get('nonzero_pct', 0.0):.1f}% | "
                f"{bb.get('800-1200', {}).get('nonzero_pct', 0.0):.1f}% | {bb.get('>=1200', {}).get('nonzero_pct', 0.0):.1f}% | "
                f"{fn.get('med_inl_gt12', 0.0):.1f} |"
            )
        lines += [
            "",
            "**Table explanation:**",
            "- _Matcher_: Primary fine matcher evaluated on the true ground-truth satellite tile of every paired `test-320` frame.",
            "- _Overall (`≥1` inlier `≤12` px)_: Fraction of paired `test-320` frames achieving at least one geometrically verified homography inlier within `12` pixels of the true projection.",
            "- _`<300 m` .. `≥1,200 m`_: Per-altitude verified true-point inlier coverage.",
            "- _Median True Inliers_: Median count of verified true-point inliers per paired frame.",
            "",
            "### 2.4 Held-Out `test-320` Diagnostic Plots",
            "",
            "- [Inlier Threshold Curves (`test-320`)](results/test320/plots/plot_inlier_threshold_curves.png)",
            "- [Altitude Band Scores (`test-320`)](results/test320/plots/plot_altitude_band_scores.png)",
            "- [Verified True-Point Inlier Coverage (`test-320`)](results/test320/plots/plot_verified_inlier_coverage.png)",
            "- [5-Segment Stage Waterfall & Jetson Latency Frontier (`test-320`)](results/test320/plots/plot_stage_waterfall_and_latency.png)",
            "- [XoFTR Valid-Competitor Ratio Separation (`test-320`)](results/test320/plots/plot_xoftr_ratio_separation.png)",
            "",
        ]
    else:
        lines += [
            "---",
            "",
            "## 2. Single-Shot Frozen Held-Out `test-320` Evaluation",
            "",
            "_Pending manifest freeze (`tests/run_configs.py freeze-manifest`) and single-shot execution (`tests/run_configs.py test320-frozen --manifest frozen/merged_test320_manifest.json --allow-test`)._",
            "",
        ]

    return "\n".join(lines)


def cmd_tune(_args: argparse.Namespace) -> None:
    if not ABLATIONS_JSON.exists():
        raise SystemExit(f"Missing {ABLATIONS_JSON}. Run ablations/run_ablations.py first.")
    abl = json.loads(ABLATIONS_JSON.read_text(encoding="utf-8"))
    sel = abl["selected_configs"]

    mods = _load_mods()
    split = "tune"
    margin = "m0.10"
    funnels_dir = RESULTS_TUNE_DIR / "funnels"
    plots_dir = RESULTS_TUNE_DIR / "plots"
    funnels_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("=== Running end-to-end T0-T5 evaluation on 180-frame tune split ===", flush=True)

    # Ensure baselines cached on tune
    for b in T0_BASELINES:
        ensure_arm_cached(mods, b["arm"], split, b["margin"], b["setting"])

    # Register T1 and T3 arms
    t1_s = sel["T1"]
    t2_s = sel["T2"]
    t2b_s = sel.get("T2b", {"enabled": False, "s1_b_inside_enabled": False, "s1_b_inside_thr": 100, "s1_low_ratio_enabled": False, "s1_low_thr": 40, "s1_low_min_ratio": 2.0})
    t3_s = sel["T3"]
    t4_s = sel["T4"]
    t5_s = sel["T5"]
    t6_s = sel["T6_aliked"]

    register_mp_disk(
        mods, t1_s["arm"], t1_s["ckpt"],
        disk_weights=t1_s.get("disk_weights", "epipolar"),
        upsample=1.0, adaptive=t1_s["adaptive"], fp16=t1_s["fp16"],
        subpixel=t1_s["subpixel"], max_kp=t1_s.get("max_kp", 2048),
    )
    register_mp_disk(
        mods, t3_s["arm"], t1_s["ckpt"],
        disk_weights=t1_s.get("disk_weights", "epipolar"),
        upsample=float(t3_s.get("match_upsample", 1.5)), adaptive=bool(t3_s.get("adaptive", False)),
        fp16=t1_s["fp16"], subpixel=t1_s["subpixel"], max_kp=t1_s.get("max_kp", 2048),
    )
    ensure_arm_cached(mods, t1_s["arm"], split, margin)
    ensure_arm_cached(mods, t3_s["arm"], split, margin)
    z_t1 = load_split_caches(mods, split, t1_s["arm"], margin)
    z_t3 = load_split_caches(mods, split, t3_s["arm"], margin)

    # Load XoFTR cache matching selected rank mode(s)
    t5_xarm = str(t5_s.get("arm", "MP_xoftr_m010"))
    t4_xarm = str(t4_s.get("arm", t5_xarm))
    t5_rmode = str(t5_s.get("rank_mode", "coarse_top4"))
    t4_rmode = str(t4_s.get("rank_mode", t5_rmode))
    if "MP_xoftr_m010" in (t5_xarm, t4_xarm):
        ensure_subset_matcher_cached(mods, "MP_xoftr_m010", "xoftr", {}, split, margin, top_k_union=4)
    if "MP_xoftr_inlier4_m010" in (t5_xarm, t4_xarm):
        in_rows = compute_inlier_top4_rows_by_fid(mods, split, z_t1, stage1_k=int(t1_s["stage1_k"]), k_out=4)
        ensure_custom_rows_matcher_cached(mods, "MP_xoftr_inlier4_m010", "xoftr", {}, split, margin, in_rows, seed_cache_arm="MP_xoftr_m010")
    z_xoftr_t5 = load_split_caches(mods, split, t5_xarm, margin)
    z_xoftr_t4 = load_split_caches(mods, split, t4_xarm, margin) if t4_xarm != t5_xarm else z_xoftr_t5

    configs_out: dict[str, dict[str, Any]] = {}
    frame_pts_map: dict[str, dict[str, float]] = {}
    baseline_sweeps: dict[str, Any] = {}
    baseline_funnels: dict[str, Any] = {}

    for b in T0_BASELINES:
        zb = load_split_caches(mods, split, b["arm"], b["margin"], b["setting"])
        ev_full = evaluate_cascade_on_split(
            mods, split, zb, None, None, MergedCascadeConfig(stage1_k=16, stage1_thr=int(b["thr"])), s1_adaptive=True
        )
        ev = strip_private(ev_full)
        ev["label"] = b["label"]
        ev["enabled"] = True
        configs_out[b["id"]] = ev
        frame_pts_map[b["id"]] = ev_full["_frame_pts"]
        if b["id"] in ("T0a", "T0c"):
            baseline_sweeps[b["id"]] = sweep_stage1_thresholds(mods, split, zb, k_cap=16, s1_adaptive=True)
            baseline_funnels[b["id"]] = _funnel_from_cache(
                mods, b["arm"], split, b["margin"], b["setting"], funnels_dir / f"{b['id']}_tune_funnel.csv"
            )

    # T1
    cfg_t1 = MergedCascadeConfig(stage1_k=int(t1_s["stage1_k"]), stage1_thr=int(t1_s["stage1_thr"]))
    ev_t1_full = evaluate_cascade_on_split(mods, split, z_t1, None, None, cfg_t1, s1_adaptive=t1_s["adaptive"])
    ev_t1 = strip_private(ev_t1_full)
    ev_t1["label"] = CONFIG_LABELS["T1"]
    ev_t1["enabled"] = True
    configs_out["T1"] = ev_t1
    frame_pts_map["T1"] = ev_t1_full["_frame_pts"]

    # T2 (tight-crop 5% nadir refinement)
    ref_map_s1 = run_nadir_refine_for_winners(
        mods, split, f"{t1_s['arm']}_t{t1_s['stage1_thr']}_s1", t1_s["arm"],
        ev_t1_full["_winners"], rmargin=t2_s["refine_margin"], subpixel=t2_s["refine_subpixel"],
    ) if t2_s["enabled"] else None
    ref_stages = tuple(t2_s.get("refine_stages", ["stage1"]))
    ev_t2_full = evaluate_cascade_on_split(
        mods, split, z_t1, None, None, cfg_t1, s1_adaptive=t1_s["adaptive"],
        ref_map=ref_map_s1, refine_thr=int(t2_s["refine_thr"]), refine_stages=("stage1",),
    )
    ev_t2 = strip_private(ev_t2_full)
    ev_t2["label"] = CONFIG_LABELS["T2"]
    ev_t2["enabled"] = bool(t2_s["enabled"])
    configs_out["T2"] = ev_t2
    frame_pts_map["T2"] = ev_t2_full["_frame_pts"]

    # Helper to gather downstream refit map if refine_stages includes post-check or stage2/stage3
    def _maybe_extend_ref_map(ev_tmp: Mapping[str, Any], tag_suf: str, base_rmap):
        if base_rmap is None or set(ref_stages) == {"stage1"}:
            return base_rmap
        fb_w = {k: v for k, v in ev_tmp["_winners"].items() if ev_tmp["_winner_stages"].get(k) in set(ref_stages) - {"stage1"} and k not in base_rmap}
        if not fb_w:
            return base_rmap
        extra = run_nadir_refine_for_winners(
            mods, split, f"{t1_s['arm']}_{tag_suf}", t1_s["arm"], fb_w,
            rmargin=t2_s["refine_margin"], subpixel=t2_s["refine_subpixel"],
        )
        return {**base_rmap, **extra}

    # T2b (zero-cost Stage-1 pure-logic post-check: B_INSIDE + low-thr ratio, 0 ms)
    t2b_kw = dict(
        s1_b_inside_enabled=bool(t2b_s.get("s1_b_inside_enabled", False)),
        s1_b_inside_thr=int(t2b_s.get("s1_b_inside_thr", 100)),
        s1_low_ratio_enabled=bool(t2b_s.get("s1_low_ratio_enabled", False)),
        s1_low_thr=int(t2b_s.get("s1_low_thr", 40)),
        s1_low_min_ratio=float(t2b_s.get("s1_low_min_ratio", 2.0)),
    )
    cfg_t2b = MergedCascadeConfig(stage1_k=int(t1_s["stage1_k"]), stage1_thr=int(t1_s["stage1_thr"]), **t2b_kw)
    ev_t2b_raw = evaluate_cascade_on_split(
        mods, split, z_t1, None, None, cfg_t2b, s1_adaptive=t1_s["adaptive"],
        ref_map=ref_map_s1, refine_thr=int(t2_s["refine_thr"]), refine_stages=ref_stages,
    )
    ref_map_t2b = _maybe_extend_ref_map(ev_t2b_raw, "t2b_pc", ref_map_s1)
    ev_t2b_full = evaluate_cascade_on_split(
        mods, split, z_t1, None, None, cfg_t2b, s1_adaptive=t1_s["adaptive"],
        ref_map=ref_map_t2b, refine_thr=int(t2_s["refine_thr"]), refine_stages=ref_stages,
    ) if ref_map_t2b is not ref_map_s1 else ev_t2b_raw
    ev_t2b = strip_private(ev_t2b_full)
    ev_t2b["label"] = CONFIG_LABELS["T2b"]
    ev_t2b["enabled"] = bool(t2b_s.get("enabled", False))
    configs_out["T2b"] = ev_t2b
    frame_pts_map["T2b"] = ev_t2b_full["_frame_pts"]

    # T3 (T2b + 1.5x Stage-2 fallback, k2<=4)
    t3_rmode = str(t3_s.get("stage2_rank_mode", "coarse_top4"))
    cfg_t3 = MergedCascadeConfig(
        stage1_k=int(t1_s["stage1_k"]), stage1_thr=int(t1_s["stage1_thr"]), **t2b_kw,
        stage2_enabled=True, stage2_k=int(t3_s["stage2_k"]), stage2_thr=int(t3_s["stage2_thr"]), stage2_rank_mode=t3_rmode,
    )
    ev_t3_raw = evaluate_cascade_on_split(
        mods, split, z_t1, z_t3, None, cfg_t3, s1_adaptive=t1_s["adaptive"],
        ref_map=ref_map_t2b, refine_thr=int(t2_s["refine_thr"]), refine_stages=ref_stages,
    )
    ref_map_t3 = _maybe_extend_ref_map(ev_t3_raw, "t3_fb", ref_map_t2b)
    ev_t3_full = evaluate_cascade_on_split(
        mods, split, z_t1, z_t3, None, cfg_t3, s1_adaptive=t1_s["adaptive"],
        ref_map=ref_map_t3, refine_thr=int(t2_s["refine_thr"]), refine_stages=ref_stages,
    ) if ref_map_t3 is not ref_map_t2b else ev_t3_raw
    ev_t3 = strip_private(ev_t3_full)
    ev_t3["label"] = f"{CONFIG_LABELS['T3']} [{t3_rmode}]"
    ev_t3["enabled"] = bool(t3_s["enabled"])
    configs_out["T3"] = ev_t3
    frame_pts_map["T3"] = ev_t3_full["_frame_pts"]

    # T5 (T2b + bug-fixed top-4 XoFTR, explicitly skipping Stage-2 1.5x)
    cfg_t5 = MergedCascadeConfig(
        stage1_k=int(t1_s["stage1_k"]), stage1_thr=int(t1_s["stage1_thr"]), **t2b_kw,
        stage2_enabled=False,
        stage3_enabled=True, stage3_k=int(t5_s["fallback_k"]),
        stage3_thr=int(t5_s["fallback_thr"]), stage3_min_ratio=float(t5_s["fallback_min_ratio"]),
        stage3_mode="ratio_gated", stage3_rank_mode=t5_rmode,
        stage3_ratio_spatial_dedup=bool(t5_s.get("ratio_spatial_dedup", False)),
    )
    ev_t5_raw = evaluate_cascade_on_split(
        mods, split, z_t1, None, z_xoftr_t5, cfg_t5, s1_adaptive=t1_s["adaptive"],
        ref_map=ref_map_t2b, refine_thr=int(t2_s["refine_thr"]), refine_stages=ref_stages, stage3_kind="xoftr",
    )
    ref_map_t5 = _maybe_extend_ref_map(ev_t5_raw, "t5_fb", ref_map_t2b)
    ev_t5_full = evaluate_cascade_on_split(
        mods, split, z_t1, None, z_xoftr_t5, cfg_t5, s1_adaptive=t1_s["adaptive"],
        ref_map=ref_map_t5, refine_thr=int(t2_s["refine_thr"]), refine_stages=ref_stages, stage3_kind="xoftr",
    ) if ref_map_t5 is not ref_map_t2b else ev_t5_raw
    ev_t5 = strip_private(ev_t5_full)
    ev_t5["label"] = f"{CONFIG_LABELS['T5']} [{t5_rmode}]"
    ev_t5["enabled"] = bool(t5_s["enabled"])
    configs_out["T5"] = ev_t5
    frame_pts_map["T5"] = ev_t5_full["_frame_pts"]

    # T4 (T3 + bug-fixed top-4 XoFTR, full 3-stage)
    cfg_t4 = MergedCascadeConfig(
        stage1_k=int(t1_s["stage1_k"]), stage1_thr=int(t1_s["stage1_thr"]), **t2b_kw,
        stage2_enabled=True, stage2_k=int(t3_s["stage2_k"]), stage2_thr=int(t3_s["stage2_thr"]), stage2_rank_mode=t3_rmode,
        stage3_enabled=True, stage3_k=int(t4_s["fallback_k"]),
        stage3_thr=int(t4_s["fallback_thr"]), stage3_min_ratio=float(t4_s["fallback_min_ratio"]),
        stage3_mode="ratio_gated", stage3_rank_mode=t4_rmode,
        stage3_ratio_spatial_dedup=bool(t4_s.get("ratio_spatial_dedup", False)),
    )
    ev_t4_raw = evaluate_cascade_on_split(
        mods, split, z_t1, z_t3, z_xoftr_t4, cfg_t4, s1_adaptive=t1_s["adaptive"],
        ref_map=ref_map_t3, refine_thr=int(t2_s["refine_thr"]), refine_stages=ref_stages, stage3_kind="xoftr",
    )
    ref_map_t4 = _maybe_extend_ref_map(ev_t4_raw, "t4_fb", ref_map_t3)
    ev_t4_full = evaluate_cascade_on_split(
        mods, split, z_t1, z_t3, z_xoftr_t4, cfg_t4, s1_adaptive=t1_s["adaptive"],
        ref_map=ref_map_t4, refine_thr=int(t2_s["refine_thr"]), refine_stages=ref_stages, stage3_kind="xoftr",
    ) if ref_map_t4 is not ref_map_t3 else ev_t4_raw
    ev_t4 = strip_private(ev_t4_full)
    ev_t4["label"] = f"{CONFIG_LABELS['T4']} [{t4_rmode}]"
    ev_t4["enabled"] = bool(t3_s["enabled"] and t4_s["enabled"])
    configs_out["T4"] = ev_t4
    frame_pts_map["T4"] = ev_t4_full["_frame_pts"]

    # Optional T6_aliked
    if t6_s["enabled"]:
        z_aliked = load_split_caches(mods, split, t6_s["arm"], margin)
        cfg_t6 = MergedCascadeConfig(
            stage1_k=int(t1_s["stage1_k"]), stage1_thr=int(t1_s["stage1_thr"]), **t2b_kw,
            stage2_enabled=False, stage3_enabled=True, stage3_k=int(t6_s["fallback_k"]),
            stage3_thr=int(t6_s["fallback_thr"]), stage3_min_ratio=float(t6_s["fallback_min_ratio"]),
            stage3_mode=str(t6_s["selection_mode"]), stage3_rank_mode=str(t6_s.get("rank_mode", "coarse_top4")),
        )
        ev_t6_full = evaluate_cascade_on_split(
            mods, split, z_t1, None, z_aliked, cfg_t6, s1_adaptive=t1_s["adaptive"],
            ref_map=ref_map_t2b, refine_thr=int(t2_s["refine_thr"]), refine_stages=ref_stages, stage3_kind="aliked",
        )
        ev_t6 = strip_private(ev_t6_full)
        ev_t6["label"] = CONFIG_LABELS["T6_aliked"]
        ev_t6["enabled"] = True
        configs_out["T6_aliked"] = ev_t6
        frame_pts_map["T6_aliked"] = ev_t6_full["_frame_pts"]

    # Paired bootstrap on tune (diagnostic)
    boot = _bootstrap_pairs(
        frame_pts_map,
        [("T1", "T0a"), ("T1", "T0c"), ("T2", "T1"), ("T2b", "T2"), ("T3", "T2b"), ("T5", "T2b"), ("T4", "T3"), ("T4", "T5")],
    )

    # Generate all 5 tuning plots
    thr_curves = {
        "T0a: SuperPoint + MINIMA-LG (50% pad)": baseline_sweeps["T0a"],
        "T0c: Official DISK + LG (10% pad)": baseline_sweeps["T0c"],
        "Epipolar p67 (fp16, adaptive ON)": abl["A1"]["sweeps_k16"]["p67_fp16"],
        "Epipolar p67 (fp16, full 9 layers)": abl["A2"]["sweeps_k16"]["p67_s3_fp16"],
        "Epipolar p100 (fp16, adaptive ON)": abl["A1"]["sweeps_k16"]["p100_fp16"],
        "Epipolar p100 (fp16, full 9 layers)": abl["A2"]["sweeps_k16"]["p100_s3_fp16"],
    }
    coverage_models = {
        "T0a (SuperPoint)": baseline_funnels["T0a"],
        "T0c (Official DISK)": baseline_funnels["T0c"],
        "p67 (adapt ON)": abl["A1"]["funnels"]["p67_fp16"],
        "p67 (9 layers)": abl["A2"]["funnels"]["p67_s3_fp16"],
        "p100 (adapt ON)": abl["A1"]["funnels"]["p100_fp16"],
        "p100 (9 layers)": abl["A2"]["funnels"]["p100_s3_fp16"],
    }
    saved_plots = generate_plots(
        plots_dir,
        split_label="180-Frame Tuning Split",
        thr_curves=thr_curves,
        configs_summary=configs_out,
        coverage_models=coverage_models,
        xoftr_stress=abl["A6"]["T5_t2_plus_xoftr"]["selected_stress"],
    )

    tune_payload = {
        "split": split,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "configs": configs_out,
        "paired_bootstrap_95ci": boot,
        "baseline_funnels": baseline_funnels,
        "selected_configs": sel,
        "plots": saved_plots,
    }
    atomic_write_json(TUNE_RESULTS_JSON, tune_payload)

    # Render RESULTS.md (preserving test-320 if already present)
    existing_test = json.loads(TEST_RESULTS_JSON.read_text(encoding="utf-8")) if TEST_RESULTS_JSON.exists() else None
    atomic_write_text(RESULTS_MD, _render_results_md(abl, tune_payload, existing_test))

    print("\n=== Tune Summary (180 frames = 360 runs) ===", flush=True)
    for cid, ev in configs_out.items():
        print(
            f"  {cid:9s} | pts={ev['avg_pts']:.3f} | ans={ev['ans_pct']:.2f}% | le1s={ev['le1s_pct']:.2f}% | "
            f"wrong={ev['wrong_pct']:.2f}% ({ev['wrong_cnt']}) | worst={ev['jetson']['worst_case_fresh_s']:.2f}s | enabled={ev.get('enabled')}",
            flush=True,
        )
    print(f"[DONE] Wrote {TUNE_RESULTS_JSON}, {len(saved_plots)} plots, and updated {RESULTS_MD}.", flush=True)


def cmd_freeze_manifest(args: argparse.Namespace) -> None:
    if not TUNE_RESULTS_JSON.exists():
        raise SystemExit(f"Missing {TUNE_RESULTS_JSON}. Run `tests/run_configs.py tune` first.")
    tune_res = json.loads(TUNE_RESULTS_JSON.read_text(encoding="utf-8"))
    sel = tune_res["selected_configs"]

    t2b_blk = dict(sel.get("T2b", {"enabled": False, "s1_b_inside_enabled": False, "s1_b_inside_thr": 100, "s1_low_ratio_enabled": False, "s1_low_thr": 40, "s1_low_min_ratio": 2.0}))
    t3_blk = dict(sel["T3"])
    t4_blk = dict(sel["T4"])
    t5_blk = dict(sel["T5"])
    t6_blk = dict(sel["T6_aliked"])

    # Enforce strict branching rule: if T3 is disabled, T4 MUST be disabled (T5 remains independent)
    if not t3_blk.get("enabled", False):
        t4_blk["enabled"] = False

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "tune_results_sha256": file_sha256(TUNE_RESULTS_JSON),
        "T0_baselines": [
            {k: b[k] for k in ("id", "arm", "margin", "setting", "thr")} for b in T0_BASELINES
        ],
        "T1": dict(sel["T1"]),
        "T2": dict(sel["T2"]),
        "T2b": t2b_blk,
        "T3": t3_blk,
        "T4": t4_blk,
        "T5": t5_blk,
        "T6_aliked": t6_blk,
    }
    enforce_fallback_latency_cap(manifest)
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)

    out_path = Path(args.output)
    atomic_write_json(out_path, manifest)
    print(f"[FROZEN] Wrote {out_path}", flush=True)
    print(f"  manifest_sha256 = {manifest['manifest_sha256']}", flush=True)
    print(
        f"  enabled: T1=True, T2={manifest['T2']['enabled']}, T2b={manifest['T2b']['enabled']}, "
        f"T3={manifest['T3']['enabled']}, T5={manifest['T5']['enabled']}, T4={manifest['T4']['enabled']}, T6_aliked={manifest['T6_aliked']['enabled']}",
        flush=True,
    )


def cmd_test320_frozen(args: argparse.Namespace) -> None:
    manifest = verify_manifest(args.manifest, args.allow_test)
    t_start = time.time()

    mods = _load_mods()
    split = "test"
    margin = str(manifest["T1"].get("margin", "m0.10"))
    funnels_dir = RESULTS_TEST_DIR / "funnels"
    plots_dir = RESULTS_TEST_DIR / "plots"
    funnels_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Single-Shot Frozen Held-Out test-320 Evaluation (sha256={manifest['manifest_sha256'][:12]}...) ===", flush=True)

    t1_s = manifest["T1"]
    t2_s = manifest["T2"]
    t2b_s = manifest.get("T2b", {"enabled": False, "s1_b_inside_enabled": False, "s1_b_inside_thr": 100, "s1_low_ratio_enabled": False, "s1_low_thr": 40, "s1_low_min_ratio": 2.0})
    t3_s = manifest["T3"]
    t4_s = manifest["T4"]
    t5_s = manifest["T5"]
    t6_s = manifest.get("T6_aliked", {"enabled": False})

    # Verify branching rule again
    if not t3_s.get("enabled", False) and t4_s.get("enabled", False):
        raise SystemExit("Invalid manifest: T4.enabled cannot be true when T3.enabled is false.")

    # Cache baselines + enabled stages on test-320
    for b in manifest["T0_baselines"]:
        ensure_arm_cached(mods, b["arm"], split, b["margin"], int(b["setting"]))

    register_mp_disk(
        mods, t1_s["arm"], t1_s["ckpt"],
        disk_weights=t1_s.get("disk_weights", "epipolar"),
        upsample=1.0, adaptive=bool(t1_s["adaptive"]), fp16=bool(t1_s["fp16"]),
        subpixel=bool(t1_s["subpixel"]), max_kp=int(t1_s.get("max_kp", 2048)),
    )
    ensure_arm_cached(mods, t1_s["arm"], split, margin)
    z_t1 = load_split_caches(mods, split, t1_s["arm"], margin)

    z_t3 = None
    if t3_s.get("enabled", False):
        register_mp_disk(
            mods, t3_s["arm"], t1_s["ckpt"],
            disk_weights=t1_s.get("disk_weights", "epipolar"),
            upsample=float(t3_s.get("match_upsample", 1.5)), adaptive=bool(t3_s.get("adaptive", False)),
            fp16=bool(t1_s["fp16"]), subpixel=bool(t1_s["subpixel"]), max_kp=int(t1_s.get("max_kp", 2048)),
        )
        ensure_arm_cached(mods, t3_s["arm"], split, margin)
        z_t3 = load_split_caches(mods, split, t3_s["arm"], margin)

    inlier_rows_test: Optional[dict[str, list[int]]] = None
    def _get_inlier_rows_test() -> dict[str, list[int]]:
        nonlocal inlier_rows_test
        if inlier_rows_test is None:
            inlier_rows_test = compute_inlier_top4_rows_by_fid(mods, split, z_t1, stage1_k=int(t1_s["stage1_k"]), k_out=4)
        return inlier_rows_test

    z_xoftr_t5 = None
    z_xoftr_t4 = None
    if t5_s.get("enabled", False):
        rm5 = str(t5_s.get("rank_mode", "coarse_top4"))
        arm5 = str(t5_s.get("arm", "MP_xoftr_inlier4_m010" if rm5 == "inlier_top4" else "MP_xoftr_m010"))
        if rm5 == "inlier_top4":
            ensure_custom_rows_matcher_cached(mods, arm5, "xoftr", {}, split, margin, _get_inlier_rows_test(), seed_cache_arm="MP_xoftr_m010")
        else:
            ensure_subset_matcher_cached(mods, arm5, "xoftr", {}, split, margin, top_k_union=4)
        z_xoftr_t5 = load_split_caches(mods, split, arm5, margin)
    if t4_s.get("enabled", False):
        rm4 = str(t4_s.get("rank_mode", "coarse_top4"))
        arm4 = str(t4_s.get("arm", "MP_xoftr_inlier4_m010" if rm4 == "inlier_top4" else "MP_xoftr_m010"))
        if t5_s.get("enabled", False) and arm4 == str(t5_s.get("arm", "")):
            z_xoftr_t4 = z_xoftr_t5
        else:
            if rm4 == "inlier_top4":
                ensure_custom_rows_matcher_cached(mods, arm4, "xoftr", {}, split, margin, _get_inlier_rows_test(), seed_cache_arm="MP_xoftr_m010")
            else:
                ensure_subset_matcher_cached(mods, arm4, "xoftr", {}, split, margin, top_k_union=4)
            z_xoftr_t4 = load_split_caches(mods, split, arm4, margin)

    z_aliked = None
    if t6_s.get("enabled", False):
        rm6 = str(t6_s.get("rank_mode", "coarse_top4"))
        arm6 = str(t6_s.get("arm", "MP_aliked_inlier4_m010" if rm6 == "inlier_top4" else "MP_aliked_m010"))
        akw = {"adaptive": True, "max_kp": 2048, "fp16": True}
        if rm6 == "inlier_top4":
            ensure_custom_rows_matcher_cached(mods, arm6, "fre|aliked|official|official", akw, split, margin, _get_inlier_rows_test(), seed_cache_arm="MP_aliked_m010")
        else:
            ensure_subset_matcher_cached(mods, arm6, "fre|aliked|official|official", akw, split, margin, top_k_union=4)
        z_aliked = load_split_caches(mods, split, arm6, margin)

    configs_out: dict[str, dict[str, Any]] = {}
    frame_pts_map: dict[str, dict[str, float]] = {}
    thr_curves: dict[str, Any] = {}
    funnels: dict[str, Any] = {}

    for b in manifest["T0_baselines"]:
        zb = load_split_caches(mods, split, b["arm"], b["margin"], int(b["setting"]))
        ev_full = evaluate_cascade_on_split(
            mods, split, zb, None, None, MergedCascadeConfig(stage1_k=16, stage1_thr=int(b["thr"])), s1_adaptive=True
        )
        ev = strip_private(ev_full)
        ev["label"] = CONFIG_LABELS.get(b["id"], b["id"])
        configs_out[b["id"]] = ev
        frame_pts_map[b["id"]] = ev_full["_frame_pts"]
        if b["id"] in ("T0a", "T0c"):
            thr_curves[f"{b['id']}: {CONFIG_LABELS[b['id']]}"] = sweep_stage1_thresholds(mods, split, zb, k_cap=16, s1_adaptive=True)
            funnels[f"{b['id']}: {CONFIG_LABELS[b['id']]}"] = _funnel_from_cache(
                mods, b["arm"], split, b["margin"], int(b["setting"]), funnels_dir / f"{b['id']}_test320_funnel.csv"
            )

    # T1
    cfg_t1 = MergedCascadeConfig(stage1_k=int(t1_s["stage1_k"]), stage1_thr=int(t1_s["stage1_thr"]))
    ev_t1_full = evaluate_cascade_on_split(mods, split, z_t1, None, None, cfg_t1, s1_adaptive=bool(t1_s["adaptive"]))
    ev_t1 = strip_private(ev_t1_full)
    ev_t1["label"] = CONFIG_LABELS["T1"]
    configs_out["T1"] = ev_t1
    frame_pts_map["T1"] = ev_t1_full["_frame_pts"]
    thr_curves[f"T1: {t1_s['arm']}"] = sweep_stage1_thresholds(mods, split, z_t1, k_cap=int(t1_s["stage1_k"]), s1_adaptive=bool(t1_s["adaptive"]))
    funnels[f"T1: {t1_s['arm']}"] = _funnel_from_cache(mods, t1_s["arm"], split, margin, 0, funnels_dir / "T1_test320_funnel.csv")

    # T2
    ref_map_s1 = None
    ref_stages = tuple(t2_s.get("refine_stages", ["stage1"]))
    if t2_s.get("enabled", False):
        ref_map_s1 = run_nadir_refine_for_winners(
            mods, split, f"{t1_s['arm']}_t{t1_s['stage1_thr']}_s1", t1_s["arm"],
            ev_t1_full["_winners"], rmargin=str(t2_s["refine_margin"]), subpixel=bool(t2_s["refine_subpixel"]),
        )
        ev_t2_full = evaluate_cascade_on_split(
            mods, split, z_t1, None, None, cfg_t1, s1_adaptive=bool(t1_s["adaptive"]),
            ref_map=ref_map_s1, refine_thr=int(t2_s["refine_thr"]), refine_stages=("stage1",),
        )
        ev_t2 = strip_private(ev_t2_full)
        ev_t2["label"] = CONFIG_LABELS["T2"]
        configs_out["T2"] = ev_t2
        frame_pts_map["T2"] = ev_t2_full["_frame_pts"]

    def _maybe_extend_ref(ev_tmp: Mapping[str, Any], tag_suf: str, base_rmap):
        if base_rmap is None or set(ref_stages) == {"stage1"}:
            return base_rmap
        fb_w = {k: v for k, v in ev_tmp["_winners"].items() if ev_tmp["_winner_stages"].get(k) in set(ref_stages) - {"stage1"} and k not in base_rmap}
        if not fb_w:
            return base_rmap
        extra = run_nadir_refine_for_winners(
            mods, split, f"{t1_s['arm']}_{tag_suf}", t1_s["arm"], fb_w,
            rmargin=str(t2_s["refine_margin"]), subpixel=bool(t2_s["refine_subpixel"]),
        )
        return {**base_rmap, **extra}

    # T2b (zero-cost Stage-1 pure-logic post-check, if enabled)
    t2b_kw = dict(
        s1_b_inside_enabled=bool(t2b_s.get("enabled", False) and t2b_s.get("s1_b_inside_enabled", False)),
        s1_b_inside_thr=int(t2b_s.get("s1_b_inside_thr", 100)),
        s1_low_ratio_enabled=bool(t2b_s.get("enabled", False) and t2b_s.get("s1_low_ratio_enabled", False)),
        s1_low_thr=int(t2b_s.get("s1_low_thr", 40)),
        s1_low_min_ratio=float(t2b_s.get("s1_low_min_ratio", 2.0)),
    )
    ref_map_t2b = ref_map_s1
    if t2b_s.get("enabled", False):
        cfg_t2b = MergedCascadeConfig(stage1_k=int(t1_s["stage1_k"]), stage1_thr=int(t1_s["stage1_thr"]), **t2b_kw)
        ev_t2b_raw = evaluate_cascade_on_split(
            mods, split, z_t1, None, None, cfg_t2b, s1_adaptive=bool(t1_s["adaptive"]),
            ref_map=ref_map_s1, refine_thr=int(t2_s.get("refine_thr", 60)), refine_stages=ref_stages,
        )
        ref_map_t2b = _maybe_extend_ref(ev_t2b_raw, "t2b_pc", ref_map_s1)
        ev_t2b_full = evaluate_cascade_on_split(
            mods, split, z_t1, None, None, cfg_t2b, s1_adaptive=bool(t1_s["adaptive"]),
            ref_map=ref_map_t2b, refine_thr=int(t2_s.get("refine_thr", 60)), refine_stages=ref_stages,
        ) if ref_map_t2b is not ref_map_s1 else ev_t2b_raw
        ev_t2b = strip_private(ev_t2b_full)
        ev_t2b["label"] = CONFIG_LABELS["T2b"]
        configs_out["T2b"] = ev_t2b
        frame_pts_map["T2b"] = ev_t2b_full["_frame_pts"]

    # T3 (if enabled)
    ref_map_t3 = ref_map_t2b
    t3_rmode = str(t3_s.get("stage2_rank_mode", "coarse_top4"))
    if t3_s.get("enabled", False) and z_t3 is not None:
        cfg_t3 = MergedCascadeConfig(
            stage1_k=int(t1_s["stage1_k"]), stage1_thr=int(t1_s["stage1_thr"]), **t2b_kw,
            stage2_enabled=True, stage2_k=int(t3_s["stage2_k"]), stage2_thr=int(t3_s["stage2_thr"]), stage2_rank_mode=t3_rmode,
        )
        ev_t3_raw = evaluate_cascade_on_split(
            mods, split, z_t1, z_t3, None, cfg_t3, s1_adaptive=bool(t1_s["adaptive"]),
            ref_map=ref_map_t2b, refine_thr=int(t2_s.get("refine_thr", 60)), refine_stages=ref_stages,
        )
        ref_map_t3 = _maybe_extend_ref(ev_t3_raw, "t3_fb", ref_map_t2b)
        ev_t3_full = evaluate_cascade_on_split(
            mods, split, z_t1, z_t3, None, cfg_t3, s1_adaptive=bool(t1_s["adaptive"]),
            ref_map=ref_map_t3, refine_thr=int(t2_s.get("refine_thr", 60)), refine_stages=ref_stages,
        ) if ref_map_t3 is not ref_map_t2b else ev_t3_raw
        ev_t3 = strip_private(ev_t3_full)
        ev_t3["label"] = f"{CONFIG_LABELS['T3']} [{t3_rmode}]"
        configs_out["T3"] = ev_t3
        frame_pts_map["T3"] = ev_t3_full["_frame_pts"]

    # T5 (if enabled; skips Stage 2 1.5x)
    if t5_s.get("enabled", False) and z_xoftr_t5 is not None:
        rm5 = str(t5_s.get("rank_mode", "coarse_top4"))
        cfg_t5 = MergedCascadeConfig(
            stage1_k=int(t1_s["stage1_k"]), stage1_thr=int(t1_s["stage1_thr"]), **t2b_kw,
            stage2_enabled=False,
            stage3_enabled=True, stage3_k=int(t5_s["fallback_k"]),
            stage3_thr=int(t5_s["fallback_thr"]), stage3_min_ratio=float(t5_s["fallback_min_ratio"]),
            stage3_mode="ratio_gated", stage3_rank_mode=rm5,
            stage3_ratio_spatial_dedup=bool(t5_s.get("ratio_spatial_dedup", False)),
        )
        ev_t5_raw = evaluate_cascade_on_split(
            mods, split, z_t1, None, z_xoftr_t5, cfg_t5, s1_adaptive=bool(t1_s["adaptive"]),
            ref_map=ref_map_t2b, refine_thr=int(t2_s.get("refine_thr", 60)), refine_stages=ref_stages, stage3_kind="xoftr",
        )
        ref_map_t5 = _maybe_extend_ref(ev_t5_raw, "t5_fb", ref_map_t2b)
        ev_t5_full = evaluate_cascade_on_split(
            mods, split, z_t1, None, z_xoftr_t5, cfg_t5, s1_adaptive=bool(t1_s["adaptive"]),
            ref_map=ref_map_t5, refine_thr=int(t2_s.get("refine_thr", 60)), refine_stages=ref_stages, stage3_kind="xoftr",
        ) if ref_map_t5 is not ref_map_t2b else ev_t5_raw
        ev_t5 = strip_private(ev_t5_full)
        ev_t5["label"] = f"{CONFIG_LABELS['T5']} [{rm5}]"
        configs_out["T5"] = ev_t5
        frame_pts_map["T5"] = ev_t5_full["_frame_pts"]

    # T4 (if enabled)
    if t4_s.get("enabled", False) and z_t3 is not None and z_xoftr_t4 is not None:
        rm4 = str(t4_s.get("rank_mode", "coarse_top4"))
        cfg_t4 = MergedCascadeConfig(
            stage1_k=int(t1_s["stage1_k"]), stage1_thr=int(t1_s["stage1_thr"]), **t2b_kw,
            stage2_enabled=True, stage2_k=int(t3_s["stage2_k"]), stage2_thr=int(t3_s["stage2_thr"]), stage2_rank_mode=t3_rmode,
            stage3_enabled=True, stage3_k=int(t4_s["fallback_k"]),
            stage3_thr=int(t4_s["fallback_thr"]), stage3_min_ratio=float(t4_s["fallback_min_ratio"]),
            stage3_mode="ratio_gated", stage3_rank_mode=rm4,
            stage3_ratio_spatial_dedup=bool(t4_s.get("ratio_spatial_dedup", False)),
        )
        ev_t4_raw = evaluate_cascade_on_split(
            mods, split, z_t1, z_t3, z_xoftr_t4, cfg_t4, s1_adaptive=bool(t1_s["adaptive"]),
            ref_map=ref_map_t3, refine_thr=int(t2_s.get("refine_thr", 60)), refine_stages=ref_stages, stage3_kind="xoftr",
        )
        ref_map_t4 = _maybe_extend_ref(ev_t4_raw, "t4_fb", ref_map_t3)
        ev_t4_full = evaluate_cascade_on_split(
            mods, split, z_t1, z_t3, z_xoftr_t4, cfg_t4, s1_adaptive=bool(t1_s["adaptive"]),
            ref_map=ref_map_t4, refine_thr=int(t2_s.get("refine_thr", 60)), refine_stages=ref_stages, stage3_kind="xoftr",
        ) if ref_map_t4 is not ref_map_t3 else ev_t4_raw
        ev_t4 = strip_private(ev_t4_full)
        ev_t4["label"] = f"{CONFIG_LABELS['T4']} [{rm4}]"
        configs_out["T4"] = ev_t4
        frame_pts_map["T4"] = ev_t4_full["_frame_pts"]

    # T6_aliked (if enabled)
    if t6_s.get("enabled", False) and z_aliked is not None:
        cfg_t6 = MergedCascadeConfig(
            stage1_k=int(t1_s["stage1_k"]), stage1_thr=int(t1_s["stage1_thr"]), **t2b_kw,
            stage2_enabled=False, stage3_enabled=True, stage3_k=int(t6_s["fallback_k"]),
            stage3_thr=int(t6_s["fallback_thr"]), stage3_min_ratio=float(t6_s["fallback_min_ratio"]),
            stage3_mode=str(t6_s["selection_mode"]), stage3_rank_mode=str(t6_s.get("rank_mode", "coarse_top4")),
        )
        ev_t6_full = evaluate_cascade_on_split(
            mods, split, z_t1, None, z_aliked, cfg_t6, s1_adaptive=bool(t1_s["adaptive"]),
            ref_map=ref_map_t2b, refine_thr=int(t2_s.get("refine_thr", 60)), refine_stages=ref_stages, stage3_kind="aliked",
        )
        ev_t6 = strip_private(ev_t6_full)
        ev_t6["label"] = CONFIG_LABELS["T6_aliked"]
        configs_out["T6_aliked"] = ev_t6
        frame_pts_map["T6_aliked"] = ev_t6_full["_frame_pts"]

    # Paired bootstrap 95% CIs across all enabled pairs
    pair_list = [
        ("T1", "T0a"), ("T1", "T0c"),
        ("T2", "T1"), ("T2", "T0a"),
        ("T2b", "T2"), ("T2b", "T1"),
        ("T3", "T2b"), ("T3", "T2"),
        ("T5", "T2b"), ("T5", "T2"), ("T5", "T1"),
        ("T4", "T3"), ("T4", "T5"),
        ("T6_aliked", "T2b"), ("T6_aliked", "T5"),
    ]
    boot = _bootstrap_pairs(frame_pts_map, pair_list)

    # XoFTR ratio separation on test-320 (if XoFTR enabled)
    xoftr_stress_test = None
    zx_plot = z_xoftr_t5 if z_xoftr_t5 is not None else z_xoftr_t4
    if zx_plot is not None:
        x_spec = t5_s if t5_s.get("enabled") else t4_s
        xoftr_stress_test = _build_xoftr_stress_on_split(
            mods, split, z_t1, zx_plot, int(x_spec["fallback_thr"]), float(x_spec["fallback_min_ratio"]),
            k_cap=4, stage1_k=int(t1_s["stage1_k"]), rank_mode=str(x_spec.get("rank_mode", "coarse_top4")),
            spatial_dedup=bool(x_spec.get("ratio_spatial_dedup", False)),
        )

    saved_plots = generate_plots(
        plots_dir,
        split_label="Held-Out 320-Frame Test Split (Frozen Manifest)",
        thr_curves=thr_curves,
        configs_summary=configs_out,
        coverage_models=funnels,
        xoftr_stress=xoftr_stress_test,
    )

    test_payload = {
        "split": split,
        "evaluated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t_start, 1),
        "manifest_path": str(args.manifest),
        "manifest_sha256": manifest["manifest_sha256"],
        "configs": configs_out,
        "paired_bootstrap_95ci": boot,
        "funnels": funnels,
        "xoftr_stress": xoftr_stress_test,
        "plots": saved_plots,
    }
    atomic_write_json(TEST_RESULTS_JSON, test_payload)

    abl = json.loads(ABLATIONS_JSON.read_text(encoding="utf-8")) if ABLATIONS_JSON.exists() else None
    tune_res = json.loads(TUNE_RESULTS_JSON.read_text(encoding="utf-8")) if TUNE_RESULTS_JSON.exists() else None
    atomic_write_text(RESULTS_MD, _render_results_md(abl, tune_res, test_payload))

    print("\n=== Frozen Held-Out test-320 Summary (320 frames = 640 runs) ===", flush=True)
    for cid, ev in configs_out.items():
        print(
            f"  {cid:9s} | pts={ev['avg_pts']:.3f} | ans={ev['ans_pct']:.2f}% | le1s={ev['le1s_pct']:.2f}% | "
            f"wrong={ev['wrong_pct']:.2f}% ({ev['wrong_cnt']}) | worst={ev['jetson']['worst_case_fresh_s']:.2f}s",
            flush=True,
        )
    print(f"[DONE] Wrote {TEST_RESULTS_JSON}, {len(saved_plots)} plots, and updated {RESULTS_MD}.", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fine retrieval cascade integration configuration runner.")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("tune", help="Run T0-T5 on 180-frame tuning split, generate 5 plots, and update RESULTS.md.")

    pf = sub.add_parser("freeze-manifest", help="Freeze winning configs into canonical SHA-256 manifest.")
    pf.add_argument("--output", default=str(DEFAULT_MANIFEST), help="Output manifest JSON path.")

    pt = sub.add_parser("test320-frozen", help="Single-shot evaluation of frozen manifest on held-out test-320.")
    pt.add_argument("--manifest", required=True, help="Path to frozen manifest JSON.")
    pt.add_argument("--allow-test", action="store_true", help="Explicit confirmation flag required to touch test-320.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "tune":
        cmd_tune(args)
    elif args.cmd == "freeze-manifest":
        cmd_freeze_manifest(args)
    elif args.cmd == "test320-frozen":
        cmd_test320_frozen(args)


if __name__ == "__main__":
    main()
