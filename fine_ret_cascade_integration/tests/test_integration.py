#!/usr/bin/env python3
"""Pure-Python pytest verification suite for fine_ret_cascade_integration.

Verifies:
  1. Direct integration with fixed `fine_retrieval_exp/cascade.py` (Bug #1 & Bug #2).
  2. T1-T5 sequential fail-fast execution (including T5 completely skipping Stage 2 1.5x).
  3. Hard Jetson latency rule (`fallback_k <= 4` whenever `stage1_k == 16`) & calibrated latency math.
  4. Distractor stress test & deterministic 5-fold frame-level CV (both ratio_gated & first_accepted).
  5. `test320-frozen` CLI guards (`--allow-test`, missing manifest, tampered SHA-256).
  6. 5-plot generation smoke test.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

INTEGRATION_DIR = Path(__file__).resolve().parent.parent
if str(INTEGRATION_DIR) not in sys.path:
    sys.path.insert(0, str(INTEGRATION_DIR))
if str(INTEGRATION_DIR / "tests") not in sys.path:
    sys.path.insert(0, str(INTEGRATION_DIR / "tests"))

from common import (  # noqa: E402
    MergedCascadeConfig,
    clopper_pearson_upper95,
    compute_jetson_latency,
    compute_manifest_sha256,
    decide_merged,
    enforce_fallback_latency_cap,
    eval_cv5,
    eval_distractor_stress,
    generate_plots,
    half_tile_sep_m,
    paired_bootstrap_frame_diff,
    project_union_cache,
    rank_candidates_by_s1_inliers,
    run_live_merged_cascade,
    verify_manifest,
)
import run_configs  # noqa: E402


def _make_union_z(rows, inliers, fail, lat=None, lon=None):
    n = len(rows)
    return {
        "rows": np.array(rows, dtype=np.int32),
        "inliers": np.array(inliers, dtype=np.int32),
        "fail": np.array(fail, dtype=np.int32),
        "est_lat": np.full(n, 28.5, dtype=np.float64) if lat is None else np.array(lat, dtype=np.float64),
        "est_lon": np.full(n, 77.2, dtype=np.float64) if lon is None else np.array(lon, dtype=np.float64),
    }


def test_bug1_and_bug2_integration_in_decide_merged():
    # Union has 20 rows; coarse list selects non-contiguous rows [12, 3, 7, 1]
    sel = [12, 3, 7, 1]
    z1 = _make_union_z(rows=[1, 3, 7, 12], inliers=[20, 30, 15, 40], fail=[1, 1, 1, 1])
    # Stage-3 XoFTR cache has rows in sorted order [1, 3, 7, 12]:
    # rank 0 (row 12): fail=2 (invalid, 60 inl) -> MUST NOT enter ratio!
    # rank 1 (row 3):  fail=0 (valid, 35 inl)   -> winner
    # rank 2 (row 7):  fail=0 (valid, 5 inl)    -> runner-up (ratio = 35/5 = 7.0 >= 1.4 -> ACCEPT!)
    # rank 3 (row 1):  fail=0 (valid, 4 inl)
    z3 = _make_union_z(
        rows=[1, 3, 7, 12],
        inliers=[4, 35, 5, 60],
        fail=[0, 0, 0, 2],
        lat=[28.1, 28.3, 28.7, 28.9],
        lon=[77.1, 77.3, 77.7, 77.9],
    )
    cfg = MergedCascadeConfig(
        stage1_k=4, stage1_thr=80, stage2_enabled=False,
        stage3_enabled=True, stage3_k=4, stage3_thr=25, stage3_min_ratio=1.4,
    )
    dec = decide_merged(z1, None, z3, n_union=20, sel_s1=sel, sel_s2=sel, sel_s3=sel, cfg=cfg)
    assert dec.answered is True
    assert dec.stage == "stage3_xoftr"
    assert dec.cand_index == 1
    assert dec.union_row == 3
    assert dec.inliers == 35
    assert math.isclose(dec.est_lat, 28.3)
    assert math.isclose(dec.top1_top2_ratio, 7.0)


def test_t1_to_t5_sequential_fail_fast_and_t5_skips_stage2():
    cands = list(range(16))

    # T1: Stage-1 hit at index 2 stops immediately
    calls = {"s1": 0, "s2": 0, "s3": 0, "ref": 0}

    def s1_hit2(c):
        calls["s1"] += 1
        return {"fail": 0, "inliers": 95 if c == 2 else 20, "est_lat": 28.5, "est_lon": 77.2}

    def s2_never(_c):
        calls["s2"] += 1
        return {"fail": 0, "inliers": 100, "est_lat": 28.6, "est_lon": 77.3}

    def s3_never(_batch):
        calls["s3"] += 1
        return {"fail": np.zeros(4, dtype=np.int32), "inliers": np.array([40, 5, 5, 5]), "est_lat": np.full(4, 28.7), "est_lon": np.full(4, 77.4)}

    def ref_ok(_la, _lo):
        calls["ref"] += 1
        return {"fail": 0, "inliers": 90, "est_lat": 28.5001, "est_lon": 77.2001}

    cfg_t2 = MergedCascadeConfig(stage1_k=16, stage1_thr=80, stage2_enabled=False, stage3_enabled=False)
    d_t2 = run_live_merged_cascade(cands, s1_hit2, s2_never, s3_never, ref_ok, cfg=cfg_t2, refine_thr=60)
    assert d_t2.answered and d_t2.stage == "stage1"
    assert d_t2.n_s1_eval == 3 and d_t2.n_s2_eval == 0 and d_t2.n_s3_eval == 0
    assert calls == {"s1": 3, "s2": 0, "s3": 0, "ref": 1}
    assert math.isclose(d_t2.est_lat, 28.5001)

    # T5: Stage 1 misses all 16, Stage 2 (1.5x) MUST BE COMPLETELY SKIPPED, Stage 3 XoFTR runs on top 4
    calls5 = {"s1": 0, "s2": 0, "s3": 0}

    def s1_all_miss(_c):
        calls5["s1"] += 1
        return {"fail": 1, "inliers": 12, "est_lat": 28.5, "est_lon": 77.2}

    def s2_should_not_run(_c):
        calls5["s2"] += 1
        raise AssertionError("Stage 2 (1.5x) must NOT run under T5!")

    def s3_top4(batch):
        calls5["s3"] += 1
        assert len(batch) == 4
        return {
            "fail": np.array([0, 0, 0, 0], dtype=np.int32),
            "inliers": np.array([10, 42, 12, 8], dtype=np.int32),
            "est_lat": np.array([28.1, 28.2, 28.3, 28.4]),
            "est_lon": np.array([77.1, 77.2, 77.3, 77.4]),
        }

    cfg_t5 = MergedCascadeConfig(
        stage1_k=16, stage1_thr=80, stage2_enabled=False,
        stage3_enabled=True, stage3_k=4, stage3_thr=25, stage3_min_ratio=1.4,
    )
    d_t5 = run_live_merged_cascade(cands, s1_all_miss, s2_should_not_run, s3_top4, None, cfg=cfg_t5)
    assert d_t5.answered and d_t5.stage == "stage3_xoftr"
    assert d_t5.cand_index == 1 and d_t5.n_s1_eval == 16 and d_t5.n_s2_eval == 0 and d_t5.n_s3_eval == 4
    assert calls5 == {"s1": 16, "s2": 0, "s3": 1}

    # T4: Stage 1 misses all 16, Stage 2 misses all 4, Stage 3 rescues on top 4
    calls4 = {"s1": 0, "s2": 0, "s3": 0}

    def s1_miss4(_c):
        calls4["s1"] += 1
        return {"fail": 1, "inliers": 10, "est_lat": 28.5, "est_lon": 77.2}

    def s2_miss4(_c):
        calls4["s2"] += 1
        return {"fail": 1, "inliers": 45, "est_lat": 28.5, "est_lon": 77.2}

    def s3_hit4(batch):
        calls4["s3"] += 1
        assert len(batch) == 4
        return {
            "fail": np.array([0, 0, 0, 0], dtype=np.int32),
            "inliers": np.array([38, 10, 8, 5], dtype=np.int32),
            "est_lat": np.full(4, 28.2),
            "est_lon": np.full(4, 77.2),
        }

    cfg_t4 = MergedCascadeConfig(
        stage1_k=16, stage1_thr=80, stage2_enabled=True, stage2_k=4, stage2_thr=80,
        stage3_enabled=True, stage3_k=4, stage3_thr=25, stage3_min_ratio=1.4,
    )
    d_t4 = run_live_merged_cascade(cands, s1_miss4, s2_miss4, s3_hit4, None, cfg=cfg_t4)
    assert d_t4.answered and d_t4.stage == "stage3_xoftr"
    assert d_t4.n_s1_eval == 16 and d_t4.n_s2_eval == 4 and d_t4.n_s3_eval == 4
    assert calls4 == {"s1": 16, "s2": 4, "s3": 1}


def test_jetson_latency_cap_enforcement_and_formula():
    valid_manifest = {
        "T1": {"stage1_k": 16, "stage1_thr": 80},
        "T3": {"enabled": True, "stage2_k": 4},
        "T4": {"enabled": True, "fallback_k": 4},
        "T5": {"enabled": True, "fallback_k": 4},
        "T6_aliked": {"enabled": False, "fallback_k": 4},
    }
    enforce_fallback_latency_cap(valid_manifest)

    bad_t3 = {**valid_manifest, "T3": {"enabled": True, "stage2_k": 8}}
    with pytest.raises(SystemExit):
        enforce_fallback_latency_cap(bad_t3)

    bad_t5 = {**valid_manifest, "T5": {"enabled": True, "fallback_k": 8}}
    with pytest.raises(SystemExit):
        enforce_fallback_latency_cap(bad_t5)

    # Check calibrated Orin NX worst-case latencies match Section 4.5 (at s1_adaptive=False -> 0.370s)
    cfg_t5 = MergedCascadeConfig(stage1_k=16, stage2_enabled=False, stage3_enabled=True, stage3_k=4)
    j5 = compute_jetson_latency([], cfg_t5, s1_adaptive=False, refine_enabled=True, stage3_kind="xoftr")
    assert math.isclose(j5["worst_case_fresh_s"], 0.0765 + 16 * 0.370 + 4 * 0.709, abs_tol=1e-2)
    assert j5["within_24s_deadline"] is True

    cfg_t4 = MergedCascadeConfig(stage1_k=16, stage2_enabled=True, stage2_k=4, stage3_enabled=True, stage3_k=4)
    j4 = compute_jetson_latency([], cfg_t4, s1_adaptive=False, refine_enabled=True, stage3_kind="xoftr")
    assert math.isclose(j4["worst_case_fresh_s"], 0.0765 + 16 * 0.370 + 4 * 0.400 + 4 * 0.709, abs_tol=1e-2)
    assert j4["within_24s_deadline"] is True


def test_distractor_stress_and_cv5_both_modes():
    # Build 10 synthetic frames (2 runs each = 20 runs)
    records = []
    frame_runs = []
    for i in range(10):
        fid = f"frame_{i:03d}"
        is_dist = (i % 2 == 1)
        if is_dist:
            # No GT in top-4: tied low inliers [26, 24, 10, 5] -> ratio 1.08 (rejected by ratio_gated, accepted by first_accepted at t=25)
            z3 = _make_union_z([0, 1, 2, 3], [26, 24, 10, 5], [0, 0, 0, 0])
            truth_row = 9
            err_fn = lambda _la, _lo: 500.0  # > 8*sigma (sigma=15)
            pts_fn = lambda _la, _lo: (-20.0, True)
        else:
            # GT in top-4 at row 0: strong clean peak [45, 8, 5, 4] -> ratio 5.625 (accepted cleanly)
            z3 = _make_union_z([0, 1, 2, 3], [45, 8, 5, 4], [0, 0, 0, 0])
            truth_row = 0
            err_fn = lambda _la, _lo: 4.0
            pts_fn = lambda _la, _lo: (10.0, False)
        proj = project_union_cache(z3, n_union=10)
        runs = []
        for c in ("c0", "c1"):
            records.append(
                {"frame_id": fid, "coarse": c, "sel4": [0, 1, 2, 3], "truth_row": truth_row, "proj_z3": proj, "sigma_m": 15.0, "err_fn": err_fn}
            )
            runs.append(
                {"coarse": c, "base_answered": False, "base_pts": 0.0, "base_wrong": False, "sel4": [0, 1, 2, 3], "proj_z3": proj, "pts_fn": pts_fn}
            )
        frame_runs.append({"frame_id": fid, "runs": runs})

    # ratio_gated rejects distractors (0 wrong) while rescuing all true frames
    st_rg = eval_distractor_stress(records, thr=25, min_ratio=1.4, k_cap=4, mode="ratio_gated")
    assert st_rg["n_no_gt_in_top4"] == 10
    assert st_rg["distractor_any_accept"] == 0
    assert st_rg["distractor_wrong_accept"] == 0

    cv_rg = eval_cv5(frame_runs, thr_grid=(25, 30), ratio_grid=(1.3, 1.4), k_cap=4, mode="ratio_gated")
    assert cv_rg["passes_cv_gate"] is True
    assert cv_rg["oof_new_wrong"] == 0
    assert cv_rg["oof_avg_pts"] == 5.0

    # first_accepted at t=25 accepts tied distractors -> wrong > 0; CV5 picks t=30 -> 0 wrong
    st_fa = eval_distractor_stress(records, thr=25, k_cap=4, mode="first_accepted")
    assert st_fa["distractor_wrong_accept"] == 10
    cv_fa = eval_cv5(frame_runs, thr_grid=(25, 30), ratio_grid=(0.0,), k_cap=4, mode="first_accepted")
    assert cv_fa["passes_cv_gate"] is True
    assert all(fc["thr"] == 30 for fc in cv_fa["fold_choices"])


def test_manifest_guards_and_cli_allow_test(tmp_path: Path):
    m = {
        "schema_version": 1,
        "T1": {"stage1_k": 16, "stage1_thr": 80},
        "T3": {"enabled": False, "stage2_k": 4},
        "T4": {"enabled": False, "fallback_k": 4},
        "T5": {"enabled": True, "fallback_k": 4},
    }
    m["manifest_sha256"] = compute_manifest_sha256(m)
    mp = tmp_path / "manifest.json"
    mp.write_text(json.dumps(m), encoding="utf-8")

    # Missing --allow-test MUST exit with code 2
    with pytest.raises(SystemExit) as exc:
        verify_manifest(str(mp), allow_test=False)
    assert exc.value.code == 2

    with pytest.raises(SystemExit) as exc_cli:
        run_configs.main(["test320-frozen", "--manifest", str(mp)])
    assert exc_cli.value.code == 2

    # Valid manifest + allow_test=True succeeds
    loaded = verify_manifest(str(mp), allow_test=True)
    assert loaded["manifest_sha256"] == m["manifest_sha256"]

    # Tampered SHA-256 fails
    m["T1"]["stage1_thr"] = 60
    mp.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(SystemExit):
        verify_manifest(str(mp), allow_test=True)


def test_paired_bootstrap_and_5_plots_smoke(tmp_path: Path):
    b = paired_bootstrap_frame_diff(np.array([10.0, 10.0, 6.0, 6.0]), np.array([6.0, 6.0, 3.0, 3.0]), n_boot=500, seed=42)
    assert b["mean"] > 0 and b["ci95_lo"] > 0 and b["p_ge0"] == 1.0

    dummy_sweep = {
        "by_thr": {str(t): {"avg_pts": 6.0 - 0.002 * abs(t - 80), "wrong_pct": 0.0 if t >= 60 else 1.0} for t in (20, 40, 60, 80, 100)}
    }
    dummy_cfg = {
        "label": "Dummy",
        "avg_pts": 6.5,
        "n_runs": 100,
        "by_band": {"<300": 8.0, "300-800": 7.0, "800-1200": 6.0, ">=1200": 5.0},
        "valid_stage_counts": {"stage1_valid": 75, "stage2_valid": 3, "stage3_valid": 4, "wrong": 1, "rejected": 17},
        "jetson": {"amortized_mean_s": 2.1, "worst_case_fresh_s": 8.83},
    }
    dummy_cov = {
        "nonzero_pct": 85.0,
        "by_band": {b: {"nonzero_pct": 80.0} for b in ("<300", "300-800", "800-1200", ">=1200")},
    }
    dummy_stress = {
        "min_ratio": 1.4,
        "ratios_true_top4": [2.5, 3.8, 5.1],
        "ratios_distractor_top4": [1.05, 1.15],
        "n_no_valid_true_top4": 2,
        "n_no_valid_distractor_top4": 40,
        "distractor_any_accept": 0,
        "distractor_wrong_accept": 0,
    }
    saved = generate_plots(
        tmp_path,
        split_label="Smoke Test",
        thr_curves={"Model A": dummy_sweep},
        configs_summary={"T0a": dummy_cfg, "T1": dummy_cfg, "T5": dummy_cfg},
        coverage_models={"Model A": dummy_cov},
        xoftr_stress=dummy_stress,
    )
    assert len(saved) == 5
    for p in saved:
        assert Path(p).exists() and Path(p).stat().st_size > 1000


def test_stage1_postcheck_b_inside_and_low_ratio_and_inlier_top4():
    # 1) B_INSIDE rescue (fail == 8, inliers == 127) accepted; fail == 10 (B_INSIDE|B_SCALE) rejected
    sel = list(range(16))
    inliers = [10] * 16
    fails = [1] * 16
    inliers[6] = 127
    fails[6] = 8  # only B_INSIDE failed
    inliers[2] = 150
    fails[2] = 10  # B_INSIDE | B_SCALE -> must NOT rescue
    z1 = _make_union_z(sel, inliers, fails, lat=[28.0 + 0.01 * i for i in range(16)], lon=[77.0] * 16)
    cfg_pc = MergedCascadeConfig(
        stage1_k=16, stage1_thr=80,
        s1_b_inside_enabled=True, s1_b_inside_thr=100,
        s1_low_ratio_enabled=True, s1_low_thr=40, s1_low_min_ratio=2.0,
    )
    dec_bi = decide_merged(z1, None, None, 16, sel, sel[:4], sel[:4], cfg_pc)
    assert dec_bi.answered and dec_bi.stage == "stage1_b_inside"
    assert dec_bi.cand_index == 6 and dec_bi.inliers == 127 and dec_bi.n_s1_eval == 16

    # 2) Low-threshold ratio gate: 54 vs 10 (ratio 5.4 >= 2.0) rescued; tied 54 vs 45 (1.2 < 2.0) rejected
    inliers_lr = [10] * 16
    inliers_lr[9] = 54
    z1_lr = _make_union_z(sel, inliers_lr, [1] * 16)
    dec_lr = decide_merged(z1_lr, None, None, 16, sel, sel[:4], sel[:4], cfg_pc)
    assert dec_lr.answered and dec_lr.stage == "stage1_low_ratio"
    assert dec_lr.cand_index == 9 and dec_lr.inliers == 54 and dec_lr.top1_top2_ratio >= 5.0

    inliers_tie = [10] * 16
    inliers_tie[9] = 54
    inliers_tie[4] = 45
    z1_tie = _make_union_z(sel, inliers_tie, [1] * 16)
    dec_tie = decide_merged(z1_tie, None, None, 16, sel, sel[:4], sel[:4], cfg_pc)
    assert not dec_tie.answered

    # 3) inlier_top4 ordering: pulls rank-10 candidate (28 inliers) & tie-breaks by coarse rank
    inliers_rank = [2, 2, 0, 5, 0, 0, 12, 0, 0, 0, 28, 0, 5, 0, 0, 0]
    sub1 = {
        "inliers": np.array(inliers_rank, dtype=np.int32),
        "fail": np.ones(16, dtype=np.int32),
    }
    top4 = rank_candidates_by_s1_inliers(sub1, sel, k_out=4).tolist()
    # Expected order: idx 10 (28), idx 6 (12), idx 3 (5, coarse rank 3 < 12), idx 12 (5)
    assert top4 == [10, 6, 3, 12]

    # Verify T5 with inlier_top4 rescues rank-10 candidate via XoFTR while coarse_top4 misses it
    z1_r = _make_union_z(sel, inliers_rank, [1] * 16)
    z3_inlier = _make_union_z(
        rows=[0, 1, 2, 3, 6, 10, 12],
        inliers=[5, 4, 3, 6, 8, 42, 7],
        fail=[0, 0, 0, 0, 0, 0, 0],
        lat=[28.0, 28.0, 28.0, 28.0, 28.0, 28.99, 28.0],
        lon=[77.0] * 7,
    )
    cfg_coarse = MergedCascadeConfig(stage1_k=16, stage1_thr=80, stage3_enabled=True, stage3_k=4, stage3_thr=25, stage3_min_ratio=1.4, stage3_rank_mode="coarse_top4")
    cfg_inlier = MergedCascadeConfig(stage1_k=16, stage1_thr=80, stage3_enabled=True, stage3_k=4, stage3_thr=25, stage3_min_ratio=1.4, stage3_rank_mode="inlier_top4")
    assert not decide_merged(z1_r, None, z3_inlier, 16, sel, sel[:4], sel[:4], cfg_coarse).answered
    dec_in = decide_merged(z1_r, None, z3_inlier, 16, sel, sel[:4], sel[:4], cfg_inlier)
    assert dec_in.answered and dec_in.stage == "stage3_xoftr" and dec_in.union_row == 10 and math.isclose(dec_in.est_lat, 28.99)

    # Verify live wrapper passes exact inlier_top4 candidates to eval_s3_batch
    seen_batch = []
    def s1_live(c):
        return {"fail": 1, "inliers": inliers_rank[c], "est_lat": 28.0, "est_lon": 77.0}
    def s3_live(batch):
        seen_batch.extend(batch)
        return {
            "fail": np.zeros(len(batch), dtype=np.int32),
            "inliers": np.array([42 if c == 10 else 6 for c in batch], dtype=np.int32),
            "est_lat": np.full(len(batch), 28.99),
            "est_lon": np.full(len(batch), 77.0),
        }
    d_live = run_live_merged_cascade(sel, s1_live, None, s3_live, None, cfg=cfg_inlier)
    assert seen_batch == [10, 6, 3, 12]
    assert d_live.answered and d_live.stage == "stage3_xoftr" and d_live.inliers == 42


def test_clopper_pearson_upper95_and_spatial_dedup_ratio_gate():
    # 0 wrong out of 38 -> 1 - 0.05**(1/38) = 7.58% (~8% 95% upper bound)
    ub38 = clopper_pearson_upper95(0, 38)
    assert abs(ub38 - (1.0 - 0.05 ** (1.0 / 38.0))) < 1e-9
    assert 0.075 < ub38 < 0.077
    # General k > 0 monotonicity
    ub1_38 = clopper_pearson_upper95(1, 38)
    assert ub1_38 > ub38 and ub1_38 < 0.14

    # Half-tile separation scales with alt / cam_fx
    ht = half_tile_sep_m(600.0, 450.0)
    assert abs(ht - (128.0 * 600.0 / 450.0)) < 1e-6

    # Overlapping agreeing candidates (~11 m apart) rejected without dedup, rescued with spatial dedup
    sel = [0, 1, 2, 3]
    z1_miss = _make_union_z(sel, [10, 10, 10, 10], [1, 1, 1, 1])
    z3_ov = _make_union_z(
        sel, [40, 38, 8, 5], [0, 0, 0, 0],
        lat=[28.5000, 28.5001, 28.5200, 28.5400],
        lon=[77.2000, 77.2000, 77.2000, 77.2000],
    )
    cfg_no_dedup = MergedCascadeConfig(stage1_k=4, stage1_thr=80, stage3_enabled=True, stage3_k=4, stage3_thr=25, stage3_min_ratio=1.4, stage3_ratio_spatial_dedup=False)
    cfg_dedup = MergedCascadeConfig(stage1_k=4, stage1_thr=80, stage3_enabled=True, stage3_k=4, stage3_thr=25, stage3_min_ratio=1.4, stage3_ratio_spatial_dedup=True)
    assert not decide_merged(z1_miss, None, z3_ov, 4, sel, sel, sel, cfg_no_dedup, min_sep_m=ht).answered
    d_ok = decide_merged(z1_miss, None, z3_ov, 4, sel, sel, sel, cfg_dedup, min_sep_m=ht)
    assert d_ok.answered and d_ok.cand_index == 0 and math.isclose(d_ok.top1_top2_ratio, 5.0)

    # eval_distractor_stress reports exact 95% upper bound
    rec = {
        "frame_id": "f0", "coarse": "c0", "sel4": sel, "truth_row": 99,
        "proj_z3": project_union_cache(z3_ov, 4), "sigma_m": 15.0, "half_tile_m": ht,
        "err_fn": lambda _la, _lo: 500.0,
    }
    st_no = eval_distractor_stress([rec] * 38, thr=25, min_ratio=1.4, k_cap=4, mode="ratio_gated", spatial_dedup=False)
    assert st_no["distractor_wrong_accept"] == 0
    assert abs(st_no["distractor_wrong_ub95_pct"] - 7.58) < 0.05
    # With spatial_dedup=True, two overlapping wrong candidates agreeing at a wrong location DO fire (caught by stress test!)
    st_yes = eval_distractor_stress([rec] * 5, thr=25, min_ratio=1.4, k_cap=4, mode="ratio_gated", spatial_dedup=True)
    assert st_yes["distractor_wrong_accept"] == 5


def test_analysis_exporter_taxonomy_and_fail_flags():
    sys.path.insert(0, str(INTEGRATION_DIR / "analysis"))
    import export_analysis_csvs as exp

    assert exp.decode_fail_flags(0) == "PASS"
    assert exp.decode_fail_flags(1) == "B_INLIERS"
    assert exp.decode_fail_flags(8) == "B_INSIDE"
    assert exp.decode_fail_flags(10) == "B_SCALE|B_INSIDE"
    assert exp.decode_fail_flags(-1).startswith("UNCACHED")

    # All 7 mutually exclusive diagnostic buckets
    assert exp.classify_failure_category(
        answered=True, err_m=5.0, sigma_m=10.0, gt_in_top16=True,
        s1_truth_inliers=120, inl_gt12=120.0, rep6=0.4, rep6_chance=0.1,
    ) == "resolved_le1s"
    assert exp.classify_failure_category(
        answered=True, err_m=25.0, sigma_m=10.0, gt_in_top16=True,
        s1_truth_inliers=120, inl_gt12=120.0, rep6=0.4, rep6_chance=0.1,
    ) == "resolved_precision_gap"
    assert exp.classify_failure_category(
        answered=True, err_m=95.0, sigma_m=10.0, gt_in_top16=True,
        s1_truth_inliers=10, inl_gt12=0.0, rep6=0.05, rep6_chance=0.1,
    ) == "severe_wrong_gt8s"
    assert exp.classify_failure_category(
        answered=False, err_m=float("nan"), sigma_m=10.0, gt_in_top16=False,
        s1_truth_inliers=0, inl_gt12=float("nan"), rep6=float("nan"), rep6_chance=float("nan"),
    ) == "coarse_miss_gt_out_of_top16"
    assert exp.classify_failure_category(
        answered=False, err_m=float("nan"), sigma_m=10.0, gt_in_top16=True,
        s1_truth_inliers=55, inl_gt12=40.0, rep6=0.3, rep6_chance=0.1,
    ) == "gate_killed_true_match"
    assert exp.classify_failure_category(
        answered=False, err_m=float("nan"), sigma_m=10.0, gt_in_top16=True,
        s1_truth_inliers=12, inl_gt12=5.0, rep6=0.05, rep6_chance=0.10,
    ) == "detector_repeatability_failure"
    assert exp.classify_failure_category(
        answered=False, err_m=float("nan"), sigma_m=10.0, gt_in_top16=True,
        s1_truth_inliers=12, inl_gt12=5.0, rep6=0.25, rep6_chance=0.10,
    ) == "descriptor_matching_failure"


def test_pnp_pose_recovers_true_camera_despite_corrupted_imu_and_dem_relief():
    from pnp_pose import (
        R_BODY_FROM_CAM,
        body_to_ned,
        northup_match_to_undistorted_uv,
        solve_pnp_pose,
    )

    K = np.array([[202.41, 0.0, 163.49], [0.0, 202.30, 121.69], [0.0, 0.0, 1.0]], dtype=np.float64)
    # True 3D camera pose (tilted 15 deg, 800 m AGL over local terrain)
    lat_c, lon_c, z_ref = 27.10, 71.47, 195.0
    C_true = np.array([15.0, -22.0, -800.0], dtype=np.float64)  # N, E, D
    R_cam2ned_true = body_to_ned(135.0, 8.0, -13.0) @ R_BODY_FROM_CAM
    R_cw_true = R_cam2ned_true.T

    # 80 3D ground points with +/- 30 m terrain elevation relief
    rng = np.random.default_rng(7)
    N_pts = rng.uniform(-450.0, 450.0, size=80)
    E_pts = rng.uniform(-450.0, 450.0, size=80)
    D_pts = rng.uniform(-30.0, 30.0, size=80)  # real 60 m terrain relief!
    X_w = np.stack([N_pts, E_pts, D_pts], axis=-1)

    # Project into true undistorted thermal sensor
    X_cam = (X_w - C_true[None, :]) @ R_cw_true.T
    assert np.all(X_cam[:, 2] > 100.0)
    u_true = K[0, 0] * (X_cam[:, 0] / X_cam[:, 2]) + K[0, 2]
    v_true = K[1, 1] * (X_cam[:, 1] / X_cam[:, 2]) + K[1, 2]
    uv_true = np.stack([u_true, v_true], axis=-1)

    # Now construct a CORRUPTED IMU north-up warp (yaw +4 deg, pitch +3.5 deg, roll -3 deg, alt +25 m)
    yaw_imu, pitch_imu, roll_imu, agl_imu = 139.0, 11.5, -16.0, 825.0
    R_cam2ned_imu = body_to_ned(yaw_imu, pitch_imu, roll_imu) @ R_BODY_FROM_CAM
    # Forward-map uv_true onto the corrupted IMU flat plane at D = agl_imu (exact inverse of query.north_up)
    rays_cam = np.stack([(u_true - K[0, 2]) / K[0, 0], (v_true - K[1, 2]) / K[1, 1], np.ones_like(u_true)], axis=-1)
    rays_ned_imu = rays_cam @ R_cam2ned_imu.T
    N_nom = rays_ned_imu[:, 0] * agl_imu / rays_ned_imu[:, 2]
    E_nom = rays_ned_imu[:, 1] * agl_imu / rays_ned_imu[:, 2]

    gq = 4.0
    e_min, n_max = -1000.0, 1000.0
    wo, ho = 500, 500
    rw, rh = 384, 384
    xq = (E_nom - e_min) / gq - 0.5
    yq = (n_max - N_nom) / gq - 0.5
    sx, sy = rw / wo, rh / ho
    p0_match = np.stack([(xq + 0.5) * sx - 0.5, (yq + 0.5) * sy - 0.5], axis=-1)
    qinfo = {"shape": (ho, wo), "gsd": gq, "extent_m": (e_min, 1000.0, -1000.0, n_max)}

    # 1) Verify northup_match_to_undistorted_uv cancels corrupted IMU identically (< 1e-6 px!)
    uv_rec = northup_match_to_undistorted_uv(p0_match, qinfo, rw, rh, K, R_cam2ned_imu, agl_imu)
    assert float(np.max(np.abs(uv_rec - uv_true))) < 1e-6

    # 2) Verify unconstrained 6-DoF PnP recovers true 3D camera center to < 0.05 m despite IMU bias & 60m DEM relief!
    res = solve_pnp_pose(
        X_w, uv_rec, K, lat_c, lon_c, z_ref,
        homog_lat=lat_c, homog_lon=lon_c,
        yaw_imu_deg=yaw_imu, pitch_imu_deg=pitch_imu, roll_imu_deg=roll_imu,
        alt_agl_meta_m=agl_imu, takeoff_dem_m=z_ref, mode="pnp_lm",
    )
    assert res.ok and res.used_pnp
    assert abs(res.cam_n_m - C_true[0]) < 0.05
    assert abs(res.cam_e_m - C_true[1]) < 0.05
    assert abs(res.cam_agl_m - (-C_true[2])) < 0.05
    assert res.reproj_med_px < 1e-3

    # 3) Verify T7 solve_boresight_map_pnp recovers true 3D camera center cleanly with boresight prior
    from pnp_pose import solve_boresight_map_pnp

    res_t7 = solve_boresight_map_pnp(
        X_w, uv_rec, K, lat_c, lon_c, z_ref,
        homog_lat=lat_c, homog_lon=lon_c,
        yaw_imu_deg=yaw_imu, pitch_imu_deg=pitch_imu, roll_imu_deg=roll_imu,
        alt_agl_meta_m=agl_imu, takeoff_dem_m=z_ref,
        boresight_pitch_deg=-3.5, boresight_roll_deg=3.0,
        inv_sigma_tilt_px_per_rad=1500.0,
    )
    assert res_t7.ok and res_t7.used_pnp
    assert abs(res_t7.cam_n_m - C_true[0]) < 0.05
    assert abs(res_t7.cam_e_m - C_true[1]) < 0.05
    assert abs(res_t7.cam_agl_m - (-C_true[2])) < 0.05




