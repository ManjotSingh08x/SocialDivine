import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cascade import (
    CascadeConfig,
    decide_from_caches,
<<<<<<< HEAD
    decide_from_caches_for_sel,
    project_union_cache,
    run_live_cascade,
    select_smart_fallback_indices,
    select_stage1,
    select_stage1_tier2,
    select_stage2_xoftr,
    select_stage2_xoftr_with_ratio,
    slice_projected,
=======
    run_live_cascade,
    select_smart_fallback_indices,
    select_stage1,
    select_stage1_tier2,
    select_stage2_xoftr,
>>>>>>> origin/fine_retrieval_exp
)


def _make_cache(inliers, fail=None, lat=27.0, lon=71.0):
    n = len(inliers)
    return {
        "inliers": np.array(inliers, dtype=np.int32),
        "fail": np.zeros(n, dtype=np.int32) if fail is None else np.array(fail, dtype=np.int32),
        "est_lat": np.full(n, lat, dtype=np.float64),
        "est_lon": np.full(n, lon, dtype=np.float64),
    }


def test_stage1_hit_within_top16_skips_fallback():
    z1 = _make_cache([10] * 15 + [120] + [200] * 16)
    z2 = _make_cache([100, 10, 10, 10])
    d = decide_from_caches(z1, z2, CascadeConfig(stage1_k=16, stage1_thr=120))
    assert d.answered and d.stage == "stage1" and d.cand_index == 15 and d.inliers == 120


def test_stage1_ignores_candidates_beyond_top16():
    # Hit at index 16 (17th candidate) must NOT be accepted when stage1_k=16
    z1 = _make_cache([10] * 16 + [300])
    assert select_stage1(z1, k_cap=16, thr=80) is None


def test_fallback_only_sees_top4_and_enforces_ratio_gate():
    # Clear true match at index 2 (inliers=35 vs runner-up 18 -> ratio=1.94 >= 1.4)
    z_ok = _make_cache([12, 18, 35, 10, 200])
    d_ok = select_stage2_xoftr(z_ok, k_cap=4, thr=25, min_ratio=1.4)
    assert d_ok is not None and d_ok.cand_index == 2 and d_ok.inliers == 35

    # Tied distractors in top-4 (29 vs 27 -> ratio=1.07 < 1.4) must be rejected,
    # even though index 4 (outside top-4) has 200 inliers!
    z_fp = _make_cache([29, 27, 15, 12, 200])
    assert select_stage2_xoftr(z_fp, k_cap=4, thr=25, min_ratio=1.4) is None


def test_non_inlier_gate_failure_rejected():
    # fail=2 (bit 1 set, non-inlier geometric failure) must be rejected
    z1 = _make_cache([250, 10], fail=[2, 0])
    assert select_stage1(z1, k_cap=16, thr=80) is None
    # fail=1 (bit 0 only = inlier-count bit from default thr) is allowed if inliers >= thr
    z1_ok = _make_cache([90, 10], fail=[1, 0])
    d = select_stage1(z1_ok, k_cap=16, thr=80)
    assert d is not None and d.cand_index == 0


def test_live_cascade_fail_fast_and_top4_slicing():
    cfg = CascadeConfig(stage1_k=16, stage1_thr=80, fallback_k=4, fallback_thr=25, fallback_min_ratio=1.4)
    cands = list(range(32))

    # Case 1: Stage 1 accepts at index 3 -> Stage 2 is NEVER called
    s1_seen, fb_seen = [], []

    def s1_hit(c):
        s1_seen.append(c)
        return {"fail": 0, "inliers": 95 if c == 3 else 5, "est_lat": 27.1, "est_lon": 71.2}

    def fb_never(cs):
        fb_seen.extend(cs)
        return _make_cache([100, 0, 0, 0])

    d1 = run_live_cascade(cands, s1_hit, fb_never, cfg)
    assert d1.stage == "stage1" and d1.cand_index == 3
    assert s1_seen == [0, 1, 2, 3]
    assert fb_seen == []

    # Case 2: All 16 Stage-1 candidates fail -> Stage 2 gets strictly top-4
    s1_seen.clear()
    fb_seen.clear()

    def s1_all_fail(c):
        s1_seen.append(c)
        return {"fail": 0, "inliers": 10, "est_lat": 27.1, "est_lon": 71.2}

    def fb_top4(cs):
        fb_seen.extend(cs)
        return _make_cache([14, 38, 12, 10])

    d2 = run_live_cascade(cands, s1_all_fail, fb_top4, cfg)
    assert d2.stage == "fallback_xoftr" and d2.cand_index == 1
    assert s1_seen == list(range(16))
    assert fb_seen == [0, 1, 2, 3]
    assert math.isclose(d2.top1_top2_ratio, 38.0 / 14.0)


<<<<<<< HEAD
def test_xoftr_ratio_gate_excludes_geometrically_invalid_candidates():
    # Invalid idx 0 (fail=2, 60 inliers) must NOT inflate ratio for tied valid pair (26 vs 24)
    z_false_accept = _make_cache([60, 26, 24, 5], fail=[2, 0, 1, 1])
    d_rej, r_rej = select_stage2_xoftr_with_ratio(z_false_accept, k_cap=4, thr=25, min_ratio=1.4)
    assert d_rej is None and math.isclose(r_rej, 26.0 / 24.0)

    # Invalid idx 0 (fail=2, 40 inliers) must NOT suppress clean valid winner (35 vs 5)
    z_clean = _make_cache([40, 35, 5, 5], fail=[2, 0, 1, 1])
    d_ok, r_ok = select_stage2_xoftr_with_ratio(z_clean, k_cap=4, thr=25, min_ratio=1.4)
    assert d_ok is not None and d_ok.cand_index == 1 and math.isclose(r_ok, 7.0)

    # Sole geometrically valid candidate -> runner_up=0 -> ratio=30/1 -> ACCEPT
    z_sole = _make_cache([40, 30, 0, 0], fail=[2, 0, -2, -2])
    d_sole, r_sole = select_stage2_xoftr_with_ratio(z_sole, k_cap=4, thr=25, min_ratio=1.4)
    assert d_sole is not None and d_sole.cand_index == 1 and math.isclose(r_sole, 30.0)

    # Spatial dedup: overlapping agreeing candidate (~11 m away) excluded from runner_up
    z_ov = {
        "inliers": np.array([40, 38, 8, 5], dtype=np.int32),
        "fail": np.array([0, 0, 0, 0], dtype=np.int32),
        "est_lat": np.array([28.5000, 28.5001, 28.5200, 28.5400], dtype=np.float64),
        "est_lon": np.array([77.2000, 77.2000, 77.2000, 77.2000], dtype=np.float64),
    }
    assert select_stage2_xoftr(z_ov, k_cap=4, thr=25, min_ratio=1.4, min_sep_m=0.0) is None
    d_ov, r_ov = select_stage2_xoftr_with_ratio(z_ov, k_cap=4, thr=25, min_ratio=1.4, min_sep_m=150.0)
    assert d_ov is not None and d_ov.cand_index == 0 and math.isclose(r_ov, 5.0)


def test_union_cache_projection_and_rank_slicing():
    z_u = {
        "rows": np.array([7, 2, 9], dtype=np.int32),
        "inliers": np.array([100.0, 150.0, 90.0], dtype=np.float64),
        "fail": np.array([0, 0, 0], dtype=np.int32),
        "est_lat": np.array([float("nan"), 27.5, 27.6], dtype=np.float64),
        "est_lon": np.array([71.0, 71.5, 71.6], dtype=np.float64),
    }
    proj = project_union_cache(z_u, 10)
    sub = slice_projected(proj, [7, 4, 2])
    d1 = select_stage1(sub, k_cap=16, thr=80)
    assert d1 is not None and d1.cand_index == 2 and d1.inliers == 150

    d2 = decide_from_caches_for_sel(z_u, None, 10, [4, 9], [4, 9], CascadeConfig(stage1_k=16, stage1_thr=80))
    assert d2.answered and d2.cand_index == 1 and d2.inliers == 90

=======
def test_stage1_tier2_strict_gates_and_ratio():
    # Non-inlier geometric failures (e.g. B_INSIDE fail=8) must ALWAYS be rejected even at high inliers
    z_b8 = _make_cache([0, 0, 127, 0], fail=[0, 0, 8, 0])
    assert select_stage1_tier2(z_b8, k_cap=16, thr=40, min_ratio=2.0) is None

    # Clean Tier-1b ratio rescue (54 vs 10 -> 5.4x >= 2.0)
    z_t2 = _make_cache([10, 54, 8, 0])
    d2 = select_stage1_tier2(z_t2, k_cap=16, thr=40, min_ratio=2.0)
    assert d2 is not None and d2.stage == "stage1_tier2" and d2.cand_index == 1 and d2.inliers == 54

    # Tied distractors (55 vs 40 -> 1.375x < 2.0) must be rejected
    z_tie = _make_cache([40, 55, 10])
    assert select_stage1_tier2(z_tie, k_cap=16, thr=40, min_ratio=2.0) is None


def test_smart_fallback_selection_strictly_caps_to_4_and_promotes_matches():
    n_matches = [0] * 16
    n_matches[11] = 14
    n_matches[7] = 5
    idxs = select_smart_fallback_indices(n_matches, k_cap=16, fallback_k=4)
    assert len(idxs) == 4
    assert idxs == [11, 7, 0, 1]

    # End-to-end live cascade maps winning cand_index back to original index 11 when smart_fallback_selection=True
    cfg = CascadeConfig(
        stage1_k=16,
        stage1_thr=80,
        fallback_k=4,
        fallback_thr=25,
        fallback_min_ratio=1.4,
        smart_fallback_selection=True,
    )
    cands = list(range(32))
    fb_seen = []

    def s1_eval(c):
        return {"fail": 0, "inliers": 0, "n_matches": 14 if c == 11 else 0, "est_lat": 27.0, "est_lon": 71.0}

    def fb_eval(cs):
        fb_seen.extend(cs)
        return _make_cache([42, 10, 8, 5])  # index 0 in fb batch == original candidate 11

    d = run_live_cascade(cands, s1_eval, fb_eval, cfg)
    assert fb_seen == [11, 0, 1, 2]
    assert len(fb_seen) == 4
    assert d.answered and d.stage == "fallback_xoftr" and d.cand_index == 11 and d.inliers == 42
>>>>>>> origin/fine_retrieval_exp
