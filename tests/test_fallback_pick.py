"""Two-pass fallback selection (thermal_geoloc.localise.fallback_pick) across random candidate sets
(inlier counts, geometric failures, missing homographies, ties, and ratio gates).

    PYTHONPATH=src:. python3 -m pytest -q tests/test_fallback_pick.py
"""
import math

import numpy as np
import pytest

pytest.importorskip("cv2")

from thermal_geoloc.localise import fallback_pick  # noqa: E402

GATES = ("ratio", "scale", "rot", "inside", "prior")


def _reference_select(results, min_inliers, min_ratio):
    """Independent reference specification for fallback_pick."""
    inls = [float(r.get("inliers") or 0) for r in results]
    best_idx = None
    best_inl = -1.0
    for i, r in enumerate(results):
        if "fail" not in r or r.get("lat") is None:
            continue
        other_fails = [f for f in r["fail"] if f != "inliers"]
        if other_fails or inls[i] < float(min_inliers):
            continue
        if inls[i] > best_inl:
            best_inl = inls[i]
            best_idx = i
    if best_idx is None:
        return None, float("nan")
    ordered = sorted(inls, reverse=True)
    second = ordered[1] if len(ordered) > 1 else 0.0
    ratio = ordered[0] / max(1.0, second)
    if ratio < float(min_ratio):
        return None, ratio
    return best_idx, ratio


@pytest.mark.parametrize("seed", range(20))
def test_random_candidate_sets_match_spec(seed):
    rng = np.random.default_rng(seed)
    for _ in range(500):
        n = int(rng.integers(1, 6))
        res = []
        for _ in range(n):
            inl = int(rng.choice([rng.integers(0, 60), rng.integers(20, 40), 30, 25, 24]))
            if rng.random() < 0.1:
                res.append({"matches": inl, "inliers": inl, "ok": False})
                continue
            fails = [g for g in GATES if rng.random() < 0.15]
            if inl < 30:
                fails = ["inliers"] + fails
            res.append({
                "matches": inl,
                "inliers": inl,
                "ok": not fails,
                "fail": fails,
                "lat": 27.0 + float(rng.random()),
                "lon": 71.0 + float(rng.random()),
            })
        ours, r12 = fallback_pick(res, 25, 1.4)
        ref_idx, ref_r12 = _reference_select(res, 25, 1.4)
        assert ours == ref_idx, (res, ours, ref_idx)
        if ref_idx is not None:
            assert math.isclose(r12, ref_r12, rel_tol=1e-9, abs_tol=1e-12)


def test_explicit_fallback_pick_cases():
    mk = lambda inls: [  # noqa: E731
        {"inliers": i, "fail": [] if i >= 30 else ["inliers"], "lat": 27.0, "lon": 71.0}
        for i in inls
    ]
    assert fallback_pick(mk([12, 18, 35, 10]), 25, 1.4)[0] == 2
    assert fallback_pick(mk([29, 27, 15, 12]), 25, 1.4)[0] is None    # tied distractors
    assert fallback_pick(mk([14, 38, 12, 10]), 25, 1.4)[0] == 1
    assert fallback_pick([], 25, 1.4)[0] is None
    # Single strong candidate (second defaults to 0 -> denom clamped to 1.0)
    idx, ratio = fallback_pick(mk([26]), 25, 1.4)
    assert idx == 0 and ratio == pytest.approx(26.0)
    # Candidate with high inliers but geometric gate failure is rejected
    bad_geom_only = [{"inliers": 50, "fail": ["scale"], "lat": 27.0, "lon": 71.0}]
    assert fallback_pick(bad_geom_only, 25, 1.4)[0] is None
    bad_geom_plus_weak = [
        {"inliers": 50, "fail": ["scale"], "lat": 27.0, "lon": 71.0},
        {"inliers": 20, "fail": ["inliers"], "lat": 27.0, "lon": 71.0},
    ]
    assert fallback_pick(bad_geom_plus_weak, 25, 1.4)[0] is None
