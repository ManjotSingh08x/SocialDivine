"""sd.localise.fallback_pick (pass 2 of the two-pass fine stage) == the team's fine_retrieval_exp/cascade.py
select_stage2_xoftr, on random XoFTR result sets (inlier counts, geometric failures, missing fits, ties).

    python -m pytest -q tests/test_fallback_pick.py
"""
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
CASCADE = os.path.join(HERE, "..", "..", "coarse-retrieval-explore", "fine_retrieval_exp")
if not os.path.isfile(os.path.join(CASCADE, "cascade.py")):
    pytest.skip("coarse-retrieval-explore/fine_retrieval_exp/cascade.py not in this checkout", allow_module_level=True)
sys.path.insert(0, CASCADE)
import cascade  # noqa: E402

from sd.localise import fallback_pick  # noqa: E402

GATES = ["ratio", "scale", "rot", "inside", "prior"]


def to_cache(results):
    """Our evaluate_matches dicts -> the cascade's cache arrays (fail bit 0 = inliers, other bits = other gates)."""
    fail, inl, lat, lon = [], [], [], []
    for r in results:
        if "fail" not in r:                       # no homography: no position, never valid
            fail.append(1 << 6), inl.append(r["inliers"]), lat.append(np.nan), lon.append(np.nan)
            continue
        b = 0
        for f in r["fail"]:
            b |= 1 if f == "inliers" else 1 << (1 + GATES.index(f))
        fail.append(b), inl.append(r["inliers"]), lat.append(r["lat"]), lon.append(r["lon"])
    return {"fail": np.array(fail), "inliers": np.array(inl), "est_lat": np.array(lat), "est_lon": np.array(lon)}


@pytest.mark.parametrize("seed", range(20))
def test_same_decision_as_cascade(seed):
    rng = np.random.default_rng(seed)
    for _ in range(500):
        n = int(rng.integers(1, 5))
        res = []
        for _ in range(n):
            inl = int(rng.choice([rng.integers(0, 60), rng.integers(20, 40), 30, 25, 24]))
            if rng.random() < 0.1:
                res.append({"matches": inl, "inliers": inl, "ok": False})
                continue
            fails = [g for g in GATES if rng.random() < 0.15]
            if inl < 30:
                fails = ["inliers"] + fails
            res.append({"matches": inl, "inliers": inl, "ok": not fails, "fail": fails,
                        "lat": 27.0 + rng.random(), "lon": 71.0 + rng.random()})
        ours, r12 = fallback_pick(res, 25, 1.4)
        ref = cascade.select_stage2_xoftr(to_cache(res), k_cap=4, thr=25, min_ratio=1.4)
        assert (ours is None) == (ref is None), (res, ours, ref)
        if ref is not None:
            assert ours == ref.cand_index and math.isclose(r12, ref.top1_top2_ratio)


def test_examples_from_cascade_tests():
    mk = lambda inls: [{"inliers": i, "fail": [] if i >= 30 else ["inliers"], "lat": 27.0, "lon": 71.0} for i in inls]  # noqa: E731
    assert fallback_pick(mk([12, 18, 35, 10]), 25, 1.4)[0] == 2
    assert fallback_pick(mk([29, 27, 15, 12]), 25, 1.4)[0] is None    # tied distractors
    assert fallback_pick(mk([14, 38, 12, 10]), 25, 1.4)[0] == 1
