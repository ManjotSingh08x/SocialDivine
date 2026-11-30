"""python -m pytest test_report.py: pick-best, default reject, CV and AUC on hand-made rows."""
import math

import report
from common import points, sigma_m


def row(cand, score, err, inl=0, ok=True, sig=10.0):
    return {"cand": cand, "ok": ok, "score": score if ok else -math.inf, "inl": inl, "err": err, "sig": sig,
            "alt": 200.0, "pts": points(err, sig), "t": 0.1, "tie": hash(cand) & 0xFFFF}


def test_scoring_matches_kit():
    assert round(sigma_m(50, 400), 3) == round(math.hypot(8, 0.75), 3)  # alt clamped to 100 m
    assert [points(e, 10) for e in (10, 20, 40, 80, 81)] == [10, 6, 3, 0, -20]


def test_frame_points_picks_highest_accepted_score():
    rows = [row("pos", 50, 5, inl=50), row("neg1", 80, 900, inl=80), row("neg2", 99, 5, ok=False)]
    assert report.frame_points(rows, thr=60) == -20       # strongest accepted is the wrong one
    assert report.frame_points(rows, thr=90) == 0         # nothing accepted -> no_match
    assert report.frame_points(rows, 0, default=True) == -20  # MIN_INLIERS 40: both pass, neg1 wins


def test_cv_and_auc():
    frames = {f"f{i}": [row("pos", 60 + i, 5, inl=60 + i), row("neg1", 30, 900, inl=30)] for i in range(8)}
    names = sorted(frames)
    assert set(report.cv_points(frames, names).values()) == {10}  # threshold above 30 is learnt on each fold
    assert report.auc(frames, names) == 1.0
