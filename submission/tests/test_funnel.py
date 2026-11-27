"""The coarse funnel (sd.localise.nms_topk) that feeds fine matching and the retrieval eval's funnel rank.

    python -m pytest -q tests/test_funnel.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from sd import settings  # noqa: E402
from sd.localise import nms_topk  # noqa: E402


def test_nms_skips_neighbours_and_keeps_score_order():
    tile_m = 100.0
    r = settings.NMS_RADIUS_TILES * tile_m
    # 0 best; 1 is inside 0's NMS radius; 2 is just outside it; 3 is far
    e = np.array([0.0, 0.9 * r, 1.1 * r, 1000.0])
    n = np.zeros(4)
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    assert nms_topk(scores, e, n, tile_m, 16).tolist() == [0, 2, 3]
    assert nms_topk(scores, e, n, tile_m, 2).tolist() == [0, 2]
