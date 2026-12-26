"""Coarse NMS funnel (thermal_geoloc.localise.nms_topk) feeding fine matching.

    PYTHONPATH=src:. python3 -m pytest -q tests/test_funnel.py
"""
import numpy as np
import pytest

pytest.importorskip("cv2")

from thermal_geoloc import settings  # noqa: E402
from thermal_geoloc.localise import nms_topk  # noqa: E402


def test_nms_skips_neighbours_and_keeps_score_order():
    tile_m = 100.0
    r = settings.NMS_RADIUS_TILES * tile_m
    # 0 best; 1 is inside 0's NMS radius; 2 is just outside it; 3 is far
    e = np.array([0.0, 0.9 * r, 1.1 * r, 1000.0])
    n = np.zeros(4)
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    assert nms_topk(scores, e, n, tile_m, 16).tolist() == [0, 2, 3]
    assert nms_topk(scores, e, n, tile_m, 2).tolist() == [0, 2]
