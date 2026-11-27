"""sd/handcrafted.mim_descriptors (integral images) == the original per-keypoint loop: same keypoints kept, same
descriptors, on random MIM maps with ragged validity and keypoints at the image edges and on half pixels.

    python -m pytest -q tests/test_rift_desc.py
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

from sd import handcrafted as hc  # noqa: E402


@pytest.mark.parametrize("seed", range(5))
def test_integral_descriptors_match_loop(seed):
    rng = np.random.default_rng(seed)
    H, W = rng.integers(120, 300, 2)
    mim = rng.integers(0, 6, (H, W))
    yy, xx = np.mgrid[:H, :W]
    valid = ((yy - H / 2) ** 2 / (0.45 * H) ** 2 + (xx - W / 2) ** 2 / (0.5 * W) ** 2 < 1) & (rng.random((H, W)) > 0.05)
    pts = np.concatenate([rng.uniform(-5, [W + 5, H + 5], (300, 2)),
                          rng.integers(0, [W, H], (50, 2)) + 0.5,          # rounding ties
                          [[24, 24], [W - 24, H - 24], [23.5, 30], [W - 24.5, 40]]]).astype(np.float32)
    keep, desc = hc.mim_descriptors(mim, valid, pts, 6, 48, 6)
    p_ref, d_ref = hc._mim_descriptors_loop(mim, valid, pts, 6, 48, 6)
    assert len(keep) > 20
    np.testing.assert_array_equal(pts[keep], p_ref)
    np.testing.assert_allclose(desc, d_ref, rtol=0, atol=1e-6)
