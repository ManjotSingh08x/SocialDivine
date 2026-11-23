"""Query making on synthetic north-up images (no real data, CPU only)."""
from __future__ import annotations

import numpy as np

from cre import config
from cre.levels import Nearest
from cre.querying import make_query
from cre.types import Frame

LEVELS = config.TILE_GSD_LEVELS
POLICY = Nearest(LEVELS)


def _frame():
    return Frame(frame_id="f0", filename="f0.png", image_path="", split="tune", band="150-300", alt=200.0,
                 lat_sc=27.0, lon_sc=71.5, lat_gt=27.0, lon_gt=71.5, centre_off_e=0.0, centre_off_n=0.0,
                 debug=False)


def _prepared(img, gsd=1.0, valid=None):
    """Dict shaped like vendor.query.prepare's output, for a north-up image img (float in [0, 1])."""
    ho, wo = img.shape
    valid = np.ones((ho, wo), bool) if valid is None else valid
    u8 = np.rint(img * 255).astype(np.uint8)
    return {"image": img.astype(np.float32), "valid": valid, "info": {"gsd": gsd, "shape": (ho, wo)},
            "preview": np.zeros((config.PREVIEW_PX, config.PREVIEW_PX), np.uint8), "preview_gsd": 1.3,
            "centre_offset_m": (12.0, -7.0), "agl": 100.0, "u8": u8}


def test_pad_and_native_shapes_are_multiples_of_16():
    prep = _prepared(np.random.default_rng(0).random((150, 300)).astype(np.float32))
    pad = make_query(prep, _frame(), "pad", POLICY)
    nat = make_query(prep, _frame(), "native", POLICY)
    for q in (pad, nat):
        assert q.preview.dtype == np.uint8
        assert q.preview.shape == q.preview_valid.shape
        assert q.preview.shape[0] % 16 == 0 and q.preview.shape[1] % 16 == 0
    # pad: long side is PREVIEW_PX, the short side keeps the aspect ratio (150 * 256 / 300 = 128)
    assert pad.preview.shape == (128, 256)
    # native: GSD 1.0 -> level 1.13 (nearest in log scale to 300 / 256 = 1.17); sides 300/1.13 and 150/1.13
    assert nat.preview.shape == (144, 272)
    # pad with padding: 100 x 300 -> 85 rows of content, padded to 96 with 5 rows above and 6 below (all invalid)
    prep2 = _prepared(np.random.default_rng(4).random((100, 300)).astype(np.float32))
    pad2 = make_query(prep2, _frame(), "pad", POLICY)
    assert pad2.preview.shape == (96, 256)
    assert not pad2.preview_valid[:5].any() and not pad2.preview_valid[-6:].any()
    assert pad2.preview_valid[5:-6].all()
    assert (pad2.preview[:5] == 0).all() and (pad2.preview[-6:] == 0).all()


def test_pad_and_native_keep_footprint_centre_at_image_centre():
    ho, wo = 151, 301                       # odd sizes: the image centre is a pixel centre
    img = np.zeros((ho, wo), np.float32)
    cy, cx = ho // 2, wo // 2
    img[cy - 2:cy + 3, cx - 2:cx + 3] = 1.0  # bright 5 x 5 dot at the north-up image centre
    prep = _prepared(img)
    for aspect in ("pad", "native"):
        q = make_query(prep, _frame(), aspect, POLICY)
        w = q.preview.astype(np.float64)
        ys, xs = np.mgrid[0:w.shape[0], 0:w.shape[1]]
        mx = (w * xs).sum() / w.sum()
        my = (w * ys).sum() / w.sum()
        assert abs(mx - (w.shape[1] - 1) / 2) <= 1.0, aspect
        assert abs(my - (w.shape[0] - 1) / 2) <= 1.0, aspect


def test_native_preview_gsd_is_the_level():
    prep = _prepared(np.random.default_rng(1).random((200, 260)).astype(np.float32), gsd=0.9)
    q = make_query(prep, _frame(), "native", POLICY)
    assert q.preview_gsd == q.level
    assert q.level in LEVELS


def test_squash_equals_prepare_preview():
    rng = np.random.default_rng(2)
    prep = _prepared(rng.random((180, 240)).astype(np.float32))
    prep["preview"] = rng.integers(0, 256, (config.PREVIEW_PX, config.PREVIEW_PX), dtype=np.uint8)
    prep["preview_gsd"] = 1.37
    q = make_query(prep, _frame(), "squash", POLICY)
    np.testing.assert_array_equal(q.preview, prep["preview"])
    assert q.preview_gsd == 1.37
    assert q.level == POLICY.choose(1.37)
    assert q.centre_offset_m == (12.0, -7.0)
