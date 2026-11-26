"""CAEVL encoder, CNN-VLAD fit, CAEVL split protocol, VLAD centring, DSMAC rerank/interleave. Synthetic data only
(the real-metadata md5 check runs only when refdata/drone/d1 is present)."""
import csv
import json
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CRE_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CRE_ROOT, "scripts"))

from cre import config  # noqa: E402
from cre.dsmac import DiscScores, window_max  # noqa: E402
from cre.ext.caevl import CaevlNet, CaevlVladNet, Encoder, tile_valid, to_canvas  # noqa: E402
from cre.scorers import ClsScorer, VladScorer  # noqa: E402

import fit_caevl_vlad  # noqa: E402
import make_devset  # noqa: E402
import rerank_dsmac as rd  # noqa: E402
import sweep  # noqa: E402


def _ckpt(path, seed=0):
    torch.manual_seed(seed)
    enc = Encoder()
    torch.save({"config": {"size": 256, "width": 64, "latent": 1024}, "encoder": enc.state_dict(),
                "meta": {}}, path)
    return str(path)


def _blocks(n, rng):
    """Synthetic grey tiles with rectangles (edges for Canny)."""
    out = np.zeros((n, 256, 256), np.uint8)
    for i in range(n):
        out[i] = rng.integers(60, 120)
        for _ in range(6):
            y, x = rng.integers(0, 200, 2)
            out[i, y:y + rng.integers(20, 56), x:x + rng.integers(20, 56)] = rng.integers(150, 250)
    return out


def test_caevl_encode_shapes_and_determinism(tmp_path):
    net = CaevlNet(_ckpt(tmp_path / "w.pt"), device="cpu")
    tiles = _blocks(3, np.random.default_rng(0))
    d1, d2 = net.encode_u8(tiles), net.encode_u8(tiles)
    assert d1.shape == (3, 1024)
    np.testing.assert_allclose(np.linalg.norm(d1, axis=1), 1.0, atol=1e-5)
    np.testing.assert_array_equal(d1, d2)
    assert net.conv_maps(tiles, layer=3).shape == (3, 16, 16, 512)
    assert net.conv_maps(tiles, layer=4).shape == (3, 8, 8, 512)
    # a native (smaller) query preview is padded at its own GSD; its mask removes the padding border
    q = tiles[0, :192, :160]
    dq = net.encode_u8(q[None], valid=np.ones((1, 192, 160), bool), query=True)
    assert dq.shape == (1, 1024) and np.isfinite(dq).all()


def test_to_canvas_and_tile_valid():
    img = np.full((100, 300), 7, np.uint8)
    out, v = to_canvas(img, np.ones(img.shape, bool))
    assert out.shape == (256, 256) and v.sum() == 100 * 256        # padded rows, cropped columns
    t = np.full((256, 256), 100, np.uint8)
    t[:, :80] = 0                                                   # nodata block -> invalid
    t[200, 200] = t[10, 150] = 0                                    # clipped dark pixels -> still valid
    v = tile_valid(t)
    assert not v[:, :80].any() and v[200, 200] and v[10, 150]


def _processed(tmp_path, n=48):
    pd_ = tmp_path / "pd"
    pd_.mkdir()
    rng = np.random.default_rng(1)
    np.save(pd_ / "tiles_u8.npy", _blocks(n, rng))
    tiles = np.zeros((n, 5))
    tiles[:, 0] = np.repeat([1.6, 3.2], n // 2)
    np.save(pd_ / "tiles.npy", tiles)
    return str(pd_)


def test_fit_caevl_vlad_roundtrip(tmp_path):
    w = _ckpt(tmp_path / "w.pt")
    pd_ = _processed(tmp_path)
    out = fit_caevl_vlad.fit(pd_, w, layer=4, clusters=4, k_in=8, d_out=16, n_sample=48, cells_per_tile=16,
                             batch=16, device="cpu")
    meta = json.load(open(os.path.join(out, "vlad.json")))
    assert meta["d_out"] == 16 and meta["layer"] == 4
    net = CaevlVladNet(w, out, device="cpu")
    tiles = np.load(os.path.join(pd_, "tiles_u8.npy"))[:5]
    d = net.encode_u8(tiles)
    assert d.shape == (5, 16)
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(d, net.encode_u8(tiles), atol=1e-6)
    # skipped when it exists
    assert fit_caevl_vlad.fit(pd_, w, layer=4, clusters=4, k_in=8, d_out=16, device="cpu") == out


def _meta_rows(n=90, seed=3):
    rng = np.random.default_rng(seed)
    return [{"filename": f"{i:04d}.png", "lat_gtruth": f"{27 + rng.random() * 0.1:.6f}",
             "lon_gtruth": f"{71.4 + rng.random() * 0.1:.6f}"} for i in range(n)]


def test_caevl_protocol_rule():
    rows = _meta_rows()
    split, priors = make_devset.caevl_protocol(rows, check=False)
    assert sum(v == "tune" for v in split.values()) == 30            # 3 blocks of 30: block 0 only
    assert split == make_devset.caevl_protocol(rows, check=False)[0]
    for r in rows:
        lat, lon = priors[r["filename"]]
        d = np.hypot((lat - float(r["lat_gtruth"])) * 111320,
                     (lon - float(r["lon_gtruth"])) * 111320 * np.cos(np.radians(lat)))
        assert d <= config.PRIOR_MAX_M + 1


def test_caevl_protocol_real_md5():
    meta = os.path.join(config.DRONE_DIR, "metadata.csv")
    if not os.path.exists(meta):
        pytest.skip("refdata/drone/d1 not present")
    rows = list(csv.DictReader(open(meta)))
    split, _ = make_devset.caevl_protocol(rows)                     # raises if the lists differ
    assert sum(v == "tune" for v in split.values()) == 180


class _Store:
    def __init__(self, x):
        self.x = x

    def rows(self, idx):
        return self.x[idx]


def test_vlad_centring_matches_cls():
    rng = np.random.default_rng(0)
    T = rng.standard_normal((20, 6)).astype(np.float32)
    lv = np.repeat([1.0, 2.0], 10)
    tq = [rng.standard_normal(6).astype(np.float32) for _ in range(5)]
    q = rng.standard_normal(6).astype(np.float32)
    v, c = VladScorer(centre=True), ClsScorer(centre=True)
    v.prepare(_Store(T), lv, tq)
    c.prepare(_Store(T), lv, tq)
    np.testing.assert_allclose(v.score(q, T[:10], 1.0), c.score(q, T[:10], 1.0))
    raw = VladScorer(centre=False)
    np.testing.assert_allclose(raw.score(q, T, 1.0), T @ q, rtol=1e-6)


def test_window_max_finds_local_peak():
    S = torch.zeros(50, 60)
    S[20, 30] = 5.0
    S[45, 5] = 9.0                                                  # outside the window
    ds = DiscScores({"orient": S}, torch.arange(60.0)[None] * 10, -torch.arange(50.0)[:, None] * 10,
                    torch.ones(50, 60, dtype=torch.bool), gsd_c=10.0, tile_m=100.0)
    s, e, n = window_max(ds, "orient", np.array([280.0]), np.array([-190.0]), radius_m=40.0)
    assert s[0] == 5.0 and e[0] == 300.0 and n[0] == -200.0


def _cache():
    # base order: 3 far candidates, then the true one at rank 4; DSMAC puts the truth first
    ce = np.array([0.0, 500.0, 1000.0, 2000.0, 3000.0])
    cn = np.zeros(5)
    return {"cand_e": ce, "cand_n": cn, "cand_score": np.array([5.0, 4.0, 3.0, 2.0, 1.0]),
            "peak_e": np.array([2010.0, 4000.0]), "peak_n": np.zeros(2), "peak_s": np.array([1.0, 0.5]),
            "true_e": 2000.0, "true_n": 0.0, "tile_m": 100.0,
            "w0.5_s": np.array([0.1, 0.1, 0.1, 0.9, 0.1]), "w0.5_e": ce + 5, "w0.5_n": cn}


def test_rank_variants():
    c = _cache()
    fh = lambda name: rd.first_hit(*rd.rank_variant(c, name), 2000.0, 0.0, 50.0)  # noqa: E731
    assert fh("base") == 4
    assert fh("dsmac") == 1
    assert fh("il_8") == 2                                          # base[0], dsmac[0] (= truth), ...
    assert fh("rr_a0.0_n16_r0.5") == 1                             # DSMAC only: the truth moves to the top
    assert fh("rr_a1.0_n16_r0.5") == 4                             # pipeline order only
    assert fh("rr_a0.75_n16_r0.5") == 3                            # z: base -0.71*.75 + dsmac 2.0*.25 > cand 3
    e, n = rd.rank_variant(c, "il_8")
    assert len(e) == 6                                              # 2010 is within NMS of 2000: dropped
    assert all(v in rd.all_variants([0.5]) for v in ("base", "dsmac", "il_16", "rr_a0.5_n32_r0.5"))


def test_sweep_paired_key():
    cfg = {"aspect": "squash", "level_policy": "nearest"}
    sweep.set_path(cfg, "aspect+level_policy", ["native", "cover"])
    assert cfg == {"aspect": "native", "level_policy": "cover"}
    with pytest.raises(ValueError):
        sweep.set_path(cfg, "aspect+level_policy", ["native"])


def test_score_rows_from_cache(tmp_path):
    from cre.types import Frame
    c = dict(_cache(), t_corr_s=2.0, t_peaks_s=0.1, t_retrieve_s=0.3, t_window_s=0.05)
    np.savez(tmp_path / "f1.npz", **c)
    fr = Frame("f1", "f1.png", "", "test", "ge1200", 1500.0, 0, 0, 0, 0, 0, 0, False)
    rows = rd.score([fr], str(tmp_path), "rr_a0.0_n16_r0.5")
    assert rows[0]["first_hit_rank"] == 1 and rows[0]["hit_at_128"] == 1
    assert rows[0]["t_variant_s"] == pytest.approx(0.3 + 2.0 + 0.05)
    assert rd.score([fr], str(tmp_path), "base")[0]["t_variant_s"] == pytest.approx(0.3)
    st = rd.stats(rows)
    assert st["hit@128"] == 1.0 and "hit@16_ge1200" in st
