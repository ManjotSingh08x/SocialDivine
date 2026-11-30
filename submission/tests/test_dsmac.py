"""DSMAC coarse stage (sd/dsmac.py) and the weighted rerank fusion.

    python -m pytest -q tests/test_dsmac.py          (CPU; the correlation test also runs on CUDA when available)
"""
import math
import os
import sys

import cv2
import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

from sd import dsmac, geo, rerank, settings  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def scene(seed=0, size=512):
    """PAN-like map with fields and tracks: oriented edges for the gradient correlation."""
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), 6)
    base = cv2.normalize(base, None, 0, 1, cv2.NORM_MINMAX)
    for _ in range(90):
        x, y, w, h = rng.integers(0, size - 40, 4)
        cv2.rectangle(base, (int(x), int(y)), (int(x + w % 60 + 6), int(y + h % 60 + 6)), float(rng.random()), -1)
    for _ in range(12):
        p = rng.integers(0, size, 4)
        cv2.line(base, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), float(rng.random()), 3)
    return np.clip(base, 0, 1).astype(np.float32)


@pytest.mark.parametrize("device", DEVICES)
def test_orient_finds_inverted_crop(device):
    """Gradient orientation (doubled angle) is polarity-invariant: an inverted (thermal-like) crop still peaks at
    its true top-left position."""
    m = scene(0)
    y0, x0, h, w = 173, 211, 120, 150
    T = 1 - m[y0:y0 + h, x0:x0 + w]
    T = cv2.GaussianBlur(T, (0, 0), 0.8)
    Vt = np.ones(T.shape, bool)
    Vt[:15, :25] = False                              # irregular footprint
    d = torch.device(device)
    S, vf = dsmac.orient_scores(torch.from_numpy(m).to(d), torch.ones(m.shape, device=d),
                                torch.from_numpy(T * Vt).to(d), torch.from_numpy(Vt).to(d))
    y, x = np.unravel_index(int(torch.argmax(S)), S.shape)
    assert (y, x) == (y0, x0)
    assert float(vf[y, x]) == pytest.approx(1.0, abs=1e-4)
    pk = dsmac.peaks(S, vf >= dsmac.MIN_VALID, 20, 5)
    assert pk[0] == (y0, x0) and len(pk) == 5
    assert all((a - c) ** 2 + (b - e) ** 2 > 400 for i, (a, b) in enumerate(pk) for (c, e) in pk[i + 1:])


def ref_orient(I, Vi, T, Vt):
    """cre/dsmac.score_maps "orient", verbatim maths (unpadded complex FFTs), as the parity reference."""
    def fc(A, K):
        H, W = A.shape
        Kp = torch.zeros((H, W), dtype=K.dtype)
        Kp[:K.shape[0], :K.shape[1]] = K
        return torch.fft.ifft2(torch.fft.fft2(A) * torch.conj(torch.fft.fft2(Kp)))
    H, W = I.shape
    h, w = T.shape
    M = Vt.float()
    n = M.sum().clamp_min(1)
    vf = fc(Vi.to(torch.complex64), M.to(torch.complex64)).real / n
    gx, gy = dsmac._grad(I)
    mag = torch.sqrt(gx * gx + gy * gy) * Vi
    Gi = torch.polar(mag, 2 * torch.atan2(gy, gx))
    tx, ty = dsmac._grad(T)
    tmag = torch.sqrt(tx * tx + ty * ty) * M
    Gt = torch.polar(tmag, 2 * torch.atan2(ty, tx))
    num = fc(Gi, Gt).real
    e_i = fc((mag * mag).to(torch.complex64), M.to(torch.complex64)).real.clamp_min(1e-8)
    S = num / torch.sqrt(e_i * (tmag * tmag).sum().clamp_min(1e-8))
    return S[:H - h + 1, :W - w + 1], vf[:H - h + 1, :W - w + 1]


def test_lean_orient_matches_cre_reference():
    m = scene(1, 397)                                   # odd, non-smooth size: exercises the FFT padding
    Vi = np.ones(m.shape, np.float32)
    Vi[300:, :120] = 0                                  # map edge
    T = 1 - m[50:161, 70:203]
    Vt = np.ones(T.shape, bool)
    Vt[:9, :17] = False
    a = [torch.from_numpy(x) for x in (m, Vi, (T * Vt).astype(np.float32), Vt)]
    S, vf = dsmac.orient_scores(*a)
    rS, rvf = ref_orient(*a)
    ok = rvf >= dsmac.MIN_VALID
    assert S.shape == rS.shape
    assert torch.allclose(vf, rvf, atol=1e-4)
    assert torch.allclose(S[ok], rS[ok], atol=2e-4)
    assert int(torch.argmax(torch.where(ok, S, -1e9))) == int(torch.argmax(torch.where(ok, rS, -1e9)))


def test_interleave_order_and_nms(monkeypatch):
    monkeypatch.setattr(settings, "NMS_RADIUS_TILES", 0.5)
    lat0, lon0 = 27.0, 71.5
    at = lambda e, n, s: (*geo.local_to_latlon(e, n, lat0, lon0), s)   # noqa: E731
    base = [at(0, 0, .9), at(1000, 0, .8), at(2000, 0, .7), at(3000, 0, .6)]
    extra = [at(0, 2000, .5), at(1010, 0, .4), at(0, 4000, .3)]     # #2 is a duplicate of base #2 (10 m away)
    out, src = dsmac.interleave(base, extra, 2, 100.0, lat0, lon0)
    # r1 d1 r2 (d2 suppressed) r3 r4 ; d3 is beyond k = 2
    assert src == ["r", "d", "r", "r", "r"]
    assert [round(c[2], 1) for c in out] == [.9, .5, .8, .7, .6]


def test_fuse_weights_and_pipe():
    pipe = -np.log(np.arange(1, 5, dtype=float))
    cfog = np.array([0.1, 0.2, 0.9, np.nan])
    order, _ = rerank.fuse([pipe, cfog], [0.1, 0.8])           # CFOG dominates
    assert order[0] == 2 and order[-1] == 3
    order, _ = rerank.fuse([pipe, cfog], [1.0, 0.0])           # pipe alone keeps the pool order
    assert order == [0, 1, 2, 3]


class FakeMaps:
    """MapSet.render stand-in over one big synthetic scene at 1 m/px centred on (lat0, lon0)."""

    def __init__(self, img, lat0, lon0, gsd0=1.0):
        self.img, self.lat0, self.lon0, self.gsd0 = img, lat0, lon0, gsd0

    def render(self, lat, lon, gsd, w, h):
        e, n = geo.approx_offsets_m(np.array([lat]), np.array([lon]), self.lat0, self.lon0)
        H, W = self.img.shape
        cx, cy = W / 2 + e[0] / self.gsd0, H / 2 - n[0] / self.gsd0
        s = gsd / self.gsd0
        A = np.float32([[s, 0, cx - s * w / 2], [0, s, cy - s * h / 2]])
        out = cv2.warpAffine(self.img, A, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_AREA, borderValue=0)
        val = cv2.warpAffine(np.ones_like(self.img), A, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST,
                             borderValue=0) > 0
        return out, val


def test_dsmac_peak_near_truth(monkeypatch):
    """End to end on a small disc: the best DSMAC peak lands within half a tile of the true footprint centre."""
    monkeypatch.setattr(settings, "SEARCH_RADIUS_M", 700.0)
    monkeypatch.setattr(settings, "SEARCH_MARGIN_M", 0.0)
    monkeypatch.setattr(settings, "DSMAC_MIN_GSD", 2.0)
    big = cv2.resize(scene(3, 1024), (2048, 2048), interpolation=cv2.INTER_LINEAR)   # 1 m/px, 2 km square
    lat0, lon0 = 27.0, 71.5
    true_e, true_n = 260.0, -310.0                      # footprint centre, m from the map centre
    gsd_img = 2.0
    cx, cy = 1024 + true_e, 1024 - true_n
    half = 150
    crop = big[int(cy - half):int(cy + half), int(cx - half):int(cx + half)]
    img = 1 - cv2.resize(crop, (150, 150), interpolation=cv2.INTER_AREA)            # 2 m/px, inverted
    q = {"image": img, "valid": np.ones(img.shape, bool), "info": {"gsd": gsd_img}, "centre_offset_m": (0.0, 0.0)}
    prior_lat, prior_lon = geo.local_to_latlon(100.0, 50.0, lat0, lon0)            # prior 112 m off the map centre
    d = dsmac.DSMAC(FakeMaps(big, lat0, lon0), torch.device("cpu"))
    pk, info = d(q, 2.0, prior_lat, prior_lon, 4)
    assert info["dsmac_peaks"] >= 1
    tl, tn = geo.local_to_latlon(true_e, true_n, lat0, lon0)
    assert geo.haversine_m(pk[0][0], pk[0][1], tl, tn) <= 0.5 * settings.TILE_PX * 2.0


@pytest.mark.parametrize("r", [1, 7, 40])
def test_separable_peak_filter_matches_square(r):
    """dsmac.peaks' two 1-D max pools equal one (2r+1)^2 max pool (what cre used)."""
    import torch.nn.functional as F
    S = torch.from_numpy(np.random.default_rng(r).random((203, 157), dtype=np.float32))
    sq = F.max_pool2d(S[None, None], 2 * r + 1, stride=1, padding=r)[0, 0]
    sep = F.max_pool2d(F.max_pool2d(S[None, None], (1, 2 * r + 1), stride=1, padding=(0, r)),
                       (2 * r + 1, 1), stride=1, padding=(r, 0))[0, 0]
    assert torch.equal(sq, sep)
