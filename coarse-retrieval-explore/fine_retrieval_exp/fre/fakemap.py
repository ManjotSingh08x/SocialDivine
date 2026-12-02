"""Procedural stand-in for cre.vendor.mapsrc.MapSet (tests and laptop smoke runs only; FRE_FAKE_MAP=1).

A tiled texture defined on metric ground coordinates (east, north from (lat0, lon0)), rendered with the MapSet pixel
convention: pixel (w/2 - 0.5, h/2 - 0.5) is (lat, lon); x grows east, y grows south; a mip pyramid avoids aliasing at
coarse GSDs. Also a fake site description (camera, bounds, exclusion points) for the dataset."""
from __future__ import annotations

import math

import cv2
import numpy as np


class FakeMap:
    def __init__(self, lat0=26.9, lon0=71.9, size=2048, px_m=1.0, seed=0, extent_deg=0.2):
        rng = np.random.default_rng(seed)
        img = np.zeros((size, size), np.float32)
        for s in (1.5, 4, 10, 25, 60):
            n = cv2.GaussianBlur(rng.standard_normal((size, size)).astype(np.float32), (0, 0), s,
                                 borderType=cv2.BORDER_REFLECT)
            img += n / (n.std() + 1e-6)
        for _ in range(3000):                                       # "buildings", "fields"
            x, y = (int(v) for v in rng.integers(0, size, 2))
            w, h = (int(v) for v in rng.integers(4, 60, 2))
            cv2.rectangle(img, (x, y), (x + w, y + h), float(rng.uniform(-4, 4)), -1)
        img = (img - img.min()) / (img.max() - img.min())
        self.levels = [img]
        while self.levels[-1].shape[0] > 64:
            self.levels.append(cv2.pyrDown(self.levels[-1], borderType=cv2.BORDER_REFLECT))
        self.lat0, self.lon0, self.size, self.px_m = lat0, lon0, size, px_m
        self.bounds = (lon0 - extent_deg, lat0 - extent_deg, lon0 + extent_deg, lat0 + extent_deg)
        self.sources = [type("Src", (), {"bounds_wgs84": self.bounds})()]

    def render(self, lat, lon, gsd, w, h):
        from cre.vendor import geo
        m_lat, m_lon = geo.m_per_deg(lat)
        ec, nc = (lon - self.lon0) * m_lon, (lat - self.lat0) * m_lat
        lvl = int(np.clip(math.floor(math.log2(max(gsd / self.px_m / 1.5, 1.0))), 0, len(self.levels) - 1))
        tex = self.levels[lvl]
        tpx = self.px_m * 2 ** lvl
        xs = (ec + (np.arange(w) - (w / 2 - 0.5)) * gsd) / tpx
        ys = -(nc - (np.arange(h) - (h / 2 - 0.5)) * gsd) / tpx
        mx, my = np.meshgrid(xs, ys)
        n = tex.shape[0]
        img = cv2.remap(tex, (mx % n).astype(np.float32), (my % n).astype(np.float32), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_WRAP)
        return img.astype(np.float32), np.ones((h, w), bool)


def fake_site(fm, n_excl=6, seed=0, buffer_m=300.0):
    rng = np.random.default_rng(seed)
    K = [[[400.0, 0, 159.5], [0, 400.0, 127.5], [0, 0, 1]]]
    excl = [{"frame_id": f"x{i}", "lat": float(fm.lat0 + rng.uniform(-0.1, 0.1)),
             "lon": float(fm.lon0 + rng.uniform(-0.1, 0.1)), "r_m": 400.0} for i in range(n_excl)]
    cam = {"K": K, "dist": [[-0.05, 0.01, 0.0, 0.0, 0.0]], "wh": [320, 256], "alt_range": [200.0, 1800.0],
           "tilt_std": [1.0, 1.0], "tile_alt": [250.0, 600.0, 1500.0], "tile_m": [256 * 0.8, 256 * 1.6, 256 * 3.2],
           "alt": [250.0, 600.0, 1500.0], "pitch": [0, 0, 0], "roll": [0, 0, 0]}
    return dict(exclusion=excl, camera=cam, bounds=[list(fm.bounds)], buffer_m=buffer_m, lat0=fm.lat0, lon0=fm.lon0)
