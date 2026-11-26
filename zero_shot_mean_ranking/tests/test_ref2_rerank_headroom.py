"""Reranker headroom: NMS/hit rules and an end-to-end run on a tiny synthetic ref2 cache (CPU, no encoder)."""
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch  # noqa: F401  imported here, so patch.dict(sys.modules) below does not unload it after main()

SCRIPTS = Path(__file__).resolve().parents[1] / "tools/dinov3"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("headroom", SCRIPTS / "ref2_rerank_headroom.py")
hr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hr)


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(a))


OLD = SimpleNamespace(haversine_m=haversine_m, choose_level=lambda levels, g, rule: int(np.searchsorted(levels, g)))


class Units(unittest.TestCase):
    def test_nms_matches_serve_rule(self):
        x = np.array([0., 100., 200., 1000.])
        y = np.zeros(4)
        # radius 100: tile 1 (exactly at the radius) is suppressed, as serve keeps only d > radius
        self.assertEqual(hr.nms_pick(np.array([0, 1, 2, 3]), x, y, 100., 10), [0, 2, 3])
        self.assertEqual(hr.nms_pick(np.array([0, 1, 2, 3]), x, y, 0., 2), [0, 1])
        self.assertEqual(hr.nms_pick(np.array([3, 0, 1, 2]), x, y, 100., 2), [3, 0])

    def test_suppressed_true_tile_counts_for_its_pick(self):
        x, y = np.array([0., 100., 1000.]), np.zeros(3)
        np.testing.assert_array_equal(hr.pick_hits([0, 2], np.array([1]), x, y, 100.), [True, False])
        np.testing.assert_array_equal(hr.pick_hits([0, 2], np.array([1]), x, y, 0.), [False, False])

    def test_perturbation_is_within_radius_and_seeded(self):
        rows = pd.DataFrame(dict(lat_gtruth=[27.0] * 500, lon_gtruth=[71.0] * 500))
        lat, lon, r = hr.perturbed_priors(rows, 5000., 0)
        d = haversine_m(lat, lon, 27.0, 71.0)
        self.assertLess(d.max(), 5000 * 1.01)
        np.testing.assert_allclose(d, r, rtol=0.01)
        self.assertGreater(np.median(r), 3000)  # uniform in area: median radius = 5000 / sqrt(2)
        np.testing.assert_array_equal(hr.perturbed_priors(rows, 5000., 0)[0], lat)


class Chance(unittest.TestCase):
    def test_random_scores_match_chance(self):
        rng = np.random.default_rng(0)
        x, y = np.meshgrid(np.arange(30) * 50., np.arange(30) * 50.)
        x, y = x.ravel(), y.ravel()
        local = np.arange(len(x))
        fc = (725., 725.)
        ks = (1, 8, 32)
        ch = hr.chance_recall(local, x, y, 50., 64, np.array([], int), fc, 50., ks, 400, rng)["strict"]
        real = np.zeros(len(ks))
        for _ in range(400):  # "real" orders that are themselves random must match chance
            _, _, s = hr.evaluate_order(rng.permutation(local), x, y, 50., 64, np.array([], int), fc, 50.)
            r = hr.first_rank(s)
            real += [r is not None and r <= k for k in ks]
        np.testing.assert_allclose(real / 400, ch, atol=0.06)
        self.assertGreater(ch[-1], ch[0])

    def test_strict_rule(self):
        x, y = np.array([0., 100., 300.]), np.zeros(3)
        np.testing.assert_array_equal(hr.strict_hits([0, 1, 2], x, y, (90., 0.), 50.), [False, True, False])


class EndToEnd(unittest.TestCase):
    def test_synthetic_cache(self):
        from pyproj import Transformer
        rng = np.random.default_rng(3)
        crs = "EPSG:32642"
        to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        x0, y0 = to_utm.transform(71.4, 27.1)
        side, step = 256.0, 128.0  # one level, gsd 1 m, 50 % overlap
        gx, gy = np.meshgrid(np.arange(-7000, 7000, step), np.arange(-7000, 7000, step))
        cx, cy = x0 + gx.ravel(), y0 + gy.ravel()
        lon, lat = to_wgs.transform(cx, cy)
        n_t = len(cx)
        tiles = pd.DataFrame(dict(file=[f"t{i}.png" for i in range(n_t)], gsd=1.0, crs=crs,
                                  left=cx - side / 2, right=cx + side / 2, bottom=cy - side / 2, top=cy + side / 2,
                                  center_x=cx, center_y=cy, center_lon=lon, center_lat=lat,
                                  tile_ground_w=side, tile_ground_h=side, product="p"))
        D = 1024
        temb = rng.normal(size=(n_t, D)).astype(np.float32)
        temb /= np.linalg.norm(temb, axis=1, keepdims=True)
        n_q = 12
        rows, qemb = [], np.empty((n_q, D), np.float32)
        for i in range(n_q):
            j = int(rng.integers(n_t))
            while abs(gx.ravel()[j]) > 3000 or abs(gy.ravel()[j]) > 3000:
                j = int(rng.integers(n_t))
            noise = 0.0 if i < 6 else 5.0  # 6 exact queries, 6 nearly random
            q = temb[j] + noise * rng.normal(size=D).astype(np.float32)
            qemb[i] = q / np.linalg.norm(q)
            # UAV 100 m east of tile j's centre, image centre (= footprint centre) exactly on tile j's centre:
            # strict hits need the offset subtracted with the right sign (a wrong sign lands 200 m away)
            glon, glat = to_wgs.transform(cx[j] + 100, cy[j])
            rows.append(dict(filename=f"q{i}.png", lat_sc=glat, lon_sc=glon, lat_gtruth=glat, lon_gtruth=glon,
                             alt=2000.0 - 100 * i, cam_fx=200.0))
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            emb = src / "embeddings/dinov3_l16/cls"
            emb.mkdir(parents=True)
            for name, arr in (("queries", qemb), ("tiles", temb)):
                np.save(emb / f"{name}.npy", arr)
                (emb / f"{name}.json").write_text(json.dumps({"shape": list(arr.shape), "signature": "t"}))
            pd.DataFrame(rows).to_csv(src / "selected_frames.csv", index=False)
            tiles.to_csv(src / "tiles.csv", index=False)
            (src / "levels.json").write_text(json.dumps({"gsd_m": [1.0]}))
            for r in rows:
                qd = src / "queries" / Path(r["filename"]).stem
                qd.mkdir(parents=True)
                qd.joinpath("metadata.json").write_text(json.dumps({
                    "north_up": {"shape": [256, 256], "uav_pixel_xy": [227.5, 127.5], "gsd_m_per_px": 1.0},
                    "north_up_preview": {"gsd_m_per_px": 1.0}}))
            pd.DataFrame({"filename": [f"q{i}.png" for i in range(1, n_q)]}).to_csv(Path(tmp) / "val.csv", index=False)
            out = Path(tmp) / "out"
            argv = ["x", "--source", str(src), "--results", str(out), "--embedding", "cls", "--variant", "raw",
                    "--frames", str(Path(tmp) / "val.csv"), "--device", "cpu", "--max-n", "32", "--seed", "1", "--chance-seeds", "5"]
            with patch.object(sys, "argv", argv), patch.dict(sys.modules, {"ir_eo_tile_retrieval": OLD}):
                hr.main()
            f = pd.read_csv(out / "frames.csv").set_index("filename")
            c = pd.read_csv(out / "candidates.csv")
            self.assertEqual(len(f), n_q - 1)                  # --frames honoured (q0 left out)
            self.assertTrue(f.reachable.all())                 # disc margin keeps the true tile
            self.assertTrue((f.prior_offset_m > 0).all())      # perturbed by default
            exact = [f"q{i}.png" for i in range(1, 6)]
            self.assertTrue(f.reachable_strict.all())
            for rule in ("strict", "loose"):
                self.assertTrue((f.loc[exact, f"rank_raw_{rule}"] == 1).all(), rule)
                self.assertTrue((f.loc[exact, f"rank_nms_{rule}"] == 1).all(), rule)
                # NMS never pushes a hit down: the true tile is picked or suppressed by an earlier pick (loose);
                # strict: a picked strict tile keeps its order among picks
                both = f[f"rank_nms_{rule}"].notna() & f[f"rank_raw_{rule}"].notna()
                if rule == "loose":
                    self.assertTrue((f[f"rank_nms_{rule}"][both] <= f[f"rank_raw_{rule}"][both]).all())
            # chance baseline: a valid probability, and far below the exact queries' recall@1 = 1
            ch = f.filter(like="chance_strict_at_")
            self.assertTrue(((ch >= 0) & (ch <= 1)).all().all())
            self.assertLess(f.loc[exact, "chance_strict_at_1"].max(), 0.2)
            self.assertTrue((ch.diff(axis=1).iloc[:, 1:] >= -1e-9).all().all())  # monotone in K
            self.assertTrue(c.hit_strict.any() and c.hit_loose.any())
            # NMS picks of one query are farther apart than the radius
            for _, g in c.groupby("filename"):
                xy = tiles.loc[g.tile_index, ["center_x", "center_y"]].to_numpy()
                d = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
                self.assertGreater(d[~np.eye(len(xy), dtype=bool)].min(), 0.5 * side)
            self.assertIn("HEADROOM", (out / "summary.txt").read_text())


if __name__ == "__main__":
    unittest.main()
