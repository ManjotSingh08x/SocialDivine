"""Patch-token rerank replay: vote geometry, chance formula and an end-to-end run on a synthetic world.

The synthetic world gives every 16 m ground cell a fixed random patch feature; a tile's / query's patch tokens are
the features of the cells under its patches. CLS tokens are only weakly informative, so the CLS order is poor and
the patch vote must recover the true tile and its offset.
"""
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
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "tools/dinov3"
sys.path.insert(0, str(SCRIPTS))


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hr = load("headroom", "ref2_rerank_headroom.py")
rp = load("replay", "ref2_patch_rerank_replay.py")


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(a))


OLD = SimpleNamespace(haversine_m=haversine_m, choose_level=lambda levels, g, rule: int(np.searchsorted(levels, g)))


class Units(unittest.TestCase):
    def test_patch_offsets_orientation(self):
        e, n = rp.patch_offsets(256., 128.)
        self.assertAlmostEqual(e[0], -120.)   # row 0, col 0: west ...
        self.assertAlmostEqual(n[0], 60.)     # ... and north edge
        self.assertAlmostEqual(e[15], 120.)
        self.assertAlmostEqual(n[255], -60.)

    def test_chance_formula(self):
        self.assertAlmostEqual(rp.chance_at(10, 1, 3), 0.3)
        self.assertAlmostEqual(rp.chance_at(10, 2, 1), 0.2)
        self.assertAlmostEqual(rp.chance_at(10, 2, 2), 1 - (8 * 7) / (10 * 9))
        self.assertEqual(rp.chance_at(10, 0, 5), 0.0)
        self.assertEqual(rp.chance_at(4, 2, 3), 1.0)

    def test_mcnemar_exact(self):
        self.assertEqual(rp.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(rp.mcnemar_exact(4, 0), 0.125)           # 2 * 0.5**4
        self.assertAlmostEqual(rp.mcnemar_exact(10, 2), 2 * 79 / 4096)  # 2 * (1 + 12 + 66) / 2**12
        self.assertEqual(rp.mcnemar_exact(3, 3), 1.0)
        self.assertAlmostEqual(rp.mcnemar_exact(2, 10), rp.mcnemar_exact(10, 2))

    def test_paired_counts(self):
        # q0: vote finds the hit at 1, CLS at 3; q1: CLS at 1, vote at 3; q2: neither
        mk = lambda hits, votes: pd.DataFrame(dict(nms_rank=[1, 2, 3], vote=votes, hit_strict=hits))
        groups = [mk([0, 0, 1], [0., 0., 9.]), mk([1, 0, 0], [0., 9., 8.]), mk([0, 0, 0], [3., 2., 1.])]
        line = rp.paired_lines(groups, "strict", "vote", (1, 3))
        self.assertEqual(line, "@1 +1/-1 p=1  @3 +0/-0 p=1")

    def test_vote_recovers_a_shift(self):
        rng = np.random.default_rng(0)
        d = 8
        world = {}
        feat = lambda c: world.setdefault(c, rng.normal(size=d))
        def tokens(ce, cn):
            e, n = rp.patch_offsets(256., 256.)
            return np.stack([feat((int(np.floor((ce + x) / 16)), int(np.floor((cn + y) / 16)))) for x, y in zip(e, n)])
        q = torch.nn.functional.normalize(torch.tensor(tokens(64., -32.), dtype=torch.float32), dim=-1)
        t = torch.nn.functional.normalize(torch.tensor(np.stack([tokens(0., 0.), tokens(5000., 0.)]),
                                                       dtype=torch.float32), dim=-1)
        e, n = rp.patch_offsets(256., 256.)
        f = lambda x: torch.tensor(x, dtype=torch.float32)
        mnn, vote, off = rp.match_scores(q, t, torch.ones(256, dtype=torch.bool), torch.ones(2, 256, dtype=torch.bool),
                                         f(e), f(n), f(np.stack([e, e])), f(np.stack([n, n])), 16., 0.0, torch)
        self.assertGreater(vote[0], 3 * vote[1])
        np.testing.assert_allclose(off[0].numpy(), [64., -32.], atol=1e-4)  # query centre relative to tile centre


class EndToEnd(unittest.TestCase):
    def test_synthetic_world(self):
        from pyproj import Transformer
        rng = np.random.default_rng(5)
        crs, d = "EPSG:32642", 16
        to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        x0, y0 = to_utm.transform(71.4, 27.1)
        x0, y0 = math.floor(x0 / 16) * 16, math.floor(y0 / 16) * 16
        side, step = 256.0, 128.0
        gx, gy = np.meshgrid(np.arange(-2048, 2048 + 1, step), np.arange(-2048, 2048 + 1, step))
        gx, gy = gx.ravel(), gy.ravel()
        cx, cy = x0 + gx, y0 + gy
        lon, lat = to_wgs.transform(cx, cy)
        n_t = len(cx)
        world = {}
        feat = lambda c: world.setdefault(c, rng.normal(size=d))
        pe, pn = rp.patch_offsets(side, side)

        def patch_vec(ce, cn):
            v = np.stack([feat((int(np.floor((ce + x - x0) / 16)), int(np.floor((cn + y - y0) / 16))))
                          for x, y in zip(pe, pn)]).ravel()
            return (v / np.linalg.norm(v)).astype(np.float32)

        tiles = pd.DataFrame(dict(file=[f"t{i}.png" for i in range(n_t)], gsd=1.0, crs=crs, valid_fraction=1.0,
                                  left=cx - side / 2, right=cx + side / 2, bottom=cy - side / 2, top=cy + side / 2,
                                  center_x=cx, center_y=cy, center_lon=lon, center_lat=lat,
                                  tile_ground_w=side, tile_ground_h=side, product="p"))
        t_patch = np.stack([patch_vec(a, b) for a, b in zip(cx, cy)])
        t_cls = rng.normal(size=(n_t, 1024)).astype(np.float32)
        t_cls /= np.linalg.norm(t_cls, axis=1, keepdims=True)
        n_q, rows, q_patch, q_cls, shifts = 8, [], [], [], []
        for i in range(n_q):
            j = int(rng.integers(n_t))
            while abs(gx[j]) > 1000 or abs(gy[j]) > 1000:
                j = int(rng.integers(n_t))
            sh = np.array([(i % 3) * 32.0, -(i % 2) * 48.0])  # footprint centre offset from tile j, 16 m aligned
            fce, fcn = cx[j] + sh[0], cy[j] + sh[1]
            shifts.append(sh)
            q_patch.append(patch_vec(fce, fcn))
            c = t_cls[j] + 1.5 * rng.normal(size=1024).astype(np.float32)  # weak CLS signal
            q_cls.append(c / np.linalg.norm(c))
            ulon, ulat = to_wgs.transform(fce + 100, fcn)  # UAV 100 m east of the footprint centre
            rows.append(dict(filename=f"q{i}.png", lat_sc=ulat, lon_sc=ulon, lat_gtruth=ulat, lon_gtruth=ulon,
                             alt=500.0, cam_fx=200.0))
        with tempfile.TemporaryDirectory() as tmp, patch.object(rp.base, "DIM", 256 * d):
            src = Path(tmp) / "src"
            for sub, q, t in (("embeddings/dinov3_l16/cls", np.stack(q_cls), t_cls),
                              ("embeddings/dinov3_l16", np.stack(q_patch), t_patch)):
                (src / sub).mkdir(parents=True, exist_ok=True)
                for name, arr in (("queries", q), ("tiles", t)):
                    np.save(src / sub / f"{name}.npy", arr)
                    (src / sub / f"{name}.json").write_text(json.dumps({"shape": list(arr.shape), "signature": "t"}))
            pd.DataFrame(rows).to_csv(src / "selected_frames.csv", index=False)
            tiles.to_csv(src / "tiles.csv", index=False)
            (src / "levels.json").write_text(json.dumps({"gsd_m": [1.0]}))
            for r in rows:
                qd = src / "queries" / Path(r["filename"]).stem
                qd.mkdir(parents=True)
                qd.joinpath("metadata.json").write_text(json.dumps({
                    "north_up": {"shape": [256, 256], "uav_pixel_xy": [227.5, 127.5], "gsd_m_per_px": 1.0},
                    "north_up_preview": {"gsd_m_per_px": 1.0, "ground_extent_m": [256.0, 256.0]}}))
            hdir, rdir = Path(tmp) / "head", Path(tmp) / "rep"
            argv = ["x", "--source", str(src), "--results", str(hdir), "--embedding", "cls", "--variant", "raw",
                    "--device", "cpu", "--max-n", "64", "--radius-m", "1000", "--perturb-max-m", "1000",
                    "--margin-m", "0", "--chance-seeds", "3"]
            with patch.object(sys, "argv", argv), patch.dict(sys.modules, {"ir_eo_tile_retrieval": OLD}):
                hr.main()
            argv = ["x", "--source", str(src), "--headroom", str(hdir), "--results", str(rdir),
                    "--max-n", "64", "--device", "cpu"]
            with patch.object(sys, "argv", argv):
                rp.main()
            P = pd.read_csv(rdir / "reranked_candidates.csv")
            top = P.sort_values("vote", ascending=False).groupby("filename").head(1).set_index("filename")
            in_pool = P.groupby("filename").hit_strict.any()
            self.assertGreaterEqual(int(in_pool.sum()), 3)  # enough queries with the truth in the pool
            for f in in_pool[in_pool].index:
                self.assertTrue(top.at[f, "hit_strict"], f)                # vote puts a true tile first
                self.assertLessEqual(top.at[f, "refined_err_m"], 16.0, f)  # and localises it to one patch
            cos1 = P[P.nms_rank == 1].set_index("filename").hit_strict
            self.assertGreaterEqual(int(top.hit_strict.sum()), int(cos1.sum()))
            text = (rdir / "summary.txt").read_text()
            self.assertIn("vote peak", text)
            self.assertIn("AT THE SERVE BUDGET", text)
            self.assertIn("paired vs CLS: vote", text)
            self.assertIn("exact McNemar p =", text)


if __name__ == "__main__":
    unittest.main()
