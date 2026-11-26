"""CFOG / RIFT rerank replay: shift recovery under contrast inversion, CRS mapping, end-to-end synthetic run."""
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "tools/dinov3"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("handcrafted", SCRIPTS / "ref2_handcrafted_rerank_replay.py")
hc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hc)


def world_image(size, seed):
    """Smooth random texture with a few straight 'roads' and blocks: structure both sensors would share."""
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), 6)
    img = (img - img.min()) / (img.max() - img.min())
    for _ in range(12):
        p = rng.integers(0, size, 4)
        cv2.line(img, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), float(rng.random()), int(rng.integers(2, 6)))
    for _ in range(25):
        x, y = rng.integers(0, size - 30, 2)
        cv2.rectangle(img, (int(x), int(y)), (int(x + rng.integers(8, 30)), int(y + rng.integers(8, 30))),
                      float(rng.random()), -1)
    return img


def as_thermal(img, seed):
    """Different sensor: inverted contrast, gamma, noise."""
    rng = np.random.default_rng(seed)
    t = (1.0 - img) ** 1.8 + 0.03 * rng.normal(size=img.shape).astype(np.float32)
    return np.clip(t, 0, 1).astype(np.float32)


class Matching(unittest.TestCase):
    def setUp(self):
        self.world = world_image(600, 1)
        self.tile = self.world[100:356, 120:376]                    # 256 x 256 tile
        self.q = as_thermal(self.world[170:330, 190:390], 2)        # 160 x 200 query inside the tile
        self.shift = (190 - 120, 170 - 100)                         # query top-left in tile px
        self.other = world_image(256, 7)
        self.ones_t = np.ones((256, 256), bool)
        self.ones_q = np.ones(self.q.shape, bool)

    def test_fft_shift_scores_recovers_exact_crop(self):
        rng = np.random.default_rng(0)
        T = rng.random((3, 40, 50)).astype(np.float32)
        Q = T[:, 10:25, 5:30].copy()
        s, ok, dxs, dys = hc.fft_shift_scores(T, np.ones((40, 50), bool), Q, np.ones((15, 25), bool), 0.5)
        i, j = np.unravel_index(np.argmax(s), s.shape)
        self.assertEqual((dxs[j], dys[i]), (5, 10))
        self.assertAlmostEqual(float(s[i, j]), 1.0, places=4)   # NCC of an exact crop
        # partial overlap off the left/top edge is scored, but only above the overlap floor
        self.assertTrue(ok[dys == -3][:, dxs == -5].all())   # 12 x 20 of 15 x 25 = 64 % overlap
        self.assertFalse(ok[dys == -14][:, dxs == -24].any())

    def test_cfog_survives_contrast_inversion(self):
        Qf, qm = hc.cfog_features(self.q, self.ones_q)
        peak, z, s = hc.cfog_match(Qf, qm, *hc.cfog_features(self.tile, self.ones_t))
        self.assertLessEqual(abs(s[0] - self.shift[0]), 1)
        self.assertLessEqual(abs(s[1] - self.shift[1]), 1)
        peak_o, z_o, _ = hc.cfog_match(Qf, qm, *hc.cfog_features(self.other, self.ones_t))
        self.assertGreater(peak, peak_o)
        self.assertGreater(z, z_o)

    def test_rift_survives_contrast_inversion(self):
        pq, dq = hc.rift_features(self.q, self.ones_q)
        pt, dt = hc.rift_features(self.tile, self.ones_t)
        inl, nm, s = hc.rift_match(pq, dq, pt, dt)
        self.assertGreaterEqual(inl, 8)
        self.assertLessEqual(abs(s[0] - self.shift[0]), 2)
        self.assertLessEqual(abs(s[1] - self.shift[1]), 2)
        po, do = hc.rift_features(self.other, self.ones_t)
        self.assertLess(hc.rift_match(pq, dq, po, do)[0], inl)

    def test_masked_border_is_not_structure(self):
        # a query that is half black must not match a tile just because of its footprint edge
        q = self.q.copy()
        v = np.ones(q.shape, bool)
        q[:, :100] = 0
        v[:, :100] = False
        Qf, qm = hc.cfog_features(q, v)
        self.assertTrue((Qf[:, :, :100] == 0).all() and not qm[:, :100].any())
        peak, _, s = hc.cfog_match(Qf, qm, *hc.cfog_features(self.tile, self.ones_t))
        self.assertLessEqual(abs(s[0] - self.shift[0]), 1)

    def test_shift_to_crs(self):
        tile = {"left": 1000.0, "top": 5000.0}
        # query 100 x 60 px at gsd 2 m, top-left at tile px (10, 20): centre px (10 + 49.5, 20 + 29.5)
        x, y = hc.shift_to_crs(tile, 2.0, (10.0, 20.0), (60, 100))
        self.assertAlmostEqual(x, 1000 + (59.5 + 0.5) * 2)
        self.assertAlmostEqual(y, 5000 - (49.5 + 0.5) * 2)

    def test_resample_undoes_square_stretch(self):
        g = np.zeros((256, 256), np.float32)
        g2, v2 = hc.resample_query(g, np.ones_like(g, bool), (400.0, 200.0), 2.0)
        self.assertEqual(g2.shape, (100, 200))


class EndToEnd(unittest.TestCase):
    def test_recall16_compares_same_shortlist_and_counts_empty_query_as_miss(self):
        scores = pd.DataFrame({
            "filename": ["query"] * 128,
            "nms_rank": range(1, 129),
            "contains": [False] * 127 + [True],
            "cfog_peak": [0.] * 127 + [1.],
            "rift_inliers": [0] * 127 + [5],
        })
        report = hc.recall16_report(scores, ["query", "empty"], 128).set_index("method")
        self.assertEqual(report.recall_at_16.to_dict(), {"cls": 0.0, "cfog": 0.5, "rift": 0.5})
        self.assertTrue(report.shortlist_recall.eq(0.5).all())

    def test_synthetic_source(self):
        from pyproj import Transformer
        crs = "EPSG:32642"
        to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        x0, y0 = to_utm.transform(71.4, 27.1)
        x0, y0 = float(round(x0)), float(round(y0))
        size, side, step = 1280, 256, 128
        world = world_image(size, 3)          # 1 m/px, top-left at (x0, y0)
        rng = np.random.default_rng(4)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            (src / "tiles").mkdir(parents=True)
            rows_t = []
            for r in range(0, size - side + 1, step):
                for c in range(0, size - side + 1, step):
                    f = f"t_r{r}_c{c}.png"
                    rgb = np.repeat((world[r:r + side, c:c + side] * 254 + 1).astype(np.uint8)[..., None], 3, 2)
                    cv2.imwrite(str(src / "tiles" / f), rgb)
                    rows_t.append(dict(file=f, gsd=1.0, crs=crs, left=x0 + c, top=y0 - r, right=x0 + c + side,
                                       bottom=y0 - r - side, center_x=x0 + c + side / 2, center_y=y0 - r - side / 2,
                                       tile_ground_w=float(side), tile_ground_h=float(side), tile_px=256,
                                       valid_fraction=1.0))
            tiles = pd.DataFrame(rows_t)
            tiles.to_csv(src / "tiles.csv", index=False)
            frames, cand_rows = [], []
            for qi in range(4):
                # footprint 200 x 160 m centred on (fx, fy) in world px; UAV 30 m east of the footprint centre
                fx, fy = int(rng.integers(300, size - 300)), int(rng.integers(300, size - 300))
                crop = world[fy - 80:fy + 80, fx - 100:fx + 100]
                th = as_thermal(crop, 10 + qi)
                prev = cv2.resize((th * 254 + 1).astype(np.uint8), (256, 256), interpolation=cv2.INTER_LINEAR)
                tri = np.array([[0, 0], [90, 0], [0, 90]], np.int32)  # black corner: outside the footprint
                cv2.fillPoly(prev, [tri], 0)
                name = f"q{qi}.png"
                (src / "queries" / f"q{qi}").mkdir(parents=True)
                cv2.imwrite(str(src / "queries" / f"q{qi}" / "north_up_preview.png"), prev)
                ux, uy = x0 + fx + 30, y0 - fy
                lon, lat = to_wgs.transform(ux, uy)
                (src / "queries" / f"q{qi}" / "metadata.json").write_text(json.dumps({
                    "north_up": {"shape": [160, 200], "uav_pixel_xy": [99.5 + 30, 79.5], "gsd_m_per_px": 1.0},
                    "north_up_preview": {"gsd_m_per_px": math.sqrt(200 / 256 * 160 / 256),
                                         "ground_extent_m": [200.0, 160.0]}}))
                frames.append(dict(filename=name, lat_sc=lat, lon_sc=lon, lat_gtruth=lat, lon_gtruth=lon,
                                   alt=500.0 + 600 * qi, cam_fx=200.0))
                fcx, fcy = x0 + fx, y0 - fy
                d = np.hypot(tiles.center_x - fcx, tiles.center_y - fcy).to_numpy()
                hit = d <= 0.5 * side
                contains = ((tiles.left <= ux) & (ux <= tiles.right) & (tiles.bottom <= uy) & (uy <= tiles.top)).to_numpy()
                pool = list(rng.permutation(np.flatnonzero(~hit))[:14]) + list(np.flatnonzero(hit)[:1])
                pool = [int(i) for i in rng.permutation(pool)]
                for k, j in enumerate(pool, 1):
                    cand_rows.append(dict(filename=name, cover_gsd=1.0, nms_rank=k, tile_index=j,
                                          file=tiles.file.iat[j], cosine=1.0 - 0.01 * k,
                                          contains=bool(contains[j]), hit_loose=bool(contains[j] or hit[j]),
                                          hit_strict=bool(hit[j])))
            pd.DataFrame(frames).to_csv(src / "selected_frames.csv", index=False)
            head = Path(tmp) / "head"
            head.mkdir()
            pd.DataFrame(cand_rows).to_csv(head / "candidates.csv", index=False)
            out = Path(tmp) / "out"
            argv = ["x", "--source", str(src), "--headroom", str(head), "--results", str(out), "--max-n", "16",
                    "--workers", "1"]
            with patch.object(sys, "argv", argv):
                hc.main()
            P = pd.read_csv(out / "reranked_candidates.csv")
            top = P.sort_values(["cfog_peak", "nms_rank"], ascending=[False, True]).groupby("filename").head(1)
            self.assertTrue(top.hit_strict.all())                     # CFOG: true tile first for every query
            best = P[P.hit_strict]
            self.assertTrue((best.cfog_err_m <= 3).all(), best.cfog_err_m.tolist())   # within ~2 px at 1 m/px
            # RIFT is weaker on these small, noisy, resampled images (few repeatable corners): the true tile must
            # be in its top 3 (ties keep the CLS order), and where RIFT ranks it first the shift must be right
            P["rank_r"] = P.sort_values(["filename", "rift_inliers", "nms_rank"], ascending=[True, False, True]) \
                .groupby("filename").cumcount() + 1
            self.assertTrue((P[P.hit_strict].groupby("filename").rank_r.min() <= 3).all())
            wins = P[P.hit_strict & (P.rank_r == 1)]
            self.assertGreaterEqual(len(wins), 2)
            self.assertTrue((wins.rift_err_m <= 4).all(), wins.rift_err_m.tolist())
            text = (out / "summary.txt").read_text()
            self.assertIn("PRIMARY K=16 strict: CLS", text)
            self.assertIn("RIFT inliers", text)


if __name__ == "__main__":
    unittest.main()
