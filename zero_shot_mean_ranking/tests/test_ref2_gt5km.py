"""Check explicit GT-centred masking, candidate counts and cached input loading."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd


SCRIPTS = Path(__file__).resolve().parents[1] / "tools/dinov3"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("gt5km", SCRIPTS / "ref2_gt5km_retrieval.py")
gt5km = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gt5km)


class Gt5kmTest(unittest.TestCase):
    def test_gt_geometry_supports_older_signature_without_changing_source_rows(self):
        rows = pd.DataFrame([dict(filename="q", lat_sc=10., lon_sc=20., lat_gtruth=30., lon_gtruth=40.)])
        def older_geometry(actual_rows, metas, tiles, levels, radius_km, old):
            self.assertEqual(actual_rows.lat_sc.tolist(), [30.])
            self.assertEqual(actual_rows.lon_sc.tolist(), [40.])
            self.assertEqual(radius_km, 5.)
            return [{"filename": "q", "cand": np.array([True]), "contains": np.array([True])}]
        with patch.object(gt5km.base, "geometry", side_effect=older_geometry):
            frames = gt5km.gt_geometry(rows, [{"north_up_preview": {"gsd_m_per_px": 1.}}],
                                       pd.DataFrame({"gsd": [1.]}), [1.], None)
        self.assertEqual(rows.lat_sc.tolist(), [10.])
        self.assertEqual(rows.lon_sc.tolist(), [20.])
        self.assertEqual(frames[0]["search_center"], "gt")
        self.assertEqual(frames[0]["search_lat"], 30.)

    def test_geometry_never_checks_a_query_against_other_gsd_levels(self):
        rows = pd.DataFrame({"filename": ["q1", "q2"], "lat_gtruth": [0., 0.], "lon_gtruth": [0., 0.]})
        metas = [{"north_up_preview": {"gsd_m_per_px": g}} for g in (1.1, 2.1)]
        tiles = pd.DataFrame({"gsd": [1., 1., 2., 2., 3., 3.]})
        calls = []
        def geometry(local_rows, local_meta, local_tiles, levels, radius, old):
            calls.append((local_rows.filename.tolist(), local_tiles.gsd.tolist(), levels))
            return [{"filename": f, "cand": np.array([True, False]), "contains": np.array([True, False])}
                    for f in local_rows.filename]
        with patch.object(gt5km.base, "geometry", side_effect=geometry):
            frames = gt5km.gt_geometry(rows, metas, tiles, [1., 2., 3.], None)
        self.assertEqual(calls, [(["q1"], [2., 2.], [2.]), (["q2"], [3., 3.], [3.])])
        np.testing.assert_array_equal(np.flatnonzero(frames[0]["cand"]), [2])
        np.testing.assert_array_equal(np.flatnonzero(frames[1]["cand"]), [4])
        with self.assertRaises(ValueError):
            gt5km.gt_geometry(rows, metas, tiles, [1.], None)

    def test_gt_mask_is_independent_of_supplied_prior(self):
        # Identity geographic transform keeps this unit test independent of GDAL/PROJ binaries.
        transform = SimpleNamespace(from_crs=lambda *a, **k: SimpleNamespace(transform=lambda x, y: (x, y)))
        rows = pd.DataFrame([dict(filename="q", alt=500, cam_fx=200, lat_gtruth=0., lon_gtruth=0.,
                                  lat_sc=0., lon_sc=.1)])
        tiles = pd.DataFrame(dict(crs=["EPSG:4326"] * 3, center_lat=[0.] * 3, center_lon=[0., .01, .1],
                                  left=[-.001, .009, .099], right=[.001, .011, .101],
                                  bottom=[-.001] * 3, top=[.001] * 3))
        meta = [{"north_up": {"shape": [256, 256], "uav_pixel_xy": [127.5, 127.5], "gsd_m_per_px": 1.},
                 "north_up_preview": {"gsd_m_per_px": 1.}}]
        old = SimpleNamespace(choose_level=lambda *a: 0, haversine_m=gt5km.base.center_distance_m)
        with patch.dict(sys.modules, {"pyproj": SimpleNamespace(Transformer=transform)}):
            gt = gt5km.base.geometry(rows, meta, tiles, [1.], 5., old, search_center="gt")[0]
            prior = gt5km.base.geometry(rows, meta, tiles, [1.], 5., old)[0]
        np.testing.assert_array_equal(gt["cand"], [True, True, False])
        np.testing.assert_array_equal(prior["cand"], [False, False, True])
        self.assertEqual(gt["search_lon"], 0)
        self.assertEqual(gt["search_radius_km"], 5)
        self.assertTrue(gt["contains"][0])

    def test_candidate_report_has_exactly_one_selected_gsd_row_per_query(self):
        tiles = pd.DataFrame({"gsd": [1., 1., 1., 2., 2., 3.]})
        frames = []
        for i, (cover, mask, truth) in enumerate([
            (1., [1, 1, 0, 1, 0, 1], [1, 0, 0, 1, 0, 1]),
            (2., [1, 0, 1, 0, 1, 0], [0, 0, 1, 0, 1, 0])]):
            frames.append(dict(filename=f"q{i}", alt=500, search_lat=0, search_lon=0,
                               cover_gsd=cover, cand=np.array(mask, dtype=bool),
                               contains=np.array(truth, dtype=bool)))
        with tempfile.TemporaryDirectory() as tmp:
            summary = gt5km.candidate_reports(tiles, frames, [1., 2., 3.], Path(tmp))
            np.testing.assert_allclose(summary.mean_candidates_within_5km, [2., 1., np.nan], equal_nan=True)
            self.assertEqual(summary.n_queries_assigned.tolist(), [1, 1, 0])
            self.assertEqual(summary.total_eligible_query_tile_pairs.tolist(), [2, 1, 0])
            self.assertEqual(summary.unique_tiles_checked.tolist(), [2, 1, 0])
            per_query = pd.read_csv(Path(tmp) / "candidate_counts_per_query.csv")
            self.assertEqual(len(per_query), 2)
            self.assertFalse(per_query.filename.duplicated().any())
            self.assertEqual(per_query.selected_gsd.tolist(), [1., 2.])
            self.assertEqual(per_query.n_candidates_checked.sum(), 3)
            self.assertEqual(per_query.n_candidates_within_5km.sum(), 3)

    def test_completed_pair_loading_and_missing_stamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "embeddings/dinov3_l16/cls"
            folder.mkdir(parents=True)
            for name, count in (("queries", 2), ("tiles", 3)):
                path = folder / f"{name}.npy"
                np.save(path, np.ones((count, 1024), dtype=np.float32))
                path.with_suffix(".json").write_text(json.dumps({"shape": [count, 1024], "signature": "test"}))
            q, t = gt5km.load_pair(root, "cls", 2, 3)
            self.assertEqual(q.shape, (2, 1024))
            del q, t
            (folder / "tiles.json").unlink()
            with self.assertRaises(FileNotFoundError):
                gt5km.load_pair(root, "cls", 2, 3)

    def test_three_cached_experiments_produce_comparison_with_identical_candidates(self):
        rng = np.random.default_rng(9)
        with tempfile.TemporaryDirectory() as tmp, patch.object(gt5km.base, "DIM", 4):
            root = Path(tmp)
            output = root / "gt5km"
            output.mkdir()
            emb = root / "embeddings/dinov3_l16"
            (emb / "cls").mkdir(parents=True)
            for folder, dim in ((emb, 4), (emb / "cls", 1024)):
                for name in ("queries", "tiles"):
                    values = rng.normal(size=(3, dim)).astype(np.float32)
                    values /= np.linalg.norm(values, axis=1, keepdims=True)
                    path = folder / f"{name}.npy"
                    np.save(path, values)
                    path.with_suffix(".json").write_text(json.dumps({"shape": [3, dim], "signature": name}))
            tiles = pd.DataFrame(dict(gsd=[1., 1., 2.], file=["a", "b", "c"], product=["p"] * 3,
                                      center_lat=[0.] * 3, center_lon=[0., .01, .1]))
            frames = [dict(filename=f"q{i}", alt=500, cand=np.array([True, True, False]),
                           contains=np.array([True, False, False]), cover_gsd=1., preview_gsd=1.,
                           search_center="gt", search_lat=0., search_lon=0., search_radius_km=5.,
                           gt_lat=0., gt_lon=0., east_off_m=0., north_off_m=0., sigma_m=10.) for i in range(3)]
            frames[2].update(cover_gsd=2., preview_gsd=1.5, cand=np.array([False, False, True]),
                             contains=np.array([False, False, True]))
            old = SimpleNamespace(M_PER_DEG_LAT=111320, haversine_m=gt5km.base.center_distance_m,
                                  points=lambda *a: 0,
                                  summarise=lambda records: {"n_frames": len(records),
                                      "median_rank": float(np.median([r["rank"] for r in records]))})
            args = SimpleNamespace(device="cpu", tile_chunk=2, query_chunk=3)
            with patch.object(gt5km.base, "cosine_scores", wraps=gt5km.base.cosine_scores) as scorer:
                gt5km.run_experiments(root, output, tiles, frames, [1., 2.], args, old)
                self.assertEqual(scorer.call_count, 6)
                for call in scorer.call_args_list:
                    ids = call.kwargs["query_indices"]
                    np.testing.assert_array_equal(call.args[2], [0, 1] if ids == [0, 1] else [2])
                    self.assertIn(ids, ([0, 1], [2]))
                del call  # the loop variable also retains the final call's source memmaps
                scorer.reset_mock()  # release source memmaps held by recorded arguments on Windows
            comparison = pd.read_csv(output / "comparison.csv")
            self.assertEqual(comparison.experiment.tolist(), ["cls_raw", "cls_centred", "patch_concat"])
            self.assertTrue(comparison.all_experiments_complete.all())
            self.assertEqual(comparison.search_radius_km.tolist(), [5.] * 3)
            for sub in ("", "cls", "cls_centred"):
                per_frame = pd.read_csv(output / sub / "per_frame_dinov3_l16.csv")
                self.assertEqual(per_frame.n_candidates.tolist(), [2, 2, 1])
                self.assertEqual(per_frame.selected_gsd.tolist(), [1., 1., 2.])
                self.assertEqual(per_frame.search_center.unique().tolist(), ["gt"])
            self.assertFalse((root / "summary.csv").exists())
            audit = pd.read_csv(output / "assignment_audit.csv")
            self.assertEqual(len(audit), 3)
            self.assertTrue(audit.filter(like="n_results_").eq(1).all().all())
            by_gsd = pd.read_csv(output / "results_by_gsd.csv")
            self.assertEqual(by_gsd.groupby("experiment").n_frames.sum().tolist(), [3, 3, 3])


if __name__ == "__main__":
    unittest.main()
