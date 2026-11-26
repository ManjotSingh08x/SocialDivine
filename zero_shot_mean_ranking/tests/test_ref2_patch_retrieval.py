"""CPU checks that do not need rasterio, model weights, or the real maps."""
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import torch


SCRIPT = Path(__file__).resolve().parents[1] / "tools/dinov3/ref2_patch_retrieval.py"
spec = importlib.util.spec_from_file_location("ref2_patch", SCRIPT)
retrieval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(retrieval)


class Ref2PatchTest(unittest.TestCase):
    def test_selection_uses_highest_altitudes_with_stable_ties(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = pd.DataFrame({"filename": ["a", "b", "c", "d"], "alt": [100, 900, 900, 600]})
            rows.to_csv(root / "metadata.csv", index=False)
            for name in rows.filename:
                (root / name).touch()
            selected = retrieval.select_frames(root / "metadata.csv", root, 3)
            self.assertEqual(selected.filename.tolist(), ["b", "c", "d"])
            with self.assertRaises(ValueError):
                retrieval.select_frames(root / "metadata.csv", root, 451)
            (root / "b").unlink()
            with self.assertRaises(FileNotFoundError):
                retrieval.select_frames(root / "metadata.csv", root, 3)

    def test_patch_descriptor_excludes_special_tokens_and_preserves_order(self):
        tokens = torch.zeros(1, 261, 1024)
        tokens[:, :5] = 10000  # CLS + 4 registers must have no effect
        tokens[0, 5, 0] = 3
        tokens[0, 6, 1] = 4
        flat = retrieval.normalized_patch_concat(tokens, 4)
        self.assertEqual(tuple(flat.shape), (1, 262144))
        self.assertAlmostEqual(float(flat[0, 0]), 0.6, places=6)
        self.assertAlmostEqual(float(flat[0, 1025]), 0.8, places=6)
        self.assertAlmostEqual(float(flat.norm()), 1.0, places=6)
        changed = tokens.clone()
        changed[:, :5] = -5000
        torch.testing.assert_close(flat, retrieval.normalized_patch_concat(changed, 4))
        swapped = tokens.clone()
        swapped[:, 5], swapped[:, 6] = tokens[:, 6], tokens[:, 5]
        self.assertEqual(float((flat * retrieval.normalized_patch_concat(swapped, 4)).sum()), 0)
        with self.assertRaises(ValueError):
            retrieval.normalized_patch_concat(tokens[:, :-1], 4)

    def test_chunked_cosine_matches_dense_cosine_with_reordered_tiles(self):
        rng = np.random.default_rng(42)
        q, t = rng.normal(size=(5, 17)), rng.normal(size=(7, 17))
        q = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)
        t = (t / np.linalg.norm(t, axis=1, keepdims=True)).astype(np.float32)
        indices = np.array([6, 1, 4, 0, 5])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiles.npy"
            np.save(path, t)
            backed = np.load(path, mmap_mode="r")
            scores = retrieval.cosine_scores(q, backed, indices, "cpu", tile_chunk=2, query_chunk=3)
            del backed  # release the Windows file mapping before temporary-directory cleanup
        np.testing.assert_allclose(scores, q @ t[indices].T, atol=1e-6)

    def test_cls_uses_only_first_token_and_separate_cache(self):
        from PIL import Image
        tokens = torch.zeros(1, 261, 1024)
        tokens[:, 1:] = 9999
        tokens[0, 0, 0] = 3
        tokens[0, 0, 1] = 4
        cls = retrieval.normalized_cls(tokens)
        self.assertEqual(tuple(cls.shape), (1, 1024))
        np.testing.assert_allclose(cls[0, :2].numpy(), [0.6, 0.8], atol=1e-6)
        changed = tokens.clone()
        changed[:, 1:] = -9999
        torch.testing.assert_close(cls, retrieval.normalized_cls(changed))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(output=root, embedding="cls")
            cache = retrieval.embedding_dir(args) / "queries.npy"
            self.assertEqual(cache, root / "embeddings/dinov3_l16/cls/queries.npy")
            path = root / "input.png"
            Image.new("RGB", (8, 8)).save(path)
            model = SimpleNamespace(config=SimpleNamespace(num_register_tokens=4))
            class Model:
                config = model.config
                def __call__(self, pixel_values):
                    return SimpleNamespace(last_hidden_state=tokens)
            def processor(**kwargs):
                return {"pixel_values": torch.zeros(1, 3, 256, 256)}
            array = retrieval.embed([path], cache, Model(), processor, "cpu", torch.float32,
                                    1, "model", embedding="cls")
            self.assertEqual(array.shape, (1, 1024))
            np.testing.assert_allclose(array, cls.numpy())
            del array

    def test_centred_cosine_matches_dense_opposite_fold_and_level_mean(self):
        rng = np.random.default_rng(11)
        q = rng.normal(size=(4, 3)).astype(np.float32)
        t = rng.normal(size=(5, 3)).astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        offsets = retrieval.query_centres(q)
        np.testing.assert_allclose(offsets[[0, 2]], np.tile(q[[1, 3]].mean(0), (2, 1)), atol=1e-7)
        changed = q.copy()
        changed[0] *= 2
        np.testing.assert_allclose(retrieval.query_centres(changed)[0], offsets[0])
        with self.assertRaises(ValueError):
            retrieval.query_centres(q[:1])
        level_indices = np.array([0, 1, 3])
        mean = retrieval.reference_centre(t, level_indices, chunk=2)
        np.testing.assert_allclose(mean, t[level_indices].mean(0), atol=1e-7)
        query_ids, tile_ids = np.array([2, 1]), np.array([3, 1])
        scores = retrieval.cosine_scores(q, t, tile_ids, "cpu", tile_chunk=1, query_chunk=1,
                                         query_indices=query_ids, query_offsets=offsets, tile_offset=mean)
        qc = q[query_ids] - offsets[query_ids]
        tc = t[tile_ids] - mean
        expected = (qc / np.linalg.norm(qc, axis=1, keepdims=True)) @ (tc / np.linalg.norm(tc, axis=1, keepdims=True)).T
        np.testing.assert_allclose(scores, expected, atol=1e-6)

    def test_embedding_cache_requires_complete_matching_signature(self):
        from PIL import Image

        class Model:
            config = SimpleNamespace(num_register_tokens=4)
            calls = 0

            def __call__(self, pixel_values):
                self.calls += 1
                tokens = torch.ones(len(pixel_values), 261, 1024)
                tokens[:, :5] = 10000
                return SimpleNamespace(last_hidden_state=tokens)

        def processor(images, **kwargs):
            return {"pixel_values": torch.zeros(len(images), 3, 256, 256)}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / "one.png", root / "two.png"]
            for p in paths:
                Image.new("RGB", (8, 8)).save(p)
            model = Model()
            cache = root / "features.npy"
            def run(signature):
                return retrieval.embed(paths, cache, model, processor, "cpu", torch.float32, 1, signature)
            first = run("model_a")
            np.testing.assert_allclose(np.linalg.norm(first, axis=1), 1, atol=1e-5)
            del first
            cached = run("model_a")
            self.assertEqual(model.calls, 2)
            del cached
            changed = run("model_b")
            self.assertEqual(model.calls, 4)
            del changed
            cache.with_suffix(".json").unlink()  # interrupted write must not be reused
            recovered = run("model_b")
            self.assertEqual(model.calls, 6)
            del recovered

    def test_ranking_multiple_truth_tiles_prior_mask_and_global_indices(self):
        tiles = pd.DataFrame({"file": ["a", "b", "c"], "product": ["p1", "p2", "p2"],
                              "center_lat": [27., 27., 27.], "center_lon": [71., 71., 71.]},
                             index=[1, 3, 4])
        frame = dict(filename="test", alt=500, cand=np.array([False, True, False, True, False]),
                     contains=np.array([False, True, False, True, True]), north_off_m=0,
                     east_off_m=0, gt_lat=27, gt_lon=71, sigma_m=10)
        old = SimpleNamespace(M_PER_DEG_LAT=111320, haversine_m=lambda *a: 0, points=lambda *a: 10)
        result = retrieval.evaluate_scores(np.array([[0.3, 0.7, 0.99]]), tiles, [frame], old)[0]
        self.assertEqual(result["rank"], 1)
        self.assertEqual(result["n_candidates"], 2)
        self.assertEqual(result["n_true_tiles"], 2)
        self.assertEqual(result["top_tile"], "b")
        self.assertEqual(result["chance_rank"], 1)
        frame["cand"][:] = False
        empty = retrieval.evaluate_scores(np.ones((1, 3)), tiles, [frame], old)[0]
        self.assertTrue(np.isnan(empty["rank"]))
        self.assertEqual(empty["points"], 0)

    def test_tile_centre_distance_is_unshifted_and_in_metres(self):
        tiles = pd.DataFrame({"file": ["a"], "product": ["p"], "center_lat": [0.], "center_lon": [1.]})
        frame = dict(filename="query", alt=500, cand=np.array([True]), contains=np.array([False]),
                     north_off_m=0, east_off_m=-111320, gt_lat=0, gt_lon=0, sigma_m=10)
        old = SimpleNamespace(M_PER_DEG_LAT=111320, haversine_m=retrieval.center_distance_m,
                              points=lambda *a: 0)
        result = retrieval.evaluate_scores(np.ones((1, 1)), tiles, [frame], old)[0]
        self.assertAlmostEqual(result["error_m"], 0)
        self.assertAlmostEqual(result["tile_center_distance_m"], 111195.08, places=2)
        frame["cand"][:] = False
        empty = retrieval.evaluate_scores(np.ones((1, 1)), tiles, [frame], old)[0]
        self.assertTrue(np.isnan(empty["tile_center_distance_m"]))
        stats = retrieval.distance_stats([result, empty])
        self.assertEqual(stats["n_selected_tiles"], 1)
        self.assertEqual(stats["mean_tile_center_distance_m"], result["tile_center_distance_m"])

    def test_saved_distances_update_all_variants_without_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame({"file": ["a", "b"], "center_lat": [0., 0.],
                          "center_lon": [0., 1.]}).to_csv(root / "tiles.csv", index=False)
            pd.DataFrame({"filename": ["q1", "q2"], "lat_gtruth": [0., 0.],
                          "lon_gtruth": [0., 0.]}).to_csv(root / "selected_frames.csv", index=False)
            for sub in ("", "cls", "cls_centred"):
                folder = root / sub
                folder.mkdir(exist_ok=True)
                pd.DataFrame({"filename": ["q1", "q2"], "top_tile": ["a", "b"],
                              "level": ["auto_cover"] * 2, "selected_gsd": [1., 2.],
                              "rank": [1, np.nan]}).to_csv(folder / "per_frame_dinov3_l16.csv", index=False)
                pd.DataFrame({"level": ["auto_cover", "gsd_1"], "median_rank": [1., 1.]}) \
                    .to_csv(folder / "summary.csv", index=False)
            retrieval.update_saved_distances(root)
            for sub in ("", "cls", "cls_centred"):
                summary = pd.read_csv(root / sub / "summary.csv")
                self.assertAlmostEqual(summary.iloc[0].mean_tile_center_distance_m, 111195.08 / 2, places=2)
                self.assertEqual(summary.iloc[0].n_selected_tiles, 2)
                self.assertEqual(summary.iloc[1].mean_tile_center_distance_m, 0)
                self.assertEqual(summary.iloc[0].median_rank, 1)

    def test_cover_only_groups_candidates_and_writes_incremental_summary(self):
        tiles = pd.DataFrame({"gsd": [1., 1., 2., 2., 3.], "file": list("abcde"),
                              "product": ["p"] * 5, "center_lat": [27.] * 5,
                              "center_lon": [71.] * 5})
        frames = []
        for i, (level, mask) in enumerate([(1., [1, 0, 0, 0, 0]),
                                           (2., [0, 0, 0, 1, 0]),
                                           (2., [0, 0, 0, 0, 0])]):
            frames.append(dict(filename=str(i), alt=500, cand=np.array(mask, dtype=bool),
                               contains=np.array(mask, dtype=bool), cover_gsd=level,
                               preview_gsd=level - 0.1, north_off_m=0, east_off_m=0,
                               gt_lat=27, gt_lon=71, sigma_m=10))
        def summarise(records):
            ranks = [r["rank"] for r in records if np.isfinite(r["rank"])]
            return {"median_rank": float(np.median(ranks)), "n_frames": len(records)}
        old = SimpleNamespace(M_PER_DEG_LAT=111320, haversine_m=lambda *a: 0,
                              points=lambda *a: 10, summarise=summarise)
        q = np.array([[1, 0], [0, 1], [1, 0]], dtype=np.float32)
        t = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [1, 0]], dtype=np.float32)
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(output=Path(tmp), device="cpu", tile_chunk=1, query_chunk=1)
            checkpoints = []
            real_save = retrieval.save_cover_results
            def save(*a):
                result = real_save(*a)
                checkpoints.append(pd.read_csv(Path(tmp) / "summary.csv"))
                return result
            with patch.object(retrieval, "cosine_scores", wraps=retrieval.cosine_scores) as score, \
                    patch.object(retrieval, "save_cover_results", side_effect=save):
                retrieval.run_cover_scoring(q, t, tiles, frames, [1., 2., 3.], args, old)
                self.assertEqual(score.call_count, 2)  # unused GSD 3 is never scored
                self.assertEqual(score.call_args_list[0].kwargs["query_indices"], [0])
                self.assertEqual(score.call_args_list[1].kwargs["query_indices"], [1, 2])
                np.testing.assert_array_equal(score.call_args_list[0].args[2], [0])
                np.testing.assert_array_equal(score.call_args_list[1].args[2], [3])
            self.assertEqual(checkpoints[0].iloc[-1].n_completed, 1)
            self.assertFalse(checkpoints[0].iloc[-1].complete)
            self.assertTrue(checkpoints[-1].iloc[-1].complete)
            rows = pd.read_csv(Path(tmp) / "per_frame_dinov3_l16.csv")
            self.assertEqual(rows.selected_gsd.tolist(), [1., 2., 2.])
            self.assertEqual(rows.n_candidates.tolist(), [1, 1, 0])
            self.assertEqual(rows.level.unique().tolist(), ["auto_cover"])
            self.assertEqual(checkpoints[-1].iloc[-1].median_rank, 1)
            args.embedding = "cls"
            retrieval.run_cover_scoring(q, t, tiles, frames, [1., 2., 3.], args, old)
            cls_summary = pd.read_csv(Path(tmp) / "cls/summary.csv")
            self.assertEqual(cls_summary.embedding.unique().tolist(), ["cls"])
            patch_summary = pd.read_csv(Path(tmp) / "summary.csv")
            self.assertEqual(patch_summary.embedding.unique().tolist(), ["patch_concat"])
            args.variant = "centred"
            retrieval.run_cover_scoring(q, t, tiles, frames, [1., 2., 3.], args, old)
            centred = pd.read_csv(Path(tmp) / "cls_centred/summary.csv")
            self.assertEqual(centred.variant.unique().tolist(), ["centred"])
            self.assertEqual(pd.read_csv(Path(tmp) / "cls/summary.csv").variant.unique().tolist(), ["raw"])
            self.assertEqual(retrieval.embedding_dir(args), Path(tmp) / "embeddings/dinov3_l16/cls")


if __name__ == "__main__":
    unittest.main()
