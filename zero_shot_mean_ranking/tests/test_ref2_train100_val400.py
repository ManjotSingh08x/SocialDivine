"""Held-out centring, altitude split, concat-before-PCA and scoring checks."""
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
import torch


SCRIPTS = Path(__file__).resolve().parents[1] / "tools/dinov3"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("split_experiment", SCRIPTS / "ref2_train100_val400.py")
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)


class TrainValTest(unittest.TestCase):
    def test_lowest100_and_remaining400_are_disjoint_with_stable_ties(self):
        rows = pd.DataFrame({"filename": [str(i) for i in range(500)], "alt": np.arange(500) // 2})
        train, val = experiment.split_rows(rows)
        self.assertEqual(train.filename.tolist(), [str(i) for i in range(100)])
        self.assertEqual(len(val), 400)
        self.assertTrue(val.alt.is_monotonic_decreasing)
        self.assertFalse(set(train.filename) & set(val.filename))
        with self.assertRaises(ValueError):
            experiment.split_rows(rows.iloc[:-1])

    def test_calibration_centre_uses_only_training_cls_and_is_cached(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(experiment, "COMPONENTS", 2):
            root = Path(tmp)
            emb = root / "embeddings/dinov3_l16/cls"
            emb.mkdir(parents=True)
            train = pd.DataFrame({"filename": [str(i) for i in range(100)], "alt": np.arange(100)})
            cached_rows = pd.concat([train, pd.DataFrame({"filename": ["validation"], "alt": [500]})], ignore_index=True)
            cached_rows.to_csv(root / "selected_frames.csv", index=False)
            cls = np.tile([.6, .8], (101, 1)).astype(np.float32)
            cls[-1] = [-1., 0.]  # must never enter the fitted centre
            np.save(emb / "queries.npy", cls)
            (emb / "queries.json").write_text(json.dumps({"signature": "source", "shape": [101, 2]}))
            args = SimpleNamespace(source=root, output=root / "result", device="cpu", weights_root=None, images=root)
            mean = experiment.prepare_calibration(train, cached_rows, cls, args, None)
            np.testing.assert_allclose(mean, [.6, .8], atol=1e-6)
            cached_mean = experiment.prepare_calibration(train, cached_rows, cls, args, None)
            np.testing.assert_array_equal(cached_mean, mean)
            stamp = json.loads((args.output / "calibration/centre.json").read_text())
            self.assertEqual(stamp["n_validation_in_fit"], 0)
            self.assertEqual(stamp["applied_to"], "queries_and_references")

    def test_only_missing_calibration_images_are_encoded(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(experiment, "COMPONENTS", 2):
            root = Path(tmp)
            train = pd.DataFrame({"filename": [f"q{i}.png" for i in range(100)], "alt": np.arange(100)})
            cached_rows = train.iloc[50:].copy()
            cached_rows.to_csv(root / "selected_frames.csv", index=False)
            emb = root / "embeddings/dinov3_l16/cls"
            emb.mkdir(parents=True)
            cls = np.tile([0., 1.], (50, 1)).astype(np.float32)
            np.save(emb / "queries.npy", cls)
            (emb / "queries.json").write_text(json.dumps({"shape": [50, 2], "signature": "cached"}))
            for name in train.filename.iloc[:50]:
                (root / name).touch()
            args = SimpleNamespace(source=root, output=root / "result", images=root, device="cpu",
                                   weights_root=None, batch_size=8)
            model = SimpleNamespace(config=SimpleNamespace(_commit_hash="test"))
            model.to = lambda *a: model
            model.eval = lambda: model
            fake_transformers = SimpleNamespace(
                AutoModel=SimpleNamespace(from_pretrained=lambda *a, **k: model),
                AutoImageProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: object()))
            def encode(paths, *a, **k):
                self.assertEqual(len(paths), 50)
                self.assertEqual(k["embedding"], "cls")
                return np.tile([1., 0.], (50, 1)).astype(np.float32)
            old = SimpleNamespace(build_queries=lambda rows, args: self.assertEqual(len(rows), 50))
            with patch.dict(sys.modules, {"transformers": fake_transformers}), \
                    patch.object(experiment.base, "embed", side_effect=encode) as encode_mock:
                mean = experiment.prepare_calibration(train, cached_rows, cls, args, old)
                self.assertEqual(encode_mock.call_count, 1)
            np.testing.assert_allclose(mean, [.5, .5])
            all_cls = np.load(args.output / "calibration/train100_cls.npy")
            np.testing.assert_array_equal(all_cls[:50], np.tile([1., 0.], (50, 1)))
            np.testing.assert_array_equal(all_cls[50:], np.tile([0., 1.], (50, 1)))

    def test_joint_concat_precedes_pca_and_query_changes_do_not_refit(self):
        rng = np.random.default_rng(18)
        def unit(shape):
            x = rng.normal(size=shape).astype(np.float32)
            return x / np.linalg.norm(x, axis=1, keepdims=True)
        pt, ct, pq, cq = unit((12, 3)), unit((12, 2)), unit((4, 3)), unit((4, 2))
        refs = experiment.JointRows(pt, ct)
        queries = experiment.JointRows(pq, cq, np.array([2, 0]))
        np.testing.assert_allclose(queries[:], np.concatenate([pq[[2, 0]], cq[[2, 0]]], axis=1) / 2**.5, atol=1e-7)
        args = SimpleNamespace(device="cpu", pca_batch_size=4, pca_oversamples=3, pca_power_iterations=1, seed=42)
        with tempfile.TemporaryDirectory() as tmp, patch.object(experiment, "COMPONENTS", 2):
            folder = Path(tmp)
            with patch.object(experiment.pca, "fit_pca", wraps=experiment.pca.fit_pca) as fit:
                q, t = experiment.joint_pca_cached(queries, refs, folder, "reference-fit", "queries-a", args)
                self.assertEqual(fit.call_args.args[0].shape, (12, 5))  # PCA sees patches AND CLS
            self.assertEqual(q.shape, (2, 2))  # final dimension is PCA dimension, not CLS appended afterwards
            np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, atol=1e-6)
            np.testing.assert_allclose(np.load(folder / "mean.npy"), refs[:].mean(0), atol=1e-6)
            self.assertEqual(np.load(folder / "components.npy").shape, (2, 5))
            del q, t
            cq[:] = -cq  # validation-only change
            with patch.object(experiment.pca, "fit_pca", side_effect=AssertionError("Validation must not refit PCA")):
                q, t = experiment.joint_pca_cached(queries, refs, folder, "reference-fit", "queries-b", args)
            del q, t
            stamp = json.loads((folder / "pca.json").read_text())
            self.assertEqual(stamp["operation_order"], "concat_patch_and_cls_then_pca")
            self.assertEqual(stamp["n_validation_in_fit"], 0)

    def test_fixed_training_centre_applies_to_both_domains_without_validation_folds(self):
        q = np.array([[1., 0.], [0., 1.]], dtype=np.float32)
        t = np.array([[1., 0.], [0., 1.], [.8, .6]], dtype=np.float32)
        centre = np.array([.4, .2], dtype=np.float32)
        tiles = pd.DataFrame({"gsd": [1., 1., 2.], "file": ["a", "b", "c"], "product": ["p"] * 3,
                              "center_lat": [0.] * 3, "center_lon": [0.] * 3})
        frames = []
        for i, (g, mask) in enumerate([(1., [1, 1, 0]), (2., [0, 0, 1])]):
            frames.append(dict(filename=f"validation{i}", alt=500, cover_gsd=g, preview_gsd=g,
                               cand=np.array(mask, dtype=bool), contains=np.array(mask, dtype=bool),
                               gt_lat=0., gt_lon=0., east_off_m=0., north_off_m=0., sigma_m=10.))
        old = SimpleNamespace(M_PER_DEG_LAT=111320, haversine_m=experiment.base.center_distance_m,
                              points=lambda *a: 0, summarise=lambda records: {"n_frames": len(records),
                                  "median_rank": float(np.median([r["rank"] for r in records]))})
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(output=Path(tmp), device="cpu", tile_chunk=2, query_chunk=2)
            with patch.object(experiment.base, "query_centres", side_effect=AssertionError("No validation mean")), \
                    patch.object(experiment.base, "cosine_scores", wraps=experiment.base.cosine_scores) as score:
                experiment.score_method("cls_centred", q, t, frames, tiles, [1., 2.], args, old, centre)
                self.assertEqual(score.call_count, 2)
                for call in score.call_args_list:
                    np.testing.assert_array_equal(call.kwargs["tile_offset"], centre)
                    np.testing.assert_array_equal(call.kwargs["query_offsets"], np.tile(centre, (2, 1)))
            experiment.report_completed(args, frames, ["cls_centred"])
            per_frame = pd.read_csv(Path(tmp) / "cls_centred/per_frame_dinov3_l16.csv")
            self.assertEqual(per_frame.selected_gsd.tolist(), [1., 2.])
            self.assertEqual(per_frame.n_candidates.tolist(), [2, 1])
            self.assertEqual(per_frame.centering_policy.unique().tolist(), ["train100_common_mean"])


if __name__ == "__main__":
    unittest.main()
