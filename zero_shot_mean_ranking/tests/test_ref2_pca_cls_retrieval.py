"""Small CPU PCA/fusion checks; no pretrained model, maps or rasterio required."""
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
spec = importlib.util.spec_from_file_location("pca_cls", SCRIPTS / "ref2_pca_cls_retrieval.py")
pca = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pca)


class PcaClsTest(unittest.TestCase):
    def test_streaming_pca_matches_exact_reference_principal_subspace(self):
        rng = np.random.default_rng(23)
        x = (rng.normal(size=(16, 7)) + np.arange(7)).astype(np.float32)
        mean, components, explained = pca.fit_pca(x, 3, "cpu", batch_size=4,
                                                 oversamples=4, power_iterations=1)
        _, singular, vt = np.linalg.svd(x - x.mean(0), full_matrices=False)
        np.testing.assert_allclose(mean.numpy(), x.mean(0), atol=1e-6)
        np.testing.assert_allclose(components.numpy().T @ components.numpy(), vt[:3].T @ vt[:3], atol=1e-5)
        np.testing.assert_allclose(components.numpy() @ components.numpy().T, np.eye(3), atol=1e-5)
        self.assertAlmostEqual(explained, float((singular[:3]**2).sum() / (singular**2).sum()), places=5)
        with self.assertRaises(ValueError):
            pca.fit_pca(x[:3], 3, "cpu")

    def test_unit_block_fusion_has_equal_weights_and_expected_cosine(self):
        projected = torch.tensor([[3., 4.], [0., 8.]])
        cls = torch.tensor([[2., 0.], [0., 2.]])
        fused = pca.fuse_blocks(projected, cls)
        np.testing.assert_allclose(fused.norm(dim=1).numpy(), [1, 1], atol=1e-6)
        np.testing.assert_allclose(fused[:, :2].norm(dim=1).numpy(), [2**-0.5] * 2, atol=1e-6)
        np.testing.assert_allclose(fused[:, 2:].norm(dim=1).numpy(), [2**-0.5] * 2, atol=1e-6)
        self.assertAlmostEqual(float(fused[0] @ fused[1]), 0.5 * (0.8 + 0), places=6)
        with self.assertRaises(ValueError):
            pca.fuse_blocks(torch.zeros(1, 2), torch.ones(1, 2))

    def test_full_cache_build_uses_only_reference_fit_and_reuses_output(self):
        rng = np.random.default_rng(44)
        with tempfile.TemporaryDirectory() as tmp, patch.object(pca, "COMPONENTS", 3), \
                patch.object(pca.base, "DIM", 6):
            root = Path(tmp)
            emb = root / "embeddings/dinov3_l16"
            (emb / "cls").mkdir(parents=True)
            inputs = []
            for name, shape in (("queries", (2, 6)), ("tiles", (8, 6)),
                                ("cls/queries", (2, 3)), ("cls/tiles", (8, 3))):
                arr = rng.normal(size=shape).astype(np.float32)
                arr /= np.linalg.norm(arr, axis=1, keepdims=True)
                inputs.append(arr)
                path = emb / f"{name}.npy"
                np.save(path, arr)
                pca.base.write_json(path.with_suffix(".json"), {"signature": name, "shape": list(shape)})
            pd.DataFrame({"filename": ["a", "b"]}).to_csv(root / "selected_frames.csv", index=False)
            pd.DataFrame({"file": list(range(8))}).to_csv(root / "tiles.csv", index=False)
            args = SimpleNamespace(output=root, device="cpu", pca_batch_size=3, pca_oversamples=2,
                                   pca_power_iterations=1, seed=42, score_only=False)
            with patch.object(pca, "fit_pca", wraps=pca.fit_pca) as fit:
                q, t = pca.build_fused(args, 2, 8)
                self.assertEqual(fit.call_count, 1)
                np.testing.assert_array_equal(fit.call_args.args[0], inputs[1])
                fit.reset_mock()  # release the source memmap retained by recorded call arguments on Windows
            self.assertEqual(q.shape, (2, 6))
            self.assertEqual(t.shape, (8, 6))
            np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, atol=1e-6)
            del q, t
            args.score_only = True
            with patch.object(pca, "fit_pca", side_effect=AssertionError("PCA must be cached")):
                q, t = pca.build_fused(args, 2, 8)
            del q, t
            model = json.loads((emb / "pca_patch_cls/pca.json").read_text())
            self.assertEqual(model["fit_scope"], "all_reference_tiles_all_gsds")
            self.assertFalse(model["whiten"])
            self.assertEqual(pca.base.results_dir(SimpleNamespace(output=root, embedding="pca_patch_cls")),
                             root / "pca_patch_cls")


if __name__ == "__main__":
    unittest.main()
