"""CPU checks for grayscale inputs, cache invalidation and real overlapping tile geometry.

Run from the repository root:
    python -m unittest discover -s zero_shot_mean_ranking/tests -v
"""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import rasterio
from rasterio.transform import from_origin


SCRIPTS = Path(__file__).resolve().parents[1] / "tools" / "dinov3"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("retrieval", SCRIPTS / "ir_eo_tile_retrieval.py")
retrieval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(retrieval)


class RetrievalInputsTest(unittest.TestCase):
    def test_rgb_becomes_three_identical_luminance_channels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rgb.png"
            rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
            Image.fromarray(rgb).save(path)
            gray = retrieval.encoder_image(path, True)
            expected = np.asarray(Image.fromarray(rgb).convert("L"))
            for channel in range(3):
                np.testing.assert_array_equal(gray[..., channel], expected)
            np.testing.assert_array_equal(retrieval.encoder_image(path), rgb)

    def test_cache_rejects_old_or_different_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"{i}.png" for i in range(2)]
            for i, path in enumerate(paths):
                Image.new("RGB", (2, 2), (i, 20, 30)).save(path)
            args = SimpleNamespace(grayscale=False, overlap=128, ft_base=None,
                                   ft_act="gelu", ft_size=None, weights_root=None)
            signature = retrieval.embedding_signature(paths, args, "test")
            cache = Path(tmp) / "embeddings.npz"
            x = np.ones((2, 3))
            np.savez(cache, cls=x, mean=x)
            self.assertIsNone(retrieval.cached_embeddings(cache, signature))
            np.savez(cache, cls=x, mean=x, signature=signature)
            np.testing.assert_array_equal(retrieval.cached_embeddings(cache, signature)[0], x)
            args.grayscale = True
            self.assertIsNone(retrieval.cached_embeddings(
                cache, retrieval.embedding_signature(paths, args, "test")))
            args.grayscale = False
            self.assertNotEqual(signature, retrieval.embedding_signature(paths[::-1], args, "test"))

    def test_real_tiler_half_stride_and_multiple_truth_tiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tif = root / "scene.tif"
            with rasterio.open(tif, "w", driver="GTiff", height=512, width=512,
                               count=3, dtype="uint8", crs="EPSG:32643",
                               transform=from_origin(500000, 4000000, 1, 1)) as dst:
                dst.write(np.full((3, 512, 512), 100, dtype=np.uint8))
            args = SimpleNamespace(tiles_dir=root / "tiles", tif=tif, gsd=[1.0], min_valid=0, overlap=128)
            tiles = retrieval.build_tiles(args)
            self.assertEqual(len(tiles), 16)
            xs = np.sort(tiles.left.unique())
            np.testing.assert_allclose(np.diff(xs), 128)
            ys = np.sort(tiles.top.unique())
            np.testing.assert_allclose(np.diff(ys), 128)
            self.assertEqual(json.loads((args.tiles_dir / "run_info.json").read_text())["overlap_px"], 128)
            # A point within the scene belongs to four tiles with 50% overlap on both axes.
            contains = ((tiles.left < 500200) & (500200 < tiles.right)
                        & (tiles.bottom < 3999800) & (3999800 < tiles.top))
            self.assertEqual(int(contains.sum()), 4)
            # Existing overlap-aware ranking must take the best of all four correct tiles.
            frame = dict(cand=np.ones(len(tiles), bool), contains=contains.to_numpy(),
                         filename="test", north_off_m=0, east_off_m=0,
                         gt_lat=tiles.center_lat.iloc[0], gt_lon=tiles.center_lon.iloc[0], sigma_m=10)
            scores = np.zeros((len(tiles), 1))
            scores[np.flatnonzero(contains)[-1]] = 1
            result = retrieval.evaluate(np.ones((1, 1)), scores, tiles, [frame], False)[0]
            self.assertEqual(result["rank"], 1)
            self.assertEqual(result["n_true_tiles"], 4)
            self.assertEqual(result["chance_rank"], 17 / 5)
            # Cache reuse with the requested geometry works, changed overlap fails.
            self.assertEqual(len(retrieval.build_tiles(args)), 16)
            args.overlap = 0
            with self.assertRaisesRegex(SystemExit, "fresh --output"):
                retrieval.build_tiles(args)


if __name__ == "__main__":
    unittest.main()
