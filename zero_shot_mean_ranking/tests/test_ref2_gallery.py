"""Gallery selection/rendering checks using small saved-result fixtures, no GPU."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import pandas as pd
from PIL import Image


SCRIPT = Path(__file__).resolve().parents[1] / "tools/dinov3/visualize_ref2_matches.py"
spec = importlib.util.spec_from_file_location("gallery", SCRIPT)
gallery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gallery)


class GalleryTest(unittest.TestCase):
    def test_three_groups_and_self_contained_gallery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("cls", "cls_centred", "tiles/map"):
                (root / folder).mkdir(parents=True)
            pd.DataFrame({"filename": ["good.png", "regress.png", "far.png"], "alt": [600, 700, 800],
                          "lat_gtruth": [0.] * 3, "lon_gtruth": [0.] * 3}) \
                .to_csv(root / "selected_frames.csv", index=False)
            pd.DataFrame({"file": ["map/a.png", "map/b.png"], "gsd": [1., 1.],
                          "center_lat": [0., 0.], "center_lon": [0., 2.],
                          "left": [-.1, 1.9], "right": [.1, 2.1], "top": [.1, .1],
                          "bottom": [-.1, -.1], "crs": ["EPSG:4326"] * 2}) \
                .to_csv(root / "tiles.csv", index=False)
            for filename in ("good.png", "regress.png", "far.png"):
                folder = root / "queries" / Path(filename).stem
                folder.mkdir(parents=True)
                Image.new("RGB", (32, 32), "gray").save(folder / "north_up_preview.png")
            for tile in ("a", "b"):
                Image.new("RGB", (32, 32), "green").save(root / f"tiles/map/{tile}.png")
            raw = pd.DataFrame({"filename": ["good.png", "regress.png", "far.png"],
                                "level": ["auto_cover"] * 3, "variant": ["raw"] * 3,
                                "top_tile": ["map/a.png", "map/a.png", "map/b.png"],
                                "rank": [1, 1, 2], "selected_gsd": [1.] * 3, "n_candidates": [2] * 3})
            raw.to_csv(root / "cls" / gallery.CSV, index=False)
            centred = raw.copy()
            centred["variant"] = "centred"
            centred.loc[1, ["top_tile", "rank"]] = ["map/b.png", 2]
            centred.to_csv(root / "cls_centred" / gallery.CSV, index=False)
            gallery.build_gallery(root, root / "gallery.html", n=1)
            chosen = pd.read_csv(root / "gallery.csv")
            self.assertEqual(len(chosen), 3)
            self.assertEqual(chosen.iloc[1].filename, "far.png")
            self.assertEqual(chosen.iloc[2].filename, "regress.png")
            self.assertEqual(chosen.iloc[2].raw_top_tile, "map/a.png")
            self.assertGreater(chosen.iloc[1].distance_m, 200000)
            html = (root / "gallery.html").read_text(encoding="utf-8")
            self.assertIn("data:image/png;base64,", html)
            self.assertIn("GT outside tile", html)
            self.assertIn("GT inside tile", html)
            self.assertEqual(html.count("<article>"), 3)
            gallery.build_gallery(root, root / "short.html", n=10)
            self.assertIn("Only 1 qualifying", (root / "short.html").read_text(encoding="utf-8"))
            with self.assertRaises(ValueError):
                gallery.safe_image(root, "../outside.png")


if __name__ == "__main__":
    unittest.main()
