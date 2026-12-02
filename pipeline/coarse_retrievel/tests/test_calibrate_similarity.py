from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.coarse_retrievel.calibrate_similarity import BOUNDS, read_tiles, score_frame
from pipeline.coarse_retrievel.inference import read_mixvpr_preview
from pipeline.preprocessor.query_image_preprocessor import model_preview


def test_choose_nearest_center_and_exclude_overlapping_negatives():
    table = pd.DataFrame([
        [0, 0, 10, 10, 5, 5],
        [4, 4, 14, 14, 9, 9],
        [8, 8, 16, 16, 12, 12],
        [12, 12, 18, 18, 15, 15],
    ], columns=BOUNDS)
    table["file"] = ["positive", "also_contains", "overlapping", "negative"]
    scores = np.array([[0.7], [0.8], [0.95], [0.9]])
    result, negatives = score_frame(scores, table, 6, 6, np.array([1]))
    assert result["tile_file"] == "positive" and result["n_tiles_containing"] == 2
    assert result["n_excluded"] == 3 and result["rank"] == 2
    np.testing.assert_array_equal(negatives, [0.9])


def test_tile_table_reads_notebook_folders_and_resolves_masks(tmp_path):
    level = tmp_path / "gsd_1.2"
    level.mkdir()
    pd.DataFrame([{
        "file": "tile.png", "gsd": 1.2, "crs": "EPSG:32642", "left": 0, "bottom": 0,
        "right": 307.2, "top": 307.2, "center_x": 153.6, "center_y": 153.6,
        "mask_file": "valid_masks/tile.png",
    }]).to_csv(level / "tiles.csv", index=False)
    row = read_tiles(tmp_path).iloc[0]
    assert row.image_path == level / "tile.png"
    assert row.mask_path == level / "valid_masks" / "tile.png"


def test_previews_keep_a_geometric_gsd_and_aligned_mask(tmp_path):
    image = np.ones((2, 4), dtype=np.float32)
    valid = np.ones_like(image, dtype=bool)
    valid[:, :2] = False
    preview, mask, meta = model_preview({"north_up": image, "north_up_valid": valid,
                                        "meta": {"north_up": {"gsd_m_per_px": 2}}}, size=4)
    assert preview.shape == mask.shape == (4, 4)
    np.testing.assert_array_equal(mask[:, 0], False)
    np.testing.assert_array_equal(mask[:, 3], True)
    assert np.isclose(meta["gsd_m_per_px"], np.sqrt(2))
    cv2.imwrite(str(tmp_path / "tile.png"), preview)
    cv2.imwrite(str(tmp_path / "mask.png"), mask.astype(np.uint8) * 255)
    tile, sat_mask = read_mixvpr_preview(tmp_path / "tile.png", tmp_path / "mask.png")
    assert tile.shape == sat_mask.shape == (256, 256)
    assert not sat_mask[:, :128].any() and sat_mask[:, 128:].all()
    assert (tile == 255).all()
