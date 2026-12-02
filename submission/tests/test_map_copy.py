"""sd/build.copy_rasters (end-term preprocessing): the map copy in the artefacts folder is lossless (same pixels,
transform, CRS, nodata) and keeps the relative layout.

    python -m pytest -q tests/test_map_copy.py
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

from sd import build  # noqa: E402


def test_copy_is_lossless(tmp_path):
    raw = tmp_path / "raw" / "scene1" / "img"
    raw.mkdir(parents=True)
    rng = np.random.default_rng(0)
    data = rng.integers(0, 2047, (1, 5000, 700), dtype=np.uint16)     # > one 4096-row window
    data[0, :10, :10] = 0
    prof = dict(driver="GTiff", width=700, height=5000, count=1, dtype="uint16", crs="EPSG:32642",
                transform=from_origin(600000, 3000000, 0.6, 0.6), nodata=0)
    with rasterio.open(raw / "BAND.tif", "w", **prof) as d:
        d.write(data)
    out = tmp_path / "art" / "map"
    build.copy_rasters(str(tmp_path / "raw"), str(out), log=lambda *a: None)
    dst = out / "scene1" / "img" / "BAND.tif"
    assert dst.is_file() and not (out / "scene1" / "img" / "BAND.tif.part").exists()
    with rasterio.open(dst) as c:
        assert np.array_equal(c.read(), data)
        assert c.transform == prof["transform"] and c.crs.to_epsg() == 32642 and c.nodata == 0
        assert c.profile["compress"].lower() == "deflate" and c.profile["tiled"]
    assert build.find_maps(str(out)) == ["scene1/img/BAND.tif"]
