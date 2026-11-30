import math

import numpy as np
import pytest

from geoloc.config import Config
from geoloc.geometry import MapGrid
from geoloc.score import geodesic_error_m, points, reference_sigma
from geoloc.tiling import iter_tiles, read_window


def test_config_levels_and_search_radius():
    config = Config.load("config.yaml")
    assert config.choose_level(600, 100) == 4
    assert config.load_radius_m(0) == pytest.approx(5500 + math.sqrt(0.5) * 84)
    # Configured margin equals ADR-012's stride/2 + NMS radius at every level.
    for level, gsd in enumerate(config.levels_gsd_m):
        assert config.nms_radius_m(level) == pytest.approx(252 * gsd)
        assert config.refinement_margin_m(level) == pytest.approx(config.stride_px * gsd / 2 + config.nms_radius_m(level))
    with pytest.raises(ValueError):
        Config(refinement_margin_px=-1)
    with pytest.raises(ValueError):
        Config(levels_gsd_m=(2, 1))
    with pytest.raises(ValueError):
        Config(tile_size_px=335)
    with pytest.raises(ValueError):
        Config(deadline_s=30)


def test_pixel_centres_and_geodetic_roundtrip():
    grid = MapGrid(101, 99, 500000, 2000000, 2, "EPSG:32643")
    assert grid.pixel_to_map(0, 0) == (500001, 1999999)
    for pixel in ((0, 0), (100, 98), (-0.5, -0.5), (24.3, 12.7)):
        assert grid.map_to_pixel(*grid.pixel_to_map(*pixel)) == pytest.approx(pixel)
    lat, lon = grid.to_wgs84(500000, 0)
    assert (lat, lon) == pytest.approx((0, 75), abs=1e-8)
    with pytest.raises(ValueError):
        MapGrid(10, 10, 0, 0, 1, "EPSG:4326")


def test_edge_tiles_and_masked_window():
    grid = MapGrid(5, 3, 0, 3, 1, "EPSG:32643")
    tiles = list(iter_tiles(grid, 0, 4, 2))
    assert len(tiles) == math.ceil(5 / 2) * math.ceil(3 / 2)
    assert tiles[0].centre_E == 2
    assert tiles[-1].valid_fraction == 1 / 16
    image = np.arange(15).reshape(3, 5)
    mask = np.ones((3, 5), dtype=bool)
    mask[0, 0] = False
    out, valid = read_window(image, mask, -1, -1, 4, 4)
    assert not valid[0].any() and not valid[:, 0].any()
    assert not valid[1, 1]
    assert out[2, 2] == image[1, 1]
    out, valid = read_window(image, mask, 100, 100, 4, 4)
    assert not out.any() and not valid.any()


@pytest.mark.parametrize("boundary,better,worse", [(1, 10, 6), (2, 6, 3), (4, 3, 0), (8, 0, -20)])
def test_scoring_boundaries(boundary, better, worse):
    sigma = reference_sigma(1000, 154.5)
    error = boundary * sigma
    assert points(error, sigma) == better
    assert points(np.nextafter(error, np.inf), sigma) == worse
    assert points(np.nextafter(error, 0), sigma) == better


def test_scoring_altitude_clamp_and_geodesic():
    assert reference_sigma(-10, 200) == reference_sigma(100, 200)
    assert reference_sigma(1000, 154.5) == pytest.approx(21.0043, abs=0.01)
    assert points(None, 8) == 0
    assert points(0, 8) == 10
    assert geodesic_error_m((0, 0), (0, 1)) == pytest.approx(111319.4908, abs=0.001)
    with pytest.raises(ValueError):
        reference_sigma(100, 0)
    with pytest.raises(ValueError):
        points(float("nan"), 8)

