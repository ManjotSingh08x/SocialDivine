import numpy as np
import pytest

from geoloc.contracts import NadirView
from geoloc.geometry import MapGrid
from geoloc.synthetic import make_map
from geoloc.demo import run


def test_nadir_outside_observations_and_coordinate_signs():
    image = np.ones((10, 12), dtype=np.float32)
    mask = np.ones_like(image, dtype=bool)
    view = NadirView(image, mask, (-4, 16), 2, "flat ground at metadata takeoff-relative altitude")
    assert not view.nadir_observed
    assert view.pixel_to_local_m(-4, 16) == (0, 0)
    assert view.pixel_to_local_m(-3, 15) == (2, 2)
    view = NadirView(image, mask, (5, 5), 2, "flat plane")
    assert view.nadir_observed
    mask[5, 5] = False
    assert not view.nadir_observed
    with pytest.raises(ValueError, match="mask"):
        NadirView(image, mask.astype(np.uint8), (0, 0), 2, "flat plane")


def test_synthetic_fixture_determinism():
    grid = MapGrid(140, 120, 500000, 2000000, 1, "EPSG:32643")
    image, mask = make_map(grid, 42)
    again, mask_again = make_map(grid, 42)
    np.testing.assert_array_equal(image, again)
    np.testing.assert_array_equal(mask, mask_again)
    assert not mask[0, 0] and image[0, 0] == 0
    assert mask[-1, -1]


def test_demo_fresh_build_and_repeat_open(tmp_path):
    first = run("config.yaml", tmp_path / "demo")
    again = run("config.yaml", tmp_path / "demo")
    assert first["top_tile"] == again["top_tile"] == [1, 2, 3]
    assert first["tiles"] == 30
    assert (tmp_path / "demo" / "synthetic_map.npz").exists()

