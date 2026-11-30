import numpy as np
import pytest

pytest.importorskip("rasterio")

from lwir_synth.common import aoi_grid, stable_seed, utm_epsg
from lwir_synth.translate_thermalgen import StripBlender, crop_origins, hann_weight


def blend(height, width, crop, stride, value_fn):
    out = np.full((height, width), -1.0)

    def emit(y0, lines):
        assert np.all(out[y0:y0 + lines.shape[0]] == -1), "line emitted twice"
        out[y0:y0 + lines.shape[0]] = lines

    b = StripBlender(width, height, crop, stride, emit)
    w = hann_weight(crop)
    for ri, y in enumerate(crop_origins(height, crop, stride)):
        if ri:
            b.next_row()
        for x in crop_origins(width, crop, stride):
            b.add(value_fn(y, x, crop), w, y, x)
    b.finish()
    return out


@pytest.mark.parametrize("h,w,crop,stride", [(1000, 1300, 512, 256), (512, 512, 512, 256),
                                             (300, 700, 512, 256), (1100, 900, 256, 128)])
def test_blender_reproduces_constant_and_covers_every_line(h, w, crop, stride):
    out = blend(h, w, crop, stride, lambda y, x, n: np.full((n, n), 0.37, np.float32))
    assert np.allclose(out, 0.37, atol=1e-5)


def test_blender_reproduces_consistent_field():
    # Crops cut from one global field must blend back to that field exactly.
    h, w = 900, 1100
    yy, xx = np.mgrid[:h + 512, :w + 512].astype(np.float32)
    field = np.sin(yy / 50) * np.cos(xx / 70)
    out = blend(h, w, 512, 256, lambda y, x, n: field[y:y + n, x:x + n])
    assert np.allclose(out, field[:h, :w], atol=1e-5)


def test_crop_origins_cover_extent():
    for size in (100, 512, 513, 10000):
        o = crop_origins(size, 512, 256)
        assert o[0] == 0 and o[-1] + 512 >= size and all(b - a == 256 for a, b in zip(o, o[1:]))


def test_grids_share_corner_and_zone():
    aoi = dict(id="t", centre_lat=33.55, centre_lon=-117.15, size_m=10000)
    g1, g06 = aoi_grid(aoi, 1.0), aoi_grid(aoi, 0.6)
    assert g1.epsg == g06.epsg == utm_epsg(33.55, -117.15) == 32611
    assert (g1.west_E, g1.north_N) == (g06.west_E, g06.north_N)
    assert g1.width == 10000 and g06.width == 16667


def test_stable_seed_is_deterministic():
    assert stable_seed(1, "a", 2) == stable_seed(1, "a", 2) != stable_seed(1, "a", 3)
