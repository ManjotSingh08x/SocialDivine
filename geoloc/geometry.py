"""North-up metric grids; integer pixel coordinates refer to pixel centres."""

from dataclasses import dataclass
import math

from pyproj import CRS, Transformer


@dataclass(frozen=True)
class MapGrid:
    width: int
    height: int
    west_m: float
    north_m: float
    gsd_m: float
    crs: str

    def __post_init__(self):
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (self.width, self.height)):
            raise ValueError("grid dimensions must be positive integers")
        if not all(math.isfinite(v) for v in (self.west_m, self.north_m, self.gsd_m)) or self.gsd_m <= 0:
            raise ValueError("invalid grid coordinates or GSD")
        parsed = CRS.from_user_input(self.crs)
        if not parsed.is_projected or any(abs(a.unit_conversion_factor - 1) > 1e-9 for a in parsed.axis_info[:2]):
            raise ValueError("grid CRS must be projected with metre units")

    def pixel_to_map(self, u, v):
        return self.west_m + (u + 0.5) * self.gsd_m, self.north_m - (v + 0.5) * self.gsd_m

    def map_to_pixel(self, east_m, north_m):
        return (east_m - self.west_m) / self.gsd_m - 0.5, (self.north_m - north_m) / self.gsd_m - 0.5

    def to_wgs84(self, east_m, north_m):
        lon, lat = Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True).transform(east_m, north_m, errcheck=True)
        return lat, lon


def circle_intersects_cell(east_m, north_m, radius_m, cell_i, cell_j, cell_size_m):
    dx = max(cell_i * cell_size_m - east_m, 0, east_m - (cell_i + 1) * cell_size_m)
    dy = max(cell_j * cell_size_m - north_m, 0, north_m - (cell_j + 1) * cell_size_m)
    return dx * dx + dy * dy <= radius_m * radius_m

