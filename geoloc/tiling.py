"""Deterministic grid anchored at the map's upper-left pixel edge."""

from dataclasses import dataclass
import math

import numpy as np

from .geometry import MapGrid


@dataclass(frozen=True)
class Tile:
    level: int
    row: int
    col: int
    centre_E: float
    centre_N: float
    valid_fraction: float


def iter_tiles(grid: MapGrid, level: int, size_px: int, stride_px: int):
    """Keep starts inside the raster; pad right/bottom partial tiles.

    Count is ceil(width/stride) * ceil(height/stride). This edge policy
    keeps the last valid map pixels reachable without shifting the grid.
    """
    if size_px <= 0 or stride_px <= 0 or stride_px > size_px:
        raise ValueError("require 0 < stride <= tile size")
    for row, v in enumerate(range(0, grid.height, stride_px)):
        for col, u in enumerate(range(0, grid.width, stride_px)):
            east, north = grid.pixel_to_map(u + (size_px - 1) / 2, v + (size_px - 1) / 2)
            fraction = min(size_px, grid.width - u) * min(size_px, grid.height - v) / size_px**2
            yield Tile(level, row, col, east, north, fraction)


def cell_of(tile: Tile, cell_size_m: float):
    return math.floor(tile.centre_E / cell_size_m), math.floor(tile.centre_N / cell_size_m)


def read_window(image, mask, u: int, v: int, width: int, height: int):
    """Read HWC or HW pixels with zero padding and a separate boolean mask."""
    if image.ndim not in (2, 3) or mask.shape != image.shape[:2] or mask.dtype != bool:
        raise ValueError("expected HW/HWC image and boolean HW mask")
    if width <= 0 or height <= 0:
        raise ValueError("window dimensions must be positive")
    out = np.zeros((height, width) + image.shape[2:], dtype=image.dtype)
    valid = np.zeros((height, width), dtype=bool)
    x0, y0 = max(0, u), max(0, v)
    x1, y1 = min(image.shape[1], u + width), min(image.shape[0], v + height)
    if x1 > x0 and y1 > y0:
        dest = np.s_[y0-v:y1-v, x0-u:x1-u]
        out[dest] = image[y0:y1, x0:x1]
        valid[dest] = mask[y0:y1, x0:x1]
        out[~valid] = 0
    return out, valid

