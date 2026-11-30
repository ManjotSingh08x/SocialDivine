"""Deterministic georeferenced EO-like pixels, unrelated to thermal realism."""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .geometry import MapGrid


def make_map(grid: MapGrid, seed: int):
    rng = np.random.default_rng(seed)
    v, u = np.indices((grid.height, grid.width))
    image = 80 + 40 * np.sin(u / 17) + 35 * np.cos(v / 23) + rng.normal(0, 6, (grid.height, grid.width))
    image[(u % 121 < 8) | (v % 97 < 6)] = 210
    image = np.clip(image, 0, 255).astype(np.uint8)
    mask = np.ones(image.shape, dtype=bool)
    # Explicit missing-map region; black intensity alone must not imply nodata.
    mask[: max(1, grid.height // 20), : max(1, grid.width // 20)] = False
    image[~mask] = 0
    return image, mask


def save_map(path, grid, image, mask):
    """NPZ fixture only; production map windows will use georeferenced COGs."""
    path = Path(path)
    np.savez_compressed(path, image=image, mask=mask)
    path.with_suffix(".json").write_text(json.dumps(asdict(grid), indent=2), encoding="utf-8")

