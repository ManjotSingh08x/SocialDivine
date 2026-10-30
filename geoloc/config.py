"""Validated prototype settings, with no implicit camera intrinsics."""

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import random

import numpy as np
import yaml


@dataclass(frozen=True)
class Config:
    seed: int = 42
    levels_gsd_m: tuple[float, ...] = (0.5, 1, 2, 4, 8, 16)
    tile_size_px: int = 336
    stride_px: int = 168
    patch_size_px: int = 14
    descriptor_dim: int = 1024
    cell_size_m: float = 5000
    search_radius_m: float = 5000
    safety_margin_m: float = 500
    nms_radius_footprints: float = 0.75
    # Per side, beyond the actual query extent; ADR-012 bound is s/2 + r = 336 px.
    refinement_margin_px: float = 336
    top_k: int = 10
    deadline_s: float = 25

    def __post_init__(self):
        for name in ("seed", "tile_size_px", "stride_px", "patch_size_px", "descriptor_dim", "top_k"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < (0 if name == "seed" else 1):
                raise ValueError(f"{name} must be an integer in its valid range")
        for name in ("cell_size_m", "search_radius_m", "deadline_s"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("safety_margin_m", "nms_radius_footprints", "refinement_margin_px"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.tile_size_px % self.patch_size_px or self.stride_px > self.tile_size_px:
            raise ValueError("tile size must be patch-aligned and stride must not exceed tile size")
        levels = tuple(self.levels_gsd_m)
        if not levels or any(not math.isfinite(g) or g <= 0 for g in levels) or tuple(sorted(set(levels))) != levels:
            raise ValueError("levels must be positive, finite, unique and ascending")
        object.__setattr__(self, "levels_gsd_m", levels)
        if self.deadline_s >= 30:
            raise ValueError("internal deadline must reserve time below the 30 s limit")

    @classmethod
    def load(cls, path: str | Path):
        with open(path, encoding="utf-8") as stream:
            values = yaml.safe_load(stream)
        if not isinstance(values, dict):
            raise ValueError("configuration must be a mapping")
        return cls(**values)

    def as_dict(self):
        return asdict(self)

    def choose_level(self, altitude_m: float, focal_px: float) -> int:
        if not math.isfinite(altitude_m) or altitude_m <= 0 or not math.isfinite(focal_px) or focal_px <= 0:
            raise ValueError("geometry altitude and focal length must be finite and positive")
        gsd = altitude_m / focal_px
        return min(range(len(self.levels_gsd_m)), key=lambda i: abs(math.log(self.levels_gsd_m[i] / gsd)))

    def load_radius_m(self, level: int) -> float:
        return self.search_radius_m + math.sqrt(0.5) * self.stride_px * self.levels_gsd_m[level] + self.safety_margin_m

    def nms_radius_m(self, level: int) -> float:
        return self.nms_radius_footprints * self.tile_size_px * self.levels_gsd_m[level]

    def refinement_margin_m(self, level: int) -> float:
        return self.refinement_margin_px * self.levels_gsd_m[level]


def seed_runtime(seed: int):
    """Seed the implemented CPU path. Model adapters must seed their own runtime."""
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)

