"""Tile-level choice for a query."""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Sequence


class LevelPolicy(ABC):
    def __init__(self, levels: Sequence[float]):
        self.levels = sorted(float(g) for g in levels)

    @abstractmethod
    def choose(self, preview_gsd: float) -> float:
        """Tile level (m/px) to search for a preview of this GSD."""


class Nearest(LevelPolicy):
    """Serve rule (localise.py:89): the level nearest the preview GSD in log scale."""

    def choose(self, preview_gsd: float) -> float:
        return min(self.levels, key=lambda g: abs(math.log(preview_gsd / g)))


class Cover(LevelPolicy):
    """The finest level whose GSD is >= the preview's (submission gpu_ablations/4-1_table_3_level_rule.py, from
    gsd_ladder.py); the coarsest level if the preview is coarser than all of them."""

    def choose(self, preview_gsd: float) -> float:
        return next((g for g in self.levels if g >= preview_gsd), self.levels[-1])


POLICIES = {"nearest": Nearest, "cover": Cover}


def make_policy(name: str, levels: Sequence[float]) -> LevelPolicy:
    if name not in POLICIES:
        raise ValueError(f"level policy {name!r} not in {sorted(POLICIES)}")
    return POLICIES[name](levels)
