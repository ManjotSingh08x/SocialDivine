"""CLS-token global scorer, optionally centred (CONTRACTS.md section 5; maths from submission/code/sd/centring.py).

Tile side:   unit(t - mu_L), mu_L = float32 mean of the level's tile rows (float16 store rows converted to float32).
Query side:  unit(q - mu_T), mu_T = float32 mean of the tune-split query descriptors.
score = unit(tile - mu_L) @ unit(q - mu_T), float32.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch

from .. import config
from .base import GlobalScorer


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class ClsScorer(GlobalScorer):
    type_name = "cls"

    def __init__(self, layer: int = 24, centre: bool = True, **params):
        super().__init__(layer=layer, centre=centre, **params)
        self.centre = bool(centre)
        self._mu_t: Optional[np.ndarray] = None          # (d,) float32 query mean
        self._mu: dict = {}                              # level (float) -> (d,) float32 tile mean
        self._centred: dict = {}                         # unused (was a full centred copy per level: score() never
                                                         # read it, and it cost 0.76 GB per part on 185k tiles)
        self._row_level: Optional[np.ndarray] = None     # (N,) int: index into self._levels for each global row
        self._row_pos: Optional[np.ndarray] = None       # (N,) int: position of the row inside its level
        self._levels: List[float] = []

    def store_name(self) -> str:
        return f"cls_L{self.layer}"

    def descriptor_dim(self) -> int:
        # The input dimension is not known before encode(); the DINOv3 width is fixed in config.
        return config.DINO_DIM

    def encode(self, cls: torch.Tensor, patches: torch.Tensor, valid: Optional[torch.Tensor]) -> torch.Tensor:
        c = cls.float()
        return c / torch.linalg.norm(c, dim=-1, keepdim=True).clamp_min(1e-12)

    def prepare(self, tile_store, tile_levels: np.ndarray, tune_query_desc: List[np.ndarray],
                *, cache_gallery: bool = True) -> None:
        if not self.centre:
            return
        tile_levels = np.asarray(tile_levels, np.float64)
        levels = sorted(set(float(g) for g in tile_levels))
        n = len(tile_levels)
        row_level = np.zeros(n, np.int64)
        row_pos = np.zeros(n, np.int64)
        mu, centred = {}, {}
        for li, g in enumerate(levels):
            rows = np.flatnonzero(np.isclose(tile_levels, g))
            T = np.asarray(tile_store.rows(rows), dtype=np.float32)   # float16 store rows -> float32 copies
            m = T.mean(0).astype(np.float32)
            mu[g] = m
            if cache_gallery:
                centred[g] = _unit(T - m).astype(np.float32)
            row_level[rows] = li
            row_pos[rows] = np.arange(len(rows))
        self._levels, self._mu, self._centred = levels, mu, centred
        self._row_level, self._row_pos = row_level, row_pos
        q = np.stack([np.asarray(x, np.float32).reshape(-1) for x in tune_query_desc]).astype(np.float32)
        self._mu_t = q.mean(0).astype(np.float32)

    def _level_key(self, level: float) -> float:
        if float(level) in self._mu:
            return float(level)
        matches = [g for g in self._levels if np.isclose(g, level)]
        if len(matches) != 1:
            raise KeyError(f"level {level} not prepared (known: {self._levels})")
        return matches[0]

    def score(self, q: np.ndarray, tile_desc: np.ndarray, level: float) -> np.ndarray:
        q = np.asarray(q, np.float32).reshape(-1)
        tile_desc = np.ascontiguousarray(tile_desc, dtype=np.float32)
        if not self.centre:
            return (tile_desc @ q).astype(np.float32)
        if self._mu_t is None:
            raise RuntimeError("ClsScorer(centre=True): call prepare() before score()")
        key = self._level_key(level)
        q_c = _unit(q - self._mu_t).astype(np.float32)
        tile_c = _unit(tile_desc - self._mu[key]).astype(np.float32)
        return (tile_c @ q_c).astype(np.float32)
