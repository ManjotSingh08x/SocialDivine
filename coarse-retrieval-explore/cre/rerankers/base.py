"""Reranker (stage-2) contract. Frozen: change only together with CONTRACTS.md."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..types import RerankOutput


class Reranker(ABC):
    """Scores a shortlist of tiles from patch tokens.

    Inputs are already projected by cre.pca.project_patches (PCA-whitened to k dims, pooled, L2-normalised per cell)
    for BOTH sides, so a reranker only compares grids. Grid row 0 is north, column 0 is west, for tiles and queries.
    """

    type_name: str = ""          # config "type", e.g. "chamfer"

    def __init__(self, **params):
        self.params = dict(params)

    @abstractmethod
    def rerank(self, q: np.ndarray, q_valid: np.ndarray, tiles: np.ndarray, cell_m: float,
               debug: bool = False) -> RerankOutput:
        """q (hq, wq, k) float32; q_valid (hq, wq) bool; tiles (N, gh, gw, k) float32; cell_m = ground size of one
        grid cell in metres (DINO_PATCH * pool * level gsd).
        Returns RerankOutput with scores (N,), higher = better; offsets_m (N, 2) (east, north) of the query centre
        relative to the tile centre, or None; debug arrays only when debug=True (see CONTRACTS.md)."""
