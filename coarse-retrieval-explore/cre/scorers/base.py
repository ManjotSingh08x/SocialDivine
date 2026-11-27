"""Global (stage-1) scorer contract. Frozen: change only together with CONTRACTS.md."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np
import torch


class GlobalScorer(ABC):
    """Turns DINOv3 tokens into one descriptor per image and scores a query against tile descriptors.

    The SAME `encode` runs on tiles (scripts/build_features.py, batched on the GPU, result written to the tile store
    `store_name()`) and on queries (at retrieval time), so both sides are always computed identically.
    """

    type_name: str = ""          # config "type", e.g. "cls"

    def __init__(self, layer: int = 24, **params):
        self.layer = int(layer)
        self.params = dict(params)

    @abstractmethod
    def store_name(self) -> str:
        """Name of the tile FeatureStore holding this scorer's tile descriptors, e.g. "cls_L24"."""

    @abstractmethod
    def descriptor_dim(self) -> int:
        """Length d of one descriptor."""

    @abstractmethod
    def encode(self, cls: torch.Tensor, patches: torch.Tensor, valid: Optional[torch.Tensor]) -> torch.Tensor:
        """cls (B, D) L2-normalised, patches (B, h, w, D) raw, valid (B, h, w) bool or None (= all valid),
        all for self.layer -> (B, d) float32 descriptors, L2-normalised, same device as the input."""

    def prepare(self, tile_store, tile_levels: np.ndarray, tune_query_desc: List[np.ndarray]) -> None:
        """Called once before retrieval. tile_store: FeatureStore of store_name(); tile_levels: (N,) level gsd of
        every tile row; tune_query_desc: encode() of the tune-split queries (same aspect), for centring etc.
        Never pass test-split queries. Default: nothing to prepare."""

    @abstractmethod
    def score(self, q: np.ndarray, tile_desc: np.ndarray, level: float) -> np.ndarray:
        """q (d,) from encode(); tile_desc (n, d) float32 rows of the tile store (one level) -> (n,) float32,
        higher = better."""

    def encode_bundle(self, bundle) -> np.ndarray:
        """Query descriptor (d,) from a TokenBundle. Default: encode_numpy on self.layer. Scorers that read several
        layers (FusedScorer) override this. Retriever and registry always call this method."""
        return self.encode_numpy(bundle.cls[self.layer], bundle.patches[self.layer], bundle.patch_valid)

    def encode_numpy(self, cls: np.ndarray, patches: np.ndarray, valid: Optional[np.ndarray]) -> np.ndarray:
        """Single query convenience: cls (D,), patches (h, w, D), valid (h, w) -> (d,) float32 on the CPU."""
        c = torch.from_numpy(np.ascontiguousarray(cls, np.float32))[None]
        p = torch.from_numpy(np.ascontiguousarray(patches, np.float32))[None]
        v = None if valid is None else torch.from_numpy(np.ascontiguousarray(valid, bool))[None]
        return self.encode(c, p, v)[0].float().cpu().numpy()
