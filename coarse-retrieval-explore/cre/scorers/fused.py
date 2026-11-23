"""Late fusion of several global scorers (e.g. centred CLS + VLAD), which fail on different frames.

score = sum_i w_i * z(s_i), with z the z-score over the search disc of each part's own score. Each part keeps its
own layer, store, preparation (centring) and scoring; the fused descriptor is the concatenation of the parts'
descriptors and the fused tile store is a ConcatStore of the parts' stores.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import torch

from .base import GlobalScorer


def _z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    sd = x.std()
    return np.zeros_like(x) if not np.isfinite(sd) or sd == 0 else (x - x.mean()) / sd


class ConcatStore:
    """Row-aligned concatenation of FeatureStores (what the retriever reads for a FusedScorer)."""

    def __init__(self, parts: Sequence):
        self.parts = list(parts)
        self.name = "+".join(p.name for p in self.parts)
        self.manifest = {p.name: p.manifest for p in self.parts}
        n = {p.shape[0] for p in self.parts}
        if len(n) != 1:
            raise ValueError(f"stores have different row counts: {n}")
        self.shape = (n.pop(), sum(int(np.prod(p.shape[1:])) for p in self.parts))

    def rows(self, idx: np.ndarray) -> np.ndarray:
        return np.concatenate([p.rows(idx).reshape(len(idx), -1) for p in self.parts], axis=1)

    def check(self, tiles_sha1: str, priors_sha1: str) -> None:
        for p in self.parts:
            p.check(tiles_sha1, priors_sha1)


class FusedScorer(GlobalScorer):
    type_name = "fuse"

    def __init__(self, parts: List[GlobalScorer], weights: Sequence[float]):
        if len(parts) != len(weights) or not parts:
            raise ValueError("FusedScorer needs one weight per part")
        super().__init__(layer=parts[0].layer)
        self.parts = list(parts)
        self.weights = [float(w) for w in weights]
        self._dims: Optional[List[int]] = None

    def store_name(self) -> str:
        return "+".join(p.store_name() for p in self.parts)

    def descriptor_dim(self) -> int:
        return sum(p.descriptor_dim() for p in self.parts)

    def encode(self, cls: torch.Tensor, patches: torch.Tensor, valid: Optional[torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError("FusedScorer reads several layers: use encode_bundle()")

    def encode_bundle(self, bundle) -> np.ndarray:
        descs = [np.asarray(p.encode_bundle(bundle), np.float32).reshape(-1) for p in self.parts]
        self._dims = [d.size for d in descs]
        return np.concatenate(descs)

    def _split(self, x: np.ndarray) -> List[np.ndarray]:
        if self._dims is None:
            raise RuntimeError("encode_bundle() must run before prepare()/score()")
        cuts = np.cumsum(self._dims)[:-1]
        return np.split(x, cuts, axis=-1)

    def prepare(self, tile_store, tile_levels: np.ndarray, tune_query_desc: List[np.ndarray]) -> None:
        if not isinstance(tile_store, ConcatStore) or len(tile_store.parts) != len(self.parts):
            raise TypeError("FusedScorer.prepare needs the ConcatStore of its parts")
        per_part = list(zip(*[self._split(np.asarray(d)) for d in tune_query_desc])) if tune_query_desc else \
            [[] for _ in self.parts]
        for p, store, descs in zip(self.parts, tile_store.parts, per_part):
            p.prepare(store, tile_levels, list(descs))

    def score(self, q: np.ndarray, tile_desc: np.ndarray, level: float) -> np.ndarray:
        out = np.zeros(tile_desc.shape[0], np.float64)
        for p, w, qi, ti in zip(self.parts, self.weights, self._split(q), self._split(tile_desc)):
            out += w * _z(p.score(np.ascontiguousarray(qi), np.ascontiguousarray(ti), level))
        return out.astype(np.float32)
