"""Scorer over an external global store (stores/ext_<name>, cre/ext). Query descriptors are precomputed by the same
encoder and attached to the TokenBundle as `bundle.ext` by registry.load_cfg_query.

Config: {"type": "ext", "name": "sccloc", "centre": false}. centre=true applies the CLS centring (per-level tile
mean, tune-query mean) to these descriptors; centre=false is plain cosine, as in SCC-Loc.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from .cls import ClsScorer


class ExtScorer(ClsScorer):
    type_name = "ext"

    def __init__(self, name: str, centre: bool = False, dim: int = 1024, layer: int = 24, **params):
        super().__init__(layer=layer, centre=centre, **params)
        self.ext_name = str(name)
        self.dim = int(dim)
        self.params["name"] = self.ext_name

    def store_name(self) -> str:
        return f"ext_{self.ext_name}"

    def descriptor_dim(self) -> int:
        return self.dim

    def encode(self, cls: torch.Tensor, patches: torch.Tensor, valid: Optional[torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError("ext descriptors are precomputed (scripts/build_external_store.py)")

    def encode_bundle(self, bundle) -> np.ndarray:
        q = getattr(bundle, "ext", None)
        if isinstance(q, dict):
            q = q.get(self.ext_name)
        if q is None:
            raise ValueError(f"bundle has no ext descriptor {self.ext_name!r}: load queries with "
                             "registry.load_cfg_query")
        return np.asarray(q, np.float32).reshape(-1)
