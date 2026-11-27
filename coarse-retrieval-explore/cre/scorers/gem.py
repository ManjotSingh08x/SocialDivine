"""GeM pooling over valid patches (CONTRACTS.md section 5).

Per image and per dimension: shift the valid patches to be positive (x - min + 1e-6), then the generalised mean
(mean x^p)^(1/p) over the valid patches, then L2-normalise.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from .. import config
from .base import GlobalScorer


class GemScorer(GlobalScorer):
    type_name = "gem"

    def __init__(self, layer: int = 24, p: float = 3.0, **params):
        super().__init__(layer=layer, p=float(p), **params)
        self.p = float(p)

    def store_name(self) -> str:
        return f"gem_L{self.layer}"

    def descriptor_dim(self) -> int:
        return config.DINO_DIM

    def encode(self, cls: torch.Tensor, patches: torch.Tensor, valid: Optional[torch.Tensor]) -> torch.Tensor:
        x = patches.float()
        B = x.shape[0]
        x = x.reshape(B, -1, x.shape[-1])                                   # (B, P, D)
        if valid is None:
            v = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        else:
            v = valid.reshape(B, -1).to(device=x.device, dtype=torch.bool)  # (B, P)
        vb = v.unsqueeze(-1)                                                # (B, P, 1)
        # per-image, per-dimension minimum over the valid patches only (invalid ones cannot influence it)
        mn = x.masked_fill(~vb, float("inf")).amin(dim=1, keepdim=True)     # (B, 1, D)
        mn = torch.where(torch.isfinite(mn), mn, torch.zeros_like(mn))      # image with no valid patch
        shifted = torch.where(vb, x - mn + 1e-6, torch.zeros_like(x))       # invalid -> 0, never NaN
        count = v.sum(dim=1, keepdim=True).clamp_min(1).to(x.dtype)         # (B, 1)
        pooled = (shifted.pow(self.p).sum(dim=1) / count).pow(1.0 / self.p)  # (B, D)
        return pooled / torch.linalg.norm(pooled, dim=-1, keepdim=True).clamp_min(1e-12)

    def score(self, q: np.ndarray, tile_desc: np.ndarray, level: float) -> np.ndarray:
        return (np.asarray(tile_desc, np.float32) @ np.asarray(q, np.float32)).astype(np.float32)
