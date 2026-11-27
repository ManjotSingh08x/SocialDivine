"""NetVLAD-style global scorer (CONTRACTS.md section 5). Fitting helpers and encoder share raw_vlad().

Pipeline: patches -> PCA whitened k_in -> L2 per patch -> hard assignment to C centroids (cosine) -> sum of residuals
per cluster over valid patches -> intra-normalise per cluster -> flatten -> L2 -> PCA whitened d_out (vladproj) -> L2.
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np
import torch

from .. import config
from ..pca import PCAModel
from .base import GlobalScorer


def _l2(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return x / torch.linalg.norm(x, dim=dim, keepdim=True).clamp_min(1e-12)


def spherical_kmeans(x: torch.Tensor, clusters: int, iters: int = 30, seed: int = 0) -> torch.Tensor:
    """Cosine k-means on the rows of x (n, k). k-means++ seeding with a CPU generator seeded by `seed`.
    Empty clusters are re-seeded deterministically with the points least similar to their current centroid.
    Returns unit-norm centroids (clusters, k) on the device of x."""
    x = _l2(x.float())
    n = x.shape[0]
    if clusters > n:
        raise ValueError(f"spherical_kmeans: {clusters} clusters from {n} points")
    gen = torch.Generator().manual_seed(int(seed))
    chosen = [int(torch.randint(n, (1,), generator=gen).item())]
    best = x @ x[chosen[0]]                                  # max cosine to chosen centres
    for _ in range(1, clusters):
        d2 = (1.0 - best).clamp_min(0.0).double().cpu()
        if not torch.isfinite(d2).all() or d2.sum() <= 0:
            probs = torch.ones(n, dtype=torch.float64)
        else:
            probs = d2
        idx = int(torch.multinomial(probs, 1, generator=gen).item())
        chosen.append(idx)
        best = torch.maximum(best, x @ x[idx])
    c = _l2(x[chosen].clone())

    for _ in range(iters):
        sim = x @ c.T                                        # (n, C)
        best_sim, assign = sim.max(dim=1)
        onehot = torch.nn.functional.one_hot(assign, clusters).to(x.dtype)   # (n, C)
        counts = onehot.sum(0)                               # (C,)
        new = onehot.T @ x                                   # (C, k)
        empty = counts == 0
        if empty.any():
            far = torch.argsort(best_sim)                    # least similar points first (deterministic)
            ne = int(empty.sum())
            new[empty] = x[far[:ne]]
        new = _l2(new)
        if torch.allclose(new, c, atol=1e-7):
            c = new
            break
        c = new
    return c


def raw_vlad(xproj: torch.Tensor, valid: Optional[torch.Tensor], centroids: torch.Tensor) -> torch.Tensor:
    """xproj (B, P, k) L2-normalised, valid (B, P) bool or None, centroids (C, k) -> (B, C*k) L2-normalised VLAD.
    Each valid patch is hard-assigned to its most cosine-similar centroid; residuals are summed per cluster,
    each cluster is L2-normalised (zero clusters stay zero), then the flattened vector is L2-normalised."""
    B, P, k = xproj.shape
    C = centroids.shape[0]
    x = xproj.float()
    c = centroids.to(device=x.device, dtype=x.dtype)
    if valid is None:
        v = torch.ones(B, P, dtype=x.dtype, device=x.device)
    else:
        v = valid.to(device=x.device, dtype=x.dtype)
    assign = (x @ c.T).argmax(dim=-1)                        # (B, P)
    onehot = torch.nn.functional.one_hot(assign, C).to(x.dtype) * v.unsqueeze(-1)   # (B, P, C), invalid -> 0
    resid = x - c[assign]                                    # (B, P, k)
    V = onehot.transpose(1, 2) @ resid                       # (B, C, k)
    V = V / torch.linalg.norm(V, dim=-1, keepdim=True).clamp_min(1e-12)
    return _l2(V.reshape(B, C * k))


class VladScorer(GlobalScorer):
    type_name = "vlad"

    def __init__(self, layer: int = 20, clusters: int = 32, k_in: int = 256, d_out: Optional[int] = 1024,
                 models_dir: Optional[str] = None, centre: bool = False, **params):
        super().__init__(layer=layer, clusters=int(clusters), k_in=int(k_in), d_out=d_out, centre=bool(centre),
                         **params)
        # centre=True: the CLS centring (per-level tile mean, tune-query mean), so every embedding in a fused
        # comparison is centred the same way. False keeps the plain dot product of the frozen v2 configs.
        self.centre = bool(centre)
        self._centring = None
        self.clusters = int(clusters)
        self.k_in = int(k_in)
        self.d_out = None if d_out is None else int(d_out)
        self.models_dir = models_dir or config.processed(config.MODELS_SUBDIR)
        self._pca: Optional[PCAModel] = None
        self._proj: Optional[PCAModel] = None
        self._centroids: Optional[np.ndarray] = None
        self._dev: Dict[str, torch.Tensor] = {}              # str(device) -> centroids on that device

    def store_name(self) -> str:
        return f"vlad_L{self.layer}_c{self.clusters}"

    def descriptor_dim(self) -> int:
        return self.d_out if self.d_out is not None else self.clusters * self.k_in

    def _path(self, name: str) -> str:
        return os.path.join(self.models_dir, name)

    def _load(self) -> None:
        if self._pca is not None:
            return
        self._pca = PCAModel.load(self._path(f"pca_L{self.layer}.npz"))
        with np.load(self._path(f"vocab_L{self.layer}_c{self.clusters}.npz")) as d:
            self._centroids = np.asarray(d["centroids"], np.float32)
        if self._centroids.shape != (self.clusters, self.k_in):
            raise ValueError(f"vocab centroids {self._centroids.shape}, expected {(self.clusters, self.k_in)}")
        if self.d_out is not None:
            self._proj = PCAModel.load(self._path(f"vladproj_L{self.layer}_c{self.clusters}.npz"))

    def _centroids_on(self, device: torch.device) -> torch.Tensor:
        key = str(device)
        if key not in self._dev:
            self._dev[key] = torch.from_numpy(self._centroids).to(device)
        return self._dev[key]

    def encode(self, cls: torch.Tensor, patches: torch.Tensor, valid: Optional[torch.Tensor]) -> torch.Tensor:
        self._load()
        device = patches.device
        x = patches.float()
        B, h, w, _ = x.shape
        xp = self._pca.transform(x, self.k_in, whiten=True)              # (B, h, w, k_in)
        xp = _l2(torch.as_tensor(xp, dtype=torch.float32, device=device)).reshape(B, h * w, self.k_in)
        v = None if valid is None else valid.reshape(B, h * w).to(device=device, dtype=torch.bool)
        vlad = raw_vlad(xp, v, self._centroids_on(device))               # (B, C*k_in)
        if self.d_out is None:
            return vlad
        out = self._proj.transform(vlad, self.d_out, whiten=True)
        out = torch.as_tensor(out, dtype=torch.float32, device=device)
        return _l2(out)

    def prepare(self, tile_store, tile_levels: np.ndarray, tune_query_desc) -> None:
        if not self.centre:
            return
        from .cls import ClsScorer
        self._centring = ClsScorer(layer=self.layer, centre=True)
        self._centring.prepare(tile_store, tile_levels, tune_query_desc)

    def score(self, q: np.ndarray, tile_desc: np.ndarray, level: float) -> np.ndarray:
        if self.centre:
            if self._centring is None:
                raise RuntimeError("VladScorer(centre=True): call prepare() before score()")
            return self._centring.score(q, tile_desc, level)
        return (np.asarray(tile_desc, np.float32) @ np.asarray(q, np.float32)).astype(np.float32)
