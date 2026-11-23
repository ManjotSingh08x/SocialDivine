"""Whitened PCA on DINOv3 features and patch projection (CONTRACTS.md section 4)."""
from __future__ import annotations

from typing import Union

import numpy as np
import torch

Array = Union[np.ndarray, torch.Tensor]


class PCAModel:
    def __init__(self, mean: np.ndarray, components: np.ndarray, eigvals: np.ndarray, n: int = 0):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.components = np.asarray(components, dtype=np.float32)  # (Kmax, D), rows = eigenvectors
        self.eigvals = np.asarray(eigvals, dtype=np.float32)        # (Kmax,), descending
        self.n = int(n)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            np.savez(f, mean=self.mean, components=self.components, eigvals=self.eigvals,
                     n=np.int64(self.n))

    @staticmethod
    def load(path: str) -> "PCAModel":
        with np.load(path) as z:
            return PCAModel(z["mean"], z["components"], z["eigvals"], int(z["n"]) if "n" in z.files else 0)

    def transform(self, x: Array, k: int, whiten: bool = True) -> Array:
        """(..., D) -> (..., k): ((x - mean) @ comp[:k].T) / sqrt(eigvals[:k] + 1e-6) if whiten.
        Computes in float64 for float64 input, float32 otherwise. Same type in and out."""
        if k < 1 or k > self.components.shape[0]:
            raise ValueError(f"k={k} outside 1..{self.components.shape[0]}")
        if isinstance(x, torch.Tensor):
            dt = torch.float64 if x.dtype == torch.float64 else torch.float32
            mean = torch.as_tensor(self.mean, dtype=dt, device=x.device)
            comp = torch.as_tensor(self.components[:k], dtype=dt, device=x.device)
            y = (x.to(dt) - mean) @ comp.T
            if whiten:
                ev = torch.as_tensor(self.eigvals[:k], dtype=dt, device=x.device)
                y = y / torch.sqrt(ev + 1e-6)
            return y
        xa = np.asarray(x)
        dt = np.float64 if xa.dtype == np.float64 else np.float32
        y = (xa.astype(dt) - self.mean.astype(dt)) @ self.components[:k].astype(dt).T
        if whiten:
            y = y / np.sqrt(self.eigvals[:k].astype(dt) + 1e-6)
        return y.astype(dt, copy=False)


class CovAccumulator:
    """Streaming mean and covariance in float64 on any torch device."""

    def __init__(self, dim: int, device: str = "cpu"):
        self.dim = int(dim)
        self.device = device
        self.s = torch.zeros(self.dim, dtype=torch.float64, device=device)
        self.ss = torch.zeros(self.dim, self.dim, dtype=torch.float64, device=device)
        self.n = 0

    def update(self, x: torch.Tensor) -> None:
        x = torch.as_tensor(x).reshape(-1, self.dim).to(device=self.device, dtype=torch.float64)
        self.s += x.sum(dim=0)
        self.ss += x.T @ x
        self.n += int(x.shape[0])

    def finalize(self, kmax: int) -> PCAModel:
        if self.n < 2:
            raise ValueError("need at least 2 samples")
        if not 1 <= kmax <= self.dim:
            raise ValueError(f"kmax={kmax} outside 1..{self.dim}")
        n = float(self.n)
        # eigh on the CPU: on a 6 GB GPU the workspace for an 8192-dim (VLAD) covariance does not fit
        mean = self.s.cpu() / n
        cov = (self.ss.cpu() - n * torch.outer(mean, mean)) / (n - 1)
        cov = 0.5 * (cov + cov.T)
        evals, evecs = torch.linalg.eigh(cov)
        order = torch.argsort(evals, descending=True)
        evals = evals[order][:kmax].clamp_min(0.0)
        comps = evecs[:, order][:, :kmax].T
        return PCAModel(
            mean=mean.cpu().numpy().astype(np.float32),
            components=comps.cpu().numpy().astype(np.float32),
            eigvals=evals.cpu().numpy().astype(np.float32),
            n=self.n,
        )


def project_patches(patches: Array, pca: PCAModel, k: int, pool: int) -> Array:
    """(..., h, w, D) raw -> transform(k, whiten) -> average-pool pool x pool cells (floor h/pool, w/pool,
    remainder cropped at bottom/right) -> L2-normalise each cell. numpy in -> numpy float32 out,
    torch in -> torch float32 out. The SAME function builds patch stores and projects query patches."""
    if pool < 1:
        raise ValueError("pool must be >= 1")
    is_t = isinstance(patches, torch.Tensor)
    h, w = patches.shape[-3], patches.shape[-2]
    hp, wp = h // pool, w // pool
    if hp < 1 or wp < 1:
        raise ValueError(f"grid {h}x{w} too small for pool {pool}")
    x = patches[..., : hp * pool, : wp * pool, :]
    y = pca.transform(x, k, whiten=True)
    if pool > 1:
        lead = tuple(y.shape[:-3])
        kk = y.shape[-1]
        y = y.reshape(*lead, hp, pool, wp, pool, kk)
        y = y.mean(dim=(-4, -2)) if is_t else y.mean(axis=(-4, -2))
    if is_t:
        nrm = torch.sqrt((y * y).sum(dim=-1, keepdim=True))
        return (y / nrm.clamp_min(1e-12)).float()
    nrm = np.sqrt((y * y).sum(axis=-1, keepdims=True))
    return (y / np.maximum(nrm, 1e-12)).astype(np.float32)


def project_valid(valid: Array, pool: int) -> Array:
    """(..., h, w) bool -> (..., h//pool, w//pool): a cell is valid if >= half of its patches are valid."""
    is_t = isinstance(valid, torch.Tensor)
    v = valid.bool() if is_t else np.asarray(valid).astype(bool)
    h, w = v.shape[-2], v.shape[-1]
    hp, wp = h // pool, w // pool
    v = v[..., : hp * pool, : wp * pool]
    lead = tuple(v.shape[:-2])
    v = v.reshape(*lead, hp, pool, wp, pool)
    cnt = v.sum(dim=(-3, -1)) if is_t else v.sum(axis=(-3, -1))
    return cnt * 2 >= pool * pool
