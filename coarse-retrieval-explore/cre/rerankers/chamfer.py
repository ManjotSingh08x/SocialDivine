"""Chamfer (MaxSim) reranker: mean over valid query cells of the best cosine against any tile cell."""
from __future__ import annotations

import numpy as np
import torch

from ..types import RerankOutput
from .base import Reranker


class ChamferReranker(Reranker):
    type_name = "chamfer"

    def __init__(self, symmetric: bool = False, device: str = "cpu"):
        super().__init__(symmetric=symmetric, device=device)
        self.symmetric = bool(symmetric)
        self.device = device

    def rerank(self, q: np.ndarray, q_valid: np.ndarray, tiles: np.ndarray, cell_m: float,
               debug: bool = False) -> RerankOutput:
        hq, wq = q_valid.shape
        N, gh, gw, k = tiles.shape
        flat = np.flatnonzero(q_valid.reshape(-1))   # valid query cells, row-major
        nq = flat.size
        if N == 0:
            return RerankOutput(scores=np.zeros(0, np.float32), offsets_m=None,
                                debug={"maxsim": np.zeros((0, hq, wq), np.float32)} if debug else {})
        if nq == 0:  # nothing to compare: every tile is equally uninformative
            scores = np.full(N, -np.inf, np.float32)
            return RerankOutput(scores=scores, offsets_m=None,
                                debug={"maxsim": np.full((N, hq, wq), np.nan, np.float32)} if debug else {})

        dev = torch.device(self.device)
        qv = torch.from_numpy(np.ascontiguousarray(q.reshape(-1, k)[flat], dtype=np.float32)).to(dev)
        tt = torch.from_numpy(np.ascontiguousarray(tiles.reshape(N, gh * gw, k), dtype=np.float32)).to(dev)

        s = torch.matmul(qv, tt.transpose(1, 2))          # (N, nq, gh*gw), broadcast over N
        best_q = s.max(dim=2).values                       # (N, nq): best tile cell per query cell
        score = best_q.mean(dim=1)
        if self.symmetric:
            best_t = s.max(dim=1).values                   # (N, gh*gw): best query cell per tile cell
            score = 0.5 * (score + best_t.mean(dim=1))

        scores = score.double().cpu().numpy().astype(np.float32)
        out_debug: dict = {}
        if debug:
            maxsim = np.full((N, hq * wq), np.nan, np.float32)
            maxsim[:, flat] = best_q.cpu().numpy()
            out_debug["maxsim"] = maxsim.reshape(N, hq, wq)
        return RerankOutput(scores=scores, offsets_m=None, debug=out_debug)
