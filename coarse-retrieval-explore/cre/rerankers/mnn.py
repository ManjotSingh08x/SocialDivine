"""Mutual-nearest-neighbour reranker: counts (or sums) query/tile cell pairs that pick each other."""
from __future__ import annotations

import numpy as np

from ..types import RerankOutput
from .base import Reranker


class MnnReranker(Reranker):
    type_name = "mnn"

    def __init__(self, tau: float = 0.0, weighted: bool = False):
        super().__init__(tau=tau, weighted=weighted)
        self.tau = float(tau)
        self.weighted = bool(weighted)

    def rerank(self, q: np.ndarray, q_valid: np.ndarray, tiles: np.ndarray, cell_m: float,
               debug: bool = False) -> RerankOutput:
        hq, wq = q_valid.shape
        N, gh, gw, k = tiles.shape
        flat = np.flatnonzero(q_valid.reshape(-1))
        nq = flat.size
        if N == 0 or nq == 0:
            scores = np.zeros(N, np.float32)
            return RerankOutput(scores=scores, offsets_m=None,
                                debug={"pairs": [np.zeros((0, 4), np.int64) for _ in range(N)]} if debug else {})

        qv = np.ascontiguousarray(q.reshape(-1, k)[flat], dtype=np.float32)
        tt = np.ascontiguousarray(tiles.reshape(N, gh * gw, k), dtype=np.float32)
        s = np.matmul(qv[None], tt.transpose(0, 2, 1))     # (N, nq, nt)

        j_best = s.argmax(axis=2)                          # (N, nq): tile cell per query cell
        i_best = s.argmax(axis=1)                          # (N, nt): query cell per tile cell
        back = np.take_along_axis(i_best, j_best, axis=1)  # (N, nq): query cell that the tile cell picks
        mutual = back == np.arange(nq)[None, :]
        s_ij = np.take_along_axis(s, j_best[:, :, None], axis=2)[:, :, 0]   # (N, nq)
        keep = mutual & (s_ij > self.tau)

        if self.weighted:
            scores = np.where(keep, s_ij, 0.0).sum(axis=1)
        else:
            scores = keep.sum(axis=1)
        scores = scores.astype(np.float32)

        out_debug: dict = {}
        if debug:
            pairs = []
            for n in range(N):
                ii = np.flatnonzero(keep[n])
                qy, qx = np.divmod(flat[ii], wq)
                ty, tx = np.divmod(j_best[n, ii], gw)
                pairs.append(np.stack([qy, qx, ty, tx], axis=1).astype(np.int64).reshape(-1, 4))
            out_debug["pairs"] = pairs
        return RerankOutput(scores=scores, offsets_m=None, debug=out_debug)
