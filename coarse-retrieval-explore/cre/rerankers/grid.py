"""Grid reranker: sliding cross-correlation of the query grid over the tile grid.

Geometry. The query is centred on the tile. With size differences d_y = gh - hq and d_x = gw - wq, the exact
centring offset is d/2, which is a half-integer when d is odd. We place the query at the integer offset
base = floor(d / 2) and record the residual r = d/2 - base in {0, 0.5}. Query cell (u, v) then maps to tile cell
(u + base_y + dy, v + base_x + dx), where (dy, dx) is the integer shift. The query centre sits at
tile centre + (dy - r_y, dx - r_x) cells, with rows growing south. So the metric offset (east, north) is
((dx - r_x) * cell_m, -(dy - r_y) * cell_m). A centred pair with an odd size difference therefore gets a
half-cell offset, which is the true geometry of the placement.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..types import RerankOutput
from .base import Reranker


class GridReranker(Reranker):
    type_name = "grid"

    def __init__(self, max_shift=None, min_overlap: float = 0.5, psr: bool = False, device: str = "cpu"):
        super().__init__(max_shift=max_shift, min_overlap=min_overlap, psr=psr, device=device)
        self.max_shift = None if max_shift is None else int(max_shift)
        self.min_overlap = float(min_overlap)
        self.psr = bool(psr)
        self.device = device

    def rerank(self, q: np.ndarray, q_valid: np.ndarray, tiles: np.ndarray, cell_m: float,
               debug: bool = False) -> RerankOutput:
        hq, wq, k = q.shape
        N, gh, gw, _ = tiles.shape
        S = self.max_shift if self.max_shift is not None else max(gh, gw)
        side = 2 * S + 1
        base_y, base_x = (gh - hq) // 2, (gw - wq) // 2          # floor, works for negative differences
        r_y, r_x = 0.5 * ((gh - hq) % 2), 0.5 * ((gw - wq) % 2)  # half-cell residuals

        if N == 0:
            return RerankOutput(scores=np.zeros(0, np.float32), offsets_m=np.zeros((0, 2)),
                                debug={"corr": np.zeros((0, side, side), np.float32),
                                       "peak": np.zeros((0, 2), np.int64)} if debug else {})

        dev = torch.device(self.device)
        # zero padding so that every shift in [-S, S] is representable; out-of-tile cells add nothing
        py = max(S - base_y, base_y + S + hq - gh, 0)
        px = max(S - base_x, base_x + S + wq - gw, 0)

        valid_f = torch.from_numpy(np.asarray(q_valid, dtype=np.float32)).to(dev)            # (hq, wq)
        qm = torch.from_numpy(np.ascontiguousarray(q, dtype=np.float32)).to(dev) * valid_f[..., None]
        kernel = qm.permute(2, 0, 1)[None]                                                   # (1, k, hq, wq)
        tt = torch.from_numpy(np.ascontiguousarray(tiles, dtype=np.float32)).to(dev).permute(0, 3, 1, 2)

        def window(x):  # slice the padded correlation so index [a, b] is shift (a - S, b - S)
            return x[..., base_y - S + py: base_y + S + py + 1, base_x - S + px: base_x + S + px + 1]

        # dot products: corr[n, a, b] = sum over valid query cells inside the tile of <q, t>
        corr = window(F.conv2d(tt, kernel, padding=(py, px)))[:, 0]                          # (N, side, side)
        # overlap counts: how many valid query cells land inside the tile at each shift
        ones = torch.ones((1, 1, gh, gw), dtype=torch.float32, device=dev)
        count = window(F.conv2d(ones, valid_f[None, None], padding=(py, px)))[0, 0]          # (side, side)

        n_valid = float(valid_f.sum().item())
        ok = (count > 0) & (count >= self.min_overlap * n_valid)
        c = corr / count.clamp(min=1.0)
        c = torch.where(ok[None], c, torch.full_like(c, float("-inf")))

        flat_c = c.reshape(N, side * side)
        best = flat_c.argmax(dim=1)
        peak = flat_c.gather(1, best[:, None])[:, 0]                                          # (N,)
        peak_y = torch.div(best, side, rounding_mode="floor")
        peak_x = best % side

        if self.psr:
            finite = torch.isfinite(flat_c)
            ys = torch.arange(side, device=dev).repeat_interleave(side)
            xs = torch.arange(side, device=dev).repeat(side)
            in_win = ((ys[None] - peak_y[:, None]).abs() <= 1) & ((xs[None] - peak_x[:, None]).abs() <= 1)
            outside = finite & ~in_win
            n_out = outside.sum(dim=1).clamp(min=1).float()
            safe = torch.where(outside, flat_c, torch.zeros_like(flat_c))
            mean = safe.sum(dim=1) / n_out
            var = (torch.where(outside, (flat_c - mean[:, None]) ** 2, torch.zeros_like(flat_c))).sum(dim=1) / n_out
            psr = (peak - mean) / (var.sqrt() + 1e-6)
            psr = torch.where(outside.sum(dim=1) > 0, psr, torch.zeros_like(psr))
            score = torch.where(torch.isfinite(peak), psr, peak)
        else:
            score = peak

        dy = peak_y.cpu().numpy().astype(np.int64) - S
        dx = peak_x.cpu().numpy().astype(np.int64) - S
        east = (dx - r_x) * float(cell_m)
        north = -(dy - r_y) * float(cell_m)
        offsets = np.stack([east, north], axis=1).astype(np.float64)

        out_debug: dict = {}
        if debug:
            corr_np = c.cpu().numpy().astype(np.float32)
            corr_np[~np.isfinite(corr_np)] = np.nan
            out_debug["corr"] = corr_np
            out_debug["peak"] = np.stack([dy, dx], axis=1)
        return RerankOutput(scores=score.cpu().numpy().astype(np.float32), offsets_m=offsets, debug=out_debug)
