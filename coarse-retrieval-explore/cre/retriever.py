"""Two-stage coarse retriever (CONTRACTS.md section 7).

Steps: (1) level and search disc, (2) global scores and order, (3) shortlist, (4) rerank and fuse,
(5) greedy NMS. Without a reranker, step 5 is the serve loop of submission/code/sd/localise.py candidates().
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional

import numpy as np

from . import config
from .index import FeatureStore, TileIndex
from .pca import PCAModel, project_patches, project_valid
from .rerankers.base import Reranker
from .scorers.base import GlobalScorer
from .types import Candidate, Query, RetrievalResult, TokenBundle
from .vendor.geo import local_to_latlon


def _zscore(x: np.ndarray) -> np.ndarray:
    """z-score within the vector; non-finite entries take the minimum finite value; std 0 -> zeros."""
    x = np.asarray(x, np.float64).reshape(-1)
    if x.size == 0:
        return x.copy()
    fin = np.isfinite(x)
    if not fin.any():
        return np.zeros_like(x)
    x = np.where(fin, x, x[fin].min())
    sd = x.std()
    if not np.isfinite(sd) or sd == 0.0:
        return np.zeros_like(x)
    return (x - x.mean()) / sd


def _greedy_nms(order: np.ndarray, e: np.ndarray, n: np.ndarray, nms_m: float, limit: int) -> List[int]:
    """Serve loop (localise.py candidates): walk `order`, keep an index when its squared distance to every kept
    index is greater than nms_m**2, stop after `limit` kept. Returns indices into e / n."""
    limit = int(limit)
    order = np.asarray(order, np.int64).reshape(-1)
    if limit < 1 or order.size == 0:
        return []
    thr = nms_m * nms_m
    cap = min(limit, order.size)
    ke = np.empty(cap, np.float64)
    kn = np.empty(cap, np.float64)
    kept: List[int] = []
    for i in order:
        c = len(kept)
        if c:
            d2 = (e[i] - ke[:c]) ** 2 + (n[i] - kn[:c]) ** 2
            if not np.all(d2 > thr):
                continue
        ke[c] = e[i]
        kn[c] = n[i]
        kept.append(int(i))
        if len(kept) >= limit:
            break
    return kept


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


class CoarseRetriever:
    def __init__(self, index: TileIndex, scorer: GlobalScorer, global_store: FeatureStore,
                 reranker: Optional[Reranker] = None, patch_store: Optional[FeatureStore] = None,
                 pca: Optional[PCAModel] = None, shortlist_n: int = 100, shortlist_nms: bool = False,
                 fuse_alpha: float = 1.0, top_k: int = config.TOP_K, nms_tiles: float = config.NMS_RADIUS_TILES):
        if reranker is not None and (patch_store is None or pca is None):
            raise ValueError("a reranker needs patch_store and pca")
        self.index = index
        self.scorer = scorer
        self.global_store = global_store
        self.reranker = reranker
        self.patch_store = patch_store
        self.pca = pca
        self.shortlist_n = int(shortlist_n)
        self.shortlist_nms = bool(shortlist_nms)
        self.fuse_alpha = float(fuse_alpha)
        self.top_k = int(top_k)
        self.nms_tiles = float(nms_tiles)

    def retrieve(self, query: Query, bundle: TokenBundle, max_k: Optional[int] = None,
                 debug: bool = False) -> RetrievalResult:
        t_all = time.perf_counter()
        limit = int(self.top_k if max_k is None else max_k)
        layer = self.scorer.layer
        g = float(query.level)
        tile_m = config.TILE_PX * g
        ce, cn = query.centre_offset_m

        # 1. level and disc
        radius = config.SEARCH_RADIUS_M + config.SEARCH_MARGIN_M + math.hypot(ce, cn) + tile_m / 2
        rows, e, n = self.index.disc(g, query.lat_sc, query.lon_sc, radius)
        e = np.asarray(e, np.float64)
        n = np.asarray(n, np.float64)

        # 2. global scores and order (np.argsort(-s), as in serve)
        if rows.size:
            q = self.scorer.encode_bundle(bundle)
            s = np.asarray(self.scorer.score(q, self.global_store.rows(rows), g), np.float32)
        else:
            s = np.zeros(0, np.float32)
        gorder = np.argsort(-s).astype(np.int64)
        t_global = _ms(t_all)

        # 3. shortlist (reranker only)
        t = time.perf_counter()
        nms_m = self.nms_tiles * tile_m
        if self.reranker is not None and rows.size:
            if self.shortlist_nms:
                sl = np.asarray(_greedy_nms(gorder, e, n, nms_m, self.shortlist_n), np.int64)
            else:
                sl = gorder[: self.shortlist_n].astype(np.int64)
        else:
            sl = np.zeros(0, np.int64)
        t_short = _ms(t)

        # 4. rerank and fuse; build the pre-NMS order and the (shifted) positions
        t = time.perf_counter()
        rr = None
        sh_fused = sh_rr = sh_off = None
        if self.reranker is not None and rows.size:
            pm = self.patch_store.manifest
            pl = int(pm.get("layer") or layer)
            k = int(pm["pca"]["k"])
            pool = int(pm.get("pool") or 1)
            q_patches = project_patches(bundle.patches[pl], self.pca, k, pool)
            q_valid = project_valid(bundle.patch_valid, pool)
            tiles = self.patch_store.rows(rows[sl])
            cell_m = config.DINO_PATCH * pool * g
            rr = self.reranker.rerank(q_patches, q_valid, tiles, cell_m, debug=debug)
            scores_rr = np.asarray(rr.scores, np.float64)
            fused = self.fuse_alpha * _zscore(s[sl]) + (1.0 - self.fuse_alpha) * _zscore(scores_rr)
            f_ord = np.argsort(-fused, kind="stable")
            sh_pos = sl[f_ord]
            sh_fused = fused[f_ord]
            sh_rr = scores_rr[f_ord]
            sh_off = None if rr.offsets_m is None else np.asarray(rr.offsets_m, np.float64)[f_ord]
            rest = gorder[~np.isin(gorder, sl)]
            ord_pos = np.concatenate([sh_pos, rest]).astype(np.int64)
            order_fused = np.concatenate([sh_fused, np.full(rest.size, np.nan)])
        else:
            ord_pos = gorder
            order_fused = np.full(gorder.size, np.nan)
        n_sh = sl.size if rr is not None else 0
        e_ord = e[ord_pos].copy()
        n_ord = n[ord_pos].copy()
        if sh_off is not None:
            e_ord[:n_sh] += sh_off[:, 0]
            n_ord[:n_sh] += sh_off[:, 1]
        t_rerank = _ms(t)

        # 5. NMS over the pre-NMS order
        t = time.perf_counter()
        kept = _greedy_nms(np.arange(ord_pos.size, dtype=np.int64), e_ord, n_ord, nms_m, limit)
        cands: List[Candidate] = []
        for rank, j in enumerate(kept, 1):
            p = int(ord_pos[j])
            row = int(rows[p])
            tl = float(self.index.lat[row])
            to = float(self.index.lon[row])
            lat, lon = tl, to
            off = None
            rr_score = None
            fused_v = float(s[p])                      # without a reranker the final order is the global order
            if rr is not None:
                fused_v = float("nan")
            if rr is not None and j < n_sh:
                rr_score = float(sh_rr[j])
                fused_v = float(sh_fused[j])
                if sh_off is not None:
                    off = (float(sh_off[j, 0]), float(sh_off[j, 1]))
                    lat, lon = local_to_latlon(off[0], off[1], tl, to)
            cands.append(Candidate(rank=rank, row=row, lat=float(lat), lon=float(lon), tile_lat=tl, tile_lon=to,
                                   level=g, global_score=float(s[p]), rerank_score=rr_score,
                                   fused_score=fused_v, offset_m=off))
        t_nms = _ms(t)

        dbg: Dict[str, object] = {}
        if debug:
            dbg["shortlist_pos"] = sl.copy()           # disc positions, global-score order
            if rr is not None:
                dbg["reranker"] = dict(rr.debug)       # arrays indexed by shortlist position (global order)

        timings = {"global": t_global, "shortlist": t_short, "rerank": t_rerank, "nms": t_nms,
                   "total": _ms(t_all)}
        return RetrievalResult(
            frame_id=query.frame_id,
            level=g,
            tile_m=float(tile_m),
            disc_rows=rows.astype(np.int64),
            disc_scores=s,
            order_rows=rows[ord_pos].astype(np.int64),
            order_fused=np.asarray(order_fused, np.float64),
            shortlist_rows=rows[sl].astype(np.int64) if rr is not None else np.zeros(0, np.int64),
            candidates=cands,
            timings_ms=timings,
            debug=dbg,
        )
