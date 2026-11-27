"""Candidate pools rebuilt from the DSMAC caches (results/<split>/<cfg>+dsmac/cache/<frame_id>.npz).

A pool is the ordered, NMS-ed candidate list of one (config, variant), cut at `top`. No retrieval is rerun:
scripts/rerank_dsmac.rank_variant reproduces the order exactly from the cached pipeline candidates and DSMAC peaks.
Positions are metres east/north of the frame's prior; a hit is a position within half a tile of the true centre.
"""
from __future__ import annotations

import os
import sys

import numpy as np

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
_CRE = os.path.dirname(_SCRIPTS)
if _CRE not in sys.path:
    sys.path.insert(0, _CRE)



def rank_variant(c, name):
    """scripts/rerank_dsmac.rank_variant, imported lazily (that module pulls torch and the retrieval stack)."""
    from rerank_dsmac import rank_variant as rv
    return rv(c, name)


def nms(*a, **k):
    from rerank_dsmac import nms as f
    return f(*a, **k)

TOP = 128
# pool name -> (config id, variant); "frozen" means the config's frozen DSMAC variant
POOLS = {
    "c2_all:base": ("c2_all", "base"),
    "c2_all:dsmac": ("c2_all", "frozen"),
    "c2_heldout:base": ("c2_heldout", "base"),
    "c2_heldout:dsmac": ("c2_heldout", "frozen"),
    "c0_all:dsmac": ("c0_all", "frozen"),
    "c0_heldout:dsmac": ("c0_heldout", "frozen"),
}
CONFIGS = ("c2_all", "c2_heldout", "c0_all", "c0_heldout")


def frozen_variants(frozen_dir, configs=CONFIGS):
    """{cfg: variant} from configs/caevl/frozen/<cfg>+dsmac.json."""
    import json
    out = {}
    for c in configs:
        with open(os.path.join(frozen_dir, f"{c}+dsmac.json")) as f:
            out[c] = json.load(f)["variant"]
    return out


def cache_path(cache_dir, frame_id):
    return os.path.join(cache_dir, frame_id + ".npz")


def truth_of(cache_dirs, frame_id):
    """(true_e, true_n, tile_m) of a frame: identical in every config's cache, read from the first."""
    cfg = next(iter(cache_dirs))
    with np.load(cache_path(cache_dirs[cfg], frame_id)) as c:
        return float(c["true_e"]), float(c["true_n"]), float(c["tile_m"])


def build_pools(cache_dirs, variants, frame_id, top=TOP, pools=None):
    """cache_dirs: {cfg: cache dir}; variants: {cfg: frozen DSMAC variant}.
    -> {pool_name: dict(e, n, hit, pool_rank, tile_m)} with pool_rank 1-based, e/n float64 arrays (<= top entries).
    Pools whose config is missing from cache_dirs are skipped."""
    pools = POOLS if pools is None else pools
    out, loaded = {}, {}
    for name, (cfg, var) in pools.items():
        if cfg not in cache_dirs:
            continue
        if cfg not in loaded:
            with np.load(cache_path(cache_dirs[cfg], frame_id)) as c:
                loaded[cfg] = {k: c[k] for k in c.files}
        c = loaded[cfg]
        e, n = rank_variant(c, variants[cfg] if var == "frozen" else var)
        e = np.asarray(e, np.float64)[:top]
        n = np.asarray(n, np.float64)[:top]
        half = float(c["tile_m"]) / 2
        hit = np.hypot(e - float(c["true_e"]), n - float(c["true_n"])) <= half
        out[name] = dict(e=e, n=n, hit=hit, pool_rank=np.arange(1, len(e) + 1), tile_m=float(c["tile_m"]))
    return out


def unique_positions(pools, tol_m=1.0):
    """Dedupe positions across pools at tol_m (grid rounding, first occurrence wins).
    -> (pos [U, 2] float64 (e, n), {pool_name: int array of indices into pos, one per pool entry})."""
    key_to_idx, pos, index = {}, [], {}
    for name, p in pools.items():
        idx = np.empty(len(p["e"]), np.int64)
        for i, (e, n) in enumerate(zip(p["e"], p["n"])):
            k = (int(round(e / tol_m)), int(round(n / tol_m)))
            j = key_to_idx.get(k)
            if j is None:
                j = key_to_idx[k] = len(pos)
                pos.append((e, n))
            idx[i] = j
        index[name] = idx
    return np.asarray(pos, np.float64).reshape(-1, 2), index
