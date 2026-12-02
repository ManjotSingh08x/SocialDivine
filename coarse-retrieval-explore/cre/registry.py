"""Pipeline configs (configs/<id>.json, CONTRACTS.md section 7) and the retriever factory.

Only tune-split queries are used to prepare the scorer. Test frames are never read here.
"""
from __future__ import annotations

import glob
import json
import os
from typing import List, Tuple

from . import config
from .ext import load_ext_query
from .index import FeatureStore, TileIndex
from .pca import PCAModel
from .levels import POLICIES, make_policy
from .qcache import cache_dir_name, load_frames, load_query
from .rerankers import RERANKER_TYPES
from .retriever import CoarseRetriever
from .scorers import SCORER_TYPES
from .scorers.fused import ConcatStore, FusedScorer

DEFAULTS = {
    "reranker": None,
    "shortlist_n": 100,
    "shortlist_nms": False,
    "fuse_alpha": 1.0,
    "top_k": config.TOP_K,
    "nms_tiles": config.NMS_RADIUS_TILES,
    "level_policy": "nearest",
    "notes": "",
}


def _with_defaults(cfg: dict) -> dict:
    out = dict(cfg)
    for k, v in DEFAULTS.items():
        out.setdefault(k, v)
    return out


def _validate(cfg: dict, where: str) -> dict:
    for key in ("id", "aspect", "scorer"):
        if key not in cfg:
            raise ValueError(f"{where}: missing key {key!r}")
    if cfg["aspect"] not in config.ASPECTS:
        raise ValueError(f"{where}: aspect {cfg['aspect']!r} not in {config.ASPECTS}")
    if cfg["scorer"].get("type") not in SCORER_TYPES and cfg["scorer"].get("type") != "fuse":
        raise ValueError(f"{where}: scorer type {cfg['scorer'].get('type')!r} not in {sorted(SCORER_TYPES)}")
    if cfg.get("level_policy", "nearest") not in POLICIES:
        raise ValueError(f"{where}: level_policy {cfg.get('level_policy')!r} not in {sorted(POLICIES)}")
    rr = cfg.get("reranker")
    if rr is not None and rr.get("type") not in RERANKER_TYPES:
        raise ValueError(f"{where}: reranker type {rr.get('type')!r} not in {sorted(RERANKER_TYPES)}")
    return cfg


def load_config(path: str) -> dict:
    """Read one pipeline config and fill in the optional keys with their defaults."""
    with open(path) as f:
        cfg = json.load(f)
    return _validate(_with_defaults(cfg), path)


def list_configs(configs_dir: str) -> List[str]:
    """Sorted absolute paths of the *.json pipeline configs in configs_dir."""
    return sorted(os.path.abspath(p) for p in glob.glob(os.path.join(configs_dir, "*.json")))


def _check_store(store: FeatureStore, index: TileIndex) -> None:
    store.check(index.tiles_sha1, index.priors_sha1)
    if store.shape[0] != len(index.tiles):
        raise ValueError(f"store {store.name} has {store.shape[0]} rows, tiles.npy has {len(index.tiles)}")


def load_cfg_query(processed_dir: str, cfg: dict, frame_id: str, levels):
    """(Query, TokenBundle) for one frame under the config's aspect and level policy.

    nearest: the cached query as built. Another policy: squash / pad previews do not depend on the level, so only
    query.level is re-chosen; native previews are resampled to the level, so they come from queries/native@<policy>/
    (scripts/build_query_features.py --level-policy)."""
    q, b = _load_cfg_query_tokens(processed_dir, cfg, frame_id, levels)
    names = ext_names(cfg["scorer"])
    if names:  # external descriptors of the same preview (cre/ext), one per ext part
        cache = cache_dir_name(cfg["aspect"], cfg.get("level_policy", "nearest")) if cfg["aspect"] == "native" \
            else cfg["aspect"]
        b.ext = {n: load_ext_query(processed_dir, n, cache, frame_id) for n in names}
    return q, b


def ext_names(sc: dict) -> List[str]:
    """Names of the ext scorers in a scorer dict (fused parts included)."""
    if sc.get("type") == "fuse":
        return [n for p in sc["parts"] for n in ext_names(p)]
    return [sc["name"]] if sc.get("type") == "ext" else []


def _load_cfg_query_tokens(processed_dir: str, cfg: dict, frame_id: str, levels):
    policy = cfg.get("level_policy", "nearest")
    aspect = cfg["aspect"]
    if policy == "nearest":
        return load_query(processed_dir, aspect, frame_id)
    if aspect == "native":
        return load_query(processed_dir, aspect, frame_id, cache_name=cache_dir_name(aspect, policy))
    q, b = load_query(processed_dir, aspect, frame_id)
    q.level = float(make_policy(policy, levels).choose(q.preview_gsd))
    return q, b


def build_scorer(sc: dict, processed_dir: str, index: TileIndex):
    """(scorer, its tile store) from a config "scorer" dict. type "fuse" takes "parts": a list of scorer dicts,
    each with an extra "weight"; its store is the ConcatStore of the parts' stores."""
    stype = sc["type"]
    if stype == "fuse":
        parts, stores, weights = [], [], []
        for p in sc["parts"]:
            p = dict(p)
            weights.append(float(p.pop("weight", 1.0)))
            s, st = build_scorer(p, processed_dir, index)
            parts.append(s)
            stores.append(st)
        return FusedScorer(parts, weights), ConcatStore(stores)
    params = {k: v for k, v in sc.items() if k != "type"}
    if stype == "vlad":
        params.setdefault("models_dir", os.path.join(processed_dir, config.MODELS_SUBDIR))
    scorer = SCORER_TYPES[stype](**params)
    store = FeatureStore(processed_dir, scorer.store_name())
    _check_store(store, index)
    if stype == "ext":
        scorer.dim = store.shape[1]
    return scorer, store


def build_retriever(cfg: dict, processed_dir: str = config.PROCESSED_DIR,
                    device: str = "cpu") -> Tuple[CoarseRetriever, dict]:
    """Build the CoarseRetriever of one pipeline config. Returns (retriever, info) where info holds the store
    manifests (info["stores"]) and the number of tune queries used to prepare the scorer."""
    cfg = _validate(_with_defaults(cfg), str(cfg.get("id", "?")))

    # scorer, tiles and global store
    index = TileIndex(processed_dir)
    scorer, global_store = build_scorer(cfg["scorer"], processed_dir, index)

    # scorer preparation: tune-split queries only
    tune_desc = []
    for fr in load_frames(processed_dir):
        if fr.split != "tune":
            continue
        _, bundle = load_cfg_query(processed_dir, cfg, fr.frame_id, index.levels)
        tune_desc.append(scorer.encode_bundle(bundle))
    if not tune_desc:
        raise ValueError(f"no tune-split queries for aspect {cfg['aspect']!r} in {processed_dir}")
    scorer.prepare(global_store, index.level, tune_desc)

    # reranker, patch store and query-side PCA
    reranker = patch_store = pca = None
    stores = {global_store.name: global_store.manifest}
    if cfg["reranker"]:
        rc = cfg["reranker"]
        rparams = dict(rc.get("params", {}))
        if rc["type"] in ("chamfer", "grid"):
            rparams.setdefault("device", device)
        reranker = RERANKER_TYPES[rc["type"]](**rparams)
        patch_store = FeatureStore(processed_dir, rc["store"])
        _check_store(patch_store, index)
        pca_name = patch_store.manifest["pca"]["model"]
        pca = PCAModel.load(os.path.join(processed_dir, config.MODELS_SUBDIR, pca_name + ".npz"))
        if pca.components.shape[0] < int(patch_store.manifest["pca"]["k"]):
            raise ValueError(f"{pca_name} has fewer components than the patch store's k")
        stores[patch_store.name] = patch_store.manifest

    retriever = CoarseRetriever(
        index, scorer, global_store,
        reranker=reranker, patch_store=patch_store, pca=pca,
        shortlist_n=cfg["shortlist_n"], shortlist_nms=cfg["shortlist_nms"],
        fuse_alpha=cfg["fuse_alpha"], top_k=cfg["top_k"], nms_tiles=cfg["nms_tiles"],
    )
    info = {
        "id": cfg["id"],
        "n_tune": len(tune_desc),
        "n_tiles": int(len(index.tiles)),
        "levels": index.levels,
        "stores": stores,
    }
    return retriever, info
