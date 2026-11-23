"""CoarseRetriever, registry and the synthetic processed tree (CPU, synthetic data only, seconds).

build_synth() writes a tiny processed_dir; test_evaluate.py imports it.
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil

import numpy as np
import pytest

from cre import config, registry
from cre.index import FeatureStore, sha1_file
from cre.pca import PCAModel, project_patches
from cre.qcache import load_frames, load_query, save_query
from cre.registry import build_retriever, list_configs, load_config
from cre.scorers import ClsScorer
from cre.types import Query, TokenBundle
from cre.vendor.geo import approx_offsets_m, haversine_m, local_to_latlon, m_per_deg

D = 32            # descriptor / raw patch dimension
K = 8             # PCA dimension of the patch store
GRID = 16         # tile patch grid
QH, QW = 12, 12   # query patch grid (differs from the tile grid on purpose)
LAT0, LON0 = 27.0, 71.5
LEVELS = (1.13, 2.26)
CLS_STORE = "cls_L24"
PATCH_STORE = "patch_L24_pca8_g16"
REPO_CONFIGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _cfg(reranker=None, **kw):
    c = {"id": "t", "aspect": "squash", "scorer": {"type": "cls", "layer": 24, "centre": True},
         "reranker": reranker, "shortlist_n": 100, "shortlist_nms": False, "fuse_alpha": 1.0,
         "top_k": 16, "nms_tiles": 0.5, "notes": ""}
    c.update(kw)
    return c


def build_synth(root, n_tiles: int = 200, seed: int = 0) -> dict:
    """Write a tiny processed_dir under root/processed. Each frame's true tile is the tile under the footprint
    centre; its cached query is the tile's own descriptor and patches plus small noise, so retrieval succeeds."""
    rng = np.random.default_rng(seed)
    pd = os.path.join(str(root), "processed")
    for sub in ("devset/tune100", "devset/test400", "models"):
        os.makedirs(os.path.join(pd, sub), exist_ok=True)

    # tiles: [level, lat, lon, valid_frac, scene], level-major
    m_lat, m_lon = m_per_deg(LAT0)
    per = n_tiles // len(LEVELS)
    blocks = []
    for g in LEVELS:
        e = rng.uniform(-3000, 3000, per)
        nn = rng.uniform(-3000, 3000, per)
        blocks.append(np.stack([np.full(per, g), LAT0 + nn / m_lat, LON0 + e / m_lon,
                                np.ones(per), np.zeros(per)], axis=1))
    tiles = np.concatenate(blocks).astype(np.float64)
    N = tiles.shape[0]
    np.save(os.path.join(pd, "tiles.npy"), tiles)
    tiles_sha1 = sha1_file(os.path.join(pd, "tiles.npy"))

    cls_tile = _unit(rng.standard_normal((N, D)) + 3.0).astype(np.float32)   # shared offset, like real CLS
    raw = rng.standard_normal((N, GRID, GRID, D)).astype(np.float32)

    # frames: 4 tune, 3 test; the true tile is random per frame
    specs = [("tune", i) for i in range(4)] + [("test", i) for i in range(3)]
    frame_rows, meta = {"tune": [], "test": []}, {"tune": [], "test": []}
    frames_info = []
    queries = []
    for idx, (split, i) in enumerate(specs):
        fid = f"fr_{split}_{i}"
        g = LEVELS[idx % 2]
        rows_lvl = np.flatnonzero(np.isclose(tiles[:, 0], g))
        t = int(rng.choice(rows_lvl))
        ce, cn = (float(v) for v in rng.uniform(-40, 40, 2))
        lat_gt, lon_gt = local_to_latlon(-ce, -cn, tiles[t, 1], tiles[t, 2])
        lat_gt, lon_gt = float(lat_gt), float(lon_gt)
        d = rng.uniform(0, 800)
        th = rng.uniform(0, 2 * math.pi)
        lat_sc = lat_gt + d * math.cos(th) / m_lat
        lon_sc = lon_gt + d * math.sin(th) / m_lon
        prior = float(haversine_m(lat_sc, lon_sc, lat_gt, lon_gt))
        frame_rows[split].append({
            "frame_id": fid, "filename": fid + ".png", "split": split, "band": "lt150", "alt": 100.0,
            "lat_sc": lat_sc, "lon_sc": lon_sc, "lat_gt": lat_gt, "lon_gt": lon_gt, "prior_offset_m": prior,
            "centre_off_e": ce, "centre_off_n": cn, "debug": 1 if i == 0 else 0,
        })
        meta[split].append({"filename": fid + ".png", "lat_sc": f"{lat_sc:.6f}", "lon_sc": f"{lon_sc:.6f}",
                            "alt": "100", "yaw": "10", "lat_gtruth": f"{lat_gt:.8f}",
                            "lon_gtruth": f"{lon_gt:.8f}"})
        # cached query: the true tile's descriptor and patches plus noise
        cls_q = _unit(cls_tile[t] + 0.02 * rng.standard_normal(D)).astype(np.float32)
        patches_q = (raw[t, 2:2 + QH, 4:4 + QW] + 0.05 * rng.standard_normal((QH, QW, D))).astype(np.float32)
        query = Query(frame_id=fid, aspect="squash", preview=np.zeros((32, 32), np.uint8),
                      preview_valid=np.ones((32, 32), bool), preview_gsd=g, level=g,
                      centre_offset_m=(ce, cn), lat_sc=lat_sc, lon_sc=lon_sc)
        bundle = TokenBundle(grid=(QH, QW), cls={24: cls_q}, patches={24: patches_q},
                             patch_valid=np.ones((QH, QW), bool))
        save_query(pd, query, bundle)
        frames_info.append({"frame_id": fid, "split": split, "true_row": t, "level": g})
        queries.append(fid)

    # devset and metadata
    rows = sorted(frame_rows["tune"] + frame_rows["test"], key=lambda r: r["frame_id"])
    cols = ["frame_id", "filename", "split", "band", "alt", "lat_sc", "lon_sc", "lat_gt", "lon_gt",
            "prior_offset_m", "centre_off_e", "centre_off_n", "debug"]
    with open(os.path.join(pd, "devset", "frames.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: (f"{r[c]:.10f}" if isinstance(r[c], float) else r[c]) for c in cols})
    for split, sub in (("tune", "tune100"), ("test", "test400")):
        mcols = ["filename", "lat_sc", "lon_sc", "alt", "yaw", "lat_gtruth", "lon_gtruth"]
        with open(os.path.join(pd, "devset", sub, "metadata.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=mcols)
            w.writeheader()
            w.writerows(meta[split])
    priors_sha1 = sha1_file(os.path.join(pd, "devset", "frames.csv"))

    with open(os.path.join(pd, "map_index.json"), "w") as f:
        json.dump({"version": 1, "maps": [], "levels": list(LEVELS), "tile_px": 256, "stride_fraction": 0.5,
                   "scene_order": "newest", "priors_sha1": priors_sha1, "tiles_sha1": tiles_sha1}, f)

    # PCA (orthonormal components, Kmax = D) and the stores
    q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    pca = PCAModel(mean=(0.1 * rng.standard_normal(D)).astype(np.float32), components=q.T,
                   eigvals=np.linspace(3.0, 0.5, D), n=N)
    pca.save(os.path.join(pd, "models", "pca_L24.npz"))
    common = {"tiles_sha1": tiles_sha1, "priors_sha1": priors_sha1, "layer": 24, "l2": True,
              "vlad": None}
    w = FeatureStore.create(pd, CLS_STORE, (N, D), {**common, "name": CLS_STORE, "kind": "cls", "dim": D,
                                                     "grid": None, "pca": None, "pool": None})
    w.write(0, cls_tile)
    w.close()
    proj = project_patches(raw, pca, K, 1)
    w = FeatureStore.create(pd, PATCH_STORE, (N, GRID, GRID, K),
                            {**common, "name": PATCH_STORE, "kind": "patch", "dim": K, "grid": [GRID, GRID],
                             "pca": {"model": "pca_L24", "k": K}, "pool": 1})
    w.write(0, proj)
    w.close()

    return {"pd": pd, "tiles": tiles, "raw": raw, "cls_tile": cls_tile, "pca": pca,
            "frames": frames_info, "queries": queries}


@pytest.fixture
def synth(tmp_path):
    return build_synth(tmp_path)


def _frame(synth, split, i=0):
    fi = [f for f in synth["frames"] if f["split"] == split][i]
    return fi


def _load(pd, fid):
    return load_query(pd, "squash", fid)


# ---- (a) P0 equivalence ------------------------------------------------------------------------------------------

def _serve_candidates(index, store, mu_t, q_desc, g, ce, cn, lat_sc, lon_sc, top_k=16):
    """Local copy of submission/code/sd/localise.py candidates(), with the centred float32 level matrix."""
    sel = index.level_rows(g)
    T = np.asarray(store.rows(sel), dtype=np.float32)
    mu = T.mean(0).astype(np.float32)
    toks = (T - mu) / np.linalg.norm(T - mu, axis=-1, keepdims=True)
    toks = toks.astype(np.float32)
    lats, lons = index.lat[sel].copy(), index.lon[sel].copy()
    tile_m = config.TILE_PX * g
    e, n = approx_offsets_m(lats, lons, lat_sc, lon_sc)
    e, n = np.asarray(e), np.asarray(n)
    radius = config.SEARCH_RADIUS_M + config.SEARCH_MARGIN_M + math.hypot(ce, cn) + tile_m / 2
    near = np.flatnonzero(e * e + n * n <= radius * radius)
    qc = q_desc - mu_t
    qt = (qc / np.linalg.norm(qc)).astype(np.float32)
    scores = toks[near] @ qt
    order = near[np.argsort(-scores)]
    picked, nms = [], config.NMS_RADIUS_TILES * tile_m
    for i in order:
        if all((e[i] - e[j]) ** 2 + (n[i] - n[j]) ** 2 > nms * nms for j in picked):
            picked.append(i)
            if len(picked) >= top_k:
                break
    return [int(sel[i]) for i in picked], [float(lats[i]) for i in picked], [float(lons[i]) for i in picked]


def test_p0_matches_serve_candidates(synth):
    pd = synth["pd"]
    ret, _ = build_retriever(_cfg(), pd)
    index = ret.index
    store = FeatureStore(pd, CLS_STORE)
    enc = ClsScorer(layer=24)
    tune = [f["frame_id"] for f in synth["frames"] if f["split"] == "tune"]
    descs = []
    for fid in tune:
        _, b = _load(pd, fid)
        descs.append(enc.encode_numpy(b.cls[24], b.patches[24], b.patch_valid))
    mu_t = np.stack(descs).astype(np.float32).mean(0)

    rng = np.random.default_rng(1)
    for trial in range(8):
        g = LEVELS[trial % 2]
        ce, cn = (float(v) for v in rng.uniform(-60, 60, 2))
        lat_sc = LAT0 + float(rng.uniform(-0.02, 0.02))
        lon_sc = LON0 + float(rng.uniform(-0.02, 0.02))
        cls = _unit(rng.standard_normal(D) + 3.0).astype(np.float32)
        patches = rng.standard_normal((QH, QW, D)).astype(np.float32)
        valid = np.ones((QH, QW), bool)
        query = Query(frame_id=f"rq{trial}", aspect="squash", preview=np.zeros((32, 32), np.uint8),
                      preview_valid=np.ones((32, 32), bool), preview_gsd=g, level=g,
                      centre_offset_m=(ce, cn), lat_sc=lat_sc, lon_sc=lon_sc)
        bundle = TokenBundle(grid=(QH, QW), cls={24: cls}, patches={24: patches}, patch_valid=valid)
        res = ret.retrieve(query, bundle, max_k=16)

        q_desc = enc.encode_numpy(cls, patches, valid)
        rows, lats, lons = _serve_candidates(index, store, mu_t, q_desc, g, ce, cn, lat_sc, lon_sc)
        assert len(rows) > 1
        assert [c.row for c in res.candidates] == rows
        assert [c.rank for c in res.candidates] == list(range(1, len(rows) + 1))
        assert [c.lat for c in res.candidates] == lats
        assert [c.lon for c in res.candidates] == lons
        assert all(c.offset_m is None and c.rerank_score is None for c in res.candidates)


# ---- (b) reranker: shortlist size, fused ordering -----------------------------------------------------------------

def test_reranker_shortlist_and_fused_order(synth):
    pd = synth["pd"]
    fi = _frame(synth, "tune", 1)
    query, bundle = _load(pd, fi["frame_id"])
    ret, _ = build_retriever(_cfg({"type": "chamfer", "store": PATCH_STORE, "params": {}},
                                  shortlist_n=20, fuse_alpha=0.5), pd)
    res = ret.retrieve(query, bundle, debug=True)
    n = len(res.disc_rows)
    S = len(res.shortlist_rows)
    assert S == min(20, n)
    assert len(res.order_rows) == n
    assert set(res.order_rows.tolist()) == set(res.disc_rows.tolist())
    assert np.all(np.diff(res.order_fused[:S]) <= 1e-12)            # fused, descending
    assert np.all(np.isnan(res.order_fused[S:]))

    # independent fused score: chamfer score = mean of the valid-cell maxsim
    pos = res.debug["shortlist_pos"]
    maxsim = res.debug["reranker"]["maxsim"].reshape(S, -1)
    rr = np.nanmean(maxsim, axis=1)
    zg = (res.disc_scores[pos] - res.disc_scores[pos].mean()) / res.disc_scores[pos].std()
    zr = (rr - rr.mean()) / rr.std()
    fused = 0.5 * zg + 0.5 * zr
    np.testing.assert_allclose(np.sort(fused)[::-1], res.order_fused[:S], atol=1e-4)
    assert res.candidates[0].row == fi["true_row"]
    assert res.candidates[0].fused_score == pytest.approx(res.order_fused[0])

    # alpha = 1 keeps the global order inside the shortlist
    ret1, _ = build_retriever(_cfg({"type": "chamfer", "store": PATCH_STORE, "params": {}},
                                   shortlist_n=20, fuse_alpha=1.0), pd)
    res1 = ret1.retrieve(query, bundle)
    np.testing.assert_array_equal(res1.order_rows[:S], res1.shortlist_rows)


# ---- (c) grid offsets shift the candidate centre ------------------------------------------------------------------

def test_grid_offsets_shift_candidates(synth):
    pd = synth["pd"]
    fi = _frame(synth, "test", 0)
    query, bundle = _load(pd, fi["frame_id"])
    ret, _ = build_retriever(_cfg({"type": "grid", "store": PATCH_STORE, "params": {}}), pd)
    res = ret.retrieve(query, bundle)
    cands = {c.row: c for c in res.candidates}
    assert res.candidates[0].row == fi["true_row"]
    c = cands[fi["true_row"]]
    assert c.offset_m is not None
    cell = config.DINO_PATCH * 1 * query.level
    # the query is the tile cropped 2 cells east, so the grid peak is dx = +2 with no north shift
    assert abs(c.offset_m[0] - 2 * cell) < 0.5 * cell
    assert abs(c.offset_m[1]) < 0.5 * cell
    lat, lon = local_to_latlon(c.offset_m[0], c.offset_m[1], c.tile_lat, c.tile_lon)
    assert (c.lat, c.lon) == pytest.approx((lat, lon))
    moved = float(haversine_m(c.lat, c.lon, c.tile_lat, c.tile_lon))
    assert moved == pytest.approx(math.hypot(*c.offset_m), abs=0.5)   # haversine vs local frame
    assert moved > 0.5 * cell


# ---- (d) timings ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("reranker", [None, {"type": "mnn", "store": PATCH_STORE, "params": {}}])
def test_timings_keys(synth, reranker):
    fi = _frame(synth, "tune", 0)
    query, bundle = _load(synth["pd"], fi["frame_id"])
    ret, _ = build_retriever(_cfg(reranker), synth["pd"])
    res = ret.retrieve(query, bundle)
    assert set(res.timings_ms) == {"global", "shortlist", "rerank", "nms", "total"}
    assert all(v >= 0 for v in res.timings_ms.values())


# ---- registry ----------------------------------------------------------------------------------------------------

def test_registry_uses_only_tune_queries(synth, monkeypatch):
    seen = []
    real = registry.load_query

    def spy(pd, aspect, fid):
        seen.append(fid)
        return real(pd, aspect, fid)

    monkeypatch.setattr(registry, "load_query", spy)
    build_retriever(_cfg({"type": "chamfer", "store": PATCH_STORE, "params": {}}), synth["pd"])
    tune = {f["frame_id"] for f in synth["frames"] if f["split"] == "tune"}
    assert seen and set(seen) <= tune


def test_registry_rejects_hash_mismatch(synth, tmp_path):
    pd2 = str(tmp_path / "copy")
    shutil.copytree(synth["pd"], pd2)
    mi = os.path.join(pd2, "map_index.json")
    with open(mi) as f:
        d = json.load(f)
    d["tiles_sha1"] = "0" * 40
    with open(mi, "w") as f:
        json.dump(d, f)
    with pytest.raises(ValueError, match="tiles_sha1"):
        build_retriever(_cfg(), pd2)


def test_repo_configs_load():
    paths = list_configs(REPO_CONFIGS)
    ids = set()
    for p in paths:
        if os.path.basename(p) == "stores.json":   # not a pipeline config
            continue
        cfg = load_config(p)
        ids.add(cfg["id"])
    assert {"p0_cls", "p0_cls_native", "p0_cls_pad", "p1_cls_chamfer", "p1_cls_mnn", "p1_cls_grid_native",
            "p2_vlad_L20", "p2_gem_L24"} <= ids
