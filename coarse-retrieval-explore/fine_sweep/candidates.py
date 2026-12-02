"""Per-frame coarse candidate lists (H_heldout, I_heldout, oracle), their union, and the truth/hit definitions.

Positions are footprint-centre guesses in metres (east, north) from the frame's CAEVL-protocol search centre
(the prior); no absolute coordinates are stored in any list file.

Oracle list (per frame, deterministic, RNG = default_rng([seed, int(frame_id[:8], 16)])):
  the true footprint centre sits at a uniformly random index in [0, 16) and the other kmax-1 positions are drawn
  uniformly over the disc of radius R = 5000 + 500 m around the prior (0, 0), rejecting any within 1 x tile_m of
  the truth. Because the truth index is < 16, every prefix k in {16, 32, 48, 64} contains the truth (oracle R@k = 1),
  while the position inside the first 16 is random, so list-order tie-breaking gives it no advantage.
"""
from __future__ import annotations

import csv
import functools
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_CRE = os.path.dirname(_HERE)
for _p in (_CRE, os.path.join(_CRE, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

COARSE_NAMES = ("H_heldout", "I_heldout", "oracle")
KS = (16, 32, 48, 64)
ORACLE_R_M = 5000.0 + 500.0
ORACLE_TRUTH_WINDOW = 16
DEFAULT_RESULTS = os.path.join(_HERE, "results")
DEFAULT_FUSION_ROOT = os.path.join(_CRE, "fusion_sweep")


def _load_dependencies():
    from cre import config
    from cre.vendor import geo, query as vquery
    import make_devset
    return config, geo, vquery, make_devset


# ---- contexts ---------------------------------------------------------------------------------------------------

def _read_tile_m(fusion_root, split):
    path = os.path.join(fusion_root, "results", split, "frames_meta.csv")
    with open(path, newline="") as f:
        return {r["frame_id"]: float(r["tile_m"]) for r in csv.DictReader(f)}


def contexts_path(split, results_dir=None):
    return os.path.join(results_dir or DEFAULT_RESULTS, split, "contexts.json")


def _build_context(row, prior, tile_m, drone_dir, config, geo, vquery):
    meta = {k: (v or "") for k, v in row.items() if not k.endswith("_gtruth")}
    filename = row["filename"]
    image_path = os.path.join(drone_dir, "frames", filename)
    prepared = vquery.prepare(meta, image_path)
    ce, cn = (float(v) for v in prepared["centre_offset_m"])
    lat_gt, lon_gt = float(row["lat_gtruth"]), float(row["lon_gtruth"])
    lat_sc, lon_sc = prior
    clat, clon = geo.local_to_latlon(ce, cn, lat_gt, lon_gt)
    te, tn = geo.approx_offsets_m(float(clat), float(clon), lat_sc, lon_sc)
    alt = float(row["alt"])
    return {
        "frame_id": os.path.splitext(filename)[0], "filename": filename, "image_path": image_path, "meta": meta,
        "alt": alt, "cam_fx": float(row["cam_fx"]), "band": config.band_of(alt),
        "lat_sc": lat_sc, "lon_sc": lon_sc, "lat_gt": lat_gt, "lon_gt": lon_gt,
        "centre_off_e": ce, "centre_off_n": cn, "true_e": float(te), "true_n": float(tn), "tile_m": tile_m,
    }


def frame_contexts(split="test", processed_dir=None, drone_dir=None, fusion_root=None, limit=None, frames=None,
                   results_dir=None, rebuild=False, log=print):
    """One dict per frame of `split` (CAEVL protocol), sorted by frame_id. The full set is cached in
    results/<split>/contexts.json (rebuild=True to redo); with limit/frames the cache is read if present, otherwise
    only the selected frames are prepared and nothing is written. processed_dir is accepted for API symmetry
    (query preparation does not need it)."""
    config, geo, vquery, make_devset = _load_dependencies()
    drone_dir = drone_dir or config.DRONE_DIR
    fusion_root = fusion_root or DEFAULT_FUSION_ROOT
    cpath = contexts_path(split, results_dir)
    want = set(frames) if frames is not None else None

    def select(ctxs):
        out = [c for c in ctxs if want is None or c["frame_id"] in want]
        out.sort(key=lambda c: c["frame_id"])
        return out[:limit] if limit is not None else out

    def relocate(ctxs):
        for c in ctxs:
            c["image_path"] = os.path.join(drone_dir, "frames", c["filename"])
        return ctxs

    if os.path.exists(cpath) and not rebuild:
        with open(cpath) as f:
            return select(relocate(json.load(f)))

    with open(os.path.join(drone_dir, "metadata.csv"), newline="") as f:
        meta_rows = list(csv.DictReader(f))
    by_file, priors = make_devset.caevl_protocol(meta_rows)
    tile = _read_tile_m(fusion_root, split)
    rows = sorted((r for r in meta_rows if by_file[r["filename"]] == split),
                  key=lambda r: os.path.splitext(r["filename"])[0])
    full = want is None and limit is None
    if not full:
        sel_ids = []
        for r in rows:
            fid = os.path.splitext(r["filename"])[0]
            if want is None or fid in want:
                sel_ids.append(fid)
        sel_ids = set(sel_ids[:limit] if limit is not None else sel_ids)
        rows = [r for r in rows if os.path.splitext(r["filename"])[0] in sel_ids]
    ctxs = []
    for i, r in enumerate(rows):
        fid = os.path.splitext(r["filename"])[0]
        if fid not in tile:
            raise KeyError(f"{fid} missing from frames_meta.csv of split {split}")
        ctxs.append(_build_context(r, priors[r["filename"]], tile[fid], drone_dir, config, geo, vquery))
        if (i + 1) % 50 == 0:
            log(f"  prepared {i + 1}/{len(rows)}")
    if full:
        os.makedirs(os.path.dirname(cpath), exist_ok=True)
        tmp = cpath + ".tmp"
        with open(tmp, "w") as f:
            json.dump(ctxs, f)
        os.replace(tmp, cpath)
    return ctxs


# ---- coarse lists -----------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=4)
def _pools(fusion_root, split):
    from fusion_sweep import ensemble
    return ensemble.load_candidates(os.path.join(fusion_root, "results", split, "candidates.csv"),
                                    expect_split=split)


@functools.lru_cache(maxsize=8)
def _spec(fusion_root, name):
    with open(os.path.join(fusion_root, "frozen", f"{name}.json")) as f:
        return json.load(f)


def _fusion_list(ctx, fusion_root, name, kmax, split, spec_over=None):
    """Top-kmax positions of a frozen fusion row; spec_over (live.py): {kind, N, weights, members} replacing the frozen
    values (the pool's CAEVL / DINO / CFOG / RIFT scores are those of candidates.csv)."""
    from fusion_sweep import ensemble
    spec = {**_spec(fusion_root, name), **(spec_over or {})}
    F = _pools(fusion_root, split).get(spec["pool"], {}).get(ctx["frame_id"])
    if F is None:
        return np.zeros(0), np.zeros(0)
    order = ensemble.final_order(F, spec)[:kmax]
    return (np.array([float(F.rows[i]["e"]) for i in order]), np.array([float(F.rows[i]["n"]) for i in order]))


def oracle_list(ctx, kmax=64, seed=0, radius_m=ORACLE_R_M):
    rng = np.random.default_rng([seed, int(ctx["frame_id"][:8], 16)])
    te, tn, tile = ctx["true_e"], ctx["true_n"], ctx["tile_m"]
    slot = int(rng.integers(0, ORACLE_TRUTH_WINDOW))
    pts = []
    while len(pts) < kmax - 1:
        r = radius_m * np.sqrt(rng.random(64))
        th = rng.uniform(0, 2 * np.pi, 64)
        e, n = r * np.cos(th), r * np.sin(th)
        for a, b in zip(e, n):
            if np.hypot(a - te, b - tn) >= tile and len(pts) < kmax - 1:
                pts.append((a, b))
    pts = np.array(pts)
    out = np.insert(pts, slot, [te, tn], axis=0)
    return out[:, 0].copy(), out[:, 1].copy()


def oracle_list_k(ctx, k, kmax=64, seed=0):
    """Oracle@k order: the same negatives as oracle_list (first k-1 of them, truth removed), truth inserted at a
    seeded slot uniform in [0, k) (RNG [seed, frame id, k]). Truth is in every Oracle@k and not biased towards the
    front for first-accepted rules."""
    e, n = oracle_list(ctx, kmax, seed)
    t = np.hypot(e - ctx["true_e"], n - ctx["true_n"]) < 1e-9
    ne, nn = e[~t][:k - 1], n[~t][:k - 1]
    slot = int(np.random.default_rng([seed, int(ctx["frame_id"][:8], 16), k]).integers(0, k))
    return (np.insert(ne, slot, ctx["true_e"]), np.insert(nn, slot, ctx["true_n"]))


def coarse_lists(ctx, fusion_root=None, kmax=64, seed=0, split="test"):
    """H/I: one kmax-prefix list each (cut at k when scoring). "oracle": canonical list that fixes the union's
    position order (truth in slots [0,16)); "oracle@k" (k in KS): the per-k order the scorer uses. The oracle@k
    lists add no new positions to the union."""
    fusion_root = fusion_root or DEFAULT_FUSION_ROOT
    out = {"H_heldout": _fusion_list(ctx, fusion_root, "H_heldout", kmax, split),
           "I_heldout": _fusion_list(ctx, fusion_root, "I_heldout", kmax, split),
           "oracle": oracle_list(ctx, kmax, seed)}
    for k in KS:
        out[f"oracle@{k}"] = oracle_list_k(ctx, k, kmax, seed)
    return out


def union(lists, tol_m=1.0):
    """-> (pos (U, 2), {coarse: int array into pos}); positions within tol_m merge, first occurrence wins."""
    pos = np.zeros((0, 2))
    idx = {}
    for name, (e, n) in lists.items():
        ids = []
        for p in zip(np.asarray(e, float), np.asarray(n, float)):
            if len(pos):
                d = np.hypot(pos[:, 0] - p[0], pos[:, 1] - p[1])
                j = int(np.argmin(d))
                if d[j] <= tol_m:
                    ids.append(j)
                    continue
            pos = np.vstack([pos, p])
            ids.append(len(pos) - 1)
        idx[name] = np.array(ids, dtype=np.int64)
    return pos, idx


def hit(e, n, ctx):
    """Within tile_m/2 of the true footprint centre."""
    return np.hypot(np.asarray(e, float) - ctx["true_e"], np.asarray(n, float) - ctx["true_n"]) <= ctx["tile_m"] / 2


# ---- persistence ------------------------------------------------------------------------------------------------

SCALARS = ("alt", "cam_fx", "lat_gt", "lon_gt", "true_e", "true_n", "tile_m")


def lists_path(split_dir, fid):
    return os.path.join(split_dir, "lists", f"{fid}.npz")


def save_lists(split_dir, ctx, pos, idx, lists=None):
    path = lists_path(split_dir, ctx["frame_id"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrays = {"pos": np.asarray(pos, float), "hit": hit(pos[:, 0], pos[:, 1], ctx),
              "band": np.array(ctx["band"]), "frame_id": np.array(ctx["frame_id"]),
              "coarse": np.array(list(idx))}
    for k in SCALARS:
        arrays[k] = np.array(float(ctx[k]))
    for name, a in idx.items():
        arrays[f"idx_{name}"] = np.asarray(a, np.int64)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    return path


def load_lists(split_dir, fid):
    with np.load(lists_path(split_dir, fid), allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    out = {"pos": d["pos"], "hit": d["hit"].astype(bool), "band": str(d["band"]), "frame_id": str(d["frame_id"]),
           "idx": {str(c): d[f"idx_{c}"] for c in d["coarse"]}}
    for k in SCALARS:
        out[k] = float(d[k])
    return out
