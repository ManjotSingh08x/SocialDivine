#!/usr/bin/env python3
"""Retrieval descriptor study: several DINOv3 descriptors from ONE forward pass per tile and per query.

    SD_MODELS=... python3 descriptor_eval.py MAP_DIR DATASET_DIR WORK_DIR [--n 100] [--levels 0.57 0.8 ...]

Descriptors (all L2-normalised, cosine ranking):
  cls       final CLS token (what the solution uses now)
  mean      mean of the patch tokens (registers and CLS excluded)
  gem       generalised mean (p = 3) of the patch tokens, shifted to be positive per dimension
  cls+gem   concatenation of the two, each normalised (equal weight)
Search modes:
  1level    the tile level closest to the query preview GSD (as the solution)
  2level    the two levels on either side of the preview GSD, ranked together
Recall@k = the right tile (nearest tile centre to the true footprint centre, at any searched level whose tile
contains the footprint centre) is within the first k. Same queries and tiles for every variant.

WORK_DIR caches the pyramid, tile list and features, so a rerun only recomputes what is missing.
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from sd import geo, settings  # noqa: E402
from sd.build import build_pyramid, find_maps, sampled_stretch, tile_centres  # noqa: E402
from sd.mapsrc import MapSet, grey_bands  # noqa: E402
from sd.models import DinoEncoder  # noqa: E402
from sd.query import prepare  # noqa: E402

DESCRIPTORS = ("cls", "mean", "gem", "cls+gem")
_W = {}


def _winit(index, map_dir, work):
    """Worker: its own MapSet (rasterio handles are per process)."""
    _W["maps"] = MapSet.from_index(index, map_dir, work)


def _wrender(job):
    """Render a chunk of tile centres -> list of (lat, lon, uint8 tile) with enough valid map."""
    g, cents = job
    T = settings.TILE_PX
    out = []
    for la, lo in cents:
        im, m = _W["maps"].render(la, lo, g, T, T)
        if m.mean() >= settings.TILE_MIN_VALID:
            out.append((la, lo, np.rint(im * 255).astype(np.uint8)))
    return out


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def query_variants(q, mode):
    """-> list of (uint8 256x256 preview, preview GSD) for one query.

    stretch   whole north-up image stretched to a square (the solution)
    crop      centre square crop of side min(h, w), so ground scale is the same on both axes
    tta       stretch + rotations of +/-8 deg + scale changes of +/-10 % (score = best variant)
    """
    import cv2
    T = settings.TILE_PX
    img = np.rint(q["image"] * 255).astype(np.uint8)
    h, w = img.shape
    g = q["info"]["gsd"]
    if mode == "crop":
        sd = min(h, w)
        y0, x0 = (h - sd) // 2, (w - sd) // 2
        c = img[y0:y0 + sd, x0:x0 + sd]
        return [(cv2.resize(c, (T, T), interpolation=cv2.INTER_AREA if sd >= T else cv2.INTER_LINEAR), sd * g / T)]
    out = [(q["preview"], q["preview_gsd"])]
    if mode == "tta":
        for ang in (-8, 8):
            M = cv2.getRotationMatrix2D((T / 2, T / 2), ang, 1.0)
            out.append((cv2.warpAffine(q["preview"], M, (T, T)), q["preview_gsd"]))
        for sc in (0.9, 1.1):
            out.append((q["preview"], q["preview_gsd"] * sc))  # same pixels, other tile level choice
    return out


@torch.inference_mode()
def features(enc, tiles_u8):
    """(B, 256, 256) uint8 -> dict descriptor -> (B, D) float32, L2-normalised."""
    x = torch.from_numpy(np.ascontiguousarray(tiles_u8)).to(enc.device)
    x = x.float().div_(255).unsqueeze(1).expand(-1, 3, -1, -1)
    x = ((x - enc.mean) / enc.std).to(enc.dtype)
    h = enc.model(pixel_values=x).last_hidden_state.float()
    n_reg = getattr(enc.model.config, "num_register_tokens", 4)
    cls, patches = h[:, 0], h[:, 1 + n_reg:]
    mean = patches.mean(1)
    shifted = patches - patches.amin(1, keepdim=True) + 1e-6
    gem = shifted.pow(3).mean(1).pow(1 / 3)
    out = {"cls": cls, "mean": mean, "gem": gem}
    out = {k: torch.nn.functional.normalize(v, dim=1).cpu().numpy() for k, v in out.items()}
    out["cls+gem"] = l2(np.concatenate([out["cls"], out["gem"]], 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map_dir")
    ap.add_argument("dataset")
    ap.add_argument("work")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--levels", type=float, nargs="+", default=None, help="default: those the queries need")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=1, help="processes rendering tiles in parallel")
    ap.add_argument("--out", default=None)
    ap.add_argument("--query-modes", nargs="+", default=["stretch"], choices=["stretch", "crop", "tta"])
    ap.add_argument("--descriptors", nargs="+", default=list(DESCRIPTORS), choices=list(DESCRIPTORS))
    ap.add_argument("--render-only", action="store_true",
                    help="only render the tiles into WORK_DIR/tiles_<gsd>.npz (no model); embed elsewhere")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.work, "pyramid"), exist_ok=True)
    torch.manual_seed(0)

    # ---- queries (no model needed) ----
    meta_path = os.path.join(a.dataset, "metadata.csv")
    if not os.path.isfile(meta_path):
        meta_path = os.path.join(a.dataset, "images", "metadata.csv")
    rows = list(csv.DictReader(open(meta_path, newline="")))
    rows = rows[:: max(1, len(rows) // a.n)][: a.n]
    queries = []
    for r in rows:
        q = prepare(r, os.path.join(a.dataset, "images", r["filename"]))
        ce, cn = q["centre_offset_m"]
        fc = geo.local_to_latlon(ce, cn, float(r["lat_gtruth"]), float(r["lon_gtruth"]))
        queries.append((r, q, fc))
    all_levels = list(settings.TILE_GSD_LEVELS)

    def near_levels(g, k):
        return sorted(all_levels, key=lambda L: abs(math.log(g / L)))[:k]

    qv = {m: [query_variants(q, m) for _, q, _ in queries] for m in a.query_modes}
    levels = a.levels or sorted({L for m in qv for vs in qv[m] for _, gq in vs for L in near_levels(gq, 2)})
    print("levels:", levels, flush=True)
    T = settings.TILE_PX

    # ---- stage A: render tiles (needs the map; cached in tiles_<gsd>.npz) ----
    need_render = [g for g in levels if not os.path.isfile(os.path.join(a.work, f"tiles_{g}.npz"))
                   and not os.path.isfile(os.path.join(a.work, f"feat_{g}.npz"))]
    if need_render:
        idx_path = os.path.join(a.work, "index.json")
        if os.path.isfile(idx_path):
            index = json.load(open(idx_path))
        else:
            import rasterio
            index = {"maps": []}
            for i, rel in enumerate(find_maps(a.map_dir)):
                with rasterio.open(os.path.join(a.map_dir, rel)) as ds:
                    bands = grey_bands(ds)
                    stretch = sampled_stretch(ds, bands, ds.nodata)
                    pyr = build_pyramid(ds, bands, ds.nodata, stretch, os.path.join(a.work, "pyramid", f"m{i}"), print)
                index["maps"].append({"file": rel, "stretch": stretch,
                                      "pyramid": {f: os.path.join("pyramid", p) for f, p in pyr.items()}})
            json.dump(index, open(idx_path, "w"))
        maps = MapSet.from_index(index, a.map_dir, a.work)
        pool = None
        if a.workers > 1:
            import multiprocessing as mp
            pool = mp.get_context("spawn").Pool(a.workers, initializer=_winit, initargs=(index, a.map_dir, a.work))
        else:
            _winit(index, a.map_dir, a.work)
        for g in need_render:
            t0 = time.time()
            cents = tile_centres(maps.sources, g)
            chunks = [(g, cents[i:i + 8]) for i in range(0, len(cents), 8)]
            out = [t for part in (pool.imap(_wrender, chunks) if pool else map(_wrender, chunks)) for t in part]
            np.savez(os.path.join(a.work, f"tiles_{g}.npz"), ll=np.array([(t[0], t[1]) for t in out]),
                     u8=np.stack([t[2] for t in out]))
            print(f"level {g}: rendered {len(out)}/{len(cents)} tiles in {time.time() - t0:.0f} s", flush=True)
        if pool:
            pool.close()
    if a.render_only:
        print("render-only: done")
        return

    # ---- stage B: embed (cached in feat_<gsd>.npz) ----
    enc = DinoEncoder()
    print(f"encoder on {enc.device} ({enc.dtype}), torch threads {torch.get_num_threads()}", flush=True)
    qfeats = {m: [features(enc, np.stack([v[0] for v in vs])) for vs in qv[m]] for m in a.query_modes}
    tiles = {}
    for g in levels:
        path = os.path.join(a.work, f"feat_{g}.npz")
        if os.path.isfile(path):
            z = np.load(path)
            tiles[g] = (z["ll"], {k: z[k.replace("+", "_")] for k in DESCRIPTORS})
            continue
        t0 = time.time()
        z = np.load(os.path.join(a.work, f"tiles_{g}.npz"))
        ll, u8 = z["ll"], z["u8"]
        feats = {k: [] for k in DESCRIPTORS}
        for b in range(0, len(u8), a.batch):
            f = features(enc, u8[b:b + a.batch])
            for k in DESCRIPTORS:
                feats[k].append(f[k].astype(np.float16))
        feats = {k: np.concatenate(v) for k, v in feats.items()}
        np.savez(path, ll=ll, **{k.replace("+", "_"): v for k, v in feats.items()})
        tiles[g] = (ll, feats)
        print(f"level {g}: embedded {len(ll)} tiles in {time.time() - t0:.1f} s", flush=True)

    # ---- evaluate ----
    table = []
    for qmode in a.query_modes:
        for mode, k_lv in (("1level", 1), ("2level", 2)):
            for d in a.descriptors:
                ranks = []
                for qi, (r, q, (flat, flon)) in enumerate(queries):
                    best = {}   # (level, tile index) -> best score over the query variants
                    right = set()
                    for vi, (_, gq) in enumerate(qv[qmode][qi]):
                        qf = qfeats[qmode][qi][d][vi]
                        for g in [g for g in near_levels(gq, k_lv) if g in tiles]:
                            ll, f = tiles[g]
                            e, n = geo.approx_offsets_m(ll[:, 0], ll[:, 1], float(r["lat_sc"]), float(r["lon_sc"]))
                            ce, cn = q["centre_offset_m"]
                            rad = settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + T * g / 2
                            sel = np.flatnonzero(e * e + n * n <= rad * rad)
                            if sel.size == 0:
                                continue
                            te, tn = geo.approx_offsets_m(ll[sel, 0], ll[sel, 1], flat, flon)
                            dist = np.hypot(te, tn)
                            j0 = int(np.argmin(dist))
                            if dist[j0] <= T * g / 2:
                                right.add((g, int(sel[j0])))
                            sc = f[d][sel].astype(np.float32) @ qf
                            for t, v in zip(sel.tolist(), sc.tolist()):
                                key = (g, t)
                                if v > best.get(key, -9):
                                    best[key] = v
                    if not right or not best:
                        ranks.append(None)
                        continue
                    br = max(best[k] for k in right if k in best)
                    ranks.append(int(sum(v > br for v in best.values())) + 1)
                okr = [x for x in ranks if x is not None]
                row = {"query": qmode, "mode": mode, "descriptor": d, "queries": len(ranks),
                       **{f"recall@{k}": round(sum(x <= k for x in okr) / len(ranks), 3) for k in (1, 8, 16, 32)},
                       "median_rank": int(np.median(okr)) if okr else ""}
                table.append(row)
                print(row, flush=True)
    out = a.out or os.path.join(a.work, "descriptor_eval.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("wrote", out)


if __name__ == "__main__":
    main()
