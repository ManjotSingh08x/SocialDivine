#!/usr/bin/env python3
"""Dev only: fast retrieval sweep for CAEVL query / scoring variants on a fixed tile index.

    python sweep.py prep  DATASET FRAMES_ALL OUT.npz                      # previews, search discs, truth (once)
    python sweep.py run   PREP.npz CAEVL_PRE WEIGHTS --variants V.json --tune T --test T [--split tune|test|both]
                          [--dino-pre DINO_PRE --dino-mean MEAN.json] [--out results.csv]

V.json: [{"name", "q": {pre, sigma, clip, thr, blur, tta}, "score": {centre, csls, smooth, fuse}}, ...];
sign tests (funnel rank) are against the first variant.

Same maths as submission/tools/retrieval_eval.py (search disc, right tile, funnel rule via sd.localise.nms_topk),
but every frame's disc is computed once and query encodings are batched, so one variant costs seconds.
Variants change only the query side or the scoring; tile tokens come from CAEVL_PRE as built by embed_dev.py.
"""
import argparse
import csv
import json
import math
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "submission", "code"))
from sd import geo, settings  # noqa: E402
from sd.caevl import edges, load_encoder  # noqa: E402
from sd.localise import nms_topk  # noqa: E402

FUNNEL_K = 32
NMS0 = settings.NMS_RADIUS_TILES


# ---------------------------------------------------------------- prep: query previews + truth (encoder-free)
def prep(dataset, frames_f, out):
    from sd.query import prepare
    keep = set(open(frames_f).read().split())
    rows = [r for r in csv.DictReader(open(os.path.join(dataset, "metadata.csv"))) if r["filename"] in keep]
    P, V, meta = [], [], []
    for r in rows:
        q = prepare(r, os.path.join(dataset, "images", r["filename"]))
        ce, cn = q["centre_offset_m"]
        fla, flo = geo.local_to_latlon(ce, cn, float(r["lat_gtruth"]), float(r["lon_gtruth"]))
        P.append(q["preview"])
        V.append(q["preview_valid"])
        meta.append((float(r["alt"]), q["preview_gsd"], ce, cn, fla, flo, float(r["lat_sc"]), float(r["lon_sc"])))
    np.savez_compressed(out, names=np.array([r["filename"] for r in rows]), preview=np.stack(P), valid=np.stack(V),
                        meta=np.array(meta, np.float64))
    print(f"{out}: {len(rows)} frames")


# ---------------------------------------------------------------- discs
class Discs:
    """Per frame: chosen level, disc tile indices (into tiles.npy), their e/n offsets from the search centre (m),
    distance to the true footprint centre (m), tile size (m)."""

    def __init__(self, prep_npz, tiles, level_shift=0):
        z = np.load(prep_npz)
        self.names, self.preview, self.valid, self.meta = z["names"], z["preview"], z["valid"], z["meta"]
        self.levels = sorted(set(float(g) for g in tiles[:, 0]))
        by = {g: np.flatnonzero(np.isclose(tiles[:, 0], g)) for g in self.levels}
        self.items = []
        for alt, pg, ce, cn, fla, flo, lsc, osc in self.meta:
            li = min(range(len(self.levels)), key=lambda i: abs(math.log(pg / self.levels[i])))
            g = self.levels[min(max(li + level_shift, 0), len(self.levels) - 1)]
            sel = by[g]
            e, n = geo.approx_offsets_m(tiles[sel, 1], tiles[sel, 2], lsc, osc)
            rad = settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + settings.TILE_PX * g / 2
            d = e * e + n * n <= rad * rad
            sel, e, n = sel[d], e[d], n[d]
            te, tn = geo.approx_offsets_m(tiles[sel, 1], tiles[sel, 2], fla, flo)
            self.items.append({"g": g, "idx": sel, "e": e, "n": n, "dist": np.hypot(te, tn), "alt": alt, "pg": pg})


def ranks(scores, it):
    """(single-tile rank, funnel rank or inf) for one frame's disc scores."""
    if len(scores) == 0:
        return math.inf, math.inf
    tile_m = settings.TILE_PX * it["g"]
    right = int(np.argmin(it["dist"]))
    single = int((scores > scores[right]).sum()) + 1
    picked = nms_topk(scores, it["e"], it["n"], tile_m, FUNNEL_K)
    hit = it["dist"][picked] <= tile_m / 2
    return single, (int(np.argmax(hit)) + 1 if hit.any() else math.inf)


# ---------------------------------------------------------------- query preprocessing (before Canny)
def stretch_valid(x, v, lo=1, hi=99):
    a = x[v] if v.any() else x.ravel()
    p0, p1 = np.percentile(a, (lo, hi))
    return np.clip((x.astype(np.float32) - p0) / max(p1 - p0, 1e-3) * 255, 0, 255).astype(np.uint8)


def highpass(img, v, sigma):
    """Remove the low-frequency field (vignetting, thermal gradients): x - blur(x), blur normalised over valid."""
    x, m = img.astype(np.float32), v.astype(np.float32)
    bx = cv2.GaussianBlur(x * m, (0, 0), sigma)
    bm = cv2.GaussianBlur(m, (0, 0), sigma)
    hp = x - bx / np.maximum(bm, 1e-3)
    return np.where(v, stretch_valid(hp, v), 0).astype(np.uint8)


def clahe(img, v, clip, grid=8):
    out = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(img)
    return np.where(v, out, 0).astype(np.uint8)


def pre_fn(spec):
    kind = spec.get("pre", "none")
    if kind == "none":
        return lambda x, v: x
    if kind == "stretch":
        return lambda x, v: np.where(v, stretch_valid(x, v), 0).astype(np.uint8)
    if kind == "hp":
        return lambda x, v: highpass(x, v, spec["sigma"])
    if kind == "clahe":
        return lambda x, v: clahe(x, v, spec["clip"], spec.get("grid", 8))
    if kind == "hp+clahe":
        return lambda x, v: clahe(highpass(x, v, spec["sigma"]), v, spec["clip"])
    raise ValueError(kind)


def warp(img, v, scale=1.0, rot=0.0):
    if scale == 1.0 and rot == 0.0:
        return img, v
    c = (img.shape[1] - 1) / 2, (img.shape[0] - 1) / 2
    M = cv2.getRotationMatrix2D(c, rot, scale)
    wi = cv2.warpAffine(img, M, img.shape[::-1], flags=cv2.INTER_LINEAR, borderValue=0)
    wv = cv2.warpAffine(v.astype(np.uint8), M, v.shape[::-1], flags=cv2.INTER_NEAREST, borderValue=0) > 0
    return wi, wv


# ---------------------------------------------------------------- encoders
class Caevl:
    def __init__(self, weights):
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _ = load_encoder(weights, self.dev)

    @torch.inference_mode()
    def edges_desc(self, E):
        out = []
        for i in range(0, len(E), 256):
            x = torch.from_numpy(np.ascontiguousarray(E[i:i + 256]))[:, None].to(self.dev)
            out.append(torch.nn.functional.normalize(self.model(x).float(), dim=1).cpu().numpy())
        return np.concatenate(out)

    @torch.inference_mode()
    def local(self, E):
        """(N, S, S) float edges -> (N, C, S/32, S/32) per-cell L2-normalised unpooled features (float16)."""
        out = []
        for i in range(0, len(E), 256):
            x = torch.from_numpy(np.ascontiguousarray(E[i:i + 256]))[:, None].to(self.dev)
            f = torch.nn.functional.normalize(self.model.features(x)[0].float(), dim=1)
            out.append(f.half().cpu().numpy())
        return np.concatenate(out)

    def query_edges(self, D, spec):
        pf, thr, blur = pre_fn(spec), tuple(spec.get("thr", (30, 90))), spec.get("blur", 1.0)
        return np.stack([edges(pf(x, v), v, thr, blur) for x, v in zip(D.preview, D.valid)]).astype(np.float32)

    def query(self, D, spec):
        """L2-normalised query descriptors (N, 1024) for a query spec (pre, thr, blur, tta)."""
        pf, thr, blur = pre_fn(spec), tuple(spec.get("thr", (30, 90))), spec.get("blur", 1.0)
        tta = spec.get("tta", [(1.0, 0.0)])
        acc = 0
        for s, r in tta:
            E = []
            for x, v in zip(D.preview, D.valid):
                x2, v2 = warp(pf(x, v), v, s, r)
                E.append(edges(x2, v2, thr, blur))
            acc = acc + self.edges_desc(np.stack(E).astype(np.float32))
        return acc / np.linalg.norm(acc, axis=1, keepdims=True)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


# ---------------------------------------------------------------- scoring
def level_means(tiles, tok):
    return {g: tok[np.isclose(tiles[:, 0], g)].mean(0) for g in sorted(set(float(v) for v in tiles[:, 0]))}


def csls_r(tiles, tok, k=10, sample=4096, seed=0):
    """Hubness of each tile: mean of its top-k cosine to a random sample of same-level tiles."""
    rng = np.random.default_rng(seed)
    r = np.zeros(len(tok), np.float32)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for g in sorted(set(float(v) for v in tiles[:, 0])):
        sel = np.flatnonzero(np.isclose(tiles[:, 0], g))
        ref = torch.from_numpy(tok[rng.choice(sel, min(sample, len(sel)), replace=False)]).to(dev)
        for i in range(0, len(sel), 8192):
            s = torch.from_numpy(tok[sel[i:i + 8192]]).to(dev) @ ref.T
            r[sel[i:i + 8192]] = s.topk(k + 1, dim=1).values[:, 1:].mean(1).cpu().numpy()  # drop self (if sampled)
    return r


def neighbour_mean(scores, it):
    """Mean score of each disc tile's 8 grid neighbours (stride = half a tile) present in the disc."""
    st = settings.TILE_PX * it["g"] * settings.TILE_STRIDE_FRACTION
    ij = np.rint(np.stack([it["e"], it["n"]], 1) / st).astype(np.int64)
    pos = {(a, b): k for k, (a, b) in enumerate(ij.tolist())}
    out = np.empty_like(scores)
    for k, (a, b) in enumerate(ij.tolist()):
        nb = [pos[(a + da, b + db)] for da in (-1, 0, 1) for db in (-1, 0, 1)
              if (da or db) and (a + da, b + db) in pos]
        out[k] = scores[nb].mean() if nb else scores[k]
    return out


def zs(x):
    return (x - x.mean()) / (x.std() + 1e-6)


# ---------------------------------------------------------------- run
def evaluate(D, score_fn, frames):
    rows = []
    for k in frames:
        it = D.items[k]
        s, f = ranks(score_fn(k, it), it)
        rows.append((k, s, f))
    return rows


def summary(rows, D, frames_sel):
    sel = [(s, f) for k, s, f in rows if k in frames_sel]
    n = len(sel)
    out = {f"R@{K}": sum(f <= K for _, f in sel) / n for K in (16, 32)}
    out.update({f"single@{K}": sum(s <= K for s, _ in sel) / n for K in (16, 32)})
    fr = sorted(f for _, f in sel)
    out["fmed"] = fr[n // 2]
    return out


def centre_queries(q, D, tune, mode="global", min_n=15):
    """unit(q - mean of tuning queries); a frame never contributes to its own mean (leave-one-out).
    mode 'level': only tuning frames whose search level is within one step (fallback global if < min_n)."""
    li = np.array([D.levels.index(it["g"]) for it in D.items])
    tune = np.array(tune)
    out = np.empty_like(q)
    for k in range(len(q)):
        pool = tune[tune != k]
        if mode == "level":
            near = pool[np.abs(li[pool] - li[k]) <= 1]
            pool = near if len(near) >= min_n else pool
        out[k] = unit(q[k] - q[pool].mean(0))
    return out


def whiteners(tiles, tok, eps, dim=None, sample=40000, seed=0):
    """Per level: PCA whitening learned on that level's (centred) tile tokens, eigenvalues shrunk by
    eps * mean eigenvalue. Returns {level: W (D, d)} and 'tok': all tiles whitened + L2-normalised."""
    rng = np.random.default_rng(seed)
    d = dim or tok.shape[1]
    out = {"tok": np.empty((len(tok), d), np.float32)}
    for g in sorted(set(float(v) for v in tiles[:, 0])):
        sel = np.flatnonzero(np.isclose(tiles[:, 0], g))
        X = tok[rng.choice(sel, min(sample, len(sel)), replace=False)].astype(np.float64)
        X = X - X.mean(0)
        lam, U = np.linalg.eigh(X.T @ X / len(X))
        lam, U = lam[::-1][:d], U[:, ::-1][:, :d]
        W = (U / np.sqrt(lam + eps * lam.mean())).astype(np.float32)
        out[g] = W
        out["tok"][sel] = unit(tok[sel] @ W)
    return out


class TileImages:
    """Tile renders replayed from embed_dev.py's --cache (img.npy, mask.npy, keys.npz), by tiles.npy row."""

    def __init__(self, cache, tiles):
        z = np.load(os.path.join(cache, "keys.npz"))
        cent, kept = z["cent"], z["kept"]  # NpzFile re-reads the file on every item access: load once
        at = {tuple(map(float, cent[i])): int(i) for i in kept}
        self.row = np.array([at.get((float(g), float(la), float(lo)), -1) for g, la, lo in tiles[:, :3]])
        if (self.row < 0).any():
            raise SystemExit(f"{(self.row < 0).sum()} tiles missing from the cache")
        self.img = np.load(os.path.join(cache, "img.npy"), mmap_mode="r")
        self.msk = np.load(os.path.join(cache, "mask.npy"), mmap_mode="r")

    def edges(self, idx):
        T = settings.TILE_PX
        out = np.empty((len(idx), T, T), np.float32)
        for j, i in enumerate(idx):
            r = self.row[i]
            v = np.unpackbits(self.msk[r], axis=-1, count=T).astype(bool)
            out[j] = edges(np.asarray(self.img[r]), v, tuple(settings.CAEVL_CANNY_TILE))
        return out


def cell_valid(valid, grid):
    c = valid.shape[0] // grid
    return valid.reshape(grid, c, grid, c).mean((1, 3)) > 0.5


def local_score(fq, vq, ft, shift):
    """max over cell shifts (|dx|, |dy| <= shift) of the mean cosine between the query's valid cells and the
    tile's cells at that offset. fq (C, G, G), vq (G, G) bool, ft (N, C, G, G) -> (N,)."""
    G = fq.shape[1]
    best = np.full(len(ft), -1.0, np.float32)
    fq, ft = fq.astype(np.float32), ft.astype(np.float32)
    for dy in range(-shift, shift + 1):
        for dx in range(-shift, shift + 1):
            qy, ty = slice(max(0, -dy), G - max(0, dy)), slice(max(0, dy), G - max(0, -dy))
            qx, tx = slice(max(0, -dx), G - max(0, dx)), slice(max(0, dx), G - max(0, -dx))
            m = vq[qy, qx]
            if m.sum() < 4:
                continue
            sim = np.einsum("chw,nchw->nhw", fq[:, qy, qx], ft[:, :, ty, tx])
            best = np.maximum(best, sim[:, m].mean(1))
    return best


def sign_p(a, b):
    w, lo = sum(x < y for x, y in zip(a, b)), sum(x > y for x, y in zip(a, b))
    n = w + lo
    return w, lo, (min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, lo) + 1)) / 2 ** n) if n else 1.0)


def dino_queries(D, model_dir, mean_json):
    from sd.models import make_encoder
    enc = make_encoder("dinov3", model_dir=model_dir)
    q = np.stack([enc(x, v, query=True)[0] for x, v in zip(D.preview, D.valid)])
    mu = np.array(json.load(open(mean_json))["mean"], np.float32)
    return unit(q - mu).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prep", "run"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--dino-pre")
    ap.add_argument("--dino-dir", default=settings.DINOV3_DIR)
    ap.add_argument("--dino-mean")
    ap.add_argument("--tune")
    ap.add_argument("--test")
    ap.add_argument("--variants", help="JSON list of variants (name, q, score)")
    ap.add_argument("--split", default="tune", choices=["tune", "test", "both"])
    ap.add_argument("--out", default="sweep.csv")
    ap.add_argument("--ranks", help="also write per-frame ranks (retrieval_eval.py --ranks format, for report.py)")
    ap.add_argument("--cache", help="embed_dev.py tile cache (needed for 'rerank')")
    ap.add_argument("--model", action="append", default=[], help="NAME=PRE:WEIGHTS, extra model for 'ens'")
    a = ap.parse_args()
    if a.cmd == "prep":
        return prep(*a.args)
    prep_npz, pre, weights = a.args
    paths = {"main": (pre, weights)}
    for m in a.model:
        n, rest = m.split("=", 1)
        paths[n] = tuple(rest.split(":", 1))
    tiles = np.load(os.path.join(pre, "tiles.npy"))
    D = Discs(prep_npz, tiles)
    names = list(D.names)
    tune = {names.index(f) for f in open(a.tune).read().split()}
    test = {names.index(f) for f in open(a.test).read().split()}
    frames = sorted({"tune": tune, "test": test, "both": tune | test}[a.split])
    variants = json.load(open(a.variants))
    models, cache = {}, {}

    def model(n):
        if n not in models:
            mp, mw = paths[n]
            if not np.array_equal(np.load(os.path.join(mp, "tiles.npy")), tiles):
                raise SystemExit(f"{n}: tile grid differs from the main model's")
            models[n] = (np.load(os.path.join(mp, "tokens.npy")).astype(np.float32), Caevl(mw))
        return models[n]

    def prepared(n, qs, so):
        """(tile tokens, query descriptors) of model n after the variant's centring / zdim / whitening."""
        cmode = {True: "both", False: None}.get(so.get("centre", False), so.get("centre"))  # both | tile | query
        key = (n, json.dumps(qs, sort_keys=True), cmode, so.get("qmean", "global"), bool(so.get("zdim")),
               json.dumps(so.get("whiten"), sort_keys=True))
        if key in cache:
            return cache[key]
        tok, enc = model(n)
        qk = (n, json.dumps(qs, sort_keys=True))
        if qk not in cache:
            cache[qk] = enc.query(D, qs)
        q, T = cache[qk], tok
        if cmode in ("both", "tile"):
            tk = (n, "centred")
            if tk not in cache:
                tc = tok.copy()
                for g, mu in level_means(tiles, tok).items():
                    sel = np.isclose(tiles[:, 0], g)
                    tc[sel] = unit(tok[sel] - mu)
                cache[tk] = tc
            T = cache[tk]
        if cmode in ("both", "query"):
            q = centre_queries(q, D, sorted(tune), so.get("qmean", "global"))
        if so.get("zdim"):  # per-dimension standardisation, each domain with its own statistics
            T = T.copy()
            for g in sorted(set(float(v) for v in tiles[:, 0])):
                sel = np.isclose(tiles[:, 0], g)
                T[sel] = unit(T[sel] / (T[sel].std(0) + 1e-4))
            q = unit(q / (q[sorted(tune)].std(0) + 1e-4)).astype(np.float32)
        wh = so.get("whiten")
        if wh:
            Ws = whiteners(tiles, T, wh.get("eps", 0.1), wh.get("dim"))
            T = Ws["tok"]
            q = np.stack([unit(q[k] @ Ws[D.items[k]["g"]]) for k in range(len(q))]).astype(np.float32)
        cache[key] = (T, q)
        return T, q

    dq = dtok = None
    if any(v.get("score", {}).get("fuse") for v in variants):
        dtiles = np.load(os.path.join(a.dino_pre, "tiles.npy"))
        if not np.array_equal(dtiles, tiles):
            raise SystemExit("DINOv3 and CAEVL tile grids differ")
        dt = np.load(os.path.join(a.dino_pre, "tokens.npy")).astype(np.float32)
        for g, mu in level_means(tiles, dt).items():
            sel = np.isclose(tiles[:, 0], g)
            dt[sel] = unit(dt[sel] - mu)
        dtok, dq = dt, dino_queries(D, a.dino_dir, a.dino_mean)
    rcache = {}
    results, base_ranks, rank_rows = [], None, []
    for v in variants:
        qs, so = v.get("q", {}), v.get("score", {})
        T, q = prepared("main", qs, so)
        ens = [(m, wt) for m, wt in zip(["main"] + so.get("ens", []), so.get("ens_w", [1.0] * (1 + len(so.get("ens", [])))))]
        parts = [(prepared(m, qs, so), wt) for m, wt in ens]
        beta = so.get("csls", 0.0)
        if beta:
            ck = id(T)  # hubness of the tokens actually scored (main model)
            if ck not in rcache:
                rcache[ck] = csls_r(tiles, T)
            r = rcache[ck]
        lam, w = so.get("smooth", 0.0), so.get("fuse", 0.0)

        rr = so.get("rerank")
        if rr:
            if "timg" not in cache:
                cache["timg"] = TileImages(a.cache, tiles)
                cache["tfeat"] = {}
            enc_main = model("main")[1]
            fk = ("qfeat", json.dumps(qs, sort_keys=True))
            if fk not in cache:
                cache[fk] = enc_main.local(enc_main.query_edges(D, qs))
            qf, G = cache[fk], cache[fk].shape[-1]
            qv = [cell_valid(v, G) for v in D.valid]

            def tile_feats(idx):
                tf = cache["tfeat"]
                new = [i for i in idx if i not in tf]
                if new:
                    for i, f in zip(new, enc_main.local(cache["timg"].edges(new))):
                        tf[i] = f
                return np.stack([tf[i] for i in idx])

        def score(k, it, parts=parts):
            s = sum(wt * (Tm[it["idx"]] @ qm[k]) for (Tm, qm), wt in parts) / sum(wt for _, wt in parts)
            if beta:
                s = s - beta * r[it["idx"]]
            if lam:
                s = s + lam * neighbour_mean(s, it)
            if w:
                ds = dtok[it["idx"]] @ dq[k]
                if lam:
                    ds = ds + lam * neighbour_mean(ds, it)
                s = (1 - w) * zs(s) + w * zs(ds)
            if rr and len(s):
                top = np.argsort(-s)[:rr["n"]]
                loc = local_score(qf[k], qv[k], tile_feats(it["idx"][top].tolist()), rr.get("shift", 2))
                comb = (1 - rr["gamma"]) * zs(s[top]) + rr["gamma"] * zs(loc)
                s = s.copy()
                s[top] = s.max() + 10 + comb  # re-ranked block stays above the rest, in its new order
            return s

        settings.NMS_RADIUS_TILES = so.get("nms", NMS0)
        rows = evaluate(D, score, frames)
        settings.NMS_RADIUS_TILES = NMS0
        fr = [f for _, _, f in rows]
        rank_rows += [{"filename": D.names[k], "variant": v["name"], "rank": "" if sr == math.inf else sr,
                       "funnel_rank": "" if f == math.inf else f, "alt": D.items[k]["alt"],
                       "preview_gsd": round(D.items[k]["pg"], 3)} for k, sr, f in rows]
        if base_ranks is None:  # sign tests are against the first variant
            base_ranks = fr
        res = {"name": v["name"]}
        for sp, fs in (("tune", tune), ("test", test)):
            if fs & set(frames):
                res.update({f"{sp}_{k}": x for k, x in summary(rows, D, fs).items()})
        wn, ls, p = sign_p(fr, base_ranks)
        res.update(vs_base=f"{wn}/{ls}", p=round(p, 4))
        results.append(res)
        print(json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in res.items()}), flush=True)
    if a.ranks:
        with open(a.ranks, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rank_rows[0]))
            wr.writeheader()
            wr.writerows(rank_rows)
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(results[0]))
        wr.writeheader()
        wr.writerows(results)


if __name__ == "__main__":
    main()
