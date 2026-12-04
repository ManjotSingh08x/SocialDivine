#!/usr/bin/env python3
"""Dump the real inputs and outputs of the coarse stage's CAEVL retrieval and DSMAC, per frame, for kernel tests.

Runs the production Localiser.candidates (default COARSE, CAEVL, DSMAC il_16) on N frames spread over altitude.
Nothing in the maths is changed: the call sites are wrapped to record what goes in and what comes out, and to time
them (with a CUDA sync around GPU work). The rerank is replaced by a recorder (its input pool is saved), no fine
matching runs.

    SD_MAP=... SD_MODELS=... SD_PREPROCESS=... python3 scripts/kernels/dump_coarse.py DATASET OUT_DIR [--n 30]

OUT_DIR/<frame>.npz per frame, OUT_DIR/levels/L<g>.npy (the level's tokens exactly as Localiser holds them),
OUT_DIR/timing.csv (per-op wall times).
"""
import argparse
import csv
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "code"))
from sd import caevl, geo, settings  # noqa: E402
import sd.dsmac as sdm  # noqa: E402
import sd.localise as sl  # noqa: E402
from sd.query import prepare  # noqa: E402


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Rec:
    """Per-frame record filled by the wrappers."""

    def __init__(self):
        self.d, self.t = {}, {}

    def time(self, key, dt):
        self.t[key] = self.t.get(key, 0.0) + dt


def t_tier_k():
    """k that Localiser.localise passes to candidates() for the T tiers (same expression)."""
    if settings.FINE_SCHEDULE not in settings.T_TIERS:
        return None
    c = settings.T_TIERS[settings.FINE_SCHEDULE]
    k = max(settings.TOP_K, c["s1_k"], c["s2b_k_tail_max"] if c["s2b_enabled"] else 0)
    if settings.T_FAST_TIER:
        f = settings.T_TIERS[settings.T_FAST_TIER]
        k = max(k, f["s1_k"], f["s2b_k_tail_max"] if f["s2b_enabled"] else 0)
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=30, help="frames, evenly spread over altitude")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(a.dataset, "metadata.csv"))))
    rows.sort(key=lambda r: float(r["alt"]))
    pick = np.unique(np.linspace(0, len(rows) - 1, min(a.n, len(rows))).round().astype(int))
    rows = [rows[i] for i in pick]
    os.makedirs(os.path.join(a.out, "levels"), exist_ok=True)

    k_cand = t_tier_k()
    # coarse only: no matchers, no PnP, no T-tier DEM (none of them feeds candidates())
    settings.FINE_SCHEDULE, settings.MATCHER2, settings.PNP = "legacy_final", None, False
    real = sl.XoFTRMatcher, sl.MinimaMatcher, sl.warmup
    sl.XoFTRMatcher = sl.MinimaMatcher = (lambda *x, **k: None)
    sl.warmup = lambda *x, **k: None
    try:
        loc = sl.Localiser()
    finally:
        sl.XoFTRMatcher, sl.MinimaMatcher, sl.warmup = real
    print(f"device {loc.dsmac.device}, k {k_cand}, RERANK_N {settings.RERANK_N}, DSMAC_INTERLEAVE "
          f"{settings.DSMAC_INTERLEAVE}, DSMAC_MIN_GSD {settings.DSMAC_MIN_GSD}", flush=True)

    rec = Rec()

    # ---- wrappers (record + time; call the original unchanged) ----
    qd0 = loc.query_descriptor

    def query_descriptor(preview, valid=None):
        sync()
        t = time.perf_counter()
        qt = qd0(preview, valid)
        rec.time("encode", time.perf_counter() - t)
        rec.d.update(preview=np.asarray(preview), preview_valid=np.asarray(valid), qt=qt)
        return qt
    loc.query_descriptor = query_descriptor

    nms0 = sl.nms_topk

    def nms_topk(scores, e, n, tile_m, k):
        t = time.perf_counter()
        picked = nms0(scores, e, n, tile_m, k)
        rec.time("nms_topk", time.perf_counter() - t)
        rec.d.update(scores=scores, en=e, nn=n, tile_m=tile_m, nms_k=k, picked=picked)
        return picked
    sl.nms_topk = nms_topk

    os0 = sdm.orient_scores

    def orient_scores(I, Vi, T, Vt):
        sync()
        t = time.perf_counter()
        S, vf = os0(I, Vi, T, Vt)
        sync()
        rec.time("dsmac_orient", time.perf_counter() - t)
        rec.d.update(I=I.cpu().numpy(), Vi=Vi.cpu().numpy() > 0, T=T.cpu().numpy(), Vt=Vt.cpu().numpy() > 0)
        return S, vf
    sdm.orient_scores = orient_scores

    pk0 = sdm.peaks

    def peaks(S, ok, nms_px, k):
        sync()
        t = time.perf_counter()
        out = pk0(S, ok, nms_px, k)
        rec.time("dsmac_peaks", time.perf_counter() - t)
        okc = ok.cpu().numpy()
        rec.d.update(ok_bits=np.packbits(okc), ok_shape=np.array(okc.shape), nms_px=float(nms_px), peaks_k=int(k),
                     peaks=np.array(out, np.int64).reshape(-1, 2))
        return out
    sdm.peaks = peaks

    render0 = loc.maps.render

    def render(*args, **kw):
        t = time.perf_counter()
        out = render0(*args, **kw)
        rec.time("render", time.perf_counter() - t)
        return out
    loc.maps.render = render

    dsmac_call = loc.dsmac.__call__

    class DsmacRec:
        device = loc.dsmac.device

        def __call__(self, q, g, lat_sc, lon_sc, k):
            sync()
            t = time.perf_counter()
            out, info = dsmac_call(q, g, lat_sc, lon_sc, k)
            rec.time("dsmac_total", time.perf_counter() - t)
            rec.d.update(dsmac_out=np.array(out, np.float64).reshape(-1, 3), dsmac_gsd=info.get("dsmac_gsd", -1.0),
                         dsmac_px=info.get("dsmac_px", -1), dsmac_oom=bool(info.get("dsmac_oom", False)))
            return out, info
    loc.dsmac = DsmacRec()

    class RerankRec:
        def __call__(self, q, g, cands):
            rec.d["pool"] = np.array(cands, np.float64).reshape(-1, 3)
            return cands, {}
    loc.reranker = RerankRec()

    keys = ["encode", "edges", "cnn", "search_total", "scores", "nms_topk", "dsmac_total", "render", "dsmac_orient",
            "dsmac_peaks"]
    tcsv = open(os.path.join(a.out, "timing.csv"), "w", newline="")
    tw = csv.writer(tcsv)
    tw.writerow(["frame", "alt", "g", "n_near", "dsmac_px"] + keys)
    for i, r in enumerate(rows):
        name = r["filename"]
        stem = name.rsplit(".", 1)[0]
        meta = {k: v for k, v in r.items() if "gtruth" not in k}
        lat_sc, lon_sc = float(r["lat_sc"]), float(r["lon_sc"])
        q = prepare(meta, os.path.join(a.dataset, "images", name))
        rec.d, rec.t = {}, {}
        loc._tl, loc._t0 = [], time.time()
        g, cands = loc.candidates(q, lat_sc, lon_sc, {}, k_cand)
        tl = {s: b - a_ for s, a_, b in loc._tl}
        rec.t["search_total"] = tl.get("search", float("nan"))

        # retrieval disc, recomputed with candidates()' expressions and checked against the recorded scores
        lats, lons, toks = loc.by_level[g]
        tile_m = settings.TILE_PX * g
        ce, cn = q["centre_offset_m"]
        e, n = geo.approx_offsets_m(lats, lons, lat_sc, lon_sc)
        radius = settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + tile_m / 2
        near = np.flatnonzero(e * e + n * n <= radius * radius)
        t = time.perf_counter()
        sc = toks[near].astype(np.float32) @ rec.d["qt"]
        rec.t["scores"] = time.perf_counter() - t
        assert np.array_equal(sc, rec.d["scores"]), "recomputed retrieval scores differ from the recorded ones"
        assert np.array_equal(e[near], rec.d["en"]) and np.array_equal(n[near], rec.d["nn"])

        # encoder split: Canny (CPU) vs CNN (GPU), same calls as CaevlEncoder.__call__
        t = time.perf_counter()
        ed = caevl.edges(rec.d["preview"], rec.d["preview_valid"], settings.CAEVL_CANNY_QUERY, settings.CAEVL_QUERY_BLUR)
        rec.t["edges"] = time.perf_counter() - t
        x = torch.from_numpy(ed)[None, None].to(loc.encoder.device)
        with torch.inference_mode():
            loc.encoder.model(x)
            sync()
            t = time.perf_counter()
            loc.encoder.model(x)
            sync()
        rec.t["cnn"] = time.perf_counter() - t

        lev = os.path.join(a.out, "levels", f"L{g:g}.npy")
        if not os.path.exists(lev):
            np.save(lev, np.asarray(toks))
        dsmac_tw = rec.d.get("T").shape if "T" in rec.d else (0, 0)
        R = settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + tile_m / 2  # DSMAC's R
        np.savez(os.path.join(a.out, stem + ".npz"), g=float(g), lat_sc=lat_sc, lon_sc=lon_sc, near=near,
                 R=R, th=dsmac_tw[0], tw=dsmac_tw[1], alt=float(r["alt"]),
                 cands=np.array(cands, np.float64).reshape(-1, 3), k_cand=-1 if k_cand is None else k_cand,
                 **{k_: v for k_, v in rec.d.items() if v is not None})
        n_near, px = len(near), int(rec.d.get("dsmac_px", -1))
        tw.writerow([stem, r["alt"], g, n_near, px] + [f"{rec.t.get(k_, float('nan')) * 1e3:.2f}" for k_ in keys])
        tcsv.flush()
        print(f"{i:2d} {stem[:10]} alt {float(r['alt']):6.1f} L{g:<5g} near {n_near:6d} dsmac_px {px:5d} "
              + " ".join(f"{k_} {rec.t.get(k_, float('nan')) * 1e3:.1f}" for k_ in keys), flush=True)
    tcsv.close()


if __name__ == "__main__":
    main()
