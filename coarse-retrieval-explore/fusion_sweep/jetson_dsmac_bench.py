#!/usr/bin/env python3
"""DSMAC implementations on the same frames: time (render / correlation / peaks), GPU memory, peak agreement, R@k.

    python fusion_sweep/jetson_dsmac_bench.py --split tune --frames-file fusion_sweep/jetson45.txt
        [--arms square16:1.6:square:10:2500,sep16:1.6:sep:0:0,sep32:3.2:sep:0:0] [--out fusion_sweep/results_online]
        [--jetson] [--allow-non-jetson]

An arm is name:min_gsd:square|sep:max_frames:max_px (0 = no limit; max_frames counts the frames the arm ran on;
max_px skips frames whose DSMAC disc is larger: the square filter is O(r^2) per pixel and takes over 10 min per
frame even on kratos' RTX 5070 Ti for a 7420 px disc at 1.6 m/px). square = cre/dsmac.py's original single (2r+1)^2
max_pool2d in peaks(); sep = the separable row/column max filter of the end-term submission (identical peaks).
Correlation maths are cre/dsmac.correlate_disc in every arm (the end-term port uses the same maths; its template is
the native-aspect frame instead of the padded native@cover preview).
Per frame and arm: dsmac_px, render / corr / peaks ms (CUDA-synchronised), GPU peak MB, first-hit rank of the DSMAC
peaks alone and of the c2_heldout il_8 pool (CAEVL + CNN-VLAD retrieval interleaved with the first 8 peaks), and the
overlap of the top-16 peaks with the first arm's (positions within 1 m).
Output: <out>/<split>/dsmac.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CRE_ROOT = os.path.dirname(HERE)
for _p in (CRE_ROOT, os.path.join(CRE_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

COLS = ["frame_id", "band", "alt", "arm", "min_gsd", "peaks_impl", "dsmac_gsd", "dsmac_px", "render_ms", "corr_ms",
        "peaks_ms", "gpu_peak_mb", "first_hit_peaks", "first_hit_il8", "top16_overlap_first_arm"]


def first_hit(e, n, te, tn, half):
    d = np.hypot(np.asarray(e) - te, np.asarray(n) - tn)
    h = np.flatnonzero(d <= half)
    return int(h[0] + 1) if h.size else ""


def main(argv=None):
    import torch
    from cre import config
    from cre.dsmac import correlate_disc, disc_peaks, render_disc
    from cre.ext.caevl import CaevlNet, CaevlVladNet, vlad_model_dir
    from cre.index import TileIndex
    from cre.levels import make_policy
    from cre.qcache import load_frames
    from cre.querying import make_query, prepare_frame
    from cre.registry import load_config
    from cre.vendor import geo
    from cre.vendor.mapsrc import MapSet
    from evaluate import footprint
    from fusion_sweep.online_bench import build_ext_retriever, guard_state, select_frames
    from rerank_dsmac import rank_variant
    import json

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["tune", "test"])
    ap.add_argument("--frames-file", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--arms", default="square16:1.6:square:10:2500,sep16:1.6:sep:0:0,sep32:3.2:sep:0:0")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--sat-dir", default=config.SAT_DIR)
    ap.add_argument("--caevl-dir", default=os.environ.get("CAEVL_DIR", os.path.join(config.REPO, "weights", "caevl")))
    ap.add_argument("--out", default=os.path.join(HERE, "results_online"))
    ap.add_argument("--jetson", action="store_true")
    ap.add_argument("--allow-non-jetson", action="store_true")
    a = ap.parse_args(argv)
    guard = guard_state(a.allow_non_jetson) if a.jetson else None
    arms = []
    for s in a.arms.split(","):
        name, g, impl, k, mpx = s.split(":")
        arms.append((name, float(g), impl == "sep", int(k), int(mpx)))
    ran = {arm[0]: 0 for arm in arms}

    frames = select_frames([f for f in load_frames(a.processed_dir) if f.split == a.split], a.frames_file, a.limit)
    index = TileIndex(a.processed_dir)
    with open(os.path.join(a.processed_dir, "map_index.json")) as f:
        maps = MapSet.from_index(json.load(f), a.sat_dir, a.processed_dir)
    cw = os.path.join(a.caevl_dir, "caevl_heldout_vicregl.pt")
    caevl = CaevlNet(cw, a.device)
    cvlad = CaevlVladNet(cw, vlad_model_dir(os.path.join(a.processed_dir, "models"), cw, 3, 64), a.device)
    retr = build_ext_retriever(load_config(os.path.join(CRE_ROOT, "configs/caevl/frozen/c2_heldout.json")),
                               a.processed_dir)
    out = os.path.join(a.out, a.split)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "dsmac.csv")
    print(f"{len(frames)} frames, arms {arms}, guard {guard}", flush=True)

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    warm = True
    with open(path, "w", newline="") as fcsv:
        w = csv.writer(fcsv, lineterminator="\n")
        w.writerow(COLS)
        for k, fr in enumerate(frames):
            prep = prepare_frame(fr)
            q = make_query(prep, fr, "native", make_policy("cover", index.levels))
            pv = q.preview_valid.astype(bool)
            b = SimpleNamespace(ext={"caevl_heldout": caevl.encode_u8(q.preview[None], pv[None], query=True)[0],
                                     "cvlad_heldout_conv3_c64": cvlad.encode_u8(q.preview[None], pv[None], query=True)[0]})
            r = retr.retrieve(q, b, max_k=config.EVAL_MAX_K)
            lat = np.array([c.lat for c in r.candidates])
            lon = np.array([c.lon for c in r.candidates])
            ce, cn = geo.approx_offsets_m(lat, lon, fr.lat_sc, fr.lon_sc)
            fp = footprint(fr)
            te, tn = (float(np.asarray(x)[0]) for x in geo.approx_offsets_m(np.array([fp[0]]), np.array([fp[1]]),
                                                                           fr.lat_sc, fr.lon_sc))
            first_pk = None
            for name, g, sep, kmax, mpx in arms:
                if kmax and ran[name] >= kmax:
                    continue
                if mpx:
                    th, tw = q.preview.shape
                    gc = max(float(q.level), g)
                    R = config.SEARCH_RADIUS_M + config.SEARCH_MARGIN_M + np.hypot(fr.centre_off_e, fr.centre_off_n) \
                        + config.TILE_PX * float(q.level) / 2
                    if int(np.ceil(2 * R / gc)) + int(max(th, tw) * float(q.level) / gc) > mpx:
                        continue
                ran[name] += 1
                for rep in range(2 if (warm and sep) else 1):   # the very first call per arm pays cuFFT plan / allocator warm-up
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    t0 = time.perf_counter()
                    rend = render_disc(maps, q.preview, pv, q.level, fr.lat_sc, fr.lon_sc, fr.centre_off_e,
                                       fr.centre_off_n, g)
                    t1 = time.perf_counter()
                    sync()
                    ds = correlate_disc(maps, q.preview, pv, q.level, fr.lat_sc, fr.lon_sc, fr.centre_off_e,
                                        fr.centre_off_n, ("orient",), g, a.device, rendered=rend)
                    sync()
                    t2 = time.perf_counter()
                    pe, pn, _ = disc_peaks(ds, "orient", 200, separable=sep)
                    sync()
                    t3 = time.perf_counter()
                mem = torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else float("nan")
                c = dict(cand_e=np.asarray(ce, np.float64), cand_n=np.asarray(cn, np.float64), peak_e=pe, peak_n=pn,
                         tile_m=r.tile_m)
                e8, n8 = rank_variant(c, "il_8")
                top = {(round(x), round(y)) for x, y in zip(pe[:16], pn[:16])}
                if first_pk is None:
                    first_pk = top
                ov = len(top & first_pk) / max(1, len(first_pk))
                w.writerow([fr.frame_id, fr.band, fr.alt, name, g, "sep" if sep else "square", ds.gsd_c,
                            rend[0].shape[0], round((t1 - t0) * 1e3, 1), round((t2 - t1) * 1e3, 1),
                            round((t3 - t2) * 1e3, 1), round(mem, 1), first_hit(pe, pn, te, tn, r.tile_m / 2),
                            first_hit(np.asarray(e8)[:128], np.asarray(n8)[:128], te, tn, r.tile_m / 2), round(ov, 3)])
                fcsv.flush()
                print(f"{k + 1}/{len(frames)} {fr.frame_id[:8]} {name}: px {rend[0].shape[0]} render "
                      f"{(t1 - t0):.2f} s corr {(t2 - t1):.2f} s peaks {(t3 - t2):.2f} s mem {mem:.0f} MB", flush=True)
                del ds, rend
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            warm = False
    print("done", flush=True)


if __name__ == "__main__":
    main()
