#!/usr/bin/env python3
"""Run the coarse mode h_heldout stage (sd/hh) on dev-set frames and write online_bench-format outputs.

    SD_MAP=<maps> SD_MODELS=<models> python tools/hheld_eval.py PRE_DIR REF_PROCESSED_DIR OUT_DIR
        [--split test] [--limit N] [--frames-file F] [--set KEY=JSON ...] [--device cuda]

PRE_DIR: an sd preprocess folder with the h_heldout stores (tools/hheld_refstore.py for the reference grid,
tools/hheld_build.py / code/preprocess for ours). REF_PROCESSED_DIR: coarse-retrieval-explore processed_data (devset:
frames.csv, metadata.csv, images; ground truth used ONLY for the hit flag). --set overrides sd.settings (e.g.
HH_FUSION_WEIGHTS=[0.4,0.4,0.2]).

OUT_DIR (appended per frame, resumable via done.txt):
  candidates.csv  online_bench CAND_COLS subset: frame_id, split, band, alt, pool, pool_rank, e, n, hit, src,
                  cfog_peak, cfog_z, rift_inliers, rift_matches (pool = "hh:dsmac@B", pool order)
  retrieval.csv   the HH_LIST retrieval list: frame_id, rank, e, n, row, score, hit
  peaks.csv       DSMAC peaks: frame_id, rank, e, n
  frames.csv      per frame: level, preview shape, list sizes, DSMAC px / gsd, stage seconds, final first-hit rank
  query_desc.npz  (written at the end) frame_ids, caevl, cvlad float32 query descriptors
"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np

from hheld_common import load_frames
from sd import geo, settings


def append(path, cols, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        if new:
            w.writerow(cols)
        for r in rows:
            w.writerow(["" if (isinstance(x, float) and not math.isfinite(x)) else x for x in (r.get(c, "") for c in cols)])


CAND = ["frame_id", "split", "band", "alt", "pool", "pool_rank", "e", "n", "hit", "src", "cfog_peak", "cfog_z",
        "rift_inliers", "rift_matches"]
RET = ["frame_id", "rank", "e", "n", "row", "score", "hit"]
PK = ["frame_id", "rank", "e", "n"]
FR = ["frame_id", "split", "band", "alt", "level", "preview_h", "preview_w", "n_ret", "n_peaks", "n_pool", "dsmac_px",
      "dsmac_gsd", "first_hit", "frame_s", "hh_encode_s", "hh_search_s", "hh_dsmac_s", "hh_input_s", "hh_gpu_s",
      "hh_rift_tail_s"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pre")
    ap.add_argument("ref")
    ap.add_argument("out")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--frames-file", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    for kv in a.set:
        k, v = kv.split("=", 1)
        if not hasattr(settings, k):
            raise SystemExit(f"unknown setting {k}")
        val = json.loads(v)
        setattr(settings, k, tuple(val) if isinstance(getattr(settings, k), tuple) else val)
    from sd.hh.pipeline import HHCoarse
    from sd.mapsrc import MapSet
    from sd.query import prepare

    frames = load_frames(a.ref, a.split)
    if a.frames_file:
        want = [l.strip() for l in open(a.frames_file) if l.strip() and not l.startswith("#")]
        by = {f["frame_id"]: f for f in frames}
        frames = [by[w] for w in want]
    frames = frames[:a.limit] if a.limit else frames
    os.makedirs(a.out, exist_ok=True)
    done_p = os.path.join(a.out, "done.txt")
    done = set(open(done_p).read().split()) if os.path.exists(done_p) else set()
    todo = [f for f in frames if f["frame_id"] not in done]
    with open(os.path.join(a.out, "run.json"), "w") as f:
        import cv2
        import torch
        json.dump(dict(vars(a), settings={k: v for k, v in settings.snapshot().items() if k.startswith("HH_")
                                          or k in ("COARSE", "MAP_DIR", "MODELS_DIR")},
                       cv2=cv2.__version__, numpy=np.__version__, torch=torch.__version__), f, indent=1, default=str)
    index = json.load(open(os.path.join(a.pre, "index.json")))
    tiles = np.load(os.path.join(a.pre, "tiles.npy"))
    maps = MapSet.from_index(index, None, a.pre)
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)  # noqa: E731
    hh = HHCoarse(a.pre, tiles, index, maps, None, a.device, log)
    qd = {}
    qd_path = os.path.join(a.out, "query_desc.npz")
    if os.path.exists(qd_path):
        z = np.load(qd_path)
        qd = {str(k): (c, v) for k, c, v in zip(z["frame_ids"], z["caevl"], z["cvlad"])}
    print(f"{a.split}: {len(frames)} frames, {len(todo)} to do", flush=True)
    t_all = time.time()
    try:
        for k, fr in enumerate(todo, 1):
            t0 = time.time()
            q = prepare(fr["meta"], fr["image_path"])
            r = hh.run(q, fr["lat_sc"], fr["lon_sc"])
            fs = time.time() - t0
            # evaluation only: footprint centre from the ground truth (scripts/evaluate.footprint)
            flat, flon = geo.local_to_latlon(fr["centre_off_e"], fr["centre_off_n"], fr["lat_gt"], fr["lon_gt"])
            te, tn = (float(np.asarray(x).reshape(-1)[0]) for x in
                      geo.approx_offsets_m(np.array([float(flat)]), np.array([float(flon)]), fr["lat_sc"], fr["lon_sc"]))
            half = settings.TILE_PX * r["level"] / 2
            hitf = lambda e, n: (np.hypot(np.asarray(e) - te, np.asarray(n) - tn) <= half)  # noqa: E731
            base = dict(frame_id=fr["frame_id"], split=fr["split"], band=fr["band"], alt=fr["alt"])
            ph = hitf(r["pool_e"], r["pool_n"])
            rows = []
            for i in range(len(r["pool_e"])):
                rows.append(dict(base, pool="hh:dsmac@B", pool_rank=i + 1, e=round(float(r["pool_e"][i]), 2),
                                 n=round(float(r["pool_n"][i]), 2), hit=int(ph[i]), src=str(r["pool_src"][i]),
                                 cfog_peak=float(r.get("cfog_peak", [np.nan] * (i + 1))[i]),
                                 cfog_z=float(r.get("cfog_z", [np.nan] * (i + 1))[i]),
                                 rift_inliers=float(r.get("rift_inliers", [np.nan] * (i + 1))[i]),
                                 rift_matches=float(r.get("rift_matches", [np.nan] * (i + 1))[i])))
            append(os.path.join(a.out, "candidates.csv"), CAND, rows)
            rh = hitf(r["ret_e"], r["ret_n"])
            append(os.path.join(a.out, "retrieval.csv"), RET,
                   [dict(frame_id=fr["frame_id"], rank=i + 1, e=round(float(r["ret_e"][i]), 2),
                         n=round(float(r["ret_n"][i]), 2), row=int(r["ret_rows"][i]), score=float(r["ret_score"][i]),
                         hit=int(rh[i])) for i in range(len(r["ret_e"]))])
            append(os.path.join(a.out, "peaks.csv"), PK,
                   [dict(frame_id=fr["frame_id"], rank=i + 1, e=round(float(r["peak_e"][i]), 2),
                         n=round(float(r["peak_n"][i]), 2)) for i in range(len(r["peak_e"]))])
            fh = ph[r["order"]]
            append(os.path.join(a.out, "frames.csv"), FR, [dict(
                base, level=r["level"], preview_h=r["preview"].shape[0], preview_w=r["preview"].shape[1],
                n_ret=len(r["ret_e"]), n_peaks=len(r["peak_e"]), n_pool=len(r["pool_e"]),
                dsmac_px=r.get("dsmac_px", ""), dsmac_gsd=r.get("dsmac_gsd", ""),
                first_hit=int(np.argmax(fh)) + 1 if fh.any() else "", frame_s=round(fs, 3),
                **{k: round(v, 3) for k, v in r["timings"].items()})])
            qd[fr["frame_id"]] = (r["desc"]["caevl"], r["desc"]["cvlad"])
            with open(done_p, "a") as f:
                f.write(fr["frame_id"] + "\n")
            if k % 10 == 0 or k == len(todo):
                ids = sorted(qd)
                np.savez(qd_path, frame_ids=np.array(ids), caevl=np.stack([qd[i][0] for i in ids]),
                         cvlad=np.stack([qd[i][1] for i in ids]))
            el = time.time() - t_all
            print(f"{k}/{len(todo)} {fr['frame_id'][:8]} {fr['band']:>8} {fs:5.1f} s first hit "
                  f"{int(np.argmax(fh)) + 1 if fh.any() else '-'} (eta {(len(todo) - k) * el / k / 60:.0f} min)",
                  flush=True)
    finally:
        hh.close()


if __name__ == "__main__":
    main()
