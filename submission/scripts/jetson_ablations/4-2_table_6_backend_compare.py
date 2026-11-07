#!/usr/bin/env python3
"""XoFTR backends on real pairs: PyTorch fp32 (as shipped), PyTorch autocast bf16, TensorRT engines.

    SD_MAP=... SD_MODELS=... SD_PREPROCESS=... python3 4-2_table_6_backend_compare.py DATASET_DIR \
        [--engine bf16=xoftr_bf16.engine --engine fp32=xoftr_fp32.engine ...] [--frames 12] [--reps 3]

Pairs: for each frame, the solution's own query image at matching resolution, against (a) the crop at the
TRUE position (should match) and (b) the crop at the top retrieval candidate (mostly a wrong place). Per
backend: ms per pair (median), matches, and, after the solution's own filtering + MAGSAC (sd.localise),
inliers and the UAV position. Position difference to the fp32 reference is reported in metres, and
"accept" is the solution's acceptance (inliers, scale, rotation, inside), so a backend that changes
decisions shows up directly.
"""
import argparse
import csv
import math
import os
import statistics
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.environ.get("SD_CODE") or os.path.join(HERE, "..", "..", "code")))
sys.path.insert(0, HERE)
from sd import geo, settings  # noqa: E402
from sd.localise import Localiser, homography, valid_points  # noqa: E402
from sd.query import prepare  # noqa: E402
from sd import trt_xoftr as XT  # noqa: E402  (the solution's own TRT code)


def foreign_gpu_jobs():
    """Other GPU jobs started while we measure (an evaluation harness or a solution container)."""
    me = os.getpid()
    hits = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="ignore")
        except OSError:
            continue
        if "harness/evaluate.py" in cmd or "/data/code/run serve" in cmd:
            hits.append(f"{pid}:{cmd[:60]}")
    return hits


def pairs_for(loc, rows, ds):
    import cv2

    out = []
    for r in rows:
        meta = {k: v for k, v in r.items() if "gtruth" not in k}
        q = prepare(meta, os.path.join(ds, "images", r["filename"]))
        g, cands = loc.candidates(q, float(r["lat_sc"]), float(r["lon_sc"]))
        qi = q["info"]; ho, wo = qi["shape"]
        margin_m = settings.CROP_MARGIN_TILES * settings.TILE_PX * g
        wc_m, hc_m = wo * qi["gsd"] + 2 * margin_m, ho * qi["gsd"] + 2 * margin_m
        g_m = max(qi["gsd"] / settings.MATCH_UPSAMPLE, max(wc_m, hc_m) / settings.MATCH_LONG_SIDE)
        wc, hc = int(round(wc_m / g_m)), int(round(hc_m / g_m))
        rw, rh = max(16, int(round(wo * qi["gsd"] / g_m))), max(16, int(round(ho * qi["gsd"] / g_m)))
        qimg = cv2.resize(q["image"], (rw, rh), interpolation=cv2.INTER_AREA if rw <= wo else cv2.INTER_LINEAR)
        qmask = cv2.resize(q["valid"].astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
        sx, sy = rw / wo, rh / ho
        quav = ((qi["uav_px"][0] + 0.5) * sx - 0.5, (qi["uav_px"][1] + 0.5) * sy - 0.5)
        ce, cn = q["centre_offset_m"]
        flat, flon = geo.local_to_latlon(ce, cn, float(r["lat_gtruth"]), float(r["lon_gtruth"]))
        for kind, (la, lo) in (("truth", (flat, flon)), ("top1", cands[0][:2] if cands else (flat, flon))):
            sat, smask = loc.maps.render(la, lo, g_m, wc, hc)
            out.append(dict(name=r["filename"][:8], kind=kind, qimg=qimg, qmask=qmask, sat=sat, smask=smask,
                            quav=quav, g_m=g_m, wc=wc, hc=hc, lat=la, lon=lo))
    return out


def evaluate(p, p0, p1):
    """The solution's post-processing (match_candidate without the map render) -> inliers, position, accept."""
    keep = valid_points(p0, p["qmask"], settings.VALID_MARGIN_PX) & valid_points(p1, p["smask"], settings.VALID_MARGIN_PX)
    p0, p1 = p0[keep], p1[keep]
    H, inl = homography(p0, p1)
    res = {"matches": int(len(p0)), "inliers": int(inl.sum()), "accept": False, "e": None, "n": None}
    if H is None:
        return res
    A = H[:2, :2]
    scale = math.sqrt(abs(np.linalg.det(A)))
    rot = math.degrees(math.atan2(A[1, 0], A[0, 0]))
    u = H @ np.array([p["quav"][0], p["quav"][1], 1.0])
    if abs(u[2]) < 1e-9:
        return res
    ux, uy = u[0] / u[2], u[1] / u[2]
    res.update(e=(ux + 0.5 - p["wc"] / 2) * p["g_m"], n=(p["hc"] / 2 - uy - 0.5) * p["g_m"])
    res["accept"] = (res["inliers"] >= settings.MIN_INLIERS and settings.SCALE_RANGE[0] <= scale <= settings.SCALE_RANGE[1]
                     and abs(rot) <= settings.MAX_ROTATION_DEG and 0 <= ux < p["wc"] and 0 <= uy < p["hc"])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--engine", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--compile", action="append", default=[], metavar="BACKEND[:bf16]",
                    help="torch.compile variants of the static part, e.g. inductor, inductor:bf16, cudagraphs "
                         "(dynamic shapes; first_ms per pair shows compile / recompile cost)")
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default="bench_compare.csv")
    a = ap.parse_args()
    mp = os.path.join(a.dataset, "metadata.csv")
    rows = list(csv.DictReader(open(mp if os.path.isfile(mp) else os.path.join(a.dataset, "images", "metadata.csv"))))
    rows = rows[:: max(1, len(rows) // a.frames)][: a.frames]
    settings.XOFTR_BACKEND = "torch"  # reference = shipped PyTorch; engines are attached below
    loc = Localiser()
    matcher, model = loc.matcher, loc.matcher.model
    pairs = pairs_for(loc, rows, a.dataset)

    def torch_backend(dtype):
        def run(t0, t1):
            batch = {"image0": t0, "image1": t1}
            with torch.inference_mode(), torch.autocast("cuda", dtype=dtype or torch.float32, enabled=dtype is not None):
                model(batch)
            return batch
        return run

    backends = [("torch_fp32", torch_backend(None)), ("torch_autocast_bf16", torch_backend(torch.bfloat16))]
    for spec in a.engine:
        name, path = spec.split("=", 1)
        eng = XT.TRTStatic(path)

        def run(t0, t1, eng=eng):
            with torch.inference_mode():
                return XT.finish(model, t0, t1, eng(t0, t1))
        backends.append((f"trt_{name}", run))
    for spec in a.compile:
        import copy

        cb, _, prec = spec.partition(":")
        mc = copy.deepcopy(model)
        try:
            mc.backbone = torch.compile(mc.backbone, backend=cb, dynamic=True)
            mc.loftr_coarse = torch.compile(mc.loftr_coarse, backend=cb, dynamic=True)
        except Exception as e:
            print(f"compile {spec} unavailable: {e!r}", file=sys.stderr)
            continue
        dt = torch.bfloat16 if prec == "bf16" else None

        def run(t0, t1, mc=mc, dt=dt):
            batch = {"image0": t0, "image1": t1}
            with torch.inference_mode(), torch.autocast("cuda", dtype=dt or torch.float32, enabled=dt is not None):
                mc(batch)
            return batch
        backends.append((f"compile_{cb}" + (f"_{prec}" if prec else ""), run))

    table, ref = [], {}
    dead = set()
    for bname, fn in backends:
        for p in pairs:
            if bname in dead:
                break
            t0, t1 = matcher._tensor(p["qimg"], p["qmask"]), matcher._tensor(p["sat"], p["smask"])
            times, first = [], None
            try:
                for rep in range(a.reps + 1):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    data = fn(t0, t1)
                    torch.cuda.synchronize()
                    if rep:
                        times.append(time.perf_counter() - t)
                    else:
                        first = time.perf_counter() - t  # includes any (re)compilation for this input shape
            except Exception as e:  # e.g. torch.compile without a working triton
                print(f"{bname} failed: {e!r}"[:300], file=sys.stderr, flush=True)
                dead.add(bname)
                break
            foreign = foreign_gpu_jobs()
            if foreign:
                print(f"!!! another GPU job is running, {bname} {p['name']} is contaminated: {foreign}", file=sys.stderr, flush=True)
            p0 = data["mkpts0_f"].float().cpu().numpy().astype(np.float64)
            p1 = data["mkpts1_f"].float().cpu().numpy().astype(np.float64)
            res = evaluate(p, p0, p1)
            key = (p["name"], p["kind"])
            if bname == "torch_fp32":
                ref[key] = res
            r0 = ref[key]
            dpos = (math.hypot(res["e"] - r0["e"], res["n"] - r0["n"])
                    if res["e"] is not None and r0["e"] is not None else None)
            table.append({"backend": bname, "frame": p["name"], "pair": p["kind"], "shape0": tuple(t0.shape[2:]),
                          "shape1": tuple(t1.shape[2:]), "ms": round(1000 * statistics.median(times), 1),
                          "first_ms": round(1000 * first, 1), "foreign_gpu_job": int(bool(foreign)),
                          "raw_matches": int(data["mkpts0_f"].shape[0]), **{k: res[k] for k in ("matches", "inliers", "accept")},
                          "dpos_vs_fp32_m": round(dpos, 2) if dpos is not None else "", "accept_same": res["accept"] == r0["accept"]})
        print(f"{bname} done", file=sys.stderr, flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"\n{len(pairs)} pairs ({len(rows)} frames x truth/top1) | {torch.cuda.get_device_name(0)}")
    print(f"{'backend':22s} {'ms/pair':>8s} {'speedup':>8s} {'first-call ms (1st / max later)':>32s} {'matches':>8s} "
          f"{'inliers(truth)':>15s} {'accept truth/top1':>18s} {'same decision':>13s} {'|dpos| med/max m (truth, accepted)':>34s}")
    base = None
    for bname, _ in backends:
        rs = [r for r in table if r["backend"] == bname]
        if not rs:
            print(f"{bname:22s} FAILED (see stderr)")
            continue
        ms = statistics.median(r["ms"] for r in rs)
        fc = f"{rs[0]['first_ms']:.0f} / {max((r['first_ms'] for r in rs[1:]), default=0):.0f}"
        base = base or ms
        tr = [r for r in rs if r["pair"] == "truth"]
        dp = [r["dpos_vs_fp32_m"] for r in tr if r["dpos_vs_fp32_m"] != "" and ref[(r["frame"], "truth")]["accept"]]
        print(f"{bname:22s} {ms:8.0f} {base / ms:7.2f}x {fc:>32s} {statistics.median(r['raw_matches'] for r in rs):8.0f} "
              f"{statistics.median(r['inliers'] for r in tr):15.0f} "
              f"{sum(r['accept'] for r in tr):>8d}/{sum(r['accept'] for r in rs if r['pair'] == 'top1'):<9d} "
              f"{sum(r['accept_same'] for r in rs):>6d}/{len(rs):<6d} "
              f"{(f'{statistics.median(dp):.2f} / {max(dp):.2f}' if dp else '-'):>34s}")
    print(f"\nper pair: {a.out}")


if __name__ == "__main__":
    main()
