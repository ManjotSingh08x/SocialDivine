#!/usr/bin/env python3
"""Time XoFTR inside, module by module, at the solution's real input sizes (CUDA events), in fp32 and autocast.

    SD_MAP=... SD_MODELS=... SD_PREPROCESS=... python3 4-2_text_xoftr_breakdown.py DATASET_DIR [--frames 6] [--reps 5]

Input sizes come from the solution itself (localise's matching-resolution block on real frames), the
images are a real query and a real satellite crop, so the coarse/fine match counts are realistic.
Parts: backbone (CNN, both images) | coarse transformer (pos enc + 4x self/cross linear attention) |
coarse matching (projection, similarity, dual softmax, mutual NN -> matches) | fine process | fine matching.
"""
import argparse, csv, math, os, statistics, sys
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.environ.get("SD_CODE") or os.path.join(HERE, "..", "..", "code")))
from sd import settings  # noqa: E402
from sd.localise import Localiser  # noqa: E402
from sd.query import prepare  # noqa: E402
from einops.einops import rearrange  # noqa: E402


def sizes_and_pairs(loc, rows, ds):
    import cv2
    out = []
    for r in rows:
        meta = {k: v for k, v in r.items() if "gtruth" not in k}
        q = prepare(meta, os.path.join(ds, "images", r["filename"]))
        g = min(loc.levels, key=lambda L: abs(math.log(q["preview_gsd"] / L)))
        qi = q["info"]; ho, wo = qi["shape"]
        margin_m = settings.CROP_MARGIN_TILES * settings.TILE_PX * g
        wc_m, hc_m = wo * qi["gsd"] + 2 * margin_m, ho * qi["gsd"] + 2 * margin_m
        g_m = max(qi["gsd"] / settings.MATCH_UPSAMPLE, max(wc_m, hc_m) / settings.MATCH_LONG_SIDE)
        wc, hc = int(round(wc_m / g_m)), int(round(hc_m / g_m))
        rw, rh = max(16, int(round(wo * qi["gsd"] / g_m))), max(16, int(round(ho * qi["gsd"] / g_m)))
        qimg = cv2.resize(q["image"], (rw, rh), interpolation=cv2.INTER_AREA if rw <= wo else cv2.INTER_LINEAR)
        qmask = cv2.resize(q["valid"].astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
        sat, smask = loc.maps.render(float(r["lat_gtruth"]), float(r["lon_gtruth"]), g_m, wc, hc)  # true place
        out.append((r["filename"], loc.matcher._tensor(qimg, qmask), loc.matcher._tensor(sat, smask)))
    return out


def run_parts(m, im0, im1, ev):
    """XoFTR.forward, unchanged maths, with CUDA events between the parts."""
    data = {"image0": im0, "image1": im1, "bs": 1, "hw0_i": im0.shape[2:], "hw1_i": im1.shape[2:]}
    eps = 1e-6
    ev[0].record()
    i0 = (im0 - im0.mean(dim=[2, 3], keepdim=True)) / (im0.std(dim=[2, 3], keepdim=True) + eps)
    i1 = (im1 - im1.mean(dim=[2, 3], keepdim=True)) / (im1.std(dim=[2, 3], keepdim=True) + eps)
    c0, m0, f0 = m.backbone(i0)
    c1, m1, f1 = m.backbone(i1)
    data.update({"hw0_c": c0.shape[2:], "hw1_c": c1.shape[2:], "hw0_m": m0.shape[2:], "hw1_m": m1.shape[2:],
                 "hw0_f": f0.shape[2:], "hw1_f": f1.shape[2:]})
    ev[1].record()
    c0p, c1p = c0.clone(), c1.clone()
    a = rearrange(m.pos_encoding(c0), "n c h w -> n (h w) c")
    b = rearrange(m.pos_encoding(c1), "n c h w -> n (h w) c")
    a, b = m.loftr_coarse(a, b, None, None)
    ev[2].record()
    m.coarse_matching(a, b, data)
    ev[3].record()
    u0, u1 = m.fine_process(f0, f1, m0, m1, a, b, c0p, c1p, data)
    ev[4].record()
    m.fine_matching(u0, u1, data)
    ev[5].record()
    torch.cuda.synchronize()
    return [ev[i].elapsed_time(ev[i + 1]) for i in range(5)], int(data["mkpts0_f"].shape[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset"); ap.add_argument("--frames", type=int, default=6); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--modes", default="fp32,autocast_fp16,autocast_bf16", help="comma list of fp32/autocast_fp16/autocast_bf16")
    a = ap.parse_args()
    mp = os.path.join(a.dataset, "metadata.csv")
    rows = list(csv.DictReader(open(mp if os.path.isfile(mp) else os.path.join(a.dataset, "images", "metadata.csv"))))
    rows = rows[:: max(1, len(rows) // a.frames)][: a.frames]
    loc = Localiser()
    m = loc.matcher.model
    pairs = sizes_and_pairs(loc, rows, a.dataset)
    parts = ["backbone", "coarse_transformer", "coarse_matching", "fine_process", "fine_matching"]
    print(f"device {torch.cuda.get_device_name(0)} | torch {torch.__version__} | modes {a.modes}", flush=True)
    known = {"fp32": None, "autocast_fp16": torch.float16, "autocast_bf16": torch.bfloat16}
    modes = [(md, known[md]) for md in a.modes.split(",")]
    ref = {}
    for mode, dt in modes:
        tot = {p: [] for p in parts}; walls = []; nm = []
        for name, t0, t1 in pairs:
            for rep in range(a.reps + 1):
                ev = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
                with torch.inference_mode(), torch.autocast("cuda", dtype=dt or torch.float32, enabled=dt is not None):
                    ms, n = run_parts(m, t0, t1, ev)
                if rep == 0:
                    continue  # first rep per size: allocator/kernel selection
                for p, v in zip(parts, ms):
                    tot[p].append(v)
                walls.append(sum(ms)); nm.append(n)
            ref.setdefault(name, n) if mode == "fp32" else None
        med = {p: statistics.median(v) for p, v in tot.items()}
        s = sum(med.values())
        print(f"\n== {mode}: median total {statistics.median(walls):.0f} ms/pair, matches median {statistics.median(nm):.0f}", flush=True)
        for p in parts:
            print(f"   {p:20s} {med[p]:8.1f} ms  {100 * med[p] / s:5.1f} %", flush=True)
    print("\nsizes (query h x w | crop h x w):", sorted({(tuple(t0.shape[2:]), tuple(t1.shape[2:])) for _, t0, t1 in pairs}))


if __name__ == "__main__":
    main()
