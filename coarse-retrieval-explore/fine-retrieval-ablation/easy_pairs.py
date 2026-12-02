#!/usr/bin/env python3
"""T3: easy pairs with exact ground truth. If the matchers fail here, the problem is the code or the input, not the
thermal <-> optical gap. Tune frames only (the test split stays untouched).

  python easy_pairs.py --pairs selfwarp [--n 50] [--degrade both]   satellite crop vs a random warp of itself
  python easy_pairs.py --pairs drone    [--n 50]                    overlapping thermal frames (GT from metadata)
  python easy_pairs.py --pairs satsat   [--n 50]                    2023 scene058 vs a 2024 scene, same place
  options: --inners minimalg2048,splg2048,sp_mnn[,sp_superglue]   -> results/easy_pairs/<pairs>.csv + a summary line each

selfwarp: the production truth crop (margin 0.5 geometry) is the "crop"; the "query" is that crop warped by a random
homography (rotation +-15 deg, scale 0.8-1.25, shift +-10 % , gain / gamma / noise) into a query-sized window.
--degrade adds the production query's resolution loss: the window is shrunk to the native 320 px long side and
upsampled back, as the thermal frame is (a 1.3-1.5x upsample). GT = the inverse warp.
drone: two tune frames whose true footprints overlap (centre distance < 0.4 footprint, altitude ratio < 1.5), both
north-up at the coarser of their GSDs. GT = translation from the true positions and the nadir pixels.
satsat: the same ground window rendered from the 2023 scene and from a 2024 scene (both valid). GT = identity.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ablate as A  # noqa: E402  (sets the paths)

MS, FM, geometry = A.MS, A.FM, A.geometry
OUT = os.path.join(A.OUT, "easy_pairs")


def _prod_geometry(ctx, q):
    with A.live.patched([(A.S, "CROP_MARGIN_TILES", 0.5)]):
        return geometry.match_geometry(q["info"], ctx["tile_m"] / FM.TILE_PX)


def random_warp(rng, src_wh, dst_wh):
    """Homography crop px -> query px: centre to centre, rotation +-15 deg, scale 0.8-1.25, shift +-10 %."""
    (sw, sh), (dw, dh) = src_wh, dst_wh
    a = math.radians(rng.uniform(-15, 15))
    s = math.exp(rng.uniform(math.log(0.8), math.log(1.25)))
    t = rng.uniform(-0.1, 0.1, 2) * np.array([dw, dh])
    T0 = np.array([[1, 0, -sw / 2], [0, 1, -sh / 2], [0, 0, 1]])
    RS = np.array([[s * math.cos(a), -s * math.sin(a), 0], [s * math.sin(a), s * math.cos(a), 0], [0, 0, 1]])
    T1 = np.array([[1, 0, dw / 2 + t[0]], [0, 1, dh / 2 + t[1]], [0, 0, 1]])
    return T1 @ RS @ T0


def photometric(rng, img, mask):
    g = rng.uniform(0.7, 1.3)
    gamma = rng.uniform(0.7, 1.4)
    out = np.clip(np.clip(img, 0, 1) ** gamma * g + rng.normal(0, 0.02, img.shape), 0, 1).astype(np.float32)
    out[~mask] = 0
    return out


def degrade(img, mask, native_long=320):
    import cv2
    h, w = img.shape
    f = native_long / max(h, w)
    if f >= 1:
        return img, mask
    small = cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), mask


def pairs_selfwarp(fr, render, n, rng, deg):
    import cv2
    from cre.vendor import query as vquery
    for ctx, L in fr[:n]:
        q = vquery.prepare(ctx["meta"], ctx["image_path"])
        g = _prod_geometry(ctx, q)
        c = render(float(L["lat_gt"]), float(L["lon_gt"]), {"gsd": g["g_m"], "w": g["wc"], "h": g["hc"]})
        if c.img is None:
            continue
        Hq = random_warp(rng, (g["wc"], g["hc"]), (g["rw"], g["rh"]))
        img0 = cv2.warpPerspective(c.img, Hq, (g["rw"], g["rh"]), flags=cv2.INTER_LINEAR)
        m0 = cv2.warpPerspective(c.mask.astype(np.uint8), Hq, (g["rw"], g["rh"]), flags=cv2.INTER_NEAREST) > 0
        img0 = photometric(rng, img0, m0)
        if deg:
            img0, m0 = degrade(img0, m0)
        quav = (g["rw"] / 2, g["rh"] / 2)
        yield ctx["frame_id"], img0, m0, c.img, c.mask, np.linalg.inv(Hq), quav


def drone_pairs(fr, n, rng):
    """Overlapping tune-frame pairs, nearest-first, each frame used at most once."""
    from cre.vendor import geo
    items = [(ctx, L) for ctx, L in fr]
    lat = np.array([L["lat_gt"] for _, L in items])
    lon = np.array([L["lon_gt"] for _, L in items])
    alt = np.array([max(float(L["alt"]), 50.0) for _, L in items])
    fp = 320 * alt / np.array([float(L["cam_fx"]) for _, L in items])
    cand = []
    for i in range(len(items)):
        e, nn = geo.approx_offsets_m(lat, lon, lat[i], lon[i])
        d = np.hypot(e, nn)
        r = np.maximum(alt, alt[i]) / np.minimum(alt, alt[i])
        for j in np.nonzero((d < 0.4 * np.minimum(fp, fp[i])) & (r < 1.5))[0]:
            if j > i:
                cand.append((d[j] / min(fp[i], fp[j]), i, j))
    used, out = set(), []
    for _, i, j in sorted(cand):
        if i in used or j in used:
            continue
        used |= {i, j}
        out.append((items[i], items[j]))
    rng.shuffle(out)
    return out[:n]


def pairs_drone(fr, n, rng):
    import cv2
    from cre.vendor import geo
    from cre.vendor import query as vquery
    for (ca, La), (cb, Lb) in drone_pairs(fr, n, rng):
        qa, qb = (vquery.prepare(c["meta"], c["image_path"]) for c in (ca, cb))
        g = max(qa["info"]["gsd"], qb["info"]["gsd"])
        ims = []
        for q in (qa, qb):
            h, w = q["image"].shape
            f = q["info"]["gsd"] / g
            size = (max(8, round(w * f)), max(8, round(h * f)))
            ims.append((cv2.resize(q["image"], size, interpolation=cv2.INTER_AREA),
                        cv2.resize(q["valid"].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0,
                        np.array(q["info"]["uav_px"], float) * f))
        (i0, m0, u0), (i1, m1, u1) = ims
        e, nn = (float(v) for v in geo.approx_offsets_m(La["lat_gt"], La["lon_gt"], Lb["lat_gt"], Lb["lon_gt"]))
        shift = u1 - u0 + np.array([e / g, -nn / g])
        yield f"{ca['frame_id'][:8]}-{cb['frame_id'][:8]}", i0, m0, i1, m1, shift, tuple(u0)


def pairs_satsat(fr, render, n, rng):
    """Same ground window from the 2023 scene and an overlapping 2024 scene. Window size / GSD from a tune frame's
    production geometry; centre drawn uniformly in the two scenes' bounding-box overlap until both are >= 90 % valid."""
    from cre.vendor import query as vquery
    srcs = render.maps().sources
    old = [s for s in srcs if "2023" in os.path.basename(s.path)]
    new = [s for s in srcs if "2024" in os.path.basename(s.path)]
    pairs = []
    for so in old:
        for sn in new:
            w, s_, e, n_ = (max(so.bounds_wgs84[0], sn.bounds_wgs84[0]), max(so.bounds_wgs84[1], sn.bounds_wgs84[1]),
                            min(so.bounds_wgs84[2], sn.bounds_wgs84[2]), min(so.bounds_wgs84[3], sn.bounds_wgs84[3]))
            if e > w and n_ > s_:
                pairs.append((so, sn, (w, s_, e, n_)))
    if not pairs:
        print("no overlapping 2023 / 2024 scenes")
        return
    k = 0
    for ctx, L in fr:
        if k >= n:
            return
        q = vquery.prepare(ctx["meta"], ctx["image_path"])
        g = _prod_geometry(ctx, q)
        so, sn, (w, s_, e, n_) = pairs[k % len(pairs)]
        for _ in range(50):
            lat, lon = rng.uniform(s_, n_), rng.uniform(w, e)
            a, ma = so.render(lat, lon, g["g_m"], g["wc"], g["hc"])
            b, mb = sn.render(lat, lon, g["g_m"], g["wc"], g["hc"]) if a is not None and ma.mean() >= 0.9 else (None, None)
            if b is not None and mb.mean() >= 0.9:
                k += 1
                yield f"{ctx['frame_id'][:8]}@{lat:.4f},{lon:.4f}", a, ma, b, mb, np.zeros(2), (g["wc"] / 2, g["hc"] / 2)
                break


def match_pair(inner_name, img0, m0, img1, m1, gt, quav):
    m = A.get_matcher(inner_name, {"ratio": None} if inner_name == "sp_mnn" else {})
    inner = m.inner
    inner.prepare_query(img0, m0)
    r = inner.match_crops([img1], [m1])[0]
    keep = geometry.valid_points(r["p0"], m0, A.S.VALID_MARGIN_PX) & geometry.valid_points(r["p1"], m1, A.S.VALID_MARGIN_PX)
    p0, p1 = r["p0"][keep], r["p1"][keep]
    H, inl = geometry.homography(p0, p1)
    kp0, d0 = A.sp_features(inner, img0, m0)
    kp1, d1 = A.sp_features(inner, img1, m1)
    return A.funnel_metrics(kp0, d0, kp1, d1, gt, m1, p0, p1, inl, H, quav)


def main(argv=None):
    import pandas as pd
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", choices=("selfwarp", "drone", "satsat"), required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--degrade", choices=("no", "yes", "both"), default="both")
    ap.add_argument("--inners", default="minimalg2048,splg2048,sp_mnn")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    fr = MS.frames("tune")
    p = MS.paths()
    render = A.R.Renderer(p["processed_dir"], p["sat_dir"], "s0")
    render.begin_ms = 0.0                       # standalone use (no per-frame begin_frame)
    inners = a.inners.split(",")
    variants = {"no": [False], "yes": [True], "both": [False, True]}[a.degrade] if a.pairs == "selfwarp" else [None]
    rows, t0 = [], time.time()
    for deg in variants:
        rng = np.random.default_rng(a.seed)
        gen = (pairs_selfwarp(fr, render, a.n, rng, deg) if a.pairs == "selfwarp" else
               pairs_drone(fr, a.n, rng) if a.pairs == "drone" else pairs_satsat(fr, render, a.n, rng))
        for pid, img0, m0, img1, m1, gt, quav in gen:
            for inner in inners:
                with torch.inference_mode():
                    f = match_pair(inner, img0, m0, img1, m1, gt, quav)
                rows.append({"pairs": a.pairs, "pair": pid, "degraded": deg, "inner": inner,
                             "size0": json.dumps(img0.shape), "size1": json.dumps(img1.shape), **f})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"no {a.pairs} pairs found")
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{a.pairs}.csv")
    df.to_csv(path, index=False)
    keys = ["inner"] + (["degraded"] if a.pairs == "selfwarp" else [])
    summ = df.groupby(keys).agg(pairs=("pair", "nunique"), n_kp0=("n_kp0", "median"), n_kp1=("n_kp1", "median"),
                                rep3=("rep3", "median"), nnprec3=("nnprec3", "median"), n_match=("n_match", "median"),
                                match_gt3=("match_gt3", "median"), n_inl=("n_inl", "median"),
                                ok30=("n_inl", lambda s: (s >= 30).mean()), h_err_px=("h_err_px", "median"))
    print(summ.round(3).to_string())
    print(f"wrote {path} ({time.time() - t0:.0f} s)")
    return df


if __name__ == "__main__":
    main()
