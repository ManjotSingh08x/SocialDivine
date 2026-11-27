"""Can the (cheap) fine matcher act as a coarse re-ranker? Oracle + re-rank study with the SHIPPED fine stage.

usage: fine_rerank_oracle.py --sd-code ~/ext/sd_final2/code --sd-models ~/ext/sd_final2/models
                             [--config f3v2_fused_grid] [--split test] [--top-n 64] [--matcher sp_lg]
                             [--limit N] [--out results/<split>/fine_rerank_<config>_<matcher>.csv]

For every frame of --split, takes the coarse candidates of results/<split>/<config>/candidates.csv (rank 1..top-n,
NMS-ed) and, when none of them is a hit, adds the TRUE footprint centre as an extra "oracle" candidate (rank 0).
Each candidate goes through the shipped code path (final/code/sd: query.prepare -> the localise() crop geometry ->
MinimaMatcher(sp_lg) or XoFTR -> Localiser.evaluate_matches with its acceptance checks), and one row per
(frame, candidate) is written: inliers, ok, failed checks, estimated position and its error to the truth.

scripts/fine_rerank_report.py turns the CSV into: does the true tile out-score every distractor; hit@k after
re-ranking by (ok, inliers); accept rate on the true tile; time per pair.
Resumable: frames already in --out are skipped.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time

import numpy as np

CRE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(CRE_ROOT)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sd-code", required=True, help="final/code of the shipped build (has sd/, MINIMA/, XoFTR/)")
    ap.add_argument("--sd-models", required=True, help="its models/ (minima/, xoftr/, dinov3/)")
    ap.add_argument("--config", default="f3v2_fused_grid")
    ap.add_argument("--split", default="test", choices=["tune", "test"])
    ap.add_argument("--top-n", type=int, default=64)
    ap.add_argument("--matcher", default="sp_lg", choices=["sp_lg", "xoftr"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--true-only", action="store_true",
                    help="match only the TRUE footprint centre (fine-stage acceptance with a perfect coarse stage)")
    ap.add_argument("--processed-dir", default=os.path.join(CRE_ROOT, "processed_data"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    pd_ = a.processed_dir
    # the shipped settings read these at import time
    os.environ["SD_MODELS"] = a.sd_models
    os.environ["SD_MAP"] = os.environ.get("CRE_SAT", os.path.join(REPO, "refdata", "satellite", "cartosat3_pan"))
    os.environ["SD_PREPROCESS"] = os.path.join(pd_, "sd_preprocess")
    os.environ["SD_MATCHER2"] = ""                     # we call one matcher explicitly
    sys.path.insert(0, a.sd_code)
    from sd import geo, query as sdq, settings  # noqa: E402
    from sd.localise import Localiser  # noqa: E402
    from sd.models import MinimaMatcher, XoFTRMatcher  # noqa: E402

    tag = "trueonly" if a.true_only else a.config
    out = a.out or os.path.join(CRE_ROOT, "results", a.split, f"fine_rerank_{tag}_{a.matcher}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            done = {r["frame_id"] for r in csv.DictReader(f)}

    # frames (offset priors + truth) and per-frame level of the coarse config
    with open(os.path.join(pd_, "devset", "frames.csv")) as f:
        frames = [r for r in csv.DictReader(f) if r["split"] == a.split]
    res_dir = os.path.join(CRE_ROOT, "results", a.split, a.config)
    with open(os.path.join(res_dir, "frames.csv")) as f:
        level_of = {r["frame_id"]: float(r["level"]) for r in csv.DictReader(f)}
    cands = {}
    with open(os.path.join(res_dir, "candidates.csv")) as f:
        for r in csv.DictReader(f):
            if int(r["rank"]) <= a.top_n:
                cands.setdefault(r["frame_id"], []).append(r)
    drone_dir = os.environ.get("CRE_DRONE", os.path.join(REPO, "refdata", "drone", "d1"))
    with open(os.path.join(drone_dir, "metadata.csv")) as f:
        meta_of = {os.path.splitext(r["filename"])[0]: r for r in csv.DictReader(f)}

    # shipped localiser for maps + evaluate_matches; the matcher under test is built here
    loc = Localiser.__new__(Localiser)
    from sd.mapsrc import MapSet, load_index  # noqa: E402
    loc.index = load_index(os.environ["SD_PREPROCESS"])
    loc.maps = MapSet.from_index(loc.index, os.environ["SD_MAP"], os.environ["SD_PREPROCESS"])
    matcher = MinimaMatcher("sp_lg", "auto") if a.matcher == "sp_lg" else XoFTRMatcher(device="auto")
    min_inl = settings.MIN_INLIERS2 if a.matcher == "sp_lg" else settings.MIN_INLIERS

    cols = ["frame_id", "band", "alt", "level", "rank", "oracle", "hit", "coarse_dist_m", "inliers", "ok", "fail",
            "est_err_m", "pair_ms"]
    new = not os.path.exists(out)
    fo = open(out, "a", newline="")
    w = csv.DictWriter(fo, fieldnames=cols)
    if new:
        w.writeheader()
    todo = [fr for fr in frames if fr["frame_id"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    t_all = time.time()
    for n_fr, fr in enumerate(todo, 1):
        fid = fr["frame_id"]
        meta = dict(meta_of[fid])
        meta["lat_sc"], meta["lon_sc"] = fr["lat_sc"], fr["lon_sc"]       # the offset prior, never the truth
        lat_sc, lon_sc = float(fr["lat_sc"]), float(fr["lon_sc"])
        lat_gt, lon_gt = float(fr["lat_gt"]), float(fr["lon_gt"])
        q = sdq.prepare(meta, os.path.join(drone_dir, "frames", fr["filename"]))
        g = level_of[fid]
        # == localise(): common matching resolution and crop size
        qi = q["info"]
        ho, wo = qi["shape"]
        margin_m = settings.CROP_MARGIN_TILES * settings.TILE_PX * g
        wc_m, hc_m = wo * qi["gsd"] + 2 * margin_m, ho * qi["gsd"] + 2 * margin_m
        g_m = max(qi["gsd"] / settings.MATCH_UPSAMPLE, max(wc_m, hc_m) / settings.MATCH_LONG_SIDE)
        wc, hc = int(round(wc_m / g_m)), int(round(hc_m / g_m))
        rw, rh = max(16, int(round(wo * qi["gsd"] / g_m))), max(16, int(round(ho * qi["gsd"] / g_m)))
        import cv2
        qimg = cv2.resize(q["image"], (rw, rh), interpolation=cv2.INTER_AREA if rw <= wo else cv2.INTER_LINEAR)
        qmask = cv2.resize(q["valid"].astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
        sx, sy = rw / wo, rh / ho
        quav = ((qi["uav_px"][0] + 0.5) * sx - 0.5, (qi["uav_px"][1] + 0.5) * sy - 0.5)
        # true footprint centre (oracle candidate)
        ce, cn = float(fr["centre_off_e"]), float(fr["centre_off_n"])
        fp_lat, fp_lon = geo.local_to_latlon(ce, cn, lat_gt, lon_gt)
        cl = [(int(c["rank"]), 0, int(c["hit"]), float(c["lat"]), float(c["lon"]), float(c["dist_m"]))
              for c in sorted(cands.get(fid, []), key=lambda c: int(c["rank"]))]
        if a.true_only:
            cl = [(0, 1, 1, float(fp_lat), float(fp_lon), 0.0)]
        elif not any(h for _, _, h, *_ in cl):
            cl.insert(0, (0, 1, 1, float(fp_lat), float(fp_lon), 0.0))
        for rank, oracle, hit, lat_t, lon_t, dist in cl:
            t = time.time()
            sat, smask = loc.maps.render(lat_t, lon_t, g_m, wc, hc)
            if smask.mean() < 0.2:
                continue
            p0, p1, _ = matcher(qimg, qmask, sat, smask)
            r = Localiser.evaluate_matches(loc, p0, p1, qmask, smask, quav, g_m, lat_t, lon_t, wc, hc,
                                           lat_sc, lon_sc, min_inliers=min_inl)
            ms = (time.time() - t) * 1e3
            err = ""
            if "lat" in r:
                err = round(float(geo.haversine_m(r["lat"], r["lon"], lat_gt, lon_gt)), 1)
            w.writerow({"frame_id": fid, "band": fr["band"], "alt": fr["alt"], "level": g, "rank": rank,
                        "oracle": oracle, "hit": hit, "coarse_dist_m": round(dist, 1),
                        "inliers": int(r.get("inliers", 0)), "ok": int(bool(r.get("ok"))),
                        "fail": "|".join(r.get("fail", [])), "est_err_m": err, "pair_ms": round(ms, 1)})
        fo.flush()
        if n_fr % 10 == 0:
            el = time.time() - t_all
            print(f"{n_fr}/{len(todo)} frames, {el / n_fr:.1f} s/frame, ETA {(len(todo) - n_fr) * el / n_fr / 60:.0f} min",
                  flush=True)
    fo.close()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
