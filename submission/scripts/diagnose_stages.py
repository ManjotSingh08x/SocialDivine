#!/usr/bin/env python3
"""Stage-by-stage check of the solution against the ground truth (DEV set only, never part of serve).

It builds the solution's own Localiser and calls its methods (candidates, match_candidate, localise), so the
numbers are those of the code that is frozen. Ground truth is used only to measure:

  coarse  rank of the right tile among ALL tiles in the search disc (right = nearest tile to the true
          footprint centre), and whether a tile within half a tile size of it is in the top-K passed on
  fine    for every top-K candidate: inliers, checks, error of its UAV position (m, sigma)
  oracle  fine matching on a crop centred on the TRUE footprint centre (fine stage alone, retrieval removed)
  final   Localiser.localise() exactly as serve calls it (time budget, early stop, reject), error and points

    SD_MAP=... SD_MODELS=... SD_PREPROCESS=... python3 scripts/diagnose_stages.py DATASET_DIR OUT_DIR \
        [--limit 40] [--viz 8]

DATASET_DIR = images/ + metadata.csv with lat_gtruth/lon_gtruth (use a perturb_sc.py copy: in the raw dev set
lat_sc equals the truth). OUT_DIR gets frames.csv, summary.txt and viz/<frame>/*.png. The images show
competition data: keep OUT_DIR out of git.
"""
import argparse
import csv
import math
import os
import statistics
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from sd import geo, settings  # noqa: E402
from sd.localise import Localiser, homography, match_long_side, valid_points  # noqa: E402
from sd.query import prepare  # noqa: E402

BINS = [(1, 10), (2, 6), (4, 3), (8, 0)]


def sigma_m(alt, fx):
    return math.sqrt(8 ** 2 + (3 * max(alt, 100.0) / fx) ** 2)


def points(err, sig):
    if err is None:
        return 0
    for k, p in BINS:
        if err <= k * sig:
            return p
    return -20


def u8(a):
    return np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8)


def label(img, text):
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    for col, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(img, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, th, cv2.LINE_AA)
    return img


def match_prep(q, g):
    """The matching-resolution block of Localiser.localise, unchanged."""
    qi = q["info"]
    ho, wo = qi["shape"]
    margin_m = settings.CROP_MARGIN_TILES * settings.TILE_PX * g
    wc_m, hc_m = wo * qi["gsd"] + 2 * margin_m, ho * qi["gsd"] + 2 * margin_m
    g_m = max(qi["gsd"] / settings.MATCH_UPSAMPLE, max(wc_m, hc_m) / match_long_side(q["agl"]))
    wc, hc = int(round(wc_m / g_m)), int(round(hc_m / g_m))
    rw, rh = max(16, int(round(wo * qi["gsd"] / g_m))), max(16, int(round(ho * qi["gsd"] / g_m)))
    qimg = cv2.resize(q["image"], (rw, rh), interpolation=cv2.INTER_AREA if rw <= wo else cv2.INTER_LINEAR)
    qmask = cv2.resize(q["valid"].astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
    sx, sy = rw / wo, rh / ho
    quav = ((qi["uav_px"][0] + 0.5) * sx - 0.5, (qi["uav_px"][1] + 0.5) * sy - 0.5)
    return qimg, qmask, quav, g_m, wc, hc


def draw_pair(loc, qimg, qmask, quav, g_m, lat_c, lon_c, wc, hc, gt_ll, tag):
    """Re-run one candidate to get the crop and matches for the pictures (same functions as match_candidate)."""
    sat, smask = loc.maps.render(lat_c, lon_c, g_m, wc, hc)
    if smask.mean() < 0.2:
        return None, None
    p0, p1, _ = loc.matcher(qimg, qmask, sat, smask)
    keep = valid_points(p0, qmask, settings.VALID_MARGIN_PX) & valid_points(p1, smask, settings.VALID_MARGIN_PX)
    p0, p1 = p0[keep], p1[keep]
    H, inl = homography(p0, p1)
    sel = np.flatnonzero(inl)[:250]
    a = cv2.cvtColor(u8(qimg), cv2.COLOR_GRAY2BGR)
    b = cv2.cvtColor(u8(sat), cv2.COLOR_GRAY2BGR)
    k0 = [cv2.KeyPoint(float(x), float(y), 2) for x, y in p0[sel]]
    k1 = [cv2.KeyPoint(float(x), float(y), 2) for x, y in p1[sel]]
    pair = cv2.drawMatches(a, k0, b, k1, [cv2.DMatch(i, i, 0) for i in range(len(sel))], None,
                           matchColor=(0, 220, 0), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    pair = label(pair, f"{tag}: {int(inl.sum())}/{len(p0)} inliers")
    over = None
    if H is not None:
        warped = cv2.warpPerspective(qimg, H, (wc, hc))
        wm = cv2.warpPerspective(qmask.astype(np.float32), H, (wc, hc)) > 0.99
        over = b.copy()
        over[wm, 2] = u8(warped)[wm]  # red channel = warped thermal
        uav = H @ np.array([quav[0], quav[1], 1.0])
        if abs(uav[2]) > 1e-9:
            cv2.drawMarker(over, (int(uav[0] / uav[2]), int(uav[1] / uav[2])), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
        # truth in crop pixels: east/north of the crop centre -> pixel (inverse of localise's mapping)
        e, n = geo.approx_offsets_m(gt_ll[0], gt_ll[1], lat_c, lon_c)
        tx, ty = float(e) / g_m + wc / 2 - 0.5, hc / 2 - float(n) / g_m - 0.5
        cv2.drawMarker(over, (int(tx), int(ty)), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 20, 2)
        over = label(over, f"{tag}: red = warped thermal, red + = estimate, green x = truth")
    return pair, over


def rank_stats(name, ranks, ks):
    found = [r for r in ranks if r is not None]
    n = len(ranks)
    if not found:
        return f"{name}: never ({n} frames)"
    rec = ", ".join(f"@{k} {sum(r <= k for r in found) / n:.0%}" for k in ks)
    return (f"{name}: in {len(found)}/{n} | mean {statistics.mean(found):.1f}, median {statistics.median(found):g}, "
            f"best {min(found)}, worst {max(found)} | recall {rec}")


def accepted(pair):
    """match_candidate gives (MATCHER result, MATCHER2 result): the MATCHER2 one when it accepted, else MATCHER's."""
    r, r2 = pair
    return r2 if r2 is not None and r2["ok"] else r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--viz", type=int, default=8)
    ap.add_argument("--skip-fine", action="store_true", help="skip matching every top-K candidate (no budget)")
    ap.add_argument("--skip-oracle", action="store_true", help="skip the crop at the true footprint centre")
    a = ap.parse_args()
    meta_path = os.path.join(a.dataset, "metadata.csv")
    if not os.path.isfile(meta_path):
        meta_path = os.path.join(a.dataset, "images", "metadata.csv")
    with open(meta_path, newline="") as f:
        rows = list(csv.DictReader(f))[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    loc = Localiser()
    recs = []
    for i, r in enumerate(rows):
        name = r["filename"]
        path = os.path.join(a.dataset, "images", name)
        meta = {k: v for k, v in r.items() if "gtruth" not in k}
        lat_sc, lon_sc = float(r["lat_sc"]), float(r["lon_sc"])
        lat_gt, lon_gt = float(r["lat_gtruth"]), float(r["lon_gtruth"])
        alt, fx = float(r["alt"]), float(r["cam_fx"])
        sig = sigma_m(alt, fx)
        t0 = time.time()
        q = prepare(meta, path)
        ce, cn = q["centre_offset_m"]
        fc_lat, fc_lon = geo.local_to_latlon(ce, cn, lat_gt, lon_gt)  # true footprint centre
        rec = {"filename": name, "alt": alt, "sigma_m": round(sig, 2),
               "prior_offset_m": round(float(geo.haversine_m(lat_sc, lon_sc, lat_gt, lon_gt)))}

        # ---- coarse: the full ranking inside the search disc (same maths as Localiser.candidates) ----
        g = min(loc.levels, key=lambda L: abs(math.log(q["preview_gsd"] / L)))
        lats, lons, toks = loc.by_level[g]
        tile_m = settings.TILE_PX * g
        e, n = geo.approx_offsets_m(lats, lons, lat_sc, lon_sc)
        radius = settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + tile_m / 2
        near = np.flatnonzero(e * e + n * n <= radius * radius)
        qt = loc.query_descriptor(q["preview"], q["preview_valid"])  # centred as in serve when settings.CENTRE_DESCRIPTORS
        scores = toks[near].astype(np.float32) @ qt
        fe, fn = geo.approx_offsets_m(lats[near], lons[near], fc_lat, fc_lon)
        d = np.hypot(fe, fn)
        tgt = int(np.argmin(d))
        rec.update(level=g, preview_gsd=round(q["preview_gsd"], 3), tiles_in_disc=int(len(near)),
                   right_tile_dist_m=round(float(d[tgt]), 1), right_tile_score=round(float(scores[tgt]), 4),
                   best_score=round(float(scores.max()), 4),
                   coarse_rank_all=int((scores > scores[tgt]).sum()) + 1)

        g2, cands = loc.candidates(q, lat_sc, lon_sc)
        assert g2 == g
        hits = [k + 1 for k, (la, lo, _) in enumerate(cands)
                if geo.haversine_m(la, lo, fc_lat, fc_lon) <= tile_m / 2]
        rec["coarse_rank_topk"] = hits[0] if hits else None

        # ---- fine: every top-K candidate (no time budget, no early stop: the full picture) ----
        qimg, qmask, quav, g_m, wc, hc = match_prep(q, g)
        fine = []
        for k, (la, lo, sc) in enumerate([] if a.skip_fine else cands):
            res = accepted(loc.match_candidate(qimg, qmask, quav, g_m, la, lo, wc, hc, lat_sc, lon_sc))
            err = float(geo.haversine_m(res["lat"], res["lon"], lat_gt, lon_gt)) if res and "lat" in res else None
            fine.append((k + 1, res, err))
        good = [k for k, res, err in fine if err is not None and err <= 4 * sig]
        ok_good = [k for k, res, err in fine if err is not None and err <= 4 * sig and res["ok"]]
        ok_bad = [k for k, res, err in fine if res and res["ok"] and (err is None or err > 4 * sig)]
        rec.update(fine_first_within_4sig=good[0] if good else None, fine_good_passing=len(ok_good),
                   fine_wrong_passing=len(ok_bad),
                   fine_detail=" ".join(
                       f"#{k}:{res['inliers'] if res else '-'}inl/"
                       f"{(f'{err / sig:.1f}sig' if err is not None else '-')}"
                       f"{'' if res and res['ok'] else '(x:' + ','.join(res.get('fail', ['nofit'])) + ')' if res else '(x:empty)'}"
                       for k, res, err in fine))

        # ---- oracle: crop centred on the true footprint centre ----
        o = None if a.skip_oracle else accepted(loc.match_candidate(qimg, qmask, quav, g_m, fc_lat, fc_lon, wc, hc,
                                                                    lat_sc, lon_sc))
        o_err = float(geo.haversine_m(o["lat"], o["lon"], lat_gt, lon_gt)) if o and "lat" in o else None
        rec.update(oracle_inliers=o["inliers"] if o else None, oracle_ok=bool(o and o["ok"]),
                   oracle_err_sigma=round(o_err / sig, 2) if o_err is not None else None,
                   oracle_fail=",".join(o.get("fail", [])) if o else "empty")

        # ---- final: exactly what serve answers ----
        t1 = time.time()
        status, lat, lon, conf, info = loc.localise(path, meta, t1)
        f_err = float(geo.haversine_m(lat, lon, lat_gt, lon_gt)) if lat is not None else None
        rec.update(status=status, final_err_m=round(f_err, 1) if f_err is not None else None,
                   final_err_sigma=round(f_err / sig, 2) if f_err is not None else None,
                   points=points(f_err, sig) if status == "match" else 0,
                   points_if_answered=points(f_err, sig), conf=round(conf or 0, 3),
                   serve_seconds=round(time.time() - t1, 2), tried=len(info.get("tried", [])),
                   rerank_s=info.get("rerank_s"), dsmac_s=info.get("dsmac_s"), by=info.get("by", settings.MATCHER if status == "match" else ""))
        recs.append(rec)

        if i < a.viz:
            vd = os.path.join(a.out, "viz", name.rsplit(".", 1)[0])
            os.makedirs(vd, exist_ok=True)
            nu = cv2.cvtColor(u8(q["image"]), cv2.COLOR_GRAY2BGR)
            ux, uy = q["info"]["uav_px"]
            cv2.drawMarker(nu, (int(ux), int(uy)), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
            cv2.imwrite(os.path.join(vd, "01_query_north_up.png"), label(nu, f"north-up {q['info']['gsd']:.2f} m/px, + = UAV"))
            cells = [label(q["preview"], "query preview")]
            for k, (la, lo, sc) in enumerate(cands):
                t, _ = loc.maps.render(la, lo, g, settings.TILE_PX, settings.TILE_PX)
                ok = " RIGHT" if (k + 1) in hits else ""
                cells.append(label(u8(t), f"#{k + 1} s={sc:.3f}{ok}"))
            while len(cells) % 3:
                cells.append(np.zeros_like(cells[0]))
            cells = [c if c.ndim == 3 else cv2.cvtColor(c, cv2.COLOR_GRAY2BGR) for c in cells]
            cv2.imwrite(os.path.join(vd, "02_coarse_topk.png"),
                        np.vstack([np.hstack(cells[j:j + 3]) for j in range(0, len(cells), 3)]))
            pics = [(f"cand{k}", la, lo) for k, (la, lo, _) in enumerate(cands, 1)] + [("oracle", fc_lat, fc_lon)]
            for tag, la, lo in pics:
                pair, over = draw_pair(loc, qimg, qmask, quav, g_m, la, lo, wc, hc, (lat_gt, lon_gt), tag)
                if pair is not None:
                    cv2.imwrite(os.path.join(vd, f"03_{tag}_matches.png"), pair)
                if over is not None:
                    cv2.imwrite(os.path.join(vd, f"04_{tag}_overlay.png"), over)
        print(f"{i + 1}/{len(rows)} {name[:8]} alt {alt:4.0f} | coarse rank {rec['coarse_rank_all']}/{len(near)} "
              f"topK {rec['coarse_rank_topk']} | fine 1st<=4sig #{rec['fine_first_within_4sig']} | oracle "
              f"{rec['oracle_inliers']}inl {rec['oracle_err_sigma']}sig {'ok' if rec['oracle_ok'] else rec['oracle_fail']} | "
              f"serve {status} {rec['final_err_sigma']}sig -> {rec['points']} pts ({rec['serve_seconds']} s, {rec['tried']} tried)"
              f" | {time.time() - t0:.0f} s", flush=True)

    with open(os.path.join(a.out, "frames.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    n = len(recs)
    pts = sum(x["points"] for x in recs)
    lines = [
        f"{a.dataset} | {n} frames | TOP_K {settings.TOP_K} | MIN_INLIERS {settings.MIN_INLIERS} | "
        f"MIN_INLIER_RATIO {settings.MIN_INLIER_RATIO} | XoFTR {settings.XOFTR_BACKEND} | "
        f"centring {'on' if settings.CENTRE_DESCRIPTORS else 'off'} | encoder {settings.RETRIEVAL_ENCODER} | "
        f"rerank {settings.RERANK} (top {settings.RERANK_N}) | matcher {settings.MATCHER} + {settings.MATCHER2 or '-'} | "
        f"deadline {settings.DEADLINE_S} s | prior offset median "
        f"{statistics.median(x['prior_offset_m'] for x in recs):.0f} m",
        rank_stats("COARSE rank of the right tile among all tiles in the disc", [x["coarse_rank_all"] for x in recs],
                   (1, 3, 8, 20, 32, 100)),
        rank_stats(f"COARSE rank of a right tile in the top-{settings.TOP_K} passed on",
                   [x["coarse_rank_topk"] for x in recs], (1, 3, 8)),
        rank_stats("FINE rank of the first candidate within 4 sigma", [x["fine_first_within_4sig"] for x in recs],
                   (1, 3, 8)),
        f"FINE: candidates within 4 sigma that pass the checks: {sum(x['fine_good_passing'] > 0 for x in recs)}/{n} "
        f"frames; WRONG candidates that pass the checks: {sum(x['fine_wrong_passing'] for x in recs)} "
        f"(in {sum(x['fine_wrong_passing'] > 0 for x in recs)} frames)",
        f"ORACLE (crop at the truth): within 4 sigma {sum((x['oracle_err_sigma'] or 99) <= 4 for x in recs)}/{n}, "
        f"passes the checks {sum(x['oracle_ok'] for x in recs)}/{n}, median inliers "
        f"{statistics.median(x['oracle_inliers'] or 0 for x in recs):g}",
        f"FINAL (Localiser.localise as serve): answered {sum(x['status'] == 'match' for x in recs)}/{n}, "
        f"wrong (>8 sigma) {sum(x['points'] == -20 for x in recs)}, points {pts} -> accuracy {pts / (10 * n):.3f}; "
        f"if it always answered {sum(x['points_if_answered'] for x in recs) / (10 * n):.3f}",
        f"serve time per frame on this machine: mean {statistics.mean(x['serve_seconds'] for x in recs):.1f} s, "
        f"max {max(x['serve_seconds'] for x in recs):.1f} s",
    ]
    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
