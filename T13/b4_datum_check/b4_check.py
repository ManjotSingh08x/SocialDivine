#!/usr/bin/env python3
"""B4 DEM-datum check: when does B4 fire, and what does the takeoff-datum fix change? (no models, no matching)

For every frame of a split, runs the real sd.t12_ops.apply_b4_flyable_dem_agl twice:
  cur = frozen T13 (B4 inactive -> datum-free, cfg.takeoff_dem_m = None)
  fix = b4_keep_takeoff_datum=True (B4 inactive but alt_takeoff_pt_dem valid -> datum = takeoff)
and evaluates, at the ground-truth footprint, the altitude quantities the fine stage gates on (ttiers.py /
render_compare_pnp.py formulas):
  agl_loc  = max(20, alt + (datum - z_fp))   or max(20, alt) when datum-free   -> PnP/RC gate |cam_agl-agl_loc|/agl_loc <= rc_max_alt_rel
  z_clean  = (datum or z_fp) + alt                                             -> S1 veto / verify: |z_pnp - z_clean| <= abs + rel*alt
against the reference camera height z_true = alt_takeoff_pt_dem + alt_raw (metadata definition), i.e. what a
correct PnP pose measures. A frame "fails" a gate when the correct pose itself would be outside the tolerance.

Usage: python b4_check.py --code <dir containing sd/> --dem <tif> --split <dir with metadata.csv> --site NAME --out DIR
"""
import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--dem", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--site", required=True)
    ap.add_argument("--tier", default="t13")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    from sd import settings, t12_ops, ttiers, geo
    from sd.dem import load_dem_from_index, dem_contains
    from sd.pnp_pose import body_to_ned
    from sd.query import R_BODY_FROM_CAM

    blk = settings.resolve_tier_config(a.tier)
    cfg = ttiers.tier_cfg(blk)
    assert blk.get("b4_flyable_dem_agl"), f"B4 is off in {a.tier}"
    dem, src = load_dem_from_index(None, None, a.dem, bbox=None, log=lambda *x: None)
    kw = dict(min_flyable_clearance_m=float(blk["b4_min_flyable_clearance_m"]),
              min_flyable_frac=float(blk["b4_min_flyable_frac"]), deadband_m=float(blk["b4_deadband_m"]))
    low_thr = float(blk.get("b13_lowalt_max_agl") or 0.0)
    tol = dict(rc_rel=float(cfg.rc_max_alt_rel),
               s1_abs=float(cfg.s1_veto_alt_abs_tol_m), s1_rel=float(cfg.s1_veto_alt_rel_tol),
               v_abs=float(cfg.verify_alt_abs_tol_m), v_rel=float(cfg.verify_alt_rel_tol))

    rows = list(csv.DictReader(open(Path(a.split) / "metadata.csv")))
    out_rows = []
    for r in rows:
        lat_sc, lon_sc = float(r["lat_sc"]), float(r["lon_sc"])
        alt_raw, takeoff = float(r["alt"]), float(r["alt_takeoff_pt_dem"])
        z_true = takeoff + alt_raw
        # ground-truth footprint centre: camera axis from IMU attitude, hit on the DEM (2 iterations)
        R = body_to_ned(float(r["yaw"]), float(r["pitch"]), float(r["roll"])) @ R_BODY_FROM_CAM
        d = R[:, 2]
        la_g, lo_g = float(r["lat_gtruth"]), float(r["lon_gtruth"])
        la_f, lo_f = la_g, lo_g
        for _ in range(2):
            z_fp = float(dem.sample(np.array([la_f]), np.array([lo_f]))[0])
            lam = (z_true - z_fp) / max(float(d[2]), 0.3)
            la_f, lo_f = [float(np.atleast_1d(v)[0]) for v in geo.local_to_latlon(lam * d[1], lam * d[0], la_g, lo_g)]
        z_fp = float(dem.sample(np.array([la_f]), np.array([lo_f]))[0])
        true_agl = z_true - z_fp
        dem_active = bool(dem_contains(dem, lat_sc, lon_sc))
        rec = dict(frame=r["filename"][:10], alt_raw=alt_raw, takeoff=takeoff, z_fp=round(z_fp, 1),
                   true_agl_fp=round(true_agl, 1), dem_active=dem_active)
        for mode, keep in (("cur", False), ("fix", True)):
            if dem_active:
                meta_eff, datum, info = t12_ops.apply_b4_flyable_dem_agl(dict(r), dem, lat_sc, lon_sc,
                                                                         keep_takeoff_datum=keep, **kw)
            else:
                meta_eff, datum, info = dict(r), None, {"reason": "missing_dem"}
            alt_i = float(meta_eff["alt"])
            agl_loc = max(20.0, alt_i + (datum - z_fp)) if datum is not None else max(20.0, alt_i)
            rc_rel = abs(true_agl - agl_loc) / agl_loc
            z_clean = (datum if datum is not None else z_fp) + alt_i
            ez = z_clean - z_true
            s1_tol = tol["s1_abs"] + tol["s1_rel"] * alt_i
            v_tol = tol["v_abs"] + tol["v_rel"] * alt_i
            rec.update({
                f"{mode}_reason": info.get("reason", "datum_jump_corrected" if info.get("b4_active") else "?"),
                f"{mode}_active": bool(info.get("b4_active")),
                f"{mode}_datum_diff": info.get("datum_diff_m"),
                f"{mode}_alt_i": round(alt_i, 1), f"{mode}_datum": None if datum is None else round(datum, 1),
                f"{mode}_low": alt_i < low_thr,
                f"{mode}_agl_loc_err": round(agl_loc - true_agl, 1), f"{mode}_rc_rel": round(rc_rel, 3),
                f"{mode}_rc_fail": rc_rel > tol["rc_rel"],
                f"{mode}_zclean_err": round(ez, 1),
                f"{mode}_s1_fail": abs(ez) > s1_tol, f"{mode}_verify_fail": abs(ez) > v_tol,
            })
        out_rows.append(rec)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"b4_{a.site}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    def stats(key, sel=None):
        v = np.array([abs(x[key]) for x in out_rows if sel is None or sel(x)], float)
        if not v.size:
            return "n=0"
        return f"n={v.size} median {np.median(v):.1f} p90 {np.percentile(v, 90):.1f} max {v.max():.1f}"

    n = len(out_rows)
    summ = {
        "site": a.site, "tier": a.tier, "n": n, "dem": a.dem, "tolerances": tol, "low_thr": low_thr,
        "b4_reasons": dict(Counter(x["cur_reason"] for x in out_rows)),
        "b4_active": sum(x["cur_active"] for x in out_rows),
        "takeoff_values": sorted({x["takeoff"] for x in out_rows}),
        "low_switch_flips_vs_raw_alt": sum((x["alt_raw"] < low_thr) != x["cur_low"] for x in out_rows),
        "changed_by_fix": sum(x["cur_datum"] != x["fix_datum"] for x in out_rows),
    }
    for mode in ("cur", "fix"):
        summ[mode] = {
            "agl_loc_abs_err_m": stats(f"{mode}_agl_loc_err"),
            "zclean_abs_err_m": stats(f"{mode}_zclean_err"),
            "rc_gate_fail": sum(x[f"{mode}_rc_fail"] for x in out_rows),
            "s1_veto_fail": sum(x[f"{mode}_s1_fail"] for x in out_rows),
            "verify_fail": sum(x[f"{mode}_verify_fail"] for x in out_rows),
        }
    (out / f"b4_{a.site}_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))
    worst = sorted(out_rows, key=lambda x: -abs(x["cur_zclean_err"]))[:8]
    print("worst frames (current model):")
    for x in worst:
        print(f"  {x['frame']} alt {x['alt_raw']:.0f} takeoff {x['takeoff']:.0f} ground@fp {x['z_fp']:.0f} "
              f"B4 {x['cur_reason']} diff {x['cur_datum_diff']} | cur z_err {x['cur_zclean_err']:+.0f} m "
              f"rc_rel {x['cur_rc_rel']:.2f} s1_fail {x['cur_s1_fail']} | fix z_err {x['fix_zclean_err']:+.0f} m "
              f"rc_rel {x['fix_rc_rel']:.2f}")


if __name__ == "__main__":
    main()
