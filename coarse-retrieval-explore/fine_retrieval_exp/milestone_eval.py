#!/usr/bin/env python3
"""Preliminary evaluation of a training milestone checkpoint (ckpt_p33 / p67 / p100), launched in the background by
train.py so results appear on Drive while training continues. Tune split only: the test split stays reserved for the
final frozen choice (sweep.py step 6).

  python milestone_eval.py --kind desc --ckpt runs/desc_disk_adapter/ckpt_p33.pt --pct 33
  python milestone_eval.py --kind lg   --ckpt runs/lg_disk_official/ckpt_p67.pt --pct 67 --extractor official

What it measures (margin m0.10, query x1.0, setting s0 = the 9.1 grid's default):
  desc  true-tile funnel on the 180 tune frames for the stage-1 descriptor with the official DISK-LightGlue:
        descriptor-NN precision / repeatability (the gate-1a quantities; matches are not meaningful, LightGlue was
        trained for the old descriptor space)
  lg    the same funnel for (extractor, retrained LightGlue) - GT-consistent matches / inliers (gate-1b quantity) -
        plus the full protocol on the 180 tune frames: points at thresholds 30 and the best tune threshold, answered,
        wrong (> 8 sigma), and the per-band table
Reference rows (official DISK-LG, F_disk) are computed once and cached. Output (Drive, via results/):
  results/milestones/<arm>.json  (summary, read by analyze_milestones.py)    results/milestones/gate_<arm>.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp  # noqa: E402

A, MS = exp.A, exp.MS
MARGIN, SETTING = "m0.10", 0
OUTDIR = os.path.join(A.OUT, "milestones")


def register(arm, ext, lg):
    inner = f"fre|disk|{ext}|{lg}"
    A.ARMS[arm] = (inner, exp.SETTINGS, f"milestone: extractor {ext}, LG {lg}")
    A.ARM_DOCS[arm] = ("milestone checkpoint", "", "", "", "")
    return arm


def funnel(arm):
    import pandas as pd
    p = os.path.join(OUTDIR, f"gate_{arm}.csv")
    if not os.path.exists(p):
        exp.gate([arm], MARGIN, SETTING, log=print, out=p)
    d = pd.read_csv(p)
    cols = [c for c in ("rep6", "rep6_chance", "nnprec6", "n_match", "match_gt12", "n_inl", "inl_gt12") if c in d]
    med = d[cols].median().round(4).to_dict()
    med["accept_like"] = round(float((d.inl_gt12 >= 30).mean()), 4) if "inl_gt12" in d else None
    med["by_band_inl_gt12"] = d.groupby("group").inl_gt12.median().round(1).to_dict() if "inl_gt12" in d else {}
    return med


def protocol(arm):
    import subprocess
    subprocess.run([sys.executable, "exp.py", "run", "--split", "tune", "--arms", arm, "--margins", MARGIN,
                    "--settings", str(SETTING)], cwd=HERE, check=False)
    df = A.score("tune", arm, MARGIN, settings=[SETTING])
    d = df[(df.rule == MS.OBJ_RULE) & (df.k == MS.OBJ_K)]
    if d.empty:
        return {}
    per_thr = d.groupby("thr").points.mean()
    best_thr = int(per_thr.idxmax())
    out = {"frames": int(d.frame_id.nunique()), "points_thr30": round(float(per_thr.get(30, float("nan"))), 3),
           "best_thr": best_thr, "points_best_thr": round(float(per_thr.max()), 3)}
    for t in (30, best_thr):
        x = d[d.thr == t]
        out[f"t{t}"] = {"answered": round(float(x.answered.mean()), 3),
                        "wrong": round(float((x.err_sigma > 8).mean()), 4),
                        "le_1sigma": round(float((x.err_sigma <= 1).mean()), 3),
                        "by_band": x.groupby("group").points.mean().round(2).to_dict()}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=("desc", "lg"), required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pct", type=int, required=True)
    ap.add_argument("--extractor", default="official", help="lg: 'official' or the stage-1 checkpoint")
    a = ap.parse_args(argv)
    os.makedirs(OUTDIR, exist_ok=True)
    t0 = time.time()
    run = os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))
    arm = f"MS_{run}_p{a.pct}"
    ck = os.path.abspath(a.ckpt)
    ref = "F_disk"                    # official DISK-LG; shares its m0.10 s0 caches with sweep.py step 1
    if a.kind == "desc":
        register(arm, ck, "official")
    else:
        ext = "disk" if a.extractor in ("official", "disk") else os.path.abspath(a.extractor)
        register(arm, ext, ck)
    res = {"arm": arm, "run": run, "kind": a.kind, "pct": a.pct, "ckpt": ck, "margin": MARGIN, "setting": SETTING,
           "funnel": funnel(arm), "funnel_ref_F_disk": funnel(ref)}
    if a.kind == "lg":
        res["protocol"] = protocol(arm)
        rp = os.path.join(OUTDIR, "protocol_F_disk.json")
        if not os.path.exists(rp):
            json.dump(protocol(ref), open(rp, "w"), indent=1)
        res["protocol_ref_F_disk"] = json.load(open(rp))
    res["minutes"] = round((time.time() - t0) / 60, 1)
    res["created"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    p = os.path.join(OUTDIR, f"{arm}.json")
    json.dump(res, open(p + ".tmp", "w"), indent=1, default=str)
    os.replace(p + ".tmp", p)
    print(json.dumps(res, default=str)[:2000])
    print(f"wrote {p}")
    import subprocess
    subprocess.run([sys.executable, os.path.join(HERE, "analyze_milestones.py")], cwd=HERE, check=False)


if __name__ == "__main__":
    main()
