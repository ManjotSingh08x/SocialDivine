#!/usr/bin/env python3
"""Fallback chain from cached results (FIXES.md 9.1 item 5): answer with the primary arm; only when the primary accepts
nothing on a frame's candidate list, answer with the fallback arm. No new matching: both arms' per-frame caches are
re-scored with their own thresholds, so this costs seconds.

  python fallback.py --split tune --primary F_disk:m0.10:0:30 --fallback F_aliked:m0.10:0:30
  python fallback.py --split test ... --allow-test       once, after the chain was chosen on tune

Spec = arm:margin:setting:thr. Objective as everywhere (first_accepted, k = 32, mean over H_heldout / I_heldout).
Latency: the primary's candidates always run; the fallback's run only on frames the primary did not answer, so the
reported ms per frame is primary + (fallback where used), from the cached per-candidate timings.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp  # noqa: E402

A, MS = exp.A, exp.MS


def parse(spec):
    arm, margin, s, t = spec.split(":")
    return arm, margin, int(s), int(t)


def frame_rows(split, spec, frames):
    """{(frame_id, coarse): score_frame row} for one arm at its threshold (k = 32, first_accepted)."""
    arm, margin, s, t = spec
    out = {}
    for ctx, L in frames:
        p = A.cache_file(split, arm, margin, s, ctx["frame_id"])
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}: run {arm} {margin} s{s} on {split} first")
        Z = A.with_threshold(MS.load_npz(p), t)
        ms_frame = float(np.nansum(Z["t_total_ms"]))
        for r in MS.score_frame(ctx, L, Z, f"s{s}_t{t}", arm):
            if r["rule"] == MS.OBJ_RULE and r["k"] == MS.OBJ_K:
                out[(ctx["frame_id"], r["coarse"])] = {**r, "ms_frame": ms_frame}
    return out


def chain(split, primary, fallback, log=print):
    import pandas as pd
    fr = MS.frames(split)
    P, F = frame_rows(split, primary, fr), frame_rows(split, fallback, fr)
    rows = []
    for key, p in P.items():
        f = F[key]
        use_f = not p["answered"]
        r = f if use_f else p
        rows.append({"frame_id": key[0], "coarse": key[1], "group": p["group"], "points": r["points"],
                     "answered": r["answered"], "used_fallback": use_f, "points_primary": p["points"],
                     "ms_frame": p["ms_frame"] + (f["ms_frame"] if use_f else 0.0)})
    df = pd.DataFrame(rows)
    tag = lambda s: "_".join(map(str, s))                       # noqa: E731
    out = os.path.join(A.OUT, f"fallback_{split}_{tag(primary)}__{tag(fallback)}.csv")
    df.to_csv(out, index=False)
    s = {"frames": int(df.frame_id.nunique()), "points_primary": round(df.points_primary.mean(), 3),
         "points_chain": round(df.points.mean(), 3), "delta": round(df.points.mean() - df.points_primary.mean(), 3),
         "wrong_primary": round((df.points_primary == -20).mean(), 4), "wrong_chain": round((df.points == -20).mean(), 4),
         "fallback_used": round(df.used_fallback.mean(), 3), "answered_chain": round(df.answered.mean(), 3),
         "ms_frame_mean": round(df.ms_frame.mean(), 1), "ms_frame_p95": round(df.ms_frame.quantile(0.95), 1),
         "by_band": df.groupby("group").points.mean().round(2).to_dict()}
    log(json.dumps(s))
    log(f"wrote {out}")
    return df, s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="tune")
    ap.add_argument("--primary", required=True)
    ap.add_argument("--fallback", required=True)
    ap.add_argument("--allow-test", action="store_true")
    a = ap.parse_args(argv)
    if a.split == "test" and not a.allow_test:
        raise SystemExit("choose the chain on tune first; then rerun with --allow-test")
    chain(a.split, parse(a.primary), parse(a.fallback), A.Log(f"fallback_{a.split}"))


if __name__ == "__main__":
    main()
