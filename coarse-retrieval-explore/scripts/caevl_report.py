#!/usr/bin/env python3
"""RESULTS_caevl.md: test-split table of the CAEVL experiment (frozen configs, with and without DSMAC).

    caevl_report.py [--ids ID ...] [--caevl-dir ../weights/caevl] [--out RESULTS_caevl.md]

Also writes RESULTS_caevl.csv (every statistic, one row per method). Reads results/test/<id>/frames.csv (evaluate.py) and results/test/<id>+dsmac/{frames.csv,summary.json}
(rerank_dsmac.py). DSMAC alone is scored from the f3v2 +dsmac cache. Paired sign tests (exact two-sided binomial
over the frames where the two methods disagree) at hit@16 and hit@32 against f3v2_fused_grid and c0_all.
Also checks the harness's tune-query CAEVL mean against the shipped caevl_*_query_mean.json (cosine).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CRE_ROOT = os.path.dirname(HERE)
for p in (CRE_ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from cre import config  # noqa: E402
from cre import resources  # noqa: E402
from cre.qcache import load_frames  # noqa: E402

DEFAULT_IDS = ["p0_cls_cover", "f3v2_fused_grid"] + [f"c{i}_{w}" for w in ("all", "heldout") for i in range(5)]
KS = (1, 2, 4, 8, 16, 32, 64, 128)
W_NAME = {"all": "CAEVL weights trained on all scenes", "heldout": "CAEVL weights trained without dev search discs"}
FAMILY = {"c0": "CAEVL global, centred", "c1": "CNN-VLAD over CAEVL conv maps",
          "c2": "CAEVL global + CNN-VLAD fused", "c3": "CAEVL global + DINOv3 VLAD fused",
          "c4": "CAEVL global + DINOv3 CLS + DINOv3 VLAD fused"}


def describe(k):
    """Descriptive name for a method id (glossary: EXPERIMENTS.md)."""
    base, dsmac = (k[:-6], True) if k.endswith("+dsmac") else (k, False)
    if base == "p0_cls_cover":
        name = "DINOv3 CLS, centred (shipped baseline)"
    elif base == "f3v2_fused_grid":
        name = "DINOv3 CLS + DINOv3 VLAD fused, grid-reranked"
    elif base == "dsmac_orient":
        return "DSMAC orientation correlation over the search disc, alone"
    elif base[:2] in FAMILY and "_" in base:
        name = f"{FAMILY[base[:2]]} ({W_NAME.get(base.split('_', 1)[1], base)})"
    else:
        name = base
    return name + (" + DSMAC interleave" if dsmac else "")
BANDS = [b[2] for b in config.ALT_BANDS]


def load_ranks(path):
    """frame_id -> (first hit rank or None, band)."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            v = r.get("first_hit_rank", "")
            out[r["frame_id"]] = (int(float(v)) if v not in ("", "None") else None, r["band"])
    return out


def hit(rank, k):
    return rank is not None and rank <= k


def binom_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def row_stats(ranks):
    vals = list(ranks.values())
    out = {f"hit@{k}": np.mean([hit(r, k) for r, _ in vals]) for k in KS}
    fh = sorted(r if r is not None else 10 ** 6 for r, _ in vals)
    med = fh[len(fh) // 2]
    out["median"] = str(med) if med < 10 ** 6 else ">200"
    for b in BANDS:
        sub = [hit(r, 16) for r, bb in vals if bb == b]
        out[b] = np.mean(sub) if sub else float("nan")
    return out


def sign(a, b, k):
    common = sorted(set(a) & set(b))
    w = sum(hit(b[f][0], k) and not hit(a[f][0], k) for f in common)
    l_ = sum(hit(a[f][0], k) and not hit(b[f][0], k) for f in common)
    return w, l_, binom_p(w, l_)


def mean_check(processed_dir, caevl_dir):
    lines = []
    tune = {f.frame_id for f in load_frames(processed_dir) if f.split == "tune"}
    for w, js in (("all", "caevl_all_scenes_query_mean.json"), ("heldout", "caevl_heldout_query_mean.json")):
        qp = os.path.join(processed_dir, "ext_queries", f"caevl_{w}", "squash.npz")
        jp = os.path.join(caevl_dir, js)
        if not (os.path.exists(qp) and os.path.exists(jp)):
            continue
        z = np.load(qp)
        d = np.stack([v.astype(np.float32) for k, v in zip(z["frame_ids"], z["desc"]) if str(k) in tune])
        m = d.mean(0)
        ref = np.asarray(json.load(open(jp))["mean"], np.float32)
        cos = float(m @ ref / (np.linalg.norm(m) * np.linalg.norm(ref)))
        lines.append(f"- `{w}`: cosine(harness tune mean over {len(d)} squash previews, shipped `{js}`) = {cos:.3f}")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="*", default=DEFAULT_IDS)
    ap.add_argument("--caevl-dir", default=os.environ.get("CAEVL_DIR", os.path.join(config.REPO, "weights", "caevl")))
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--reports-dir", default=config.REPORTS_DIR)
    ap.add_argument("--out", default=os.path.join(CRE_ROOT, "RESULTS_caevl.md"))
    a = ap.parse_args(argv)
    test = os.path.join(a.reports_dir, "test")

    runs, notes, res = {}, {}, {}
    for i in a.ids:
        p = os.path.join(test, i, "frames.csv")
        if os.path.exists(p):
            runs[i] = load_ranks(p)
            sj = os.path.join(test, i, "summary.json")
            res[i] = json.load(open(sj)).get("resources", {}) if os.path.exists(sj) else {}
            cfgp = os.path.join(CRE_ROOT, "configs", "caevl", "frozen", i + ".json")
            notes[i] = json.load(open(cfgp)).get("notes", "") if os.path.exists(cfgp) else ""
        pd_ = os.path.join(test, i + "+dsmac")
        if os.path.exists(os.path.join(pd_, "frames.csv")):
            runs[i + "+dsmac"] = load_ranks(os.path.join(pd_, "frames.csv"))
            sm = json.load(open(os.path.join(pd_, "summary.json")))
            notes[i + "+dsmac"] = sm["variant"]
            r0 = dict(res.get(i, {}))
            r0["dsmac"] = sm.get("resources", {})
            res[i + "+dsmac"] = r0
    cache = os.path.join(test, "f3v2_fused_grid+dsmac", "cache")
    if os.path.isdir(cache):
        import rerank_dsmac as rd
        frames = [f for f in load_frames(a.processed_dir) if f.split == "test"]
        rows = rd.score(frames, cache, "dsmac")
        runs["dsmac_orient"] = {r["frame_id"]: (r["first_hit_rank"], r["band"]) for r in rows}
        res["dsmac_orient"] = {"dsmac": {"t_variant_s": resources.pct([r["t_variant_s"] for r in rows])}}
        notes["dsmac_orient"] = "full-disc DSMAC orientation alone"

    L = ["# CAEVL CNN weights with fused VLAD and DSMAC re-ranking (Pokhran, test split)", "",
         "Glossary of every id: [EXPERIMENTS.md](EXPERIMENTS.md). Generated by `scripts/caevl_report.py` from `kratos_run.sh`. Every row was frozen on the 180 tuning frames "
         "and scored once on the 320 test frames.", "",
         "## Protocol", "",
         "- Split and priors: CAEVL protocol (`make_devset.py --protocol caevl`): perturb_sc seed 0, blocks of 30, "
         "180 tune / 320 test, md5-checked against `configs/splits/caevl/`.",
         "- Hit: a candidate within half a tile of the true footprint centre, after NMS at half a tile (= serve).",
         "- Centring: every embedding (CAEVL, CNN-VLAD, DINOv3 CLS and VLAD) is centred: tiles minus their "
         "level mean, queries minus the tune-query mean.",
         "- Caveat: 198 of the 320 test frames have a near-duplicate tune frame (same place, similar altitude). Only "
         "global hyperparameters were tuned (aspect, fusion weights, VLAD layer/clusters, DSMAC alpha/N/radius).",
         "- Caveat: `all` weights were trained (self-supervised, map tiles only) on the whole map, test search discs "
         "included; `heldout` weights never saw a tile overlapping a dev search disc.",
         "- Caveat: `f3v2_fused_grid` and `p0_cls_cover` keep their 23 Nov settings, tuned on the old tune100 split "
         "(67 of those frames are in this test split).", ""]
    L += ["## Results (test)", "",
          "| method | name | " + " | ".join(f"R@{k}" for k in KS) + " | median rank | chosen on tune |",
          "|---|---|" + "---|" * (len(KS) + 2)]
    for k, r in runs.items():
        s = row_stats(r)
        L.append(f"| `{k}` | {describe(k)} | " + " | ".join(f"{s[f'hit@{q}']:.3f}" for q in KS) +
                 f" | {s['median']} | {notes.get(k, '')} |")
    L += ["", "Time and memory (kratos, RTX 5070 Ti; not the Jetson). Retrieval time per frame from evaluate.py; "
          "DSMAC adds its disc correlation (+ window maxima for rr_ variants). RSS / GPU peaks are per process.", "",
          "| method | retrieval ms p50 / p90 | DSMAC variant s p50 / p90 | RSS peak MB | GPU peak MB | stores GB |",
          "|---|---|---|---|---|---|"]
    for k in runs:
        r = res.get(k, {})
        t = r.get("t_total_ms", {})
        d = r.get("dsmac", {}).get("t_variant_s", {})
        f2 = lambda x: "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"  # noqa: E731
        L.append(f"| `{k}` | {f2(t.get('p50'))} / {f2(t.get('p90'))} | {f2(d.get('p50'))} / {f2(d.get('p90'))} | "
                 f"{r.get('rss_peak_mb', '-')} | {r.get('gpu_peak_mb', '-')} | {r.get('store_gb_total', '-')} |")
    csv_path = os.path.splitext(a.out)[0] + ".csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "name", *[f"R@{k}" for k in KS], "median_rank", *[f"R@16_{b}" for b in BANDS],
                    "chosen", "retrieval_ms_p50", "retrieval_ms_p90", "dsmac_s_p50", "dsmac_s_p90",
                    "rss_peak_mb", "gpu_peak_mb", "stores_gb"])
        for k, r in runs.items():
            s, rr = row_stats(r), res.get(k, {})
            d = rr.get("dsmac", {}).get("t_variant_s", {})
            w.writerow([k, describe(k), *[f"{s[f'hit@{q}']:.4f}" for q in KS], s["median"], *[f"{s[b]:.4f}" for b in BANDS],
                        notes.get(k, ""), rr.get("t_total_ms", {}).get("p50"), rr.get("t_total_ms", {}).get("p90"),
                        d.get("p50"), d.get("p90"), rr.get("rss_peak_mb"), rr.get("gpu_peak_mb"),
                        rr.get("store_gb_total")])
    L += ["", "hit@16 by altitude band:", "", "| method | " + " | ".join(BANDS) + " |",
          "|---|" + "---|" * len(BANDS)]
    for k, r in runs.items():
        s = row_stats(r)
        L.append(f"| `{k}` | " + " | ".join(f"{s[b]:.2f}" for b in BANDS) + " |")
    for ref in ("f3v2_fused_grid", "c0_all"):
        if ref not in runs:
            continue
        L += ["", f"Paired sign tests against `{ref}` (wins / losses for the row, p):", "",
              "| method | hit@16 | hit@32 |", "|---|---|---|"]
        for k, r in runs.items():
            if k == ref:
                continue
            w16, l16, p16 = sign(runs[ref], r, 16)
            w32, l32, p32 = sign(runs[ref], r, 32)
            L.append(f"| `{k}` | {w16} / {l16}, p={p16:.2g} | {w32} / {l32}, p={p32:.2g} |")
    mc = mean_check(a.processed_dir, a.caevl_dir)
    if mc:
        L += ["", "## Centring check", ""] + mc
    with open(a.out, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
