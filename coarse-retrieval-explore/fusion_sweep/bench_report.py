#!/usr/bin/env python3
"""Fusion weights, R@k and latency tables from fusion_sweep/online_bench.py and jetson_dsmac_bench.py outputs.

    python fusion_sweep/bench_report.py --kratos fusion_sweep/results_online/kratos
        --jetson fusion_sweep/results_online/jetson [--kratos-acpu ...] [--jetson-dsmac .../tune/dsmac.csv]
        [--frames-file fusion_sweep/jetson45.txt] [--weights-out fusion_sweep/frozen/online_weights.json]
        [--md fusion_sweep/JETSON_RESULTS_tables.md]

Weights: per config (<pool>@<mode>), zw(pipe+cfog+rift)@N128 fitted on the kratos tune180 run
(ensemble.fit_weights: simplex grid step 0.1, objective R@16 + R@32 then R@8). The same weights score kratos test320,
kratos tune (Jetson frames) and the Jetson run. Rows "frozen E/H" use fusion_sweep's frozen E_heldout / H_heldout
weights on the c2 pools in mode B (parity with fusion_sweep/RESULTS.md).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CRE_ROOT = os.path.dirname(HERE)
if CRE_ROOT not in sys.path:
    sys.path.insert(0, CRE_ROOT)

from fusion_sweep import ensemble as E  # noqa: E402

KS = (1, 4, 8, 16, 32, 128)
BANDS = E.BAND_LABELS
MEMBERS = ["pipe", "cfog", "rift"]
XOFTR = {"median": 11.57, "p90": 12.78, "max": 13.44}   # fine_match_candidates RESULTS_splg_breakdown, Orin, K=16


def load(path, frames=None):
    """{config: {frame_id: ensemble.Frame}} from an online_bench candidates.csv."""
    if not os.path.exists(path):
        return {}
    c = E.load_candidates(path)
    if frames is not None:
        c = {p: {f: F for f, F in d.items() if f in frames} for p, d in c.items()}
    return c


def spec(w):
    return dict(members=MEMBERS, kind="zw", N=128, weights=w)


def ranks(sp, Fs):
    return [E.first_hit(F, E.final_order(F, sp)) for F in Fs]


def rk(r, k):
    return E.recall(r, k)


def pct(v, q):
    v = [x for x in v if x == x]
    return float(np.percentile(v, q)) if v else float("nan")


def fmt(x, d=3):
    return "–" if x is None or x != x else f"{x:.{d}f}"


def fs(x):
    return "–" if x != x else (f"{x / 1000:.2f}" if x >= 0 else "–")


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fl(r, k):
    try:
        return float(r[k])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def config_order(names):
    pools = ["c2:base", "c2:dsmac", "mx:base", "mx:dsmac"]
    modes = ["A", "B", "C", "A_cpu"]
    key = lambda n: (pools.index(n.split("@")[0]) if n.split("@")[0] in pools else 9,
                     modes.index(n.split("@")[1]) if n.split("@")[1] in modes else 9)
    return sorted(names, key=key)


LABEL = {"c2": "CAEVL+CNN-VLAD", "mx": "CAEVL-MixVPR", "base": "no DSMAC", "dsmac": "+ DSMAC il_8",
         "A": "A precomputed tiles", "B": "B render @ level", "C": "C render @ exact GSD", "A_cpu": "A as implemented (CPU)"}


def label(n):
    p, m = n.split("@")
    enc, var = p.split(":")
    return f"{LABEL[enc]}, {LABEL[var]}, {LABEL[m]}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kratos", required=True)
    ap.add_argument("--kratos-acpu", default=None)
    ap.add_argument("--jetson", default=None)
    ap.add_argument("--jetson-dsmac", default=None)
    ap.add_argument("--frames-file", default=os.path.join(HERE, "jetson45.txt"))
    ap.add_argument("--weights-out", default=os.path.join(HERE, "frozen", "online_weights.json"))
    ap.add_argument("--md", default=os.path.join(HERE, "JETSON_RESULTS_tables.md"))
    a = ap.parse_args(argv)
    j45 = {l.strip() for l in open(a.frames_file) if l.strip() and not l.startswith("#")}
    out = []
    w = out.append

    # ---------------- weights on kratos tune180
    kt = load(os.path.join(a.kratos, "tune", "candidates.csv"))
    if a.kratos_acpu:
        for p, d in load(os.path.join(a.kratos_acpu, "tune", "candidates.csv")).items():
            kt.setdefault(p, {}).update(d)
    weights = {}
    for cfg in config_order(kt):
        Fs = list(kt[cfg].values())
        weights[cfg] = E.fit_weights(Fs, MEMBERS, 128) if not cfg.endswith("A_cpu") else None
    # A_cpu has no RIFT/CFOG z in the same scale as the GPU path: fit its own weights on what exists (15 frames)
    for cfg in weights:
        if weights[cfg] is None:
            weights[cfg] = E.fit_weights(list(kt[cfg].values()), MEMBERS, 128)
    frozen = {}
    for row, pool in (("E", "c2:base@B"), ("H", "c2:dsmac@B")):
        with open(os.path.join(HERE, "frozen", f"{row}_heldout.json")) as f:
            frozen[pool] = json.load(f)["weights"]
    with open(a.weights_out, "w") as f:
        json.dump({"fitted_on": "kratos tune180 (online_bench)", "spec": "zw(pipe+cfog+rift)@N128",
                   "weights": weights, "frozen_fusion_sweep": frozen}, f, indent=1)

    # ---------------- R@k: kratos test320, kratos tune (J45) vs Jetson
    ktest = load(os.path.join(a.kratos, "test", "candidates.csv"))
    kj = {p: {f: F for f, F in d.items() if f in j45} for p, d in kt.items()}
    jt = load(os.path.join(a.jetson, "tune", "candidates.csv")) if a.jetson else {}

    def rrow(cfg, Fs, wts):
        r_pool = ranks({}, Fs)
        r_rr = ranks(spec(wts), Fs)
        return r_pool, r_rr

    w("## R@k on kratos test320 (unbiased; weights fitted on tune180)\n")
    w("| config | weights pipe/cfog/rift | pool R@16 | " + " | ".join(f"R@{k}" for k in KS) + " | " +
      " | ".join(f"R@16 {b}" for b in BANDS) + " |")
    w("|---|---|---|" + "---|" * len(KS) + "---|" * len(BANDS))
    for cfg in config_order(ktest):
        Fs = list(ktest[cfg].values())
        rp, rr = rrow(cfg, Fs, weights.get(cfg))
        band = [rk([r for r, F in zip(rr, Fs) if F.band == b], 16) if any(F.band == b for F in Fs) else float("nan")
                for b in BANDS]
        w(f"| {label(cfg)} | {'/'.join(f'{x:.1f}' for x in weights[cfg])} | {fmt(rk(rp, 16))} | " +
          " | ".join(fmt(rk(rr, k)) for k in KS) + " | " + " | ".join(fmt(x, 2) for x in band) + " |")
    for cfg, wt in frozen.items():
        if cfg in ktest:
            Fs = list(ktest[cfg].values())
            rr = ranks(spec(wt), Fs)
            w(f"| {label(cfg)}, frozen {'E' if 'base' in cfg else 'H'}_heldout weights | "
              f"{'/'.join(f'{x:.1f}' for x in wt)} | | " + " | ".join(fmt(rk(rr, k)) for k in KS) + " |" + " |" * len(BANDS))
    w(f"\n{len(next(iter(ktest.values()))) if ktest else 0} test frames.\n")

    if jt:
        w("## Parity: the 45 Jetson frames on kratos vs on the Jetson (same weights)\n")
        w("| config | kratos R@1 / R@8 / R@16 / R@32 | Jetson R@1 / R@8 / R@16 / R@32 | frames whose first-hit rank differs |")
        w("|---|---|---|---|")
        for cfg in config_order(jt):
            if cfg not in kj:
                continue
            common = sorted(set(kj[cfg]) & set(jt[cfg]))
            rk_k = ranks(spec(weights[cfg]), [kj[cfg][f] for f in common])
            rk_j = ranks(spec(weights[cfg]), [jt[cfg][f] for f in common])
            diff = sum(1 for x, y in zip(rk_k, rk_j) if x != y)
            w(f"| {label(cfg)} | " + " / ".join(fmt(rk(rk_k, k)) for k in (1, 8, 16, 32)) + " | " +
              " / ".join(fmt(rk(rk_j, k)) for k in (1, 8, 16, 32)) + f" | {diff} of {len(common)} |")
        w("")
        w("## Jetson R@k per altitude band (45 frames, 4–13 per band: coarse)\n")
        w("| config | " + " | ".join(f"{b} R@1 / R@16" for b in BANDS) + " |")
        w("|---|" + "---|" * len(BANDS))
        for cfg in config_order(jt):
            Fs = list(jt[cfg].values())
            rr = ranks(spec(weights[cfg]), Fs)
            cells = []
            for b in BANDS:
                sel = [r for r, F in zip(rr, Fs) if F.band == b]
                cells.append(f"{fmt(rk(sel, 1), 2)} / {fmt(rk(sel, 16), 2)} (n={len(sel)})" if sel else "–")
            w(f"| {label(cfg)} | " + " | ".join(cells) + " |")
        w("")

    # ---------------- latency (Jetson if present, else kratos)
    src = a.jetson or a.kratos
    split = "tune" if (a.jetson or not os.path.exists(os.path.join(src, "test", "front.csv"))) else "test"
    front = read_rows(os.path.join(src, split, "front.csv"))
    confs = read_rows(os.path.join(src, split, "configs.csv"))
    cands = read_rows(os.path.join(src, split, "candidates.csv"))
    dev = "Jetson Orin NX 15 W" if a.jetson else "kratos"
    stages = ["prep_ms", "query_c2_ms", "query_mx_ms", "enc_caevl_ms", "enc_cvlad_ms", "enc_mx_ms", "retr_c2_ms",
              "retr_mx_ms", "dsmac_render_ms", "dsmac_corr_ms", "dsmac_peaks_ms", "il_c2_ms", "il_mx_ms"]
    where = {"prep_ms": "CPU", "query_c2_ms": "CPU", "query_mx_ms": "CPU", "enc_caevl_ms": "CPU Canny + GPU CNN",
             "enc_cvlad_ms": "CPU Canny + GPU CNN + VLAD", "enc_mx_ms": "CPU Canny + GPU ResNet-50/MixVPR",
             "retr_c2_ms": "CPU/GPU cosine + NMS", "retr_mx_ms": "CPU/GPU cosine + NMS",
             "dsmac_render_ms": "CPU (map render of the disc)", "dsmac_corr_ms": "GPU FFT",
             "dsmac_peaks_ms": "GPU max filter + CPU NMS", "il_c2_ms": "CPU", "il_mx_ms": "CPU"}
    w(f"## Latency on {dev}: shared front stages, per frame (ms)\n")
    w("| stage | where | median | p90 | max |")
    w("|---|---|---|---|---|")
    for s in stages:
        v = [fl(r, s) for r in front]
        w(f"| {s[:-3]} | {where[s]} | {pct(v, 50):.1f} | {pct(v, 90):.1f} | {max([x for x in v if x == x] or [float('nan')]):.1f} |")
    w("")
    w("DSMAC by altitude band (ms, median): " + "; ".join(
        f"{b}: render {pct([fl(r, 'dsmac_render_ms') for r in front if r['band'] == b], 50):.0f}, corr "
        f"{pct([fl(r, 'dsmac_corr_ms') for r in front if r['band'] == b], 50):.0f}, disc "
        f"{pct([fl(r, 'dsmac_px') for r in front if r['band'] == b], 50):.0f} px"
        for b in BANDS if any(r["band"] == b for r in front)) + "\n")

    # per config rerank
    by = defaultdict(list)
    for r in confs:
        by[f"{r['pool']}@{r['mode']}"].append(r)
    cby = defaultdict(list)
    for r in cands:
        cby[r["pool"]].append(r)
    w(f"## Rerank stage per config on {dev}, per frame (ms; median / p90)\n")
    w("| config | candidates | crop px | input (CPU) | query feats (GPU) | CFOG (GPU) | PC (GPU) | RIFT CPU sum | "
      "RIFT tail after GPU | rerank wall |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for cfg in config_order(by):
        R = by[cfg]
        g = lambda k: f"{pct([fl(r, k) for r in R], 50):.0f} / {pct([fl(r, k) for r in R], 90):.0f}"  # noqa: E731
        if cfg.endswith("A_cpu"):
            w(f"| {label(cfg)} | {pct([fl(r, 'n_cand') for r in R], 50):.0f} | 256 | {g('input_wall_ms')} | – | "
              f"CPU: {g('cpu_match_sum_ms')} (sum, CFOG + RIFT) | – | – | – | {g('rerank_wall_ms')} |")
            continue
        w(f"| {label(cfg)} | {pct([fl(r, 'n_cand') for r in R], 50):.0f} | {pct([fl(r, 'crop_px') for r in R], 50):.0f} | "
          f"{g('input_wall_ms')} | {g('qfeat_ms')} | {g('cfog_ms')} | {g('pc_ms')} | {g('rift_sum_ms')} | "
          f"{g('rift_tail_ms')} | {g('rerank_wall_ms')} |")
    w("")
    w("Per candidate (ms, median / p90): " + "; ".join(
        f"{cfg}: input {pct([fl(r, 't_input_ms') for r in cby[cfg]], 50):.1f}/{pct([fl(r, 't_input_ms') for r in cby[cfg]], 90):.1f}, "
        f"CFOG {pct([fl(r, 't_cfog_ms') for r in cby[cfg]], 50):.1f}, PC {pct([fl(r, 't_pc_ms') for r in cby[cfg]], 50):.1f}, "
        f"RIFT {pct([fl(r, 't_rift_ms') for r in cby[cfg]], 50):.1f}"
        for cfg in config_order(cby)) + "\n")

    # totals per config = front stages it needs + its rerank wall
    fr = {r["frame_id"]: r for r in front}
    w(f"## Total coarse + rerank time per config on {dev} (s per frame) and margin under 30 s with XoFTR K=16\n")
    w("| config | median | p90 | max | " + " | ".join(f"{b} median" for b in BANDS) +
      " | + XoFTR K=16 (median / max) |")
    w("|---|---|---|---|" + "---|" * len(BANDS) + "---|")
    for cfg in config_order(by):
        pool, mode = cfg.split("@")
        enc, var = pool.split(":")
        need = ["prep_ms", f"query_{enc}_ms", f"retr_{enc}_ms"] + \
            (["enc_caevl_ms", "enc_cvlad_ms"] if enc == "c2" else ["enc_mx_ms"]) + \
            (["query_c2_ms", "dsmac_render_ms", "dsmac_corr_ms", "dsmac_peaks_ms", f"il_{enc}_ms"] if var == "dsmac" else [])
        need = list(dict.fromkeys(need))
        tot, bands = [], defaultdict(list)
        for r in by[cfg]:
            f = fr.get(r["frame_id"])
            if f is None:
                continue
            t = sum(fl(f, k) for k in need if fl(f, k) == fl(f, k)) + fl(r, "rerank_wall_ms")
            tot.append(t)
            bands[r["band"]].append(t)
        w(f"| {label(cfg)} | {fs(pct(tot, 50))} | {fs(pct(tot, 90))} | {fs(max(tot) if tot else float('nan'))} | " +
          " | ".join(fs(pct(bands[b], 50)) if bands[b] else "–" for b in BANDS) +
          f" | {(pct(tot, 50) / 1000 + XOFTR['median']):.1f} / {((max(tot) if tot else 0) / 1000 + XOFTR['max']):.1f} |")
    w("")

    # ---------------- DSMAC arms
    if a.jetson_dsmac and os.path.exists(a.jetson_dsmac):
        rows = read_rows(a.jetson_dsmac)
        arms = list(dict.fromkeys(r["arm"] for r in rows))
        w("## DSMAC implementations on the Jetson (same frames)\n")
        w("| arm | frames | gsd | disc px median | render ms median / max | corr ms median / max | peaks ms median / max | "
          "GPU MB max | peaks R@16 | il_8 pool R@16 / R@32 | top-16 overlap with the first arm |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        for arm in arms:
            R = [r for r in rows if r["arm"] == arm]
            fh = [int(r["first_hit_peaks"]) if r["first_hit_peaks"] else None for r in R]
            fi = [int(r["first_hit_il8"]) if r["first_hit_il8"] else None for r in R]
            v = lambda k: [fl(r, k) for r in R]  # noqa: E731
            w(f"| {arm} ({R[0]['peaks_impl']}) | {len(R)} | {R[0]['min_gsd']} | {pct(v('dsmac_px'), 50):.0f} | "
              f"{pct(v('render_ms'), 50):.0f} / {max(v('render_ms')):.0f} | {pct(v('corr_ms'), 50):.0f} / {max(v('corr_ms')):.0f} | "
              f"{pct(v('peaks_ms'), 50):.0f} / {max(v('peaks_ms')):.0f} | {max(v('gpu_peak_mb')):.0f} | {fmt(rk(fh, 16))} | "
              f"{fmt(rk(fi, 16))} / {fmt(rk(fi, 32))} | {pct(v('top16_overlap_first_arm'), 50):.2f} |")
        w("")
    with open(a.md, "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
