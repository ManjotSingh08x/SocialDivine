#!/usr/bin/env python3
"""Fuse pipeline order, CFOG and RIFT over the c2 / c0 pools; select on tune, score once on test.

    ensemble.py --split tune --select      score every variant on tune only, freeze the best per (row, W)
    ensemble.py --split test --frozen      apply the frozen JSONs unchanged to the test candidates

Input (written by match.py): results/<split>/candidates.csv (one row per pool x pool_rank) and frames_meta.csv.
Signals: pipe = -log(pool_rank); cfog = cfog_peak; cfog_z; rift = rift_inliers.
Fusions: rrf (sum 1/(60+rank)), z (equal-weight per-frame z-sum), zw (z weights on a 0.1 simplex grid, fitted on
tune: R@16+R@32, then R@8). Missing CFOG/RIFT values count as the minimum of the reranked slice; ties keep pool order.
Rerank depth N in {16, 32, 64, 128}: only the top N of the pool are reordered, the rest follow in pool order.
Ablation rows A-J (see ROWS) each run for W in {all, heldout}; a row only sees its own signals.
Outputs: see fusion_sweep/README.md.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KS = (1, 2, 4, 8, 16, 32, 64, 128)
NS = (16, 32, 64, 128)
RRF_K = 60.0
WS = ("all", "heldout")
SIGNALS = ("pipe", "cfog", "cfog_z", "rift")
SIG_COL = {"cfog": "cfog_peak", "cfog_z": "cfog_z", "rift": "rift_inliers"}
KIND_ORDER = {"single": 0, "rrf": 1, "z": 2, "zw": 3}

# row -> (retrieval family, pool variant, allowed signals, short name, description)
ROWS = {
    "A": ("c2", "base", (), "c2", "CAEVL+CNN-VLAD, pipeline order"),
    "B": ("c2", "dsmac", (), "c2+DSMAC", "CAEVL+CNN-VLAD -> DSMAC interleave"),
    "C": ("c2", "base", ("pipe", "cfog"), "c2+CFOG", "CAEVL+CNN-VLAD -> CFOG rerank"),
    "D": ("c2", "base", ("pipe", "rift"), "c2+RIFT", "CAEVL+CNN-VLAD -> RIFT rerank"),
    "E": ("c2", "base", ("pipe", "cfog", "rift"), "c2+CFOG+RIFT", "CAEVL+CNN-VLAD -> CFOG+RIFT rerank"),
    "F": ("c2", "dsmac", ("pipe", "cfog"), "c2+DSMAC+CFOG", "CAEVL+CNN-VLAD -> DSMAC -> CFOG rerank"),
    "G": ("c2", "dsmac", ("pipe", "rift"), "c2+DSMAC+RIFT", "CAEVL+CNN-VLAD -> DSMAC -> RIFT rerank"),
    "H": ("c2", "dsmac", ("pipe", "cfog", "rift"), "c2+DSMAC+CFOG+RIFT",
          "CAEVL+CNN-VLAD -> DSMAC -> CFOG+RIFT+pipeline rerank (full)"),
    "I": ("c0", "dsmac", ("pipe", "cfog", "rift"), "c0+DSMAC+CFOG+RIFT",
          "CAEVL only -> DSMAC -> CFOG+RIFT+pipeline rerank"),
    "J": ("c2", "dsmac", ("cfog", "rift"), "c2+DSMAC, CFOG+RIFT only",
          "CAEVL+CNN-VLAD -> DSMAC -> CFOG+RIFT rerank without the pipeline score"),
}
W_TEXT = {"all": "all-scenes weights", "heldout": "held-out weights"}
LABEL = {"pipe": "pipeline", "cfog": "CFOG", "cfog_z": "CFOG(z)", "rift": "RIFT"}
POOLS = ("c2_all:base", "c2_all:dsmac", "c2_heldout:base", "c2_heldout:dsmac", "c0_all:dsmac", "c0_heldout:dsmac")


def pool_id(row, W):
    fam, var = ROWS[row][:2]
    return f"{fam}_{W}:{var}"


def descriptive_name(row, W, spec):
    fam, var = ROWS[row][:2]
    chain = ("CAEVL+CNN-VLAD" if fam == "c2" else "CAEVL") + f" ({W_TEXT[W]})"
    if var == "dsmac":
        chain += " -> DSMAC interleave"
    mem = spec.get("members") or []
    if mem:
        lab = "+".join(LABEL[m] for m in mem)
        kind = spec["kind"]
        chain += f" -> {lab} " + ("order" if kind == "single" else f"{kind}-fusion") + f" (top {spec['N']})"
    return f"{row}_{W}: {chain}"


# ---------------------------------------------------------------- data
def _bool(x):
    return str(x).strip().lower() in ("1", "1.0", "true")


def _float(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


class Frame:
    __slots__ = ("fid", "band", "alt", "hit", "sig", "rows")

    def __init__(self, fid, rows):
        rows = sorted(rows, key=lambda r: int(r["pool_rank"]))
        self.fid, self.rows = fid, rows
        self.band = rows[0]["band"]
        self.alt = _float(rows[0]["alt"])
        self.hit = np.array([_bool(r["hit"]) for r in rows])
        sig = {"pipe": -np.log(np.array([float(r["pool_rank"]) for r in rows]))}
        for s, col in SIG_COL.items():
            sig[s] = np.array([_float(r.get(col, "nan")) for r in rows])
        self.sig = sig


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_candidates(path, expect_split=None):
    """-> {pool: {frame_id: Frame}}. expect_split: every row's split must equal it (tune guard)."""
    rows = read_csv(path)
    if expect_split is not None:
        bad = {r.get("split") for r in rows if r.get("split") != expect_split}
        if bad:
            raise ValueError(f"{path}: expected only split={expect_split!r}, found {sorted(map(str, bad))}")
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["pool"]][r["frame_id"]].append(r)
    return {p: {f: Frame(f, rs) for f, rs in fr.items()} for p, fr in by.items()}


def load_meta(path, expect_split=None):
    if not os.path.exists(path):
        return {}
    rows = read_csv(path)
    if expect_split is not None:
        bad = {r.get("split") for r in rows if r.get("split") != expect_split}
        if bad:
            raise ValueError(f"{path}: expected only split={expect_split!r}, found {sorted(map(str, bad))}")
    return {r["frame_id"]: r for r in rows}


# ---------------------------------------------------------------- ordering
def filled(v):
    ok = np.isfinite(v)
    if ok.all():
        return v
    return np.where(ok, v, v[ok].min() if ok.any() else 0.0)


def zscore(v):
    sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)


def rank_order(score):
    """Indices by descending score, ties in pool order."""
    return np.lexsort((np.arange(len(score)), -np.round(score, 12)))


def fused_score(F, members, kind, N, w=None):
    sub = [filled(F.sig[m][:N]) for m in members]
    if kind == "single":
        return sub[0]
    if kind == "rrf":
        s = np.zeros(len(sub[0]))
        for v in sub:
            pos = np.empty(len(v))
            pos[rank_order(v)] = np.arange(1, len(v) + 1)
            s += 1.0 / (RRF_K + pos)
        return s
    w = [1.0] * len(sub) if w is None else w
    return sum(wk * zscore(v) for wk, v in zip(w, sub))


def final_order(F, spec):
    n = len(F.hit)
    if not spec.get("members"):
        return np.arange(n)
    N = min(int(spec["N"]), n)
    s = fused_score(F, spec["members"], spec["kind"], N, spec.get("weights"))
    return np.concatenate([rank_order(s), np.arange(N, n)])


def first_hit(F, order):
    h = F.hit[order]
    return int(np.argmax(h)) + 1 if h.any() else None


def ranks_for(spec, frames):
    return [first_hit(F, final_order(F, spec)) for F in frames]


def recall(ranks, k):
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else float("nan")


def median_rank(ranks):
    v = sorted(math.inf if r is None else r for r in ranks)
    if not v:
        return float("nan")
    m = len(v) // 2
    return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2


BAND_LABELS = ("lt150", "150-300", "300-500", "500-800", "800-1200", "ge1200")


def band_key(b):
    return (BAND_LABELS.index(b), b) if b in BAND_LABELS else (len(BAND_LABELS), b)


def band_order(frames):
    lo = {}
    for F in frames:
        lo[F.band] = min(lo.get(F.band, math.inf), F.alt)
    return sorted(lo, key=lambda b: (band_key(b)[0], lo[b], b))


def stats(ranks, frames, bands):
    out = {f"R@{k}": recall(ranks, k) for k in KS}
    out["median_rank"] = median_rank(ranks)
    for k in (16, 32):
        for b in bands:
            sel = [r for r, F in zip(ranks, frames) if F.band == b]
            out[f"R{k}_{b}"] = recall(sel, k) if sel else float("nan")
    return out


def upper_bound(frames):
    return float(np.mean([F.hit.any() for F in frames])) if frames else float("nan")


def objective(ranks):
    return (recall(ranks, 16) + recall(ranks, 32), recall(ranks, 8))


# ---------------------------------------------------------------- variants
def enumerate_variants(row):
    """All candidate specs for a row (weights unset for zw). Empty list = row without rerank."""
    sigs = ROWS[row][2]
    nonpipe = [s for s in sigs if s != "pipe"]
    if not nonpipe:
        return []
    forms = (["cfog", "cfog_z"] if "cfog" in nonpipe else [None])
    out = []
    for N in NS:
        for form in forms:
            core = [(form if s == "cfog" else s) for s in nonpipe]
            for with_pipe in ([False, True] if "pipe" in sigs else [False]):
                members = (["pipe"] if with_pipe else []) + core
                kinds = ["single"] if len(members) == 1 else ["rrf", "z", "zw"]
                for kind in kinds:
                    out.append(dict(members=members, kind=kind, N=N, weights=None))
    out.sort(key=lambda v: (v["N"], len(v["members"]), KIND_ORDER[v["kind"]]))
    return out


def variant_name(v):
    if not v.get("members"):
        return "pool order"
    base = "+".join(v["members"])
    s = f"{v['kind']}({base})@N{v['N']}" if v["kind"] != "single" else f"{base}@N{v['N']}"
    if v.get("weights"):
        s += " w=" + "/".join(f"{x:.1f}" for x in v["weights"])
    return s


def fit_weights(frames, members, N):
    """Simplex grid, step 0.1, all weights > 0; objective R@16+R@32 then R@8. Ties: first grid point."""
    m = len(members)
    grid = [w for w in itertools.product(range(1, 11), repeat=m) if sum(w) == 10]
    Z = [[zscore(filled(F.sig[s][:min(N, len(F.hit))])) for s in members] if len(F.hit) else None for F in frames]
    best, bw = None, None
    for w in grid:
        ranks = []
        for F, z in zip(frames, Z):
            if z is None:  # frame absent from the pool: a miss, kept in the denominator
                ranks.append(None)
                continue
            n, Nn = len(F.hit), len(z[0])
            sc = sum(wk / 10 * zk for wk, zk in zip(w, z))
            order = np.concatenate([rank_order(sc), np.arange(Nn, n)])
            ranks.append(first_hit(F, order))
        obj = objective(ranks)
        if best is None or obj > best:
            best, bw = obj, [x / 10 for x in w]
    return bw


def fit_variants(row, W, frames):
    cache, out = {}, []
    for v in enumerate_variants(row):
        v = dict(v)
        if v["kind"] == "zw":
            key = (tuple(v["members"]), v["N"])
            if key not in cache:
                cache[key] = fit_weights(frames, v["members"], v["N"])
            v["weights"] = cache[key]
        v.update(row=row, W=W, pool=pool_id(row, W), cfog_form=cfog_form(v["members"]))
        v["variant"] = variant_name(v)
        out.append(v)
    return out


def cfog_form(members):
    for m in members:
        if m in ("cfog", "cfog_z"):
            return "peak" if m == "cfog" else "z"
    return None


def frame_universe(pools, meta):
    fids = set(meta)
    for P in pools.values():
        fids |= set(P)
    return sorted(fids)


class _Empty:  # frame absent from a pool: counts as a miss
    def __init__(self, fid, ref):
        self.fid, self.band, self.alt = fid, ref.get("band", ""), _float(ref.get("alt"))
        self.hit, self.sig = np.zeros(0, bool), {}


def pool_frames_all(pools, pool, fids, meta):
    P = pools.get(pool, {})
    return [P[f] if f in P else _Empty(f, meta.get(f, {})) for f in fids]


def spec_ranks(spec, frames):
    return [None if len(F.hit) == 0 else first_hit(F, final_order(F, spec)) for F in frames]


def variant_row(v, ranks, frames, bands):
    s = stats(ranks, frames, bands)
    row = dict(row=v["row"], W=v["W"], variant=v["variant"], pool=v["pool"], members="+".join(v["members"]),
               cfog_form=v.get("cfog_form") or "", kind=v["kind"], N=v["N"] if v["members"] else 0,
               weights="/".join(f"{x:.1f}" for x in v["weights"]) if v.get("weights") else "")
    row.update(s)
    return row


def write_csv(path, rows, cols=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = cols or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([_fmt(r.get(c, "")) for c in cols])


def _fmt(x):
    if isinstance(x, float):
        if math.isnan(x):
            return ""
        if math.isinf(x):
            return "inf"
        return f"{x:.4f}"
    return "" if x is None else x


# ---------------------------------------------------------------- select (tune only)
def run_select(root, split="tune"):
    if split != "tune":
        raise ValueError("--select is tune only")
    rdir = os.path.join(root, "results", "tune")
    if os.path.basename(rdir) != "tune":
        raise ValueError("select must read the tune results folder")
    pools = load_candidates(os.path.join(rdir, "candidates.csv"), expect_split="tune")
    meta = load_meta(os.path.join(rdir, "frames_meta.csv"), expect_split="tune")
    fids = frame_universe(pools, meta)
    all_rows, fit_all = [], []
    os.makedirs(os.path.join(root, "frozen"), exist_ok=True)
    for W in WS:
        for row in ROWS:
            frames = pool_frames_all(pools, pool_id(row, W), fids, meta)
            bands = band_order([F for F in frames if F.band])
            base = dict(row=row, W=W, pool=pool_id(row, W), members=[], kind="none", N=0, weights=None,
                        cfog_form=None, variant="pool order")
            specs = [base] + fit_variants(row, W, frames)
            rows = [variant_row(v, spec_ranks(v, frames), frames, bands) for v in specs]
            for r in rows:
                r["selected"] = 0
            key = lambda r: (r["R@16"] + r["R@32"], r["R@8"])  # noqa: E731
            if len(specs) == 1:
                bi = 0
            else:
                bi = 1
                for i in range(2, len(rows)):
                    if key(rows[i]) > key(rows[bi]):
                        bi = i
            rows[bi]["selected"] = 1
            all_rows += rows
            fit_all += specs
            v = specs[bi]
            frozen = dict(row=row, W=W, pool=v["pool"], members=v["members"], cfog_form=v.get("cfog_form"),
                          kind=v["kind"], N=v["N"] if v["members"] else 0, weights=v.get("weights"),
                          variant=v["variant"],
                          tune={k: rows[bi][k] for k in [f"R@{k}" for k in KS] + ["median_rank"]},
                          n_tune_frames=len(frames), upper_bound_tune=upper_bound(frames))
            frozen["name"] = descriptive_name(row, W, frozen)
            with open(os.path.join(root, "frozen", f"{row}_{W}.json"), "w") as f:
                json.dump(frozen, f, indent=1)
    cols = ["row", "W", "variant", "pool", "members", "cfog_form", "kind", "N", "weights"] + \
        [f"R@{k}" for k in KS] + ["median_rank"] + sorted({c for r in all_rows for c in r if c.startswith("R16_")}, key=lambda c: band_key(c[4:])) \
        + ["selected"]
    write_csv(os.path.join(rdir, "variants.csv"), all_rows, cols)
    with open(os.path.join(root, "frozen", "variants_fit.json"), "w") as f:
        json.dump([{k: v[k] for k in ("row", "W", "pool", "members", "cfog_form", "kind", "N", "weights", "variant")}
                   for v in fit_all], f)
    return all_rows


# ---------------------------------------------------------------- test (frozen)
def timing_rows(row, W, spec, frames, meta):
    members = spec["members"]
    base = dict(row=row, W=W, name=spec["name"], N=spec["N"] if members else 0)
    if not members:
        return dict(base, rerank_ms_p50=0.0, rerank_ms_p90=0.0, rerank_ms_parallel6_p50=0.0, query_ms_p50=0.0,
                    render_ms_med=0.0, cfog_ms_med=0.0, rift_ms_med=0.0)
    use_c = any(m.startswith("cfog") for m in members)
    use_r = "rift" in members
    q, tot, par, rend, tc, tr = [], [], [], [], [], []
    for F in frames:
        if not len(F.hit):
            continue
        rs = F.rows[:min(spec["N"], len(F.rows))]
        r_ = [_float(x.get("t_render_ms")) for x in rs]
        c_ = [_float(x.get("t_cfog_ms")) for x in rs]
        i_ = [_float(x.get("t_rift_ms")) for x in rs]
        rend += r_; tc += c_; tr += i_
        per = np.nansum(r_) + (np.nansum(c_) if use_c else 0) + (np.nansum(i_) if use_r else 0)
        cpu = np.nansum(r_) + (np.nansum(i_) if use_r else 0)  # render + RIFT (GPU phase congruency not separable)
        gpu = np.nansum(c_) if use_c else 0.0
        qm = _float(meta.get(F.fid, {}).get("t_query_ms", 0))
        qm = 0.0 if math.isnan(qm) else qm
        q.append(qm)
        tot.append(qm + per)
        par.append(qm + gpu + cpu / 6.0)
    med = lambda v: float(np.nanmedian(v)) if len(v) else float("nan")  # noqa: E731
    pc = lambda v, p: float(np.percentile(v, p)) if len(v) else float("nan")  # noqa: E731
    return dict(base, rerank_ms_p50=pc(tot, 50), rerank_ms_p90=pc(tot, 90), rerank_ms_parallel6_p50=pc(par, 50),
                query_ms_p50=pc(q, 50), render_ms_med=med(rend), cfog_ms_med=med(tc) if use_c else 0.0,
                rift_ms_med=med(tr) if use_r else 0.0)


def refined_r1(spec, frames, meta):
    """Report-only: top-1 refined by the single matcher's shift lands within half a tile (needs *_err_m from candidates and tile_m from frames_meta)."""
    members = spec["members"]
    mats = {("cfog_err_m" if m.startswith("cfog") else "rift_err_m") for m in members if m != "pipe"}
    if len(mats) != 1:
        return float("nan")
    col = next(iter(mats))
    hits = []
    for F in frames:
        if not len(F.hit):
            hits.append(False)
            continue
        top = F.rows[int(final_order(F, spec)[0])]
        err, tile = _float(top.get(col)), _float(meta.get(F.fid, {}).get("tile_m", "nan"))
        if math.isnan(tile):
            return float("nan")
        hits.append(bool(err <= tile / 2) if not math.isnan(err) else False)
    return float(np.mean(hits)) if hits else float("nan")


def run_frozen(root, split="test"):
    if split != "test":
        raise ValueError("--frozen is test only")
    fdir = os.path.join(root, "frozen")
    rdir = os.path.join(root, "results", "test")
    pools = load_candidates(os.path.join(rdir, "candidates.csv"), expect_split="test")
    meta = load_meta(os.path.join(rdir, "frames_meta.csv"), expect_split="test")
    fids = frame_universe(pools, meta)
    specs = []
    for W in WS:
        for row in ROWS:
            p = os.path.join(fdir, f"{row}_{W}.json")
            if os.path.exists(p):
                specs.append(json.load(open(p)))
    if not specs:
        raise FileNotFoundError(f"no frozen JSON in {fdir}: run --split tune --select first")
    ab, tim, firsts = [], [], {}
    ref = pool_frames_all(pools, specs[0]["pool"], fids, meta)
    for s in specs:
        frames = pool_frames_all(pools, s["pool"], fids, meta)
        bands = band_order([F for F in frames if F.band])
        ranks = spec_ranks(s, frames)
        firsts[(s["row"], s["W"])] = ranks
        st = stats(ranks, frames, bands)
        r = dict(row=s["row"], W=s["W"], name=s["name"], pool=s["pool"], members="+".join(s["members"]),
                 kind=s["kind"], N=s["N"], weights="/".join(f"{x:.1f}" for x in s["weights"]) if s.get("weights")
                 else "", n_frames=len(frames))
        r.update({k: v for k, v in st.items()})
        r["upper_bound"] = upper_bound(frames)
        r["refined_R@1"] = refined_r1(s, frames, meta) if s["members"] else float("nan")
        ab.append(r)
        tim.append(timing_rows(s["row"], s["W"], s, frames, meta))
        rows = [dict(frame_id=F.fid, band=F.band, alt=F.alt, first_hit_rank=rk,
                     **{f"hit_at_{k}": int(rk is not None and rk <= k) for k in KS}) for F, rk in zip(frames, ranks)]
        write_csv(os.path.join(rdir, "rows", f"{s['row']}_{s['W']}", "frames.csv"), rows)
    bset = {c[4:] for r in ab for c in r if c.startswith(("R16_", "R32_"))}
    bands_all = [f"R{k}_{b}" for k in (16, 32) for b in sorted(bset, key=band_key)]
    cols = ["row", "W", "name", "pool", "members", "kind", "N", "weights", "n_frames"] + [f"R@{k}" for k in KS] + \
        ["median_rank", "upper_bound", "refined_R@1"] + bands_all
    write_csv(os.path.join(rdir, "ablation.csv"), ab, cols)
    write_csv(os.path.join(rdir, "timings.csv"), tim)
    # frames.csv
    tcols = sorted({c for m in meta.values() for c in m if c.startswith("true_in_pool_")})
    fr = []
    ref_by = {F.fid: F for F in ref}
    for fid in fids:
        m = meta.get(fid, {})
        F = ref_by.get(fid)
        r = dict(frame_id=fid, band=m.get("band") or (F.band if F else ""), alt=m.get("alt") or (F.alt if F else ""),
                 prior_offset_m=m.get("prior_offset_m", ""))
        for c in tcols:
            r[c] = m.get(c, "")
        fr.append(r)
    for (row, W), rk in firsts.items():
        for r, x in zip(fr, rk):
            r[f"first_hit_{row}_{W}"] = x
    write_csv(os.path.join(rdir, "frames.csv"), fr,
              ["frame_id", "band", "alt", "prior_offset_m"] + tcols + [f"first_hit_{r}_{w}" for (r, w) in firsts])
    # all variants on test (weights fitted on tune, loaded from frozen/variants_fit.json)
    vp = os.path.join(fdir, "variants_fit.json")
    if os.path.exists(vp):
        va = []
        for v in json.load(open(vp)):
            frames = pool_frames_all(pools, v["pool"], fids, meta)
            bands = band_order([F for F in frames if F.band])
            r = variant_row(v, spec_ranks(v, frames), frames, bands)
            r["selection_split"] = "tune-only; informational (not used for selection)"
            va.append(r)
        vcols = ["row", "W", "variant", "pool", "members", "cfog_form", "kind", "N", "weights"] + \
            [f"R@{k}" for k in KS] + ["median_rank"] + sorted({c for r in va for c in r if c.startswith("R16_")}, key=lambda c: band_key(c[4:])) + \
            ["selection_split"]
        write_csv(os.path.join(rdir, "variants_all.csv"), va, vcols)
    return ab


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["tune", "test"])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--select", action="store_true")
    g.add_argument("--frozen", action="store_true")
    ap.add_argument("--root", default=HERE, help="fusion_sweep directory (tests only)")
    a = ap.parse_args(argv)
    if a.select:
        rows = run_select(a.root, a.split)
        print(f"selected {sum(r['selected'] for r in rows)} rows over {len(rows)} variants -> {a.root}/frozen")
    else:
        ab = run_frozen(a.root, a.split)
        print(f"scored {len(ab)} frozen rows on test")


if __name__ == "__main__":
    main()
