#!/usr/bin/env python3
"""Parameter sweep on the TUNE split (never the test split): one table row per variant.

    sweep.py SPEC.json [--device cpu|cuda]

SPEC:
  {"name": "grid_native",
   "base": {<pipeline config, CONTRACTS.md section 7>},
   "grid": {"<key>": [values, ...], ...}}

Keys are dotted paths into the config, e.g. "fuse_alpha", "shortlist_n", "reranker.params.psr", "reranker.store",
"scorer.layer", "aspect", "scorer" (a whole scorer dict). Variants that share (aspect, scorer) reuse one built
retriever; only the reranker / shortlist / fusion settings change between them.

Writes results/tune/sweeps/<name>/results.csv (sorted: hit@16, then fewer median XoFTR calls, then hit@8) and
<variant>/frames.csv for paired comparisons. Prints the top rows.
"""
from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CRE_ROOT = os.path.dirname(HERE)
sys.path.insert(0, CRE_ROOT)
sys.path.insert(0, HERE)

import evaluate as ev  # noqa: E402
from cre import config  # noqa: E402
from cre.index import FeatureStore  # noqa: E402
from cre.pca import PCAModel  # noqa: E402
from cre.qcache import load_frames, load_query  # noqa: E402
from cre.registry import _validate, _with_defaults, build_retriever, load_cfg_query  # noqa: E402
from cre.rerankers import RERANKER_TYPES  # noqa: E402

SPLIT = "tune"


def set_path(cfg: dict, key: str, value) -> None:
    if "+" in key:  # paired keys, e.g. "aspect+level_policy": ["native", "cover"]
        keys = key.split("+")
        if not isinstance(value, (list, tuple)) or len(value) != len(keys):
            raise ValueError(f"{key}: expected {len(keys)} values, got {value!r}")
        for k, v in zip(keys, value):
            set_path(cfg, k, v)
        return
    parts = key.split(".")
    d = cfg
    for p in parts[:-1]:
        if d.get(p) is None:
            d[p] = {}
        d = d[p]
    d[parts[-1]] = value


def short(v) -> str:
    if isinstance(v, (list, tuple)):
        return "@".join(short(x) for x in v)
    if isinstance(v, dict):
        if v.get("type") == "fuse":
            return "fuse(" + "+".join(f"{_part(p)}w{p.get('weight', 1)}" for p in v["parts"]) + ")"
        return _part(v) + ("c" if v.get("centre") else "")
    return str(v)


def _part(p: dict) -> str:
    return p["name"] if p.get("type") == "ext" else f"{p.get('type')}L{p.get('layer', '')}"


def variants(spec: dict):
    keys = list(spec["grid"])
    for combo in itertools.product(*[spec["grid"][k] for k in keys]):
        cfg = copy.deepcopy(spec["base"])
        for k, v in zip(keys, combo):
            set_path(cfg, k, v)
        vid = "__".join(f"{k.split('.')[-1].split('+')[0]}={short(v)}" for k, v in zip(keys, combo)) or "base"
        cfg["id"] = f"{spec['name']}:{vid}"
        yield vid, dict(zip(keys, combo)), _validate(_with_defaults(cfg), vid)


def configure(retriever, cfg: dict, processed_dir: str, device: str, cache: dict) -> None:
    """Apply the reranker / shortlist / fusion settings of cfg to an already-built retriever."""
    rc = cfg["reranker"]
    if rc:
        params = dict(rc.get("params", {}))
        if rc["type"] in ("chamfer", "grid"):
            params.setdefault("device", device)
        retriever.reranker = RERANKER_TYPES[rc["type"]](**params)
        if rc["store"] not in cache:
            st = FeatureStore(processed_dir, rc["store"])
            pca = PCAModel.load(os.path.join(processed_dir, config.MODELS_SUBDIR, st.manifest["pca"]["model"] + ".npz"))
            cache[rc["store"]] = (st, pca)
        retriever.patch_store, retriever.pca = cache[rc["store"]]
    else:
        retriever.reranker = retriever.patch_store = retriever.pca = None
    retriever.shortlist_n = int(cfg["shortlist_n"])
    retriever.shortlist_nms = bool(cfg["shortlist_nms"])
    retriever.fuse_alpha = float(cfg["fuse_alpha"])
    retriever.top_k = int(cfg["top_k"])
    retriever.nms_tiles = float(cfg["nms_tiles"])


def row_stats(rows: list) -> dict:
    fh = np.array([r["first_hit_rank"] if r["first_hit_rank"] is not None else config.EVAL_MAX_K + 1 for r in rows])
    out = {f"hit@{k}": float(np.mean(fh <= k)) for k in (1, 2, 4, 8, 16, 32, 64, 128)}
    g = np.array([r["best_hit_global_rank"] if r["best_hit_global_rank"] is not None else 10 ** 9 for r in rows])
    out.update({f"sr@{n}": float(np.mean(g <= n)) for n in (50, 100, 200)})
    out["median_calls"] = float(np.median(fh))
    out["p75_calls"] = float(np.percentile(fh, 75))
    out["median_ms"] = float(np.median([r["t_total_ms"] for r in rows]))
    for b in [x[2] for x in config.ALT_BANDS]:
        sub = fh[np.array([r["band"] == b for r in rows])]
        out[f"hit@16_{b}"] = float(np.mean(sub <= 16)) if sub.size else float("nan")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--reports-dir", default=config.REPORTS_DIR)
    a = ap.parse_args(argv)
    with open(a.spec) as f:
        spec = json.load(f)
    out_dir = os.path.join(a.reports_dir, SPLIT, "sweeps", spec["name"])
    os.makedirs(out_dir, exist_ok=True)

    frames = [f for f in load_frames(a.processed_dir) if f.split == SPLIT]
    allv = list(variants(spec))
    groups = {}
    for vid, params, cfg in allv:
        groups.setdefault(json.dumps([cfg["aspect"], cfg["level_policy"], cfg["scorer"]], sort_keys=True), []).append((vid, params, cfg))
    print(f"{spec['name']}: {len(allv)} variants in {len(groups)} retriever group(s), {len(frames)} {SPLIT} frames")

    qcache, store_cache, results = {}, {}, []
    t0 = time.time()
    for gi, members in enumerate(groups.values()):
        base_cfg = dict(members[0][2], reranker=None)
        retriever, _ = build_retriever(base_cfg, a.processed_dir, a.device)
        aspect = base_cfg["aspect"] + "@" + base_cfg["level_policy"]
        if aspect not in qcache:
            qcache = {aspect: [load_cfg_query(a.processed_dir, base_cfg, fr.frame_id, retriever.index.levels) for fr in frames]}  # one aspect in RAM
        for vid, params, cfg in members:
            configure(retriever, cfg, a.processed_dir, a.device, store_cache)
            rows = []
            for fr, (q, b) in zip(frames, qcache[aspect]):
                res = retriever.retrieve(q, b, max_k=config.EVAL_MAX_K)
                rows.append(ev.frame_metrics(res, fr, retriever.index, aspect, cfg["reranker"] is not None))
            vdir = os.path.join(out_dir, vid)
            os.makedirs(vdir, exist_ok=True)
            ev._write_csv(os.path.join(vdir, "frames.csv"), ev.FRAME_COLUMNS, rows)
            with open(os.path.join(vdir, "config.json"), "w") as f:
                json.dump(cfg, f, indent=1)
            st = row_stats(rows)
            results.append({"variant": vid, **{k: short(v) for k, v in params.items()}, **st})
            print(f"  [{len(results)}/{len(allv)} {time.time() - t0:.0f}s] {vid}: hit@16 {st['hit@16']:.2f} "
                  f"hit@8 {st['hit@8']:.2f} median calls {st['median_calls']:.1f}", flush=True)

    results.sort(key=lambda r: (-r["hit@16"], r["median_calls"], -r["hit@8"]))
    cols = list(results[0])
    with open(os.path.join(out_dir, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(results)
    print(f"\ntop 10 of {len(results)} ({out_dir}/results.csv):")
    for r in results[:10]:
        print(f"  hit@16 {r['hit@16']:.2f} hit@8 {r['hit@8']:.2f} hit@1 {r['hit@1']:.2f} sr@100 {r['sr@100']:.2f} "
              f"calls med {r['median_calls']:.1f} p75 {r['p75_calls']:.1f} | {r['variant']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
