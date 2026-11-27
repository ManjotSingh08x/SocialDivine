#!/usr/bin/env python3
"""Write the CAEVL experiment's tune sweeps (configs/sweeps/caevl/*.json) and the list of VLAD fits / ext stores.

    caevl_specs.py [--print-stores]

Families, per CAEVL checkpoint W in {all, heldout} (all scenes / held-out stage-2 VICRegL weights). Every embedding
is centred (per-level tile mean, tune-query mean), so the families are compared on equal terms:
  c0_<W>  CAEVL global                                   (reproduces the CAEVL baseline)
  c1_<W>  CNN-VLAD over a CAEVL conv map                  (layer x clusters)
  c2_<W>  CAEVL global + CNN-VLAD                         (weights x VLAD variant)
  c3_<W>  CAEVL global + DINOv3 VLAD L20                  (weights)
  c4_<W>  CAEVL global + DINOv3 CLS L24 + DINOv3 VLAD L20 (weight triples)
Each family sweeps the query aspect too: squash at the nearest level (serve) or native at the cover level (f3v2).
The best tune variant of each family is frozen by scripts/freeze_sweep.py; DSMAC rerank/interleave is chosen on
tune per frozen config by scripts/rerank_dsmac.py --select.
"""
from __future__ import annotations

import argparse
import json
import os

CRE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(CRE_ROOT, "configs", "sweeps", "caevl")

WEIGHTS = {"all": "caevl_all_scenes_vicregl.pt", "heldout": "caevl_heldout_vicregl.pt"}
VLAD = [(4, 16), (4, 32), (4, 64), (3, 32), (3, 64)]          # (conv layer, clusters)
ASPECTS = [("squash", "nearest"), ("native", "cover")]
W2 = [0.25, 0.5, 0.75]                                         # weight of CAEVL global in 2-part fusions
W3 = [(0.5, 0.25, 0.25), (0.34, 0.33, 0.33), (0.6, 0.2, 0.2), (0.25, 0.375, 0.375)]

BASE = {"reranker": None, "shortlist_n": 100, "shortlist_nms": False, "fuse_alpha": 1.0, "top_k": 16,
        "nms_tiles": 0.5}


def caevl(w):
    return {"type": "ext", "name": f"caevl_{w}", "centre": True}


def cvlad(w, layer, c):
    return {"type": "ext", "name": f"cvlad_{w}_conv{layer}_c{c}", "centre": True}


DVLAD = {"type": "vlad", "layer": 20, "clusters": 32, "centre": True}
DCLS = {"type": "cls", "layer": 24, "centre": True}


def fuse(parts, weights):
    return {"type": "fuse", "parts": [dict(p, weight=float(x)) for p, x in zip(parts, weights)]}


def families(w):
    return {
        f"c0_{w}": [caevl(w)],
        f"c1_{w}": [cvlad(w, l, c) for l, c in VLAD],
        f"c2_{w}": [fuse([caevl(w), cvlad(w, l, c)], [x, 1 - x]) for l, c in VLAD for x in W2],
        f"c3_{w}": [fuse([caevl(w), DVLAD], [x, 1 - x]) for x in W2],
        f"c4_{w}": [fuse([caevl(w), DCLS, DVLAD], t) for t in W3],
    }


def ext_stores():
    """(name, encoder, weights file, (layer, clusters) or None) for every ext store the sweeps read."""
    out = []
    for w, f in WEIGHTS.items():
        out.append((f"caevl_{w}", "caevl", f, None))
        out += [(f"cvlad_{w}_conv{l}_c{c}", "caevl_vlad", f, (l, c)) for l, c in VLAD]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--print-stores", action="store_true",
                    help="print 'name encoder weights layer clusters' lines for kratos_run.sh")
    a = ap.parse_args(argv)
    if a.print_stores:
        for name, enc, f, lc in ext_stores():
            print(name, enc, f, *(lc or ("-", "-")))
        return
    os.makedirs(OUT, exist_ok=True)
    for w in WEIGHTS:
        for fam, scorers in families(w).items():
            spec = {"name": fam,
                    "base": dict(BASE, aspect="squash", level_policy="nearest", scorer=scorers[0]),
                    "grid": {"scorer": scorers, "aspect+level_policy": [list(x) for x in ASPECTS]}}
            with open(os.path.join(OUT, fam + ".json"), "w") as f:
                json.dump(spec, f, indent=1)
            print(f"{fam}: {len(scorers) * len(ASPECTS)} variants")


if __name__ == "__main__":
    main()
