#!/usr/bin/env python3
"""Freeze the best tune variant of each sweep as a pipeline config (tune split only; the test split is never read).

    freeze_sweep.py FAMILY [FAMILY ...] [--reports-dir DIR] [--out configs/caevl/frozen]

Reads results/tune/sweeps/<FAMILY>/results.csv (sweep.py sorts it: hit@16, then fewer median calls, then hit@8),
takes the top row's <variant>/config.json and writes <out>/<FAMILY>.json with id = FAMILY.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

CRE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CRE_ROOT)

from cre import config  # noqa: E402


def freeze(family: str, reports_dir: str, out_dir: str) -> str:
    sdir = os.path.join(reports_dir, "tune", "sweeps", family)
    with open(os.path.join(sdir, "results.csv"), newline="") as f:
        top = next(csv.DictReader(f))
    with open(os.path.join(sdir, top["variant"], "config.json")) as f:
        cfg = json.load(f)
    cfg["id"] = family
    cfg["notes"] = (f"frozen from sweeps/{family} (tune): {top['variant']}; hit@1 {float(top['hit@1']):.3f} "
                    f"hit@8 {float(top['hit@8']):.3f} hit@16 {float(top['hit@16']):.3f} "
                    f"hit@32 {float(top['hit@32']):.3f}")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, family + ".json")
    with open(path, "w") as f:
        json.dump(cfg, f, indent=1)
    print(f"{family}: {top['variant']}  tune hit@16 {float(top['hit@16']):.3f} -> {path}")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("families", nargs="+")
    ap.add_argument("--reports-dir", default=config.REPORTS_DIR)
    ap.add_argument("--out", default=os.path.join(CRE_ROOT, "configs", "caevl", "frozen"))
    a = ap.parse_args(argv)
    for fam in a.families:
        freeze(fam, a.reports_dir, a.out)


if __name__ == "__main__":
    main()
