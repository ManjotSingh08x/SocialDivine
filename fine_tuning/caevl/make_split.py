#!/usr/bin/env python3
"""Tune/test split of the Pokhran dev frames used by every CAEVL / DINOv3 / rerank result (180 tune, 320 test).

Two steps, both deterministic (the original Pokhran set d1 holds images/ and images/metadata.csv):

    python submission/tools/perturb_sc.py d1 dev_sc --max-m 5000 --seed 0   # search centre moved <= 5 km, rows shuffled
    python fine_tuning/caevl/make_split.py dev_sc/metadata.csv --out . [--check-against DIR]

Rule: rows of dev_sc/metadata.csv in file order, in blocks of 30; block b goes to tune if b % 3 == 0, else to
test. perturb_sc.py shuffles the rows (seed 0) before writing, so the blocks are random frames, not flight
segments: near-duplicate neighbouring frames can fall on both sides (the tuning split only fixed the query Canny
thresholds and the query mean, so this matters little, but keep it in mind for anything trained on tune).
Writes DIR/frames_tune.txt and DIR/frames_test.txt (one filename per line, file order) and prints counts per
altitude band. --check-against DIR compares with existing lists byte for byte. Canonical copies: splits/.
Reference md5: frames_tune.txt a42f38964865dc3f5bb63b032c61bd0e, frames_test.txt 6ced7456a66d29b358583e859967d88f.
"""
import argparse
import csv
import hashlib
import os

BLOCK = 30
BANDS = [(0, 150), (150, 300), (300, 500), (500, 700), (700, 1000), (1000, 1500), (1500, 2000), (2000, float("inf"))]


def split(rows):
    tune = [r["filename"] for i, r in enumerate(rows) if (i // BLOCK) % 3 == 0]
    test = [r["filename"] for i, r in enumerate(rows) if (i // BLOCK) % 3 != 0]
    return tune, test


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("metadata")
    ap.add_argument("--out", default=".")
    ap.add_argument("--check-against")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.metadata)))
    tune, test = split(rows)
    assert not set(tune) & set(test) and len(tune) + len(test) == len(rows) == len({r["filename"] for r in rows})
    os.makedirs(a.out, exist_ok=True)
    for name, frames in (("frames_tune.txt", tune), ("frames_test.txt", test)):
        path = os.path.join(a.out, name)
        with open(path, "w") as f:
            f.write("\n".join(frames) + "\n")
        print(f"{path}: {len(frames)} frames, md5 {hashlib.md5(open(path, 'rb').read()).hexdigest()}")
    alt = {r["filename"]: float(r["alt"]) for r in rows}
    print("\n| m AGL | tune | test |\n|---|---|---|")
    for lo, hi in BANDS:
        lab = f"{lo}+" if hi == float("inf") else f"{lo}-{hi}"
        print(f"| {lab} | {sum(lo <= alt[f] < hi for f in tune)} | {sum(lo <= alt[f] < hi for f in test)} |")
    if a.check_against:
        for name in ("frames_tune.txt", "frames_test.txt"):
            same = open(os.path.join(a.out, name), "rb").read() == open(os.path.join(a.check_against, name), "rb").read()
            print(f"{name} identical to {a.check_against}: {same}")
            if not same:
                raise SystemExit(1)


if __name__ == "__main__":
    main()
