#!/usr/bin/env python3
"""Freeze the h_heldout query-centring constants: per variant and part, the float32 mean of the 180 tune frames'
native@cover descriptors, exactly as cre/scorers/cls.ClsScorer.prepare computes it inside the reference retriever
(online_bench.build_ext_retriever: ext_queries/<name>/native@cover.npz rows (float16) -> float32, frames in
load_frames order, np.stack(...).mean(0)).

    python tools/hheld_query_means.py REF_PROCESSED_DIR [--out code/sd/hh/query_means.json]
"""
import argparse
import json
import os

import numpy as np

from hheld_common import HERE, REF_EXT, load_frames


def tune_mean(processed_dir, name, tune_ids):
    z = np.load(os.path.join(processed_dir, "ext_queries", name, "native@cover.npz"))
    table = {str(k): v for k, v in zip(z["frame_ids"], z["desc"].astype(np.float32))}
    q = np.stack([np.asarray(table[f], np.float32).reshape(-1) for f in tune_ids]).astype(np.float32)
    return q.mean(0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("processed_dir")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "code", "sd", "hh", "query_means.json"))
    a = ap.parse_args()
    tune = [f["frame_id"] for f in load_frames(a.processed_dir, "tune")]
    out = {"what": "float32 mean of the tune-split native@cover query descriptors per CAEVL variant and part "
                   "(cre/scorers/cls.ClsScorer.prepare); written by tools/hheld_query_means.py",
           "n_tune": len(tune), "source": {v: dict(parts) for v, parts in REF_EXT.items()}}
    for v, parts in REF_EXT.items():
        out[v] = {}
        for p, name in parts.items():
            mu = tune_mean(a.processed_dir, name, tune)
            out[v][p] = [float(x) for x in mu]       # float32 -> exact double -> repr: round-trips exactly
            print(v, p, name, len(tune), "frames, |mean|", float(np.linalg.norm(mu)))
    with open(a.out, "w") as f:
        json.dump(out, f)
    print("->", a.out)


if __name__ == "__main__":
    main()
