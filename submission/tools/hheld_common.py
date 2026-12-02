"""Shared helpers of the tools/hheld_*.py scripts: the reference dev set (coarse-retrieval-explore processed_data)."""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

# reference names (coarse-retrieval-explore processed_data/) per variant
REF_EXT = {"heldout": {"caevl": "caevl_heldout", "cvlad": "cvlad_heldout_conv3_c64"},
           "all": {"caevl": "caevl_all", "cvlad": "cvlad_all_conv3_c64"}}


def _read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_frames(processed_dir, split=None):
    """= cre.qcache.load_frames: devset/frames.csv joined with <split dir>/metadata.csv, sorted by frame_id.
    Returns dicts (frame_id, split, band, alt, lat_sc, lon_sc, lat_gt, lon_gt, centre_off_e/n, image_path, meta)."""
    devset = os.path.join(processed_dir, "devset")
    man = json.load(open(os.path.join(devset, "manifest.json")))
    dirs = {"tune": f"tune{man['n_tune']}", "test": f"test{man['n_test']}"}
    metas = {}
    out = []
    for r in _read_csv(os.path.join(devset, "frames.csv")):
        sub = dirs[r["split"]]
        if sub not in metas:
            metas[sub] = {m["filename"]: m for m in _read_csv(os.path.join(devset, sub, "metadata.csv"))}
        m = metas[sub][r["filename"]]
        meta = {k: v for k, v in m.items() if k is not None and "gtruth" not in k}
        out.append(dict(frame_id=r["frame_id"], split=r["split"], band=r["band"], alt=float(r["alt"]),
                        lat_sc=float(r["lat_sc"]), lon_sc=float(r["lon_sc"]), lat_gt=float(r["lat_gt"]),
                        lon_gt=float(r["lon_gt"]), centre_off_e=float(r["centre_off_e"]),
                        centre_off_n=float(r["centre_off_n"]),
                        image_path=os.path.join(devset, sub, "images", r["filename"]), meta=meta))
    out.sort(key=lambda f: f["frame_id"])
    return [f for f in out if split is None or f["split"] == split]
