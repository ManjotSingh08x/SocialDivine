"""Build thermal / satellite training pairs for scripts/train_sccloc.py.

usage: prep_pairs.py pokhran  [--split tune] [--processed-dir DIR]
       prep_pairs.py thermal_uav --root DIR [--split train|valid] [--limit N]

Each source writes processed_data/train_pairs/<source>_<split>.npz:
  q      (N, 256, 256) uint8   north-up thermal preview (squash, as queries/squash)
  qv     (N, 256, 256) bool    valid pixels of q
  s      (N, 256, 256) uint8   north-up satellite crop at the same centre and GSD (the positive)
  neg    (N, K, 256, 256) uint8 satellite crops 1..2.5 footprints away (hard negatives)
  gsd    (N,) float            m/px of q and s
  ids    (N,) str

pokhran: the dev-set frames of --split (only "tune": the test split must stay unseen). q is exactly the cached
query preview; s / neg come from the harness MapSet (same stretch / render as tiles_u8), centred on the true
footprint centre, so training sees what evaluation sees.

thermal_uav: Thermal-UAV (SCC-Loc, Apache-2.0). Frames are nadir; the centre square is rotated north-up by the
yaw, GSD from SCC-Loc utils.resolution_size, centre from utils.view_center; s / neg are read from ref.tif.
Yaw sign -1 (rotate by -yaw) checked on valid frames with yaw ~ -92 deg: roads / tree strips line up with ref.tif.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import cv2
import numpy as np

CRE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CRE_ROOT not in sys.path:
    sys.path.insert(0, CRE_ROOT)

from cre import config  # noqa: E402

PX = 256
K_NEG = 3


def _neg_offsets(rng: np.random.Generator, foot_m: float, k: int = K_NEG):
    """k (east, north) offsets 1..2.5 footprints away in random directions."""
    out = []
    for _ in range(k):
        r = rng.uniform(1.0, 2.5) * foot_m
        a = rng.uniform(0, 2 * math.pi)
        out.append((r * math.cos(a), r * math.sin(a)))
    return out


def _save(out_path: str, rows: list) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path,
             q=np.stack([r["q"] for r in rows]), qv=np.stack([r["qv"] for r in rows]),
             s=np.stack([r["s"] for r in rows]), neg=np.stack([r["neg"] for r in rows]),
             gsd=np.array([r["gsd"] for r in rows], np.float32), ids=np.array([r["id"] for r in rows]))
    print(f"{out_path}: {len(rows)} pairs")


def _dump(dump_dir: str, rows: list, n: int = 12) -> None:
    os.makedirs(dump_dir, exist_ok=True)
    for r in rows[:n]:
        row = np.concatenate([r["q"], np.full((PX, 8), 255, np.uint8), r["s"], np.full((PX, 8), 255, np.uint8),
                              r["neg"][0]], axis=1)
        cv2.imwrite(os.path.join(dump_dir, f"{r['id']}.png"), row)
    print(f"dumped {min(n, len(rows))} (query | positive | negative) PNGs to {dump_dir}")


# ---------------------------------------------------------------- pokhran (harness frames + Cartosat map)
def pokhran(processed_dir: str, split: str, seed: int = 0):
    if split != "tune":
        raise SystemExit("only the tune split may be used for training")
    from cre.qcache import load_frames, load_query
    from cre.vendor.geo import local_to_latlon
    from cre.vendor.mapsrc import MapSet

    with open(os.path.join(processed_dir, "map_index.json")) as f:
        mapset = MapSet.from_index(json.load(f), config.SAT_DIR, processed_dir)
    rng = np.random.default_rng(seed)
    rows = []
    for fr in load_frames(processed_dir):
        if fr.split != split:
            continue
        q, _ = load_query(processed_dir, "squash", fr.frame_id)
        lat, lon = local_to_latlon(fr.centre_off_e, fr.centre_off_n, fr.lat_gt, fr.lon_gt)
        g = float(q.preview_gsd)
        s, sv = mapset.render(float(lat), float(lon), g, PX, PX)
        if s is None or sv.mean() < 0.6:
            print(f"skip {fr.frame_id}: footprint off the map")
            continue
        negs = []
        for de, dn in _neg_offsets(rng, PX * g):
            nl, no = local_to_latlon(de, dn, float(lat), float(lon))
            ni, _ = mapset.render(float(nl), float(no), g, PX, PX)
            negs.append(np.zeros((PX, PX), np.uint8) if ni is None else np.rint(ni * 255).astype(np.uint8))
        rows.append({"id": fr.frame_id, "q": q.preview, "qv": q.preview_valid,
                     "s": np.rint(s * 255).astype(np.uint8), "neg": np.stack(negs), "gsd": g})
    return rows


# ---------------------------------------------------------------- Thermal-UAV (Changsha, Google map)
def _field(e: dict, *names, default=None):
    for n in names:
        if n in e:
            return e[n]
    if default is not None:
        return default
    raise KeyError(f"none of {names} in metadata entry (keys: {sorted(e)[:20]})")


def thermal_uav(root: str, split: str, limit=None, seed: int = 0, yaw_sign: float = -1.0):
    import rasterio
    from rasterio.windows import Window
    from pyproj import Transformer

    meta_path = os.path.join(root, "metadata", f"{split}_Thermal.json")
    with open(meta_path) as f:
        entries = json.load(f)
    ref = rasterio.open(os.path.join(root, "Reference_map", "changsha", "ref.tif"))
    to_ref = Transformer.from_crs("EPSG:4326", ref.crs, always_xy=True)
    res = abs(ref.transform.a)
    img_dirs = glob.glob(os.path.join(root, "Thermal-UAV", split, "changsha", "*", "Thermal"))
    by_name = {os.path.basename(p): p for d in img_dirs for p in glob.glob(os.path.join(d, "*"))}
    rng = np.random.default_rng(seed)
    if limit:
        entries = entries[: int(limit)]
    rows = []
    for e in entries:
        name = os.path.basename(str(_field(e, "image", "img_name", "name", "file", "filename")))
        path = by_name.get(name)
        if path is None:
            continue
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape
        side = min(h, w)
        # SCC-Loc utils.resolution_size: nadir pitch -90
        rel_h = float(_field(e, "rel_height"))
        gsd0 = 2 * rel_h * float(_field(e, "cam_size")) / 2 / float(_field(e, "focal_len")) / math.hypot(w, h)
        foot_m = side * gsd0
        crop = img[(h - side) // 2:(h + side) // 2, (w - side) // 2:(w + side) // 2]
        # north-up: rotate the image by the yaw (sign checked with --dump), keep the inscribed valid mask
        yaw = float(_field(e, "yaw")) * yaw_sign
        M = cv2.getRotationMatrix2D((side / 2, side / 2), yaw, 1.0)
        rot = cv2.warpAffine(crop, M, (side, side), flags=cv2.INTER_LINEAR, borderValue=0)
        valid = cv2.warpAffine(np.ones_like(crop), M, (side, side), flags=cv2.INTER_NEAREST, borderValue=0) > 0
        lo, hi = np.percentile(rot[valid], (2, 98)) if valid.any() else (0, 255)
        rot = np.clip((rot.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
        q = cv2.resize(np.rint(rot * 255).astype(np.uint8), (PX, PX), interpolation=cv2.INTER_AREA)
        qv = cv2.resize(valid.astype(np.uint8), (PX, PX), interpolation=cv2.INTER_NEAREST) > 0
        x0, y0 = to_ref.transform(float(_field(e, "lon")), float(_field(e, "lat")))

        def read_crop(cx, cy):
            col, row = ~ref.transform * (cx, cy)
            n = foot_m / res
            win = Window(col - n / 2, row - n / 2, n, n)
            a = ref.read(window=win, out_shape=(ref.count, PX, PX), boundless=True, fill_value=0,
                         resampling=rasterio.enums.Resampling.average).astype(np.float32)
            a = a[:3].mean(0) if a.shape[0] >= 3 else a[0]  # grey, as the PAN map
            v = a > 0
            if v.mean() < 0.6:
                return None
            lo2, hi2 = np.percentile(a[v], (2, 98))
            return np.rint(np.clip((a - lo2) / max(hi2 - lo2, 1e-6), 0, 1) * 255).astype(np.uint8)

        s = read_crop(x0, y0)
        if s is None:
            continue
        negs = [read_crop(x0 + de, y0 + dn) for de, dn in _neg_offsets(rng, foot_m)]
        negs = [np.zeros((PX, PX), np.uint8) if n is None else n for n in negs]
        rows.append({"id": os.path.splitext(name)[0], "q": q, "qv": qv, "s": s, "neg": np.stack(negs),
                     "gsd": foot_m / PX})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["pokhran", "thermal_uav"])
    ap.add_argument("--split", default=None)
    ap.add_argument("--root", default=None, help="Thermal-UAV Data/ folder")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--yaw-sign", type=float, default=-1.0,
                    help="-1 checked visually on valid frames with yaw ~ -92 deg (rotate by -yaw = north-up)")
    ap.add_argument("--dump", action="store_true", help="also write PNG (query | positive | negative) rows")
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    a = ap.parse_args(argv)
    if a.source == "pokhran":
        split = a.split or "tune"
        rows = pokhran(a.processed_dir, split)
    else:
        split = a.split or "train"
        rows = thermal_uav(a.root, split, a.limit, yaw_sign=a.yaw_sign)
    out = os.path.join(a.processed_dir, "train_pairs", f"{a.source}_{split}.npz")
    if a.dump:
        _dump(os.path.join(a.processed_dir, "train_pairs", f"dump_{a.source}_{split}"), rows)
    _save(out, rows)


if __name__ == "__main__":
    main()
