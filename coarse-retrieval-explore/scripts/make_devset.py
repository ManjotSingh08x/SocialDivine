#!/usr/bin/env python3
"""Write processed_data/devset/ (CONTRACTS.md section 1): frames.csv, tune<N>/ and test<N>/, manifest.json.

    python scripts/make_devset.py [--processed-dir DIR] [--drone-dir DIR]

Split: per altitude band (config.ALT_BANDS order) the frames, sorted by frame_id, are shuffled with one RNG
random.Random(SPLIT_SEED); the first q_b go to tune, q_b = largest-remainder share of N_TUNE by band size.
Priors: frames sorted by frame_id, random.Random(PRIOR_SEED): d = PRIOR_MAX_M*sqrt(u), th uniform, offset by
submission/tools/perturb_sc.py's formula. Safe to rerun: outputs are overwritten and the symlinks recreated.

--protocol caevl: the 180 tune / 320 test split and the priors of the CAEVL work (branch goku,
fine_tuning/caevl/make_split.py after submission/tools/perturb_sc.py --seed 0 --max-m 5000), re-implemented here:
metadata.csv rows in file order, shuffled with random.Random(0), priors drawn in the shuffled order from the same
generator, then blocks of 30 rows go to tune if block % 3 == 0, else test. The lists are checked byte for byte
against configs/splits/caevl/frames_{tune,test}.txt (md5 a42f3896... / 6ced7456...).
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cre import config  # noqa: E402
from cre.vendor import geo  # noqa: E402
from cre.vendor import query as vquery  # noqa: E402

METERS_PER_DEG_LAT = 111320.0  # as in submission/tools/perturb_sc.py
DEVSET = config.DEVSET_SUBDIR
BAND_LABELS = tuple(label for _, _, label in config.ALT_BANDS)


def largest_remainder(sizes, total):
    """Apportion `total` in proportion to `sizes`; leftover units go to the largest remainders, ties to the earlier."""
    tot = sum(sizes)
    base = [total * s // tot for s in sizes]
    rem = [total * s % tot for s in sizes]
    left = total - sum(base)
    for i in sorted(range(len(sizes)), key=lambda i: (-rem[i], i))[:left]:
        base[i] += 1
    return base


def split_frames(rows, n_tune, seed=config.SPLIT_SEED, labels=BAND_LABELS):
    """rows: dicts with frame_id and band. Returns {frame_id: "tune" | "test"}."""
    by_band = {lab: sorted(r["frame_id"] for r in rows if r["band"] == lab) for lab in labels}
    quotas = largest_remainder([len(by_band[lab]) for lab in labels], n_tune)
    rng = random.Random(seed)
    out = {}
    for lab, q in zip(labels, quotas):
        ids = by_band[lab]
        rng.shuffle(ids)
        for i, fid in enumerate(ids):
            out[fid] = "tune" if i < q else "test"
    return out


def draw_priors(rows, seed=config.PRIOR_SEED, max_m=config.PRIOR_MAX_M):
    """rows: dicts with frame_id, lat, lon. Returns {frame_id: (lat_sc, lon_sc)}, 6 decimals as in metadata.csv."""
    rng = random.Random(seed)
    out = {}
    for r in sorted(rows, key=lambda r: r["frame_id"]):
        lat, lon = float(r["lat"]), float(r["lon"])
        d = max_m * math.sqrt(rng.random())
        th = rng.uniform(0, 2 * math.pi)
        lat_sc = lat + d * math.cos(th) / METERS_PER_DEG_LAT
        lon_sc = lon + d * math.sin(th) / (METERS_PER_DEG_LAT * math.cos(math.radians(lat)))
        out[r["frame_id"]] = (round(lat_sc, 6), round(lon_sc, 6))
    return out


def prior_offset_m(lat_sc, lon_sc, lat_gt, lon_gt):
    return float(geo.haversine_m(lat_gt, lon_gt, lat_sc, lon_sc))


def mark_debug(rows, per_band=config.DEBUG_PER_BAND_PER_SPLIT):
    """Returns {frame_id: 0|1}: the first `per_band` frames by frame_id in each (split, band)."""
    out = {}
    groups = {}
    for r in sorted(rows, key=lambda r: r["frame_id"]):
        groups.setdefault((r["split"], r["band"]), []).append(r["frame_id"])
    for ids in groups.values():
        for i, fid in enumerate(ids):
            out[fid] = 1 if i < per_band else 0
    return out


CAEVL_BLOCK = 30
CAEVL_SPLITS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "splits", "caevl")


def caevl_protocol(meta_rows, seed=0, max_m=config.PRIOR_MAX_M, check=True):
    """metadata.csv rows (file order) -> ({filename: "tune"|"test"}, {filename: (lat_sc, lon_sc)}), as
    perturb_sc.py --seed 0 followed by make_split.py."""
    rows = list(meta_rows)
    rng = random.Random(seed)
    rng.shuffle(rows)
    priors = {}
    for r in rows:
        lat, lon = float(r["lat_gtruth"]), float(r["lon_gtruth"])
        d = max_m * math.sqrt(rng.random())
        th = rng.uniform(0, 2 * math.pi)
        priors[r["filename"]] = (float(f"{lat + d * math.cos(th) / METERS_PER_DEG_LAT:.6f}"),
                                 float(f"{lon + d * math.sin(th) / (METERS_PER_DEG_LAT * math.cos(math.radians(lat))):.6f}"))
    split = {r["filename"]: ("tune" if (i // CAEVL_BLOCK) % 3 == 0 else "test") for i, r in enumerate(rows)}
    lists = {s: "\n".join(r["filename"] for r in rows if split[r["filename"]] == s) + "\n" for s in ("tune", "test")}
    for s in ("tune", "test"):
        ref = os.path.join(CAEVL_SPLITS, f"frames_{s}.txt")
        if check and os.path.exists(ref) and open(ref).read() != lists[s]:
            raise ValueError(f"caevl protocol: {s} list differs from {ref} (metadata.csv changed?)")
    return split, priors


def _sha1(path):
    with open(path, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


def read_metadata(drone_dir):
    metadata = os.path.join(drone_dir, "metadata.csv")
    if not os.path.isfile(metadata):
        metadata = os.path.join(drone_dir, "images", "metadata.csv")
    with open(metadata, newline="") as f:
        rd = csv.DictReader(f)
        return list(rd.fieldnames), list(rd)


def build_devset(processed_dir, drone_dir, n_tune=config.N_TUNE, log=print, protocol="default"):
    header, meta_rows = read_metadata(drone_dir)
    frames_dir = os.path.abspath(os.path.join(drone_dir, "frames"))
    if not os.path.isdir(frames_dir):
        frames_dir = os.path.abspath(os.path.join(drone_dir, "images"))
    frames = []
    for row in meta_rows:
        filename = row["filename"]
        frames.append({
            "frame_id": os.path.splitext(filename)[0], "filename": filename,
            "alt": float(row["alt"]), "band": config.band_of(float(row["alt"])),
            "lat_gt": float(row["lat_gtruth"]), "lon_gt": float(row["lon_gtruth"]),
            "meta": row,
        })
    frames.sort(key=lambda r: r["frame_id"])
    ids = [r["frame_id"] for r in frames]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate frame_id in metadata.csv")

    if protocol == "caevl":
        by_file, pri_file = caevl_protocol(meta_rows)
        split = {r["frame_id"]: by_file[r["filename"]] for r in frames}
        priors = {r["frame_id"]: pri_file[r["filename"]] for r in frames}
    elif protocol == "default":
        priors = draw_priors([{"frame_id": r["frame_id"], "lat": r["lat_gt"], "lon": r["lon_gt"]} for r in frames])
        split = split_frames(frames, n_tune)
    else:
        raise ValueError(f"unknown protocol {protocol!r}")
    for r in frames:
        r["split"] = split[r["frame_id"]]
        r["lat_sc"], r["lon_sc"] = priors[r["frame_id"]]
        r["prior_offset_m"] = prior_offset_m(r["lat_sc"], r["lon_sc"], r["lat_gt"], r["lon_gt"])
    debug = mark_debug(frames)

    for i, r in enumerate(frames):
        meta = {k: (v or "") for k, v in r["meta"].items() if not k.endswith("_gtruth")}
        prepared = vquery.prepare(meta, os.path.join(frames_dir, r["filename"]))
        r["centre_off_e"], r["centre_off_n"] = (float(v) for v in prepared["centre_offset_m"])
        if (i + 1) % 100 == 0:
            log(f"  prepared {i + 1}/{len(frames)}")

    out_dir = os.path.join(processed_dir, DEVSET)
    os.makedirs(out_dir, exist_ok=True)
    frames_csv = os.path.join(out_dir, "frames.csv")
    cols = ["frame_id", "filename", "split", "band", "alt", "lat_sc", "lon_sc", "lat_gt", "lon_gt",
            "prior_offset_m", "centre_off_e", "centre_off_n", "debug"]
    with open(frames_csv, "w", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(cols)
        for r in frames:
            wr.writerow([r["frame_id"], r["filename"], r["split"], r["band"], repr(r["alt"]), repr(r["lat_sc"]),
                         repr(r["lon_sc"]), repr(r["lat_gt"]), repr(r["lon_gt"]), repr(r["prior_offset_m"]),
                         repr(r["centre_off_e"]), repr(r["centre_off_n"]), debug[r["frame_id"]]])

    counts = {s: {lab: 0 for lab in BAND_LABELS} for s in ("tune", "test")}
    for r in frames:
        counts[r["split"]][r["band"]] += 1
    n_per_split = {s: sum(counts[s].values()) for s in counts}
    for s in ("tune", "test"):
        folder = os.path.join(out_dir, f"{s}{n_per_split[s]}")
        if os.path.isdir(folder):
            shutil.rmtree(folder)  # removes the symlinks, never their targets
        os.makedirs(os.path.join(folder, "images"))
        rows = [r for r in frames if r["split"] == s]
        with open(os.path.join(folder, "metadata.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=header, lineterminator="\n")
            wr.writeheader()
            for r in rows:
                m = dict(r["meta"])
                m["lat_sc"], m["lon_sc"] = f"{r['lat_sc']:.6f}", f"{r['lon_sc']:.6f}"
                wr.writerow(m)
                source = os.path.join(frames_dir, r["filename"])
                target = os.path.join(folder, "images", r["filename"])
                try:
                    os.symlink(source, target)
                except OSError as exc:
                    if getattr(exc, "winerror", None) != 1314:
                        raise
                    shutil.copyfile(source, target)

    max_off = max(r["prior_offset_m"] for r in frames)
    manifest = {
        "n_frames": len(frames), "n_tune": n_per_split["tune"], "n_test": n_per_split["test"],
        "protocol": protocol,
        "split_seed": config.SPLIT_SEED, "prior_seed": config.PRIOR_SEED, "prior_max_m": config.PRIOR_MAX_M,
        "debug_per_band_per_split": config.DEBUG_PER_BAND_PER_SPLIT, "bands": list(BAND_LABELS),
        "counts": counts, "max_prior_offset_m": max_off, "priors_sha1": _sha1(frames_csv),
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    return manifest


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def materialise(processed_dir, drone_dir, log=print):
    """Replace the symlinks in devset/tune<N>/images and devset/test<M>/images with real copies of drone_dir/frames/*.
    Every copy is md5-checked against its source; the two folders must be disjoint and each must list exactly the
    files of its metadata.csv. Idempotent: a file that is already a real copy with the right md5 is left alone.
    Returns {split: n_files}."""
    out_dir = os.path.join(processed_dir, DEVSET)
    with open(os.path.join(out_dir, "manifest.json")) as f:
        man = json.load(f)
    folders = {"tune": f"tune{man['n_tune']}", "test": f"test{man['n_test']}"}
    names = {}
    for s, sub in folders.items():
        with open(os.path.join(out_dir, sub, "metadata.csv"), newline="") as f:
            names[s] = [r["filename"] for r in csv.DictReader(f)]
    overlap = set(names["tune"]) & set(names["test"])
    assert not overlap, f"tune and test overlap: {sorted(overlap)[:5]} ({len(overlap)})"
    frames_dir = os.path.join(drone_dir, "frames")
    summary = {}
    for s, sub in folders.items():
        img_dir = os.path.join(out_dir, sub, "images")
        os.makedirs(img_dir, exist_ok=True)
        copied = kept = 0
        for fn in names[s]:
            src, dst = os.path.join(frames_dir, fn), os.path.join(img_dir, fn)
            want = _md5(src)
            if os.path.isfile(dst) and not os.path.islink(dst) and _md5(dst) == want:
                kept += 1
                continue
            if os.path.lexists(dst):
                os.remove(dst)  # a symlink: removes the link, never its target
            tmp = dst + ".tmp"
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
            assert _md5(dst) == want, f"md5 mismatch after copy: {fn}"
            copied += 1
        listing = sorted(os.listdir(img_dir))
        assert listing == sorted(names[s]), f"{sub}/images does not match its metadata.csv"
        assert not any(os.path.islink(os.path.join(img_dir, x)) for x in listing), f"{sub}/images has symlinks"
        summary[s] = len(listing)
        log(f"{sub}: {len(listing)} files ({copied} copied, {kept} already materialised)")
    a, b = (set(os.listdir(os.path.join(out_dir, folders[s], "images"))) for s in ("tune", "test"))
    assert not (a & b), "tune and test image folders overlap"
    log("tune/test folders are disjoint and match their metadata.csv")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--drone-dir", default=config.DRONE_DIR)
    ap.add_argument("--protocol", default="default", choices=["default", "caevl"])
    ap.add_argument("--materialise", action="store_true",
                    help="only replace the images symlinks of devset/tune<N>, test<M> with md5-checked copies")
    a = ap.parse_args(argv)
    if a.materialise:
        materialise(a.processed_dir, a.drone_dir)
        return
    m = build_devset(a.processed_dir, a.drone_dir, protocol=a.protocol)
    print(f"devset -> {os.path.join(a.processed_dir, DEVSET)}")
    print(f"{'band':<10}{'tune':>6}{'test':>6}")
    for lab in BAND_LABELS:
        print(f"{lab:<10}{m['counts']['tune'][lab]:>6}{m['counts']['test'][lab]:>6}")
    print(f"{'total':<10}{m['n_tune']:>6}{m['n_test']:>6}")
    print(f"max prior offset: {m['max_prior_offset_m']:.2f} m")


if __name__ == "__main__":
    main()
