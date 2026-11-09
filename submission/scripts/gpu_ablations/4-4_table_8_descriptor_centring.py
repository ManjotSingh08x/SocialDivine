#!/usr/bin/env python3
"""Does centring the DINOv3 descriptors help the submitted pipeline? (experiment, not part of serve)

Centred cosine: subtract a fixed mean descriptor from each side before L2-normalising, then dot product.
  satellite mean: per tile level, over all tiles in preprocess/tokens.npy (derived from the map -> allowed)
  thermal mean:   over the query previews of the 60 TUNING frames (frozen constant -> allowed);
                  never computed from the evaluated frames (SPEC section 6)

Subcommands (run from the repo root, GPU workstation, one job at a time):
  embed   DATASET OUT.npz        query descriptor, level, candidate tiles and right tile for every frame
  means   TUNE.npz OUT.npz       thermal mean from the tuning frames + satellite means per level
  retrieval EMB.npz MEANS.npz OUT_DIR   ranks of the right tile, uncentred vs centred variants
  fine    DATASET OUT_DIR MEANS.npz     diagnose_stages.py unchanged, with a centring Localiser

Env: SD_MAP, SD_MODELS, SD_PREPROCESS as for the solution (see run_all.sh).
"""
import csv
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root
WORK = os.environ.get("FI_WORK", os.path.join(ROOT, "refdata", "final_ironing"))  # data + results (git-ignored)
sys.path.insert(0, os.path.join(ROOT, "submission", "code"))
sys.path.insert(0, os.path.join(ROOT, "submission", "scripts"))
from sd import geo, settings  # noqa: E402


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def read_rows(dataset):
    meta = os.path.join(dataset, "metadata.csv")
    with open(meta, newline="") as f:
        return list(csv.DictReader(f))


def load_index():
    pre = os.environ["SD_PREPROCESS"]
    tiles = np.load(os.path.join(pre, "tiles.npy"))
    tokens = np.load(os.path.join(pre, "tokens.npy")).astype(np.float32)
    return tiles, tokens


def cmd_embed(dataset, out):
    from sd.models import DinoEncoder
    from sd.query import prepare

    tiles, tokens = load_index()
    levels = sorted(set(float(g) for g in tiles[:, 0]))
    enc = DinoEncoder()
    rec = {k: [] for k in ("filename", "alt", "level", "qt", "near", "tgt")}
    rows = read_rows(dataset)
    for i, r in enumerate(rows):
        meta = {k: v for k, v in r.items() if "gtruth" not in k}
        q = prepare(meta, os.path.join(dataset, "images", r["filename"]))
        ce, cn = q["centre_offset_m"]
        lat_sc, lon_sc = float(r["lat_sc"]), float(r["lon_sc"])
        fc_lat, fc_lon = geo.local_to_latlon(ce, cn, float(r["lat_gtruth"]), float(r["lon_gtruth"]))
        # same maths as Localiser.candidates / diagnose_stages.py
        g = min(levels, key=lambda L: abs(math.log(q["preview_gsd"] / L)))
        sel = np.flatnonzero(np.isclose(tiles[:, 0], g))
        e, n = geo.approx_offsets_m(tiles[sel, 1], tiles[sel, 2], lat_sc, lon_sc)
        radius = settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + settings.TILE_PX * g / 2
        near = sel[e * e + n * n <= radius * radius]
        fe, fn = geo.approx_offsets_m(tiles[near, 1], tiles[near, 2], fc_lat, fc_lon)
        rec["filename"].append(r["filename"]); rec["alt"].append(float(r["alt"])); rec["level"].append(g)
        rec["qt"].append(enc(q["preview"])[0]); rec["near"].append(near); rec["tgt"].append(int(near[np.argmin(np.hypot(fe, fn))]))
        if (i + 1) % 50 == 0:
            print(f"embed {i + 1}/{len(rows)}", flush=True)
    np.savez(out, filename=np.array(rec["filename"]), alt=np.array(rec["alt"]), level=np.array(rec["level"]),
             qt=np.stack(rec["qt"]), tgt=np.array(rec["tgt"]),
             near=np.array(rec["near"], dtype=object), allow_pickle=True)


def cmd_means(tune_npz, out):
    t = np.load(tune_npz, allow_pickle=True)
    tiles, tokens = load_index()
    levels = sorted(set(float(g) for g in tiles[:, 0]))
    sat = np.stack([tokens[np.isclose(tiles[:, 0], g)].mean(0) for g in levels])
    np.savez(out, thermal=t["qt"].mean(0), sat_levels=np.array(levels), sat=sat, sat_global=tokens.mean(0),
             n_tune=len(t["qt"]))
    print(f"thermal mean from {len(t['qt'])} tuning frames; satellite means for {len(levels)} levels")


def ranks(emb, tokens, tiles_level, q_mean=None, sat_mean_of=None):
    """Rank of the right tile among the tiles in the disc (1 = best), per frame."""
    out = []
    for qt, near, tgt, g in zip(emb["qt"], emb["near"], emb["tgt"], emb["level"]):
        q = qt if q_mean is None else unit(qt - q_mean)
        t = tokens[near] if sat_mean_of is None else unit(tokens[near] - sat_mean_of(g))
        s = t @ q
        out.append(int((s > s[list(near).index(tgt)]).sum()) + 1)
    return np.array(out)


def cmd_retrieval(emb_npz, means_npz, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    emb = np.load(emb_npz, allow_pickle=True)
    m = np.load(means_npz)
    tiles, tokens = load_index()
    lv = list(m["sat_levels"])
    per_level = lambda g: m["sat"][lv.index(g)]  # noqa: E731
    variants = {
        "uncentred (deployed)": ranks(emb, tokens, tiles),
        "centred: thermal(tune) + sat per level": ranks(emb, tokens, tiles, m["thermal"], per_level),
        "centred: thermal(tune) + sat global": ranks(emb, tokens, tiles, m["thermal"], lambda g: m["sat_global"]),
        "sat per level only": ranks(emb, tokens, tiles, None, per_level),
        "thermal(tune) only": ranks(emb, tokens, tiles, m["thermal"], None),
    }
    # robustness: thermal mean from the other half of the evaluated frames (2-fold), sat per level
    n = len(emb["qt"]); idx = np.arange(n); r2 = np.zeros(n, int)
    for fit, test in ((idx % 2 == 0, idx % 2 == 1), (idx % 2 == 1, idx % 2 == 0)):
        mu = emb["qt"][fit].mean(0)
        sub = {k: emb[k][test] for k in ("qt", "near", "tgt", "level")}
        r2[test] = ranks(sub, tokens, tiles, mu, per_level)
    variants["centred: thermal(2-fold held-out) + sat per level"] = r2

    ks = (1, 4, 8, 12, 16, 32)
    alt = emb["alt"]
    bands = {"all": alt >= 0, "<150 m": alt < 150, "150-300 m": (alt >= 150) & (alt < 300), ">=300 m": alt >= 300}
    summary = {}
    lines = [f"# Retrieval: right tile among all tiles in the disc ({n} frames)", "",
             "| variant | " + " | ".join(f"R@{k}" for k in ks) + " | median rank | mean rank |",
             "|---|" + "---|" * (len(ks) + 2)]
    for name, r in variants.items():
        summary[name] = {"recall": {k: float((r <= k).mean()) for k in ks}, "median_rank": float(np.median(r)),
                         "mean_rank": float(r.mean()),
                         "recall8_by_band": {b: float((r[s] <= 8).mean()) for b, s in bands.items()}}
        lines.append(f"| {name} | " + " | ".join(f"{100 * (r <= k).mean():.1f}" for k in ks)
                     + f" | {np.median(r):g} | {r.mean():.1f} |")
    lines += ["", "R@8 by altitude band:", "", "| variant | " + " | ".join(f"{b} (n={int(s.sum())})" for b, s in bands.items()) + " |",
              "|---|" + "---|" * len(bands)]
    for name, v in summary.items():
        lines.append(f"| {name} | " + " | ".join(f"{100 * x:.1f}" for x in v["recall8_by_band"].values()) + " |")
    base, cen = variants["uncentred (deployed)"], variants["centred: thermal(tune) + sat per level"]
    lines += ["", f"Paired, uncentred vs centred (tune means, sat per level): frames where the right tile enters the "
              f"top 8: {int(((cen <= 8) & (base > 8)).sum())}, leaves it: {int(((cen > 8) & (base <= 8)).sum())}"]
    with open(os.path.join(out_dir, "retrieval.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out_dir, "retrieval.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(out_dir, "retrieval_frames.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "alt", "level"] + list(variants))
        for i in range(n):
            w.writerow([emb["filename"][i], emb["alt"][i], emb["level"][i]] + [int(v[i]) for v in variants.values()])
    print("\n".join(lines))


def cmd_fine(dataset, out_dir, means_npz):
    import diagnose_stages
    from sd.localise import Localiser

    m = np.load(means_npz)
    lv = [float(x) for x in m["sat_levels"]]
    # the submission centres by itself since the 7 Nov freeze (settings.CENTRE_DESCRIPTORS): switch that off here,
    # or this subclass would centre a second time
    settings.CENTRE_DESCRIPTORS = False

    class CentredLocaliser(Localiser):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            for g, (la, lo, toks) in self.by_level.items():
                self.by_level[g] = (la, lo, unit(toks - m["sat"][lv.index(g)]).astype(np.float32))
            enc = self.encoder

            def centred(x):
                return unit(enc(x) - m["thermal"]).astype(np.float32)
            self.encoder = centred
            print("centring on: thermal mean from tuning frames, satellite mean per level", flush=True)

    diagnose_stages.Localiser = CentredLocaliser
    sys.argv = ["diagnose_stages.py", dataset, out_dir, "--limit", "100000", "--viz", "0"]
    diagnose_stages.main()


def cmd_thermal_json(means_npz, out_json):
    """means.npz -> the submission's frozen thermal mean (submission/code/sd/thermal_mean.json), exact float32."""
    m = np.load(means_npz)
    d = {"what": "mean DINOv3 ViT-L/16 (LVD-1689M) CLS token (L2-normalised, as DinoEncoder returns it) of the query "
                 "previews of the 60 tuning frames; subtracted from every query descriptor before the cosine "
                 "(sd/centring.py)",
         "frames": int(m["n_tune"]), "encoder_dtype": "bf16",
         "computed_on": "RTX 3050 GPU, submission/scripts/gpu_ablations/4-4_table_8_descriptor_centring.py means (7 Nov 2026)",
         "dim": int(m["thermal"].shape[0]), "mean": [float(x) for x in m["thermal"]]}
    with open(out_json, "w") as f:
        json.dump(d, f, indent=0)
    back = np.array(json.load(open(out_json))["mean"], np.float32)
    assert np.array_equal(back, m["thermal"]), "float32 round trip failed"
    print(f"{out_json}: thermal mean of {d['frames']} tuning frames, {d['dim']} values")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"embed": cmd_embed, "means": cmd_means, "retrieval": cmd_retrieval, "fine": cmd_fine,
     "thermal-json": cmd_thermal_json}[cmd](*args)
