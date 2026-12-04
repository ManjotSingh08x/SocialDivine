"""Frame-level replay: the team's CascadeV2Runner.run_on_list (fine_ret_cascade_integration/cascade_v2_engine.py, his
matcher = fine_retrieval_exp FreLG fp16 / 9 layers, his DemSampler, fine_sweep evaluate_pair, cre.vendor.query) vs our
port sd.ttiers.run_on_list (sd DiskLG, Localiser.evaluate_matches, query.prepare), on the SAME candidate lists:

  --lists offline   his offline H_heldout / I_heldout lists (fine_sweep results/<split>/lists/*.npz, 24 per list,
                    SC._select), the frames' metadata from DATASET/metadata.csv
  --lists live      our live coarse stage (Localiser.candidates, k = 20) on DATASET frames

Per (frame, list, tier): answered, stage, candidate index, inliers, estimate, reprojection and his op counters from
both, plus whether they are identical. No wall clock (decisions only). One JSON line per run.

    cd coarse-retrieval-explore
    SD_MAP=... SD_MODELS=... SD_PREPROCESS=... PYTHONPATH=<pip kornia+lightglue>:<kornia_rs>:<scipy>:fine_retrieval_exp:\
fine_match_candidates:fine_sweep:fine-retrieval-ablation:. TORCH_HOME=... \
      python ../submission/scripts/ttiers_replay.py DATASET OUT.jsonl --lists live|offline [--frames F1,F2|--n N]
          [--lists-dir DIR] [--ckpt NAME] [--his-maps sd|cre] [--tiers t8,t9,t10]
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "submission", "code"))
sys.path.insert(0, os.path.join(REPO, "fine_ret_cascade_integration"))

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("out")
ap.add_argument("--lists", choices=("live", "offline"), required=True)
ap.add_argument("--lists-dir", default=None)
ap.add_argument("--frames", default="")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--ckpt", default=None, help="LightGlue checkpoint in models/disklg (default: T_TIER_CKPT)")
ap.add_argument("--his-maps", default="sd", choices=("sd", "cre"))
ap.add_argument("--tiers", default="t8,t9,t10")
args = ap.parse_args()

from sd import settings  # noqa: E402

if args.ckpt:
    settings.T_TIER_CKPT = {k: args.ckpt for k in settings.T_TIER_CKPT}
settings.FINE_SCHEDULE = "t9"          # Localiser loads DiskLG with the tier checkpoint and the T DEM
settings.MATCHER2 = "disk_lg"

import cascade_v2_engine as E  # noqa: E402
import exp  # noqa: E402  (FreLG)
import fine_matchers as FM  # noqa: E402
import fmc_settings as S  # noqa: E402
import geometry as G  # noqa: E402
import pnp_pose as HP  # noqa: E402
from cre.vendor import geo as vgeo  # noqa: E402
from cre.vendor import query as vquery  # noqa: E402

from sd import geo, ttiers  # noqa: E402
from sd.localise import Localiser  # noqa: E402
from sd.query import fnum, prepare  # noqa: E402

man = json.load(open(os.path.join(REPO, "fine_ret_cascade_integration", "frozen", "t8_t9_t10_test320_manifest.json")))
tiers = args.tiers.split(",")
ck = os.path.join(settings.MODELS_DIR, "disklg", settings.T_TIER_CKPT["t9"])

loc = Localiser()
ref = exp.FreLG("disk", "disk", ck, max_kp=2048, adaptive=False, fp16=True, subpixel=False, disk_weights="epipolar")
his_m = type("M", (), {})()
his_m.inner = ref
his_dem = HP.DemSampler(settings.PNP_DEM, bbox=None)
his_maps = loc.maps
if args.his_maps == "cre":
    from cre import config as cconf
    from cre.vendor.mapsrc import MapSet as CMapSet
    with open(os.path.join(cconf.PROCESSED_DIR, "map_index.json")) as f:
        his_maps = CMapSet.from_index(json.load(f), settings.MAP_DIR, cconf.PROCESSED_DIR)
his = E.CascadeV2Runner(his_m, his_maps, his_dem, {"FM": FM, "vquery": vquery}, G, S)
env = {"matcher": loc.matcher2, "maps": loc.maps, "dem": loc.tdem, "evaluate": loc.evaluate_matches}

rows = {r["filename"]: r for r in csv.DictReader(open(os.path.join(args.dataset, "metadata.csv")))}


def offline_lists():
    import score as SC  # fine_sweep/score.py
    d = args.lists_dir
    out = []
    for fn in sorted(os.listdir(d)):
        fid = fn[:-4]
        m = rows.get(fid + ".png")
        if m is None:
            continue
        z = np.load(os.path.join(d, fn), allow_pickle=True)
        L = {"pos": z["pos"], "idx": {c: z[f"idx_{c}"] for c in ("H_heldout", "I_heldout")}}
        # the lists' prior is not this metadata's lat_sc (the devset re-drew priors): rebuild it from the list's
        # true footprint-centre offset (fine_sweep/candidates._build_context: centre = GT + query centre offset,
        # (true_e, true_n) = approx_offsets_m(centre, prior)), then use it for both runners (prior check, positions)
        q0 = prepare(m, os.path.join(args.dataset, "images", fid + ".png"))
        ce, cn = q0["centre_offset_m"]
        clat, clon = vgeo.local_to_latlon(ce, cn, fnum(m, "lat_gtruth"), fnum(m, "lon_gtruth"))
        lat_sc, lon_sc = float(clat), float(clon)
        for _ in range(20):
            te, tn = vgeo.approx_offsets_m(float(clat), float(clon), lat_sc, lon_sc)
            dla, dlo = vgeo.local_to_latlon(float(te) - float(z["true_e"]), float(tn) - float(z["true_n"]), lat_sc, lon_sc)
            lat_sc, lon_sc = float(dla), float(dlo)
        te, tn = vgeo.approx_offsets_m(float(clat), float(clon), lat_sc, lon_sc)
        off = math.hypot(float(te) - float(z["true_e"]), float(tn) - float(z["true_n"]))
        m = dict(m, lat_sc=repr(lat_sc), lon_sc=repr(lon_sc))
        lists = []
        for c in ("H_heldout", "I_heldout"):
            s24 = SC._select(L, c, 24)
            las, los = vgeo.local_to_latlon(L["pos"][s24, 0], L["pos"][s24, 1], lat_sc, lon_sc)
            lists.append((c, [(float(a), float(b)) for a, b in zip(las, los)]))
        out.append((m, float(z["tile_m"]) / 256.0, lists, round(off, 3)))
    return out


def live_lists(names):
    out = []
    for fnm in names:
        m = rows[fnm]
        q = prepare(m, os.path.join(args.dataset, "images", fnm))
        g, cands = loc.candidates(q, fnum(m, "lat_sc"), fnum(m, "lon_sc"), {}, 20)
        out.append((m, g, [("live", [(c[0], c[1]) for c in cands])], None))
    return out


if args.lists == "offline":
    work = offline_lists()
else:
    names = [f for f in args.frames.split(",") if f] or list(rows)
    if args.n:
        names = names[:args.n]
    work = live_lists(names)

done = set()
if os.path.exists(args.out):
    done = {(j["frame"], j["list"], j["tier"]) for j in map(json.loads, open(args.out))}
fo = open(args.out, "a")


def pick(o):
    return {k: (None if isinstance(o[k], float) and math.isnan(o[k]) else o[k])
            for k in ("answered", "stage", "cand_idx", "inliers", "est_lat", "est_lon", "reproj_px", "ops")}


n_same = n_all = 0
for m, g, lists, off in work:
    fnm = m["filename"]
    path = os.path.join(args.dataset, "images", fnm)
    q = prepare(m, path)
    lat_sc, lon_sc = fnum(m, "lat_sc"), fnum(m, "lon_sc")
    ctx = {"meta": m, "tile_m": 256.0 * g, "lat_sc": lat_sc, "lon_sc": lon_sc, "image_path": path}
    for lid, cands in lists:
        for t in tiers:
            if (fnm, lid, t) in done:
                continue
            t1 = time.time()
            a = his.run_on_list(ctx, cands, E.CascadeV2Config(**man["frozen_configs"][t.upper()]), {})
            t2 = time.time()
            trace = []
            b = ttiers.run_on_list(env, q, m, g, lat_sc, lon_sc, cands, ttiers.tier_cfg(settings.T_TIERS[t]), {},
                                   trace=trace)
            t3 = time.time()
            A, B = pick(a), pick(b)
            same = A == B
            n_same += same
            n_all += 1
            rec = {"frame": fnm, "list": lid, "tier": t, "alt": float(m["alt"]), "n_cands": len(cands), "same": same,
                   "his": A, "ours": B, "his_s": round(t2 - t1, 2), "ours_s": round(t3 - t2, 2), "list_offset_m": off,
                   "n_matches": sum(1 for x in trace if x[0] == "match")}
            if not same:
                rec["diff"] = [k for k in A if A[k] != B[k]]
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            print(f"{fnm[:10]} {lid:9s} {t:3s} same={same} his {A['stage']}/{A['cand_idx']}/{A['inliers']} "
                  f"ours {B['stage']}/{B['cand_idx']}/{B['inliers']} ({t2 - t1:.1f}/{t3 - t2:.1f} s)", flush=True)
print(f"IDENTICAL {n_same}/{n_all}")
