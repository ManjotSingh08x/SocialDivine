"""Encode every tile and every cached query preview with an external encoder (cre/ext/encoders.py).

usage: build_external_store.py --encoder sccloc|caevl|caevl_vlad [--name NAME] [--weights CKPT]
                               [--vlad-dir DIR] [--aspects squash,native@cover] [--batch 64]
                               [--processed-dir DIR] [--device cuda] [--queries-only]

Writes processed_data/stores/ext_<name>/ (rows aligned with tiles.npy, resumable) and
processed_data/ext_queries/<name>/<aspect>.npz (frame_ids, desc) from queries/<aspect>/<frame_id>.npz previews.
An aspect is a query-cache folder name (squash, pad, native, native@cover). Query previews are encoded with their
preview_valid mask and query=True (CAEVL: query Canny settings); tiles with query=False.
Evaluate with a config whose scorer is {"type": "ext", "name": "<name>"}.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

CRE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CRE_ROOT not in sys.path:
    sys.path.insert(0, CRE_ROOT)

from cre import config  # noqa: E402
from cre.ext import ext_query_path  # noqa: E402
from cre.ext.encoders import ENCODERS  # noqa: E402
from cre.index import FeatureStore  # noqa: E402


def build_tiles(net, processed_dir: str, name: str, meta: dict, batch: int) -> None:
    tiles_u8 = np.load(os.path.join(processed_dir, "tiles_u8.npy"), mmap_mode="r")
    with open(os.path.join(processed_dir, "map_index.json")) as f:
        mi = json.load(f)
    store = f"ext_{name}"
    man_path = os.path.join(processed_dir, "stores", store, "manifest.json")
    if os.path.exists(man_path) and json.load(open(man_path)).get("complete"):
        print(f"{store}: complete, skipped")
        return
    n = tiles_u8.shape[0]
    probe = net.encode_u8(np.asarray(tiles_u8[:2]), query=False)
    manifest = dict(meta, name=store, kind="ext", layer=None, dim=int(probe.shape[1]), grid=None, pca=None,
                    pool=None, vlad=None, l2=True, tiles_sha1=mi.get("tiles_sha1"), priors_sha1=mi.get("priors_sha1"))
    w = FeatureStore.create(processed_dir, store, (n, probe.shape[1]), manifest)
    t0, start = time.time(), w.rows_done
    for s in range(start, n, batch):
        w.write(s, net.encode_u8(np.asarray(tiles_u8[s:s + batch]), query=False))
        if (s // batch) % 50 == 0:
            done = s + batch - start
            print(f"  tiles {min(s + batch, n)}/{n}  {done / max(time.time() - t0, 1e-9):.0f}/s", flush=True)
    w.close()
    print(f"{store}: {n} tiles in {time.time() - t0:.0f} s")


def build_queries(net, processed_dir: str, name: str, aspect: str, batch: int) -> None:
    files = sorted(glob.glob(os.path.join(processed_dir, config.QUERIES_SUBDIR, aspect, "*.npz")))
    if not files:
        raise FileNotFoundError(f"no cached queries for aspect {aspect!r}: run build_query_features.py first")
    ids, desc = [], []
    for s in range(0, len(files), batch):
        chunk = files[s:s + batch]
        zs = [np.load(p) for p in chunk]
        previews = [z["preview"] for z in zs]
        valids = [z["preview_valid"].astype(bool) for z in zs]
        shapes = {pv.shape for pv in previews}
        if len(shapes) == 1:
            desc.append(net.encode_u8(np.stack(previews), valid=np.stack(valids), query=True))
        else:  # pad / native previews differ in size: one at a time
            desc.append(np.concatenate([net.encode_u8(pv[None], valid=v[None], query=True)
                                        for pv, v in zip(previews, valids)]))
        ids += [os.path.splitext(os.path.basename(p))[0] for p in chunk]
    out = ext_query_path(processed_dir, name, aspect)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, frame_ids=np.array(ids), desc=np.concatenate(desc).astype(np.float16))
    print(f"{out}: {len(ids)} queries")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", required=True, choices=sorted(ENCODERS))
    ap.add_argument("--name", default=None, help="store / query-file name (default: the encoder name)")
    ap.add_argument("--weights", default=None, help="fine-tuned state dict / CAEVL checkpoint")
    ap.add_argument("--vlad-dir", default=None, help="caevl_vlad: scripts/fit_caevl_vlad.py output folder")
    ap.add_argument("--queries-only", action="store_true", help="skip the tile store")
    ap.add_argument("--aspects", default="squash")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    name = a.name or a.encoder
    net = ENCODERS[a.encoder](weights=a.weights, device=a.device, vlad_dir=a.vlad_dir)
    meta = {"encoder": a.encoder, "weights": a.weights, "vlad_dir": a.vlad_dir}
    for aspect in a.aspects.split(","):
        build_queries(net, a.processed_dir, name, aspect, a.batch)
    if not a.queries_only:
        build_tiles(net, a.processed_dir, name, meta, a.batch)


if __name__ == "__main__":
    main()
