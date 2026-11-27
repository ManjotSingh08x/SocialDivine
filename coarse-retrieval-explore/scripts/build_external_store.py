"""Encode every tile and every cached query preview with an external encoder (cre/ext/encoders.py).

usage: build_external_store.py --encoder ENCODER [--name NAME] [--weights CKPT] [--aspects squash,pad]
                               [--batch 64] [--processed-dir DIR] [--device cuda]

Writes processed_data/stores/ext_<name>/ (rows aligned with tiles.npy, resumable) and
processed_data/ext_queries/<name>/<aspect>.npz (frame_ids, desc).
CAEVL prepares previews directly from the dev set.
Evaluate with a config whose scorer is {"type": "ext", "name": "<name>"}.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

CRE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CRE_ROOT not in sys.path:
    sys.path.insert(0, CRE_ROOT)

from cre import config  # noqa: E402
from cre.ext import ext_query_path  # noqa: E402
from cre.ext.encoders import ENCODERS  # noqa: E402
from cre.index import FeatureStore, TileIndex  # noqa: E402
from cre.levels import make_policy  # noqa: E402
from cre.qcache import load_frames, save_npz_atomic  # noqa: E402
from cre.querying import make_query, prepare_frame  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_weights(path: str, processed_dir: str) -> tuple[str, str]:
    """Verify bundled weights and reassemble split checkpoints into the processed cache."""
    source = Path(path)
    manifest = source.parent / "MANIFEST.json"
    expected = None
    if manifest.is_file():
        expected = json.loads(manifest.read_text(encoding="utf-8")).get("sha256", {}).get(source.name)
    if source.is_file():
        actual = sha256(source)
        if expected and actual != expected:
            raise ValueError(f"{source}: SHA-256 differs from {manifest}")
        return str(source), actual

    parts = sorted(source.parent.glob(source.name + ".part_*"))
    if not parts or not expected:
        raise FileNotFoundError(f"checkpoint {source} or split parts plus {manifest.name} missing")
    cache = Path(processed_dir) / "checkpoints" / expected
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / source.name
    if target.is_file() and sha256(target) == expected:
        return str(target), expected
    digest = hashlib.sha256()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as out:
            temporary = Path(out.name)
            for part in parts:
                with part.open("rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        out.write(chunk)
                        digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"{source}: reassembled SHA-256 differs from {manifest}")
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return str(target), expected


def build_tiles(net, processed_dir: str, name: str, meta: dict, batch: int, with_valid: bool = False) -> None:
    tile_path = os.path.join(processed_dir, "tiles_u8.npy")
    tiles_u8 = np.load(tile_path, mmap_mode="r")
    if tiles_u8.ndim != 3 or tiles_u8.dtype != np.uint8 or not tiles_u8.flags.c_contiguous:
        raise ValueError(f"{tile_path}: expected a C-order uint8 array of shape (tiles, height, width)")
    n, *tile_shape = tiles_u8.shape
    tile_offset = tiles_u8.offset
    del tiles_u8
    tile_bytes = int(np.prod(tile_shape))
    with open(os.path.join(processed_dir, "map_index.json")) as f:
        mi = json.load(f)
    store = f"ext_{name}"
    man_path = os.path.join(processed_dir, "stores", store, "manifest.json")
    if os.path.exists(man_path):
        with open(man_path) as f:
            old = json.load(f)
        for key in ("encoder", "weights_sha256", "backbone_dir", "tiles_sha1", "priors_sha1"):
            expected = meta.get(key, mi.get(key))
            if old.get(key) != expected:
                raise ValueError(f"{store}: {key} differs; use a fresh store name or processed directory")
        if old.get("complete"):
            print(f"{store}: complete, skipped")
            return
    if with_valid:
        from cre.vendor.mapsrc import MapSet

        tile_rows = np.load(os.path.join(processed_dir, "tiles.npy"))
        maps = MapSet.from_index(mi, preprocess_dir=processed_dir)

    def encode_tiles(start, stop):
        stop = min(stop, n)
        with open(tile_path, "rb") as f:
            f.seek(tile_offset + start * tile_bytes)
            flat = np.fromfile(f, dtype=np.uint8, count=(stop - start) * tile_bytes)
        if flat.size != (stop - start) * tile_bytes:
            raise OSError(f"{tile_path}: tile data ended early reading rows [{start}, {stop})")
        images = flat.reshape(stop - start, *tile_shape)
        if not with_valid:
            return net.encode_u8(images)
        valid = np.ones(images.shape, dtype=bool)
        for i, (gsd, lat, lon, fraction, _) in enumerate(tile_rows[start:stop]):
            if fraction < 1.0:
                _, valid[i] = maps.render(lat, lon, gsd, images.shape[2], images.shape[1])
                if valid[i].mean() != fraction:
                    raise ValueError(f"tile {start + i}: rerendered validity differs from tiles.npy")
        return net.encode_u8(images, valid)

    print(f"{store}: probing tile encoder", flush=True)
    probe = encode_tiles(0, 2)
    manifest = dict(meta, name=store, kind="ext", layer=None, dim=int(probe.shape[1]), grid=None, pca=None,
                    pool=None, vlad=None, l2=True, tiles_sha1=mi.get("tiles_sha1"), priors_sha1=mi.get("priors_sha1"))
    w = FeatureStore.create(processed_dir, store, (n, probe.shape[1]), manifest)
    t0, start = time.time(), w.rows_done
    print(f"{store}: starting at tile {start}/{n}", flush=True)
    for s in range(start, n, batch):
        w.write(s, encode_tiles(s, s + batch))
        if (s // batch) % 50 == 0:
            done = s + batch - start
            print(f"  tiles {min(s + batch, n)}/{n}  {done / max(time.time() - t0, 1e-9):.0f}/s", flush=True)
    w.close()
    print(f"{store}: {n} tiles in {time.time() - t0:.0f} s")


def build_queries(net, processed_dir: str, name: str, aspect: str, batch: int, with_valid: bool = False) -> None:
    if with_valid:
        frames = load_frames(processed_dir)
        policy = make_policy("nearest", TileIndex(processed_dir).levels)
        desc = []
        for start in range(0, len(frames), batch):
            queries = [make_query(prepare_frame(frame), frame, aspect, policy)
                       for frame in frames[start:start + batch]]
            desc.append(net.encode_u8(np.stack([q.preview for q in queries]),
                                      np.stack([q.preview_valid for q in queries])))
        out = ext_query_path(processed_dir, name, aspect)
        save_npz_atomic(out, frame_ids=np.array([f.frame_id for f in frames]),
                        desc=np.concatenate(desc).astype(np.float16))
        print(f"{out}: {len(frames)} queries")
        return

    files = sorted(glob.glob(os.path.join(processed_dir, config.QUERIES_SUBDIR, aspect, "*.npz")))
    if not files:
        raise FileNotFoundError(f"no cached queries for aspect {aspect!r}: run build_query_features.py first")
    ids, desc = [], []
    for s in range(0, len(files), batch):
        chunk = files[s:s + batch]
        previews = []
        for path in chunk:
            with np.load(path) as query:
                previews.append(query["preview"])
        shapes = {pv.shape for pv in previews}
        if len(shapes) == 1:
            desc.append(net.encode_u8(np.stack(previews), valid=np.stack(valids), query=True))
        else:  # pad / native previews differ in size: one at a time
            desc.append(np.concatenate([net.encode_u8(pv[None], valid=v[None], query=True)
                                        for pv, v in zip(previews, valids)]))
        ids += [os.path.splitext(os.path.basename(p))[0] for p in chunk]
    out = ext_query_path(processed_dir, name, aspect)
    save_npz_atomic(out, frame_ids=np.array(ids), desc=np.concatenate(desc).astype(np.float16))
    print(f"{out}: {len(ids)} queries")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", required=True, choices=sorted(ENCODERS))
    ap.add_argument("--name", default=None, help="store / query-file name (default: the encoder name)")
    ap.add_argument("--weights", default=None, help="local checkpoint (required for MixVPR and CAEVL)")
    ap.add_argument("--aspects", default="squash")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    name = a.name or a.encoder
    with_valid = a.encoder.startswith("caevl_")
    if with_valid and a.aspects != "squash":
        ap.error("the supplied CAEVL encoders require --aspects squash")
    if (with_valid or a.encoder == "mixvpr") and not a.weights:
        ap.error(f"--encoder {a.encoder} requires --weights")
    meta = {"encoder": a.encoder, "weights": a.weights}
    weights = a.weights
    if (with_valid or a.encoder == "mixvpr") and weights:
        weights, meta["weights_sha256"] = resolve_weights(weights, a.processed_dir)
    if a.encoder == "caevl_dinov3":
        meta["backbone_dir"] = os.path.abspath(config.DINO_DIR)
    print(f"{name}: loading {a.encoder} on {a.device}", flush=True)
    net = ENCODERS[a.encoder](weights=weights, device=a.device)
    build_tiles(net, a.processed_dir, name, meta, a.batch, with_valid=with_valid)
    for aspect in a.aspects.split(","):
        print(f"{name}: encoding {aspect} queries", flush=True)
        build_queries(net, a.processed_dir, name, aspect, a.batch, with_valid=with_valid)


if __name__ == "__main__":
    main()
