"""Query cache (processed_dir/queries/<aspect>/<frame_id>.npz) and the dev-set frame loader (CONTRACTS.md section 3)."""
from __future__ import annotations

import csv
import json
import os
import re
import tempfile
import zipfile
from typing import Dict, List

import numpy as np

from .types import Frame, Query, TokenBundle

_LAYER_RE = re.compile(r"^cls_L(\d+)$")
_QUERY_FIELDS = ("preview", "preview_valid", "preview_gsd", "level", "centre_offset_m",
                 "lat_sc", "lon_sc", "grid", "patch_valid")


def _query_path(processed_dir: str, aspect: str, frame_id: str) -> str:
    return os.path.join(processed_dir, "queries", aspect, frame_id + ".npz")


def cache_dir_name(aspect: str, level_policy: str = "nearest") -> str:
    """Query-cache folder: <aspect> for the nearest level rule; <aspect>@<policy> when the preview itself depends on
    the level (native aspect under another level rule)."""
    return aspect if level_policy == "nearest" else f"{aspect}@{level_policy}"


def has_complete_query(processed_dir: str, cache_name: str, frame_id: str, layers) -> bool:
    """Check the NPZ directory and expected members without reading all token arrays."""
    path = _query_path(processed_dir, cache_name, frame_id)
    fields = (*_QUERY_FIELDS, *(f"{kind}_L{layer}" for layer in layers for kind in ("cls", "patches")))
    try:
        with zipfile.ZipFile(path) as archive:
            return all(archive.getinfo(field + ".npy").file_size > 0 for field in fields)
    except (FileNotFoundError, zipfile.BadZipFile, KeyError):
        return False


def save_query(processed_dir: str, query: Query, bundle: TokenBundle, cache_name: str = None) -> str:
    """Write one query cache file (uncompressed npz). Layer features are stored as float16.
    cache_name: folder under queries/ (default query.aspect, see cache_dir_name)."""
    path = _query_path(processed_dir, cache_name or query.aspect, query.frame_id)
    arrays = {
        "preview": np.asarray(query.preview, dtype=np.uint8),
        "preview_valid": np.asarray(query.preview_valid, dtype=bool),
        "preview_gsd": np.float64(query.preview_gsd),
        "level": np.float64(query.level),
        "centre_offset_m": np.asarray(query.centre_offset_m, dtype=np.float64).reshape(2),
        "lat_sc": np.float64(query.lat_sc),
        "lon_sc": np.float64(query.lon_sc),
        "grid": np.asarray(bundle.grid, dtype=np.int64).reshape(2),
        "patch_valid": np.asarray(bundle.patch_valid, dtype=bool),
    }
    layers = sorted(bundle.cls.keys())
    if sorted(bundle.patches.keys()) != layers:
        raise ValueError("TokenBundle cls and patches must have the same layers")
    for layer in layers:
        arrays[f"cls_L{layer}"] = np.asarray(bundle.cls[layer]).astype(np.float16)
        arrays[f"patches_L{layer}"] = np.asarray(bundle.patches[layer]).astype(np.float16)
    save_npz_atomic(path, **arrays)
    return path


def save_npz_atomic(path, *, compressed=False, **arrays) -> None:
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    f = tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False)
    try:
        with f:
            save = np.savez_compressed if compressed else np.savez
            save(f, **arrays)
        os.replace(f.name, path)
    finally:
        if os.path.exists(f.name):
            os.unlink(f.name)


def load_query(processed_dir: str, aspect: str, frame_id: str, cache_name: str = None):
    """-> (Query, TokenBundle) with float32 feature arrays. cache_name: folder under queries/ (default aspect)."""
    path = _query_path(processed_dir, cache_name or aspect, frame_id)
    with np.load(path) as z:
        query = Query(
            frame_id=frame_id,
            aspect=aspect,
            preview=np.asarray(z["preview"], dtype=np.uint8),
            preview_valid=np.asarray(z["preview_valid"], dtype=bool),
            preview_gsd=float(z["preview_gsd"]),
            level=float(z["level"]),
            centre_offset_m=(float(z["centre_offset_m"][0]), float(z["centre_offset_m"][1])),
            lat_sc=float(z["lat_sc"]),
            lon_sc=float(z["lon_sc"]),
        )
        layers = sorted(int(m.group(1)) for m in (_LAYER_RE.match(k) for k in z.files) if m)
        cls = {l: np.asarray(z[f"cls_L{l}"], dtype=np.float32) for l in layers}
        patches = {l: np.asarray(z[f"patches_L{l}"], dtype=np.float32) for l in layers}
        grid = z["grid"]
        bundle = TokenBundle(
            grid=(int(grid[0]), int(grid[1])),
            cls=cls,
            patches=patches,
            patch_valid=np.asarray(z["patch_valid"], dtype=bool),
        )
    return query, bundle


def _read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _split_dirs(devset: str) -> Dict[str, str]:
    """{"tune": "tune<N>", "test": "test<M>"} from devset/manifest.json (folder names carry the split sizes)."""
    man = os.path.join(devset, "manifest.json")
    if os.path.exists(man):
        with open(man) as f:
            m = json.load(f)
        return {"tune": f"tune{m['n_tune']}", "test": f"test{m['n_test']}"}
    out = {}
    for split in ("tune", "test"):  # no manifest (synthetic test data): the single <split><N> folder
        subs = [d for d in os.listdir(devset) if re.fullmatch(split + r"\d+", d)]
        if len(subs) != 1:
            raise FileNotFoundError(f"{devset}: expected one {split}<N> folder, found {subs}")
        out[split] = subs[0]
    return out


def load_frames(processed_dir: str) -> List[Frame]:
    """devset/frames.csv joined with the metadata.csv of its split (tune<N> / test<M>, sizes from manifest.json), sorted by frame_id.
    Columns containing 'gtruth' are dropped from meta."""
    devset = os.path.join(processed_dir, "devset")
    rows = _read_csv(os.path.join(devset, "frames.csv"))
    meta_by_split: Dict[str, Dict[str, Dict[str, str]]] = {}
    frames: List[Frame] = []
    for r in rows:
        split = r["split"]
        sub = _split_dirs(devset)[split]
        if sub not in meta_by_split:
            meta_rows = _read_csv(os.path.join(devset, sub, "metadata.csv"))
            meta_by_split[sub] = {m["filename"]: m for m in meta_rows}
        m = meta_by_split[sub].get(r["filename"])
        if m is None:
            raise KeyError(f"{r['filename']} not in {sub}/metadata.csv")
        meta = {k: v for k, v in m.items() if k is not None and "gtruth" not in k}
        frames.append(Frame(
            frame_id=r["frame_id"],
            filename=r["filename"],
            image_path=os.path.join(devset, sub, "images", r["filename"]),
            split=split,
            band=r["band"],
            alt=float(r["alt"]),
            lat_sc=float(r["lat_sc"]),
            lon_sc=float(r["lon_sc"]),
            lat_gt=float(r["lat_gt"]),
            lon_gt=float(r["lon_gt"]),
            centre_off_e=float(r["centre_off_e"]),
            centre_off_n=float(r["centre_off_n"]),
            debug=float(r["debug"]) != 0.0,
            meta=meta,
        ))
    frames.sort(key=lambda f: f.frame_id)
    return frames
