"""External (non-DINOv3-token) global descriptors: encoders, query descriptor files."""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

EXT_QUERIES_SUBDIR = "ext_queries"


def ext_query_path(processed_dir: str, name: str, aspect: str) -> str:
    return os.path.join(processed_dir, EXT_QUERIES_SUBDIR, name, aspect + ".npz")


@lru_cache(maxsize=32)
def _load(path: str, mtime: float):
    z = np.load(path)
    return {str(k): v for k, v in zip(z["frame_ids"], z["desc"].astype(np.float32))}


def load_ext_query(processed_dir: str, name: str, aspect: str, frame_id: str) -> np.ndarray:
    """(d,) float32 descriptor of one query preview, written by scripts/build_external_store.py."""
    path = ext_query_path(processed_dir, name, aspect)
    table = _load(path, os.path.getmtime(path))
    if frame_id not in table:
        raise KeyError(f"{frame_id} missing from {path}")
    return table[frame_id]
