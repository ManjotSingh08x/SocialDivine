"""Tile table, search discs and feature stores (CONTRACTS.md sections 2 and 3)."""
from __future__ import annotations

import datetime
import hashlib
import json
import os
from typing import Optional

import numpy as np


def sha1_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def _read_json(path: str):
    with open(path) as f:
        return json.load(f)


class TileIndex:
    """Tile table tiles.npy (N, 5): [level_gsd, lat, lon, valid_frac, scene]."""

    def __init__(self, processed_dir: str):
        self.processed_dir = processed_dir
        self.tiles = np.load(os.path.join(processed_dir, "tiles.npy"))
        self.lat = self.tiles[:, 1]
        self.lon = self.tiles[:, 2]
        self.level = self.tiles[:, 0]
        self.levels = [float(v) for v in np.unique(self.level)]
        map_index_path = os.path.join(processed_dir, "map_index.json")
        self.map_index = _read_json(map_index_path) if os.path.exists(map_index_path) else {}
        self.tiles_sha1: Optional[str] = self.map_index.get("tiles_sha1")
        self.priors_sha1: Optional[str] = self.map_index.get("priors_sha1")

    def level_rows(self, g: float) -> np.ndarray:
        """int64 rows of tiles at level g, in table order."""
        return np.flatnonzero(np.isclose(self.level, g)).astype(np.int64)

    def disc(self, g: float, lat0: float, lon0: float, radius_m: float):
        """-> (rows int64 table order, east m, north m) of level-g tiles with e^2+n^2 <= r^2, offsets from
        (lat0, lon0) by vendor.geo.approx_offsets_m (exactly as localise.py candidates())."""
        from .vendor.geo import approx_offsets_m

        sel = self.level_rows(g)
        e, n = approx_offsets_m(self.lat[sel], self.lon[sel], lat0, lon0)
        e = np.asarray(e)
        n = np.asarray(n)
        near = np.flatnonzero(e * e + n * n <= radius_m * radius_m)
        return sel[near].astype(np.int64), e[near], n[near]


class FeatureStore:
    """Read-only view of processed_dir/stores/<name>/data.npy (memory-mapped) and its manifest."""

    def __init__(self, processed_dir: str, name: str):
        self.name = name
        self.dir = os.path.join(processed_dir, "stores", name)
        self.manifest = _read_json(os.path.join(self.dir, "manifest.json"))
        self.data = np.load(os.path.join(self.dir, "data.npy"), mmap_mode="r")
        self.shape = tuple(self.data.shape)

    def rows(self, idx: np.ndarray) -> np.ndarray:
        """float32 copy of data[idx], returned in the order of idx. I/O is done on sorted unique rows."""
        idx = np.asarray(idx, dtype=np.int64).reshape(-1)
        out_shape = (idx.size,) + self.shape[1:]
        if idx.size == 0:
            return np.zeros(out_shape, dtype=np.float32)
        uniq, inv = np.unique(idx, return_inverse=True)
        block = np.asarray(self.data[uniq], dtype=np.float32)
        return block[inv.reshape(-1)]

    def check(self, tiles_sha1: str, priors_sha1: str) -> None:
        if not self.manifest.get("complete", False):
            raise ValueError(f"store {self.name} is incomplete (complete=false)")
        if self.manifest.get("tiles_sha1") != tiles_sha1:
            raise ValueError(f"store {self.name}: tiles_sha1 mismatch")
        if self.manifest.get("priors_sha1") != priors_sha1:
            raise ValueError(f"store {self.name}: priors_sha1 mismatch")

    @staticmethod
    def create(processed_dir: str, name: str, shape, manifest: dict) -> "StoreWriter":
        """Create (or resume) a float16 store. A resumed store must have the same shape and hashes."""
        shape = tuple(int(s) for s in shape)
        d = os.path.join(processed_dir, "stores", name)
        os.makedirs(d, exist_ok=True)
        data_path = os.path.join(d, "data.npy")
        man_path = os.path.join(d, "manifest.json")
        prog_path = os.path.join(d, "progress.json")

        if os.path.exists(man_path) and os.path.exists(data_path):
            old = _read_json(man_path)
            if old.get("complete", False):
                raise FileExistsError(f"store {name} is already complete")
            for key in ("tiles_sha1", "priors_sha1"):
                if key in manifest and old.get(key) != manifest[key]:
                    raise ValueError(f"store {name}: cannot resume, {key} differs")
            if tuple(old.get("shape", shape)) != shape:
                raise ValueError(f"store {name}: cannot resume, shape differs")
            data = np.lib.format.open_memmap(data_path, mode="r+")
            if data.shape != shape or data.dtype != np.float16:
                raise ValueError(f"store {name}: existing data.npy has shape {data.shape} dtype {data.dtype}")
            rows_done = int(_read_json(prog_path)["rows_done"]) if os.path.exists(prog_path) else 0
            rows_done = min(rows_done, shape[0])
            return StoreWriter(d, data, dict(old), rows_done)

        data = np.lib.format.open_memmap(data_path, mode="w+", dtype=np.float16, shape=shape)
        m = dict(manifest)
        m["dtype"] = "float16"
        m["rows"] = int(shape[0])
        m["shape"] = list(shape)
        m["complete"] = False
        m.setdefault("created", datetime.datetime.now().isoformat(timespec="seconds"))
        _write_json(man_path, m)
        _write_json(prog_path, {"rows_done": 0})
        return StoreWriter(d, data, m, 0)


class StoreWriter:
    def __init__(self, store_dir: str, data: np.memmap, manifest: dict, rows_done: int):
        self.dir = store_dir
        self.path = data.filename
        self.offset = data.offset
        self.manifest = manifest
        self.rows_done = int(rows_done)
        self.rows = int(data.shape[0])
        self.row_shape = data.shape[1:]
        self.row_bytes = int(np.prod(self.row_shape)) * data.dtype.itemsize

    def write(self, start: int, block: np.ndarray) -> None:
        """Write rows [start, start+len(block)). Rewrites of already-done rows are allowed; gaps are not."""
        block = np.asarray(block)
        n = block.shape[0]
        start = int(start)
        if start < 0 or start > self.rows_done:
            raise ValueError(f"write at {start} leaves a gap (rows_done={self.rows_done})")
        if start + n > self.rows:
            raise ValueError(f"write [{start}, {start + n}) exceeds {self.rows} rows")
        block = np.broadcast_to(block, (n, *self.row_shape)).astype(np.float16)
        # A write to an unallocated mmap page can raise SIGBUS on a full filesystem.
        # File I/O reports the error before the progress marker advances.
        try:
            with open(self.path, "r+b") as f:
                f.seek(self.offset + start * self.row_bytes)
                f.write(block.tobytes())
                f.flush()
                os.fsync(f.fileno())
        except OSError as exc:
            raise OSError(exc.errno, f"writing feature rows [{start}, {start + n}): {exc.strerror}", self.path) from exc
        self.rows_done = max(self.rows_done, start + n)
        _write_json(os.path.join(self.dir, "progress.json"), {"rows_done": self.rows_done})

    def close(self) -> None:
        if self.rows_done != self.rows:
            raise ValueError(f"close with rows_done={self.rows_done} of {self.rows}")
        self.manifest["complete"] = True
        _write_json(os.path.join(self.dir, "manifest.json"), self.manifest)
        prog = os.path.join(self.dir, "progress.json")
        if os.path.exists(prog):
            os.remove(prog)
