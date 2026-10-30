"""Plain per-level/per-cell shards, with artifact compatibility checks."""

import hashlib
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np

from .geometry import circle_intersects_cell
from .tiling import cell_of


META_DTYPE = np.dtype([
    ("level", "<i4"), ("row", "<i8"), ("col", "<i8"),
    ("centre_E", "<f8"), ("centre_N", "<f8"), ("valid_fraction", "<f4"),
])


def fingerprint(contract: dict) -> str:
    return hashlib.sha256(json.dumps(contract, sort_keys=True, allow_nan=False).encode()).hexdigest()


class DescriptorStore:
    @classmethod
    def build(cls, path, batches, *, descriptor_dim, cell_size_m, contract):
        """Consume (tiles, descriptors) batches; never overwrite an existing index.

        Bounded encoder batches avoid holding a full-region descriptor matrix.
        Publish by directory rename only after every shard and manifest is written.
        """
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        if descriptor_dim <= 0 or not math.isfinite(cell_size_m) or cell_size_m <= 0:
            raise ValueError("invalid descriptor dimension or cell size")
        contract_hash = fingerprint(contract)
        path.parent.mkdir(parents=True, exist_ok=True)
        counts = {}
        with tempfile.TemporaryDirectory(prefix=".index-build-", dir=path.parent) as temp:
            staging = Path(temp) / "index"
            staging.mkdir()
            for tiles, descriptors in batches:
                tiles = list(tiles)
                desc = np.asarray(descriptors, dtype=np.float32)
                if desc.shape != (len(tiles), descriptor_dim) or not np.isfinite(desc).all():
                    raise ValueError("descriptor batch shape or values invalid")
                norms = np.linalg.norm(desc, axis=1, keepdims=True)
                if (norms <= 0).any():
                    raise ValueError("zero descriptors are not searchable")
                desc = (desc / norms).astype("<f2")
                groups = {}
                for index, tile in enumerate(tiles):
                    if not all(math.isfinite(x) for x in (tile.centre_E, tile.centre_N, tile.valid_fraction)) or not 0 <= tile.valid_fraction <= 1:
                        raise ValueError("invalid tile geometry or validity")
                    if min(tile.level, tile.row, tile.col) < 0:
                        raise ValueError("tile identifiers must be nonnegative")
                    i, j = cell_of(tile, cell_size_m)
                    key = (tile.level, i, j)
                    groups.setdefault(key, []).append(index)
                for key, indices in groups.items():
                    stem = f"L{key[0]}_{key[1]}_{key[2]}"
                    meta = np.array([tuple(getattr(tiles[i], name) for name in META_DTYPE.names) for i in indices], dtype=META_DTYPE)
                    with (staging / f"desc_{stem}.f16").open("ab") as stream:
                        stream.write(desc[indices].tobytes())
                    with (staging / f"meta_{stem}.bin").open("ab") as stream:
                        stream.write(meta.tobytes())
                    counts[key] = counts.get(key, 0) + len(indices)
            manifest = {
                "schema_version": 1, "descriptor_dim": descriptor_dim,
                "cell_size_m": cell_size_m, "contract": contract, "fingerprint": contract_hash,
                "shards": [{"level": k[0], "i": k[1], "j": k[2], "count": n} for k, n in sorted(counts.items())],
            }
            (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
            staging.rename(path)
        return cls(path, contract)

    def __init__(self, path, expected_contract):
        self.path = Path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest["schema_version"] != 1:
            raise ValueError("unsupported index schema")
        expected = fingerprint(expected_contract)
        if expected != self.manifest["fingerprint"] or expected != fingerprint(self.manifest["contract"]):
            raise ValueError("index incompatible with expected encoder/map/preprocessing contract")
        self.dim = self.manifest["descriptor_dim"]

    def query_radius(self, level, east_m, north_m, radius_m):
        """Load intersecting cells, then filter tile centres by exact metric distance."""
        if not all(math.isfinite(x) for x in (east_m, north_m, radius_m)) or radius_m < 0:
            raise ValueError("finite coordinates and nonnegative radius required")
        started = time.perf_counter()
        descriptors, records = [], []
        cells_loaded = rows_loaded = 0
        for shard in self.manifest["shards"]:
            if shard["level"] != level or not circle_intersects_cell(
                east_m, north_m, radius_m, shard["i"], shard["j"], self.manifest["cell_size_m"]
            ):
                continue
            stem = f"L{level}_{shard['i']}_{shard['j']}"
            count = shard["count"]
            dp, mp = self.path / f"desc_{stem}.f16", self.path / f"meta_{stem}.bin"
            if dp.stat().st_size != count * self.dim * 2 or mp.stat().st_size != count * META_DTYPE.itemsize:
                raise ValueError(f"corrupt shard: {stem}")
            desc = np.memmap(dp, dtype="<f2", mode="r", shape=(count, self.dim))
            meta = np.memmap(mp, dtype=META_DTYPE, mode="r", shape=(count,))
            keep = (meta["centre_E"] - east_m)**2 + (meta["centre_N"] - north_m)**2 <= radius_m**2
            descriptors.append(np.asarray(desc[keep]))
            records.append(np.asarray(meta[keep]))
            cells_loaded += 1
            rows_loaded += count
        return (
            np.concatenate(descriptors) if descriptors else np.empty((0, self.dim), dtype=np.float16),
            np.concatenate(records) if records else np.empty(0, dtype=META_DTYPE),
            {"cells_loaded": cells_loaded, "rows_loaded": rows_loaded, "elapsed_s": time.perf_counter() - started},
        )

