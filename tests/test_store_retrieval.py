import numpy as np
import pytest

from geoloc.geometry import MapGrid
from geoloc.retrieve import rank_candidates
from geoloc.store import DescriptorStore, META_DTYPE
from geoloc.tiling import Tile, cell_of, iter_tiles


@pytest.fixture
def index(tmp_path):
    rng = np.random.default_rng(27)
    tiles = list(iter_tiles(MapGrid(103, 87, -63, 52, 1, "EPSG:32643"), 0, 14, 7))
    desc = rng.normal(size=(len(tiles), 8))
    contract = {"weights": "stub-v1", "crs": "EPSG:32643", "preprocess": "test-v1"}
    store = DescriptorStore.build(tmp_path / "index", ((tiles[i:i+13], desc[i:i+13]) for i in range(0, len(tiles), 13)),
                                  descriptor_dim=8, cell_size_m=20, contract=contract)
    return store, tiles, desc, contract


def test_shard_ownership_and_radius_queries(index):
    store, tiles, _, _ = index
    counts = {}
    for tile in tiles:
        i, j = cell_of(tile, 20)
        counts[(0, i, j)] = counts.get((0, i, j), 0) + 1
    assert {(s["level"], s["i"], s["j"]): s["count"] for s in store.manifest["shards"]} == counts
    rng = np.random.default_rng(81)
    # Includes negative cells, exact corners, region edges, zero radius and no hits.
    queries = [(0, 0, 0), (-20, 20, 20), (10000, 10000, 2)]
    queries += [(t.centre_E, t.centre_N, 0) for t in tiles[:4]]
    queries += [(rng.uniform(-100, 100), rng.uniform(-100, 100), rng.uniform(0, 100)) for _ in range(80)]
    for east, north, radius in queries:
        desc, meta, stats = store.query_radius(0, east, north, radius)
        expected = {(t.row, t.col) for t in tiles if (t.centre_E-east)**2 + (t.centre_N-north)**2 <= radius**2}
        assert set(zip(meta["row"], meta["col"])) == expected
        assert desc.shape == (len(expected), 8)
        if len(desc):
            assert np.linalg.norm(desc.astype(np.float32), axis=1) == pytest.approx(np.ones(len(desc)), abs=0.001)
        assert stats["rows_loaded"] >= len(meta)
    desc, meta, _ = store.query_radius(5, 0, 0, 100)
    assert desc.shape == (0, 8) and len(meta) == 0


def test_compatibility_and_corruption(index):
    store, _, _, contract = index
    with pytest.raises(ValueError, match="incompatible"):
        DescriptorStore(store.path, {**contract, "weights": "v2"})
    with pytest.raises(FileExistsError):
        DescriptorStore.build(store.path, [], descriptor_dim=8, cell_size_m=20, contract=contract)
    first = next(store.path.glob("desc_*.f16"))
    with first.open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError, match="corrupt"):
        store.query_radius(0, 0, 0, 1000)


def test_invalid_build_is_not_published(tmp_path):
    dest = tmp_path / "broken"
    tile = Tile(0, 0, 0, 0, 0, 1)
    with pytest.raises(ValueError, match="zero"):
        DescriptorStore.build(dest, [([tile], np.zeros((1, 8)))], descriptor_dim=8, cell_size_m=20, contract={})
    assert not dest.exists()


def test_cosine_roundtrip_and_ties(index):
    store, tiles, desc, _ = index
    loaded, meta, _ = store.query_radius(0, 0, 0, 1000)
    selected = rank_candidates(loaded, meta, desc[8], top_k=1, nms_radius_m=0, stride_m=7, refinement_margin_m=0)
    row = meta[selected[0][0]]
    assert (row["row"], row["col"]) == (tiles[8].row, tiles[8].col)
    assert selected[0][1] == pytest.approx(1, abs=1e-6)
    # Equal scores sort by tile ID rather than incoming shard order.
    order = np.arange(len(meta))[::-1]
    selected = rank_candidates(np.ones_like(loaded), meta[order], np.ones(8), top_k=1,
                               nms_radius_m=0, stride_m=7, refinement_margin_m=0)
    assert (meta[order][selected[0][0]]["row"], meta[order][selected[0][0]]["col"]) == (0, 0)


def test_nms_does_not_drop_uncovered_domain():
    meta = np.array([(0, 0, i, x, 0, 1) for i, x in enumerate([0, 168, 240, 600])], dtype=META_DTYPE)
    desc = np.array([[1, 0], [0.99, 0.01], [0.98, 0.02], [0.9, 0.1]])
    def search(margin):
        return [i for i, _ in rank_candidates(desc, meta, [1, 0], top_k=4, nms_radius_m=252,
                                             stride_m=168, refinement_margin_m=margin)]
    assert search(168) == [0, 1, 3]  # 168-away candidate cannot be covered by first window.
    assert search(336) == [0, 3]  # Both nearby domains fit with the corrected margin.

