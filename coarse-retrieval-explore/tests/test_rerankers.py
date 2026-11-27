"""Synthetic CPU tests for the patch-token rerankers (chamfer, mnn, grid)."""
from __future__ import annotations

import numpy as np
import pytest

from cre.rerankers import RERANKER_TYPES, ChamferReranker, GridReranker, MnnReranker
from cre.types import RerankOutput

K = 16
TILE = 16
N_TILES = 10
TRUE = 3


def _unit(rng, shape):
    x = rng.standard_normal(shape).astype(np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    tiles = _unit(rng, (N_TILES, TILE, TILE, K))
    return rng, tiles


def _check_output(out, n):
    assert isinstance(out, RerankOutput)
    assert out.scores.shape == (n,)
    assert out.scores.dtype.kind == "f"


def test_registry_has_all_types():
    assert set(RERANKER_TYPES) == {"chamfer", "mnn", "grid"}
    assert RERANKER_TYPES["grid"] is GridReranker


# ---------------------------------------------------------------- grid

def test_grid_recovers_shift_and_offset(data):
    _, tiles = data
    # 10x10 query, oy = ox = 3; shift (dy, dx) = (2, -3) -> top-left at tile (5, 0)
    q = tiles[TRUE][5:15, 0:10].copy()
    valid = np.ones((10, 10), bool)
    out = GridReranker().rerank(q, valid, tiles, cell_m=10.0, debug=True)
    _check_output(out, N_TILES)
    assert int(np.argmax(out.scores)) == TRUE
    assert out.scores[TRUE] == pytest.approx(1.0, abs=1e-5)
    assert np.array_equal(out.debug["peak"][TRUE], [2, -3])
    assert out.debug["corr"].shape == (N_TILES, 33, 33)
    np.testing.assert_allclose(out.offsets_m[TRUE], [-30.0, -20.0], atol=1e-6)


def test_grid_different_size_even_difference(data):
    _, tiles = data
    # 12x10 query inside 16x16: oy = 2, ox = 3; shift (dy, dx) = (-1, 2) -> top-left (1, 5)
    q = tiles[TRUE][1:13, 5:15].copy()
    out = GridReranker().rerank(q, np.ones((12, 10), bool), tiles, cell_m=10.0, debug=True)
    assert int(np.argmax(out.scores)) == TRUE
    assert np.array_equal(out.debug["peak"][TRUE], [-1, 2])
    np.testing.assert_allclose(out.offsets_m[TRUE], [20.0, 10.0], atol=1e-6)


def test_grid_odd_difference_shift(data):
    _, tiles = data
    # 11x10 query: gh - hq = 5 (odd, residual 0.5 in y), gw - wq = 6; shift (dy, dx) = (1, -2)
    # base = (2, 3); top-left = (3, 1)
    q = tiles[TRUE][3:14, 1:11].copy()
    out = GridReranker().rerank(q, np.ones((11, 10), bool), tiles, cell_m=10.0, debug=True)
    assert int(np.argmax(out.scores)) == TRUE
    assert np.array_equal(out.debug["peak"][TRUE], [1, -2])
    # east = (dx - 0) * 10 = -20; north = -(dy - 0.5) * 10 = -5
    np.testing.assert_allclose(out.offsets_m[TRUE], [-20.0, -5.0], atol=1e-6)


def test_grid_odd_difference_centred_gives_half_cell(data):
    _, tiles = data
    # 11 rows centred in 16 is 0.5 cell north of centre: query top-left (2, 3), i.e. shift (0, 0)
    q = tiles[TRUE][2:13, 3:13].copy()
    out = GridReranker().rerank(q, np.ones((11, 10), bool), tiles, cell_m=10.0, debug=True)
    assert np.array_equal(out.debug["peak"][TRUE], [0, 0])
    np.testing.assert_allclose(out.offsets_m[TRUE], [0.0, 5.0], atol=1e-6)


def test_grid_invalid_cells_ignored(data):
    rng, tiles = data
    q = tiles[TRUE][5:15, 0:10].copy()
    valid = np.ones((10, 10), bool)
    valid[0, 0] = False
    valid[3, 4] = False
    q[~valid] = _unit(rng, (int((~valid).sum()), K))  # garbage under the mask must not matter
    out = GridReranker().rerank(q, valid, tiles, cell_m=10.0, debug=True)
    assert int(np.argmax(out.scores)) == TRUE
    assert np.array_equal(out.debug["peak"][TRUE], [2, -3])
    assert out.scores[TRUE] == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("hw", [(16, 16), (12, 10)])
def test_grid_identical_centred_gives_zero_offset(data, hw):
    _, tiles = data
    h, w = hw
    oy, ox = (TILE - h) // 2, (TILE - w) // 2
    q = tiles[TRUE][oy:oy + h, ox:ox + w].copy()
    out = GridReranker().rerank(q, np.ones((h, w), bool), tiles, cell_m=7.0)
    assert int(np.argmax(out.scores)) == TRUE
    np.testing.assert_allclose(out.offsets_m[TRUE], [0.0, 0.0], atol=1e-9)


def test_grid_psr_runs_and_ranks_true_tile_first(data):
    _, tiles = data
    q = tiles[TRUE][5:15, 0:10].copy()
    out = GridReranker(psr=True).rerank(q, np.ones((10, 10), bool), tiles, cell_m=10.0)
    _check_output(out, N_TILES)
    assert np.all(np.isfinite(out.scores))
    assert int(np.argmax(out.scores)) == TRUE


# ---------------------------------------------------------------- chamfer

def test_chamfer_true_tile_highest_and_maxsim_shape(data):
    _, tiles = data
    q = tiles[TRUE][4:12, 4:12].copy()          # 8x8 query, every cell has an exact match
    valid = np.ones((8, 8), bool)
    valid[7, 7] = False
    out = ChamferReranker().rerank(q, valid, tiles, cell_m=10.0, debug=True)
    _check_output(out, N_TILES)
    assert int(np.argmax(out.scores)) == TRUE
    assert out.scores[TRUE] == pytest.approx(1.0, abs=1e-5)
    ms = out.debug["maxsim"]
    assert ms.shape == (N_TILES, 8, 8)
    assert np.isnan(ms[:, 7, 7]).all()
    assert np.isfinite(ms[:, :7, :8]).all()
    assert out.offsets_m is None


def test_chamfer_symmetric_runs(data):
    _, tiles = data
    q = tiles[TRUE][4:12, 4:12].copy()
    out = ChamferReranker(symmetric=True).rerank(q, np.ones((8, 8), bool), tiles, cell_m=10.0)
    _check_output(out, N_TILES)
    assert int(np.argmax(out.scores)) == TRUE
    assert np.all(out.scores <= 1.0 + 1e-6)


# ---------------------------------------------------------------- mnn

def test_mnn_identical_tile_counts_valid_cells(data):
    rng, tiles = data
    q = tiles[TRUE].copy()
    valid = rng.random((TILE, TILE)) > 0.2
    out = MnnReranker().rerank(q, valid, tiles, cell_m=10.0, debug=True)
    _check_output(out, N_TILES)
    assert out.scores[TRUE] == valid.sum()
    pairs = out.debug["pairs"]
    assert isinstance(pairs, list) and len(pairs) == N_TILES
    assert pairs[TRUE].shape == (int(valid.sum()), 4)
    assert np.array_equal(pairs[TRUE][:, :2], pairs[TRUE][:, 2:])
    assert out.offsets_m is None


def test_mnn_tau_filters_pairs(data):
    _, tiles = data
    q = tiles[TRUE].copy()
    valid = np.ones((TILE, TILE), bool)
    none = MnnReranker(tau=1.5).rerank(q, valid, tiles, cell_m=10.0, debug=True)
    _check_output(none, N_TILES)
    assert np.all(none.scores == 0)
    assert none.debug["pairs"][TRUE].shape == (0, 4)
    kept = MnnReranker(tau=0.5).rerank(q, valid, tiles, cell_m=10.0)
    assert kept.scores[TRUE] == TILE * TILE


def test_mnn_weighted_sums_similarities(data):
    _, tiles = data
    q = tiles[TRUE].copy()
    out = MnnReranker(weighted=True).rerank(q, np.ones((TILE, TILE), bool), tiles, cell_m=10.0)
    _check_output(out, N_TILES)
    assert out.scores[TRUE] == pytest.approx(TILE * TILE, rel=1e-5)
    assert int(np.argmax(out.scores)) == TRUE
