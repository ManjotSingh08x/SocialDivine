"""Synthetic-data tests for the stage-1 global scorers (cls, gem, vlad). CPU only, seconds."""
import numpy as np
import pytest
import torch

from cre.scorers import ClsScorer, ExtScorer, GemScorer, VladScorer, SCORER_TYPES, raw_vlad, spherical_kmeans
from cre.scorers import ClsScorer, ExtScorer, GemScorer, VladScorer, SCORER_TYPES, raw_vlad, spherical_kmeans


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class FakeStore:
    """Minimal stand-in for FeatureStore: rows(idx) -> float32 copies of float16 rows."""

    def __init__(self, data16):
        self.data16 = data16

    def rows(self, idx):
        return np.asarray(self.data16[np.asarray(idx)], dtype=np.float32)


# ---- ClsScorer --------------------------------------------------------------------------------------------

def test_cls_centring_matches_precomputed_centred_matrix_bit_exact():
    rng = np.random.default_rng(0)
    d = 64
    levels = np.repeat([0.57, 1.13, 2.26], [40, 25, 35])
    rng.shuffle(levels)
    data16 = (rng.standard_normal((len(levels), d)) + 3.0).astype(np.float16)   # shared offset, like real CLS
    store = FakeStore(data16)
    tune = [_unit(rng.standard_normal(d).astype(np.float32) + 2.0).astype(np.float32) for _ in range(20)]

    sc = ClsScorer(layer=24, centre=True)
    sc.prepare(store, levels, tune)
    mu_t = np.stack(tune).astype(np.float32).mean(0)

    q = _unit(rng.standard_normal(d).astype(np.float32) + 2.0).astype(np.float32)
    q_c = _unit(q - mu_t).astype(np.float32)
    exact_all = True
    max_diff = 0.0
    for g in np.unique(levels):
        rows_g = np.flatnonzero(levels == g)
        T_all = store.rows(rows_g)                      # whole level, float32 of float16
        mu = T_all.mean(0).astype(np.float32)
        C_all = _unit(T_all - mu).astype(np.float32)    # serve-style precomputed centred matrix
        pick = rng.permutation(len(rows_g))[:17]        # arbitrary disc subset, in a shuffled order
        expected = C_all[pick] @ q_c
        got = sc.score(q, store.rows(rows_g[pick]), float(g))
        assert got.dtype == np.float32 and got.shape == (17,)
        exact_all &= np.array_equal(got, expected)
        max_diff = max(max_diff, float(np.max(np.abs(got - expected))))
    assert exact_all, f"centring not bit-exact, max abs diff {max_diff}"


def test_cls_uncentred_is_plain_dot():
    rng = np.random.default_rng(1)
    T = _unit(rng.standard_normal((30, 16))).astype(np.float32)
    q = _unit(rng.standard_normal(16)).astype(np.float32)
    sc = ClsScorer(layer=24, centre=False)
    assert sc.store_name() == "cls_L24"
    np.testing.assert_array_equal(sc.score(q, T, 0.57), (T @ q).astype(np.float32))


def test_cls_encode_shapes_and_norm():
    rng = np.random.default_rng(2)
    sc = ClsScorer(layer=24, centre=True)
    cls = torch.from_numpy(rng.standard_normal((5, 32)).astype(np.float32))
    patches = torch.zeros(5, 4, 4, 32)
    out = sc.encode(cls, patches, None)
    assert out.shape == (5, 32) and out.dtype == torch.float32
    np.testing.assert_allclose(out.norm(dim=-1).numpy(), 1.0, atol=1e-6)
    one = sc.encode_numpy(cls[0].numpy(), patches[0].numpy(), None)
    assert one.shape == (32,) and one.dtype == np.float32
    np.testing.assert_allclose(one, out[0].numpy(), atol=1e-6)


# ---- GemScorer --------------------------------------------------------------------------------------------

def test_gem_masked_patches_do_not_change_result():
    rng = np.random.default_rng(3)
    B, h, w, D = 3, 4, 5, 16
    patches = rng.standard_normal((B, h, w, D)).astype(np.float32)
    valid = rng.random((B, h, w)) > 0.4
    valid[:, 0, 0] = True
    gem = GemScorer(layer=24, p=3.0)
    cls = torch.zeros(B, D)
    base = gem.encode(cls, torch.from_numpy(patches), torch.from_numpy(valid)).numpy()

    corrupted = patches.copy()
    corrupted[~valid] = 1e6 * rng.standard_normal(((~valid).sum(), D)).astype(np.float32)
    out = gem.encode(cls, torch.from_numpy(corrupted), torch.from_numpy(valid)).numpy()
    np.testing.assert_array_equal(out, base)
    np.testing.assert_allclose(np.linalg.norm(base, axis=-1), 1.0, atol=1e-6)
    assert gem.store_name() == "gem_L24"

    # valid=None equals an all-True mask
    a = gem.encode(cls, torch.from_numpy(patches), None).numpy()
    b = gem.encode(cls, torch.from_numpy(patches), torch.ones(B, h, w, dtype=torch.bool)).numpy()
    np.testing.assert_array_equal(a, b)


def test_gem_matches_direct_formula():
    rng = np.random.default_rng(4)
    patches = rng.standard_normal((1, 3, 3, 8)).astype(np.float32)
    gem = GemScorer(layer=24, p=3.0)
    got = gem.encode_numpy(np.zeros(8, np.float32), patches[0], None)
    x = patches[0].reshape(-1, 8)
    x = x - x.min(0) + 1e-6
    ref = (np.mean(x ** 3, 0)) ** (1 / 3)
    ref = ref / np.linalg.norm(ref)
    np.testing.assert_allclose(got, ref, atol=1e-5)


# ---- VLAD helpers -----------------------------------------------------------------------------------------

def test_spherical_kmeans_recovers_separated_clusters_and_is_deterministic():
    rng = np.random.default_rng(5)
    dirs = np.eye(3, 8, dtype=np.float32)                        # three orthogonal directions
    pts = np.concatenate([dirs[i] + 0.02 * rng.standard_normal((60, 8)).astype(np.float32) for i in range(3)])
    x = torch.from_numpy(pts)
    c1 = spherical_kmeans(x, 3, iters=30, seed=0)
    c2 = spherical_kmeans(x, 3, iters=30, seed=0)
    assert c1.shape == (3, 8)
    assert torch.equal(c1, c2)
    np.testing.assert_allclose(c1.norm(dim=-1).numpy(), 1.0, atol=1e-5)
    sims = c1.numpy() @ dirs.T                                    # each true direction has a centroid near it
    assert np.all(sims.max(axis=0) > 0.99)


def test_raw_vlad_shape_norm_and_ignores_invalid_patches():
    rng = np.random.default_rng(6)
    B, P, k, C = 2, 20, 8, 4
    x = _unit(rng.standard_normal((B, P, k))).astype(np.float32)
    cent = torch.from_numpy(_unit(rng.standard_normal((C, k))).astype(np.float32))
    valid = torch.from_numpy(rng.random((B, P)) > 0.3)
    xt = torch.from_numpy(x)
    out = raw_vlad(xt, valid, cent)
    assert out.shape == (B, C * k)
    np.testing.assert_allclose(out.norm(dim=-1).numpy(), 1.0, atol=1e-5)

    x2 = xt.clone()
    x2[~valid] = torch.randn(int((~valid).sum()), k) * 100.0
    np.testing.assert_array_equal(raw_vlad(x2, valid, cent).numpy(), out.numpy())
    assert raw_vlad(xt, None, cent).shape == (B, C * k)


# ---- VladScorer -------------------------------------------------------------------------------------------

def _write_pca(path, D, K, rng):
    comp = np.linalg.qr(rng.standard_normal((D, K)))[0].T.astype(np.float32)   # K orthonormal rows
    eig = np.sort(rng.random(K).astype(np.float32) + 0.5)[::-1].copy()
    np.savez(path, mean=(0.1 * rng.standard_normal(D)).astype(np.float32), components=comp, eigvals=eig, n=np.int64(100))


@pytest.fixture
def vlad_dir(tmp_path):
    rng = np.random.default_rng(7)
    D, k_in, C, d_out = 16, 8, 4, 6
    _write_pca(tmp_path / "pca_L20.npz", D, k_in, rng)
    cent = _unit(rng.standard_normal((C, k_in))).astype(np.float32)
    np.savez(tmp_path / "vocab_L20_c4.npz", centroids=cent)
    _write_pca(tmp_path / "vladproj_L20_c4.npz", C * k_in, d_out, rng)
    return tmp_path


def test_vlad_scorer_encode_with_projection(vlad_dir):
    rng = np.random.default_rng(8)
    sc = VladScorer(layer=20, clusters=4, k_in=8, d_out=6, models_dir=str(vlad_dir))
    assert sc.store_name() == "vlad_L20_c4" and sc.descriptor_dim() == 6
    patches = torch.from_numpy(rng.standard_normal((3, 4, 5, 16)).astype(np.float32))
    valid = torch.from_numpy(rng.random((3, 4, 5)) > 0.2)
    cls = torch.zeros(3, 16)
    out = sc.encode(cls, patches, valid)
    assert out.shape == (3, 6) and out.dtype == torch.float32
    np.testing.assert_allclose(out.norm(dim=-1).numpy(), 1.0, atol=1e-5)
    assert sc.encode(cls, patches, None).shape == (3, 6)
    T = out.numpy()
    q = out[0].numpy()
    np.testing.assert_allclose(sc.score(q, T, 0.57), T @ q, atol=1e-6)


def test_vlad_scorer_raw_vlad_without_projection(tmp_path):
    rng = np.random.default_rng(9)
    _write_pca(tmp_path / "pca_L20.npz", 16, 8, rng)
    np.savez(tmp_path / "vocab_L20_c4.npz", centroids=_unit(rng.standard_normal((4, 8))).astype(np.float32))
    sc = VladScorer(layer=20, clusters=4, k_in=8, d_out=None, models_dir=str(tmp_path))  # no vladproj file
    assert sc.descriptor_dim() == 32
    patches = rng.standard_normal((2, 3, 3, 16)).astype(np.float32)
    out = sc.encode(torch.zeros(2, 16), torch.from_numpy(patches), None)
    assert out.shape == (2, 32)
    np.testing.assert_allclose(out.norm(dim=-1).numpy(), 1.0, atol=1e-5)


def test_registry_and_exports():
    assert SCORER_TYPES == {"cls": ClsScorer, "gem": GemScorer, "vlad": VladScorer, "ext": ExtScorer}
    assert all(name == scorer.type_name for name, scorer in SCORER_TYPES.items())
