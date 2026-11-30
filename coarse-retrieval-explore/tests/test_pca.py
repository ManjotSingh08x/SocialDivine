import numpy as np
import pytest
import torch

from cre.pca import CovAccumulator, PCAModel, project_patches, project_valid


def _anisotropic(n, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    scales = np.array([3.0, 1.0, 0.2])
    z = rng.standard_normal((n, 3)) * scales
    return z @ q.T, q, scales


def _fit(x, kmax):
    acc = CovAccumulator(x.shape[1])
    for i in range(0, len(x), 1000):
        acc.update(torch.from_numpy(x[i:i + 1000]))
    return acc.finalize(kmax)


def test_pca_recovers_known_axes():
    x, q, scales = _anisotropic(20000)
    pca = _fit(x, 3)
    assert pca.components.dtype == np.float32 and pca.eigvals.dtype == np.float32
    assert np.all(np.diff(pca.eigvals) <= 0)
    np.testing.assert_allclose(pca.eigvals, scales ** 2, rtol=0.05)
    for i in range(3):
        assert abs(np.dot(pca.components[i], q[:, i])) > 0.99
    np.testing.assert_allclose(pca.mean, x.mean(0), atol=0.02)


def test_whitened_output_unit_variance():
    x, _, _ = _anisotropic(20000, rng_seed=1)
    pca = _fit(x, 3)
    y = pca.transform(x, 3, whiten=True)
    np.testing.assert_allclose(y.var(axis=0), np.ones(3), atol=0.05)
    raw = pca.transform(x, 3, whiten=False)
    np.testing.assert_allclose(raw.var(axis=0), pca.eigvals, rtol=0.05)


def test_k_prefix_equals_smaller_k():
    x, _, _ = _anisotropic(3000, rng_seed=2)
    x = np.concatenate([x, np.random.default_rng(3).standard_normal((3000, 13))], axis=1)  # D = 16
    pca = _fit(x, 16)
    full = pca.transform(x, 16)
    for k in (1, 4, 8):
        np.testing.assert_allclose(full[..., :k], pca.transform(x, k), rtol=1e-5, atol=1e-6)


def test_numpy_and_torch_agree(tmp_path):
    x, _, _ = _anisotropic(2000, rng_seed=4)
    x = np.concatenate([x, np.zeros((2000, 5))], axis=1)
    pca = _fit(x, 8)
    path = str(tmp_path / "pca.npz")
    pca.save(path)
    pca2 = PCAModel.load(path)
    np.testing.assert_array_equal(pca2.components, pca.components)
    a = pca.transform(x[:50], 5)
    b = pca2.transform(torch.from_numpy(x[:50]), 5)
    assert isinstance(a, np.ndarray) and isinstance(b, torch.Tensor)
    np.testing.assert_allclose(a, b.numpy(), rtol=1e-5, atol=1e-5)


def test_cov_accumulator_device_and_dtype_independent():
    x, _, _ = _anisotropic(500, rng_seed=5)
    a = CovAccumulator(3)
    a.update(torch.from_numpy(x[:200]))
    a.update(torch.from_numpy(x[200:]))
    b = CovAccumulator(3)
    b.update(torch.from_numpy(x))
    np.testing.assert_allclose(a.ss.numpy(), b.ss.numpy(), rtol=1e-12)
    assert a.n == b.n == 500 and a.ss.dtype == torch.float64


def _pca_d8(seed=6):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((400, 8)) * np.array([4, 3, 2, 1, 1, 1, 0.5, 0.5])
    return _fit(x, 8)


@pytest.mark.parametrize("pool, expect", [(1, (2, 4, 6, 5)), (2, (2, 2, 3, 5))])
def test_project_patches_shapes_and_unit_cells(pool, expect):
    pca = _pca_d8()
    rng = np.random.default_rng(7)
    patches = rng.standard_normal((2, 4, 6, 8)).astype(np.float32)
    out = project_patches(patches, pca, 5, pool)
    assert isinstance(out, np.ndarray) and out.dtype == np.float32
    assert out.shape == expect
    np.testing.assert_allclose(np.linalg.norm(out, axis=-1), 1.0, atol=1e-5)


def test_project_patches_pool_is_mean_then_normalise_and_crops():
    pca = _pca_d8()
    rng = np.random.default_rng(8)
    patches = rng.standard_normal((5, 7, 8)).astype(np.float32)  # odd sizes -> crop last row/col
    out = project_patches(patches, pca, 4, 2)
    assert out.shape == (2, 3, 4)
    y = pca.transform(patches[:4, :6], 4)
    cell = y.reshape(2, 2, 3, 2, 4).mean(axis=(1, 3))
    cell = cell / np.linalg.norm(cell, axis=-1, keepdims=True)
    np.testing.assert_allclose(out, cell, atol=1e-5)


def test_project_patches_torch_in_torch_out():
    pca = _pca_d8()
    patches = torch.randn(3, 4, 4, 8)
    out = project_patches(patches, pca, 6, 2)
    assert isinstance(out, torch.Tensor) and out.shape == (3, 2, 2, 6)
    torch.testing.assert_close(out.norm(dim=-1), torch.ones(3, 2, 2), atol=1e-5, rtol=0)
    ref = project_patches(patches.numpy(), pca, 6, 2)
    np.testing.assert_allclose(out.numpy(), ref, atol=1e-5)


def test_project_valid():
    valid = np.zeros((1, 4, 6), dtype=bool)
    valid[0, 0:2, 0:2] = True     # cell (0,0): 4/4 valid
    valid[0, 2, 2] = True         # cell (1,1): 1/4 valid -> invalid
    valid[0, 2:4, 4:6] = True     # cell (1,2): 4/4
    valid[0, 0, 2:4] = True       # cell (0,1): 2/4 -> valid (at least half)
    out = project_valid(valid, 2)
    assert out.shape == (1, 2, 3) and out.dtype == bool
    np.testing.assert_array_equal(out[0], [[True, True, False], [False, False, True]])
    out_t = project_valid(torch.from_numpy(valid), 2)
    assert isinstance(out_t, torch.Tensor)
    np.testing.assert_array_equal(out_t.numpy(), out)
    np.testing.assert_array_equal(project_valid(valid, 1), valid)
