import numpy as np

from cre.scorers.cls import ClsScorer
from cre.scorers.fused import ConcatStore, FusedScorer
from cre.types import TokenBundle


class _Store:
    def __init__(self, name, data):
        self.name, self.data, self.manifest, self.shape = name, data, {"name": name}, data.shape

    def rows(self, idx):
        return self.data[np.asarray(idx)].astype(np.float32)

    def check(self, *a):
        pass


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_fused_equals_weighted_zscores():
    rng = np.random.default_rng(0)
    n, d = 50, 8
    ta, tb = _unit(rng.normal(size=(n, d))), _unit(rng.normal(size=(n, d)))
    qa, qb = _unit(rng.normal(size=d)), _unit(rng.normal(size=d))
    bundle = TokenBundle(grid=(2, 2), cls={24: qa.astype(np.float32), 20: qb.astype(np.float32)},
                         patches={24: np.zeros((2, 2, d), np.float32), 20: np.zeros((2, 2, d), np.float32)},
                         patch_valid=np.ones((2, 2), bool))
    a, b = ClsScorer(layer=24, centre=False), ClsScorer(layer=20, centre=False)
    fs = FusedScorer([a, b], [0.7, 0.3])
    store = ConcatStore([_Store("a", ta), _Store("b", tb)])
    q = fs.encode_bundle(bundle)
    assert q.shape == (2 * d,)
    fs.prepare(store, np.zeros(n), [q])
    idx = np.arange(10, 40)
    got = fs.score(q, store.rows(idx), 1.0)
    sa, sb = ta[idx] @ qa, tb[idx] @ qb
    z = lambda x: (x - x.mean()) / x.std()  # noqa: E731
    np.testing.assert_allclose(got, 0.7 * z(sa) + 0.3 * z(sb), rtol=1e-5, atol=1e-5)
    assert store.shape == (n, 2 * d)
