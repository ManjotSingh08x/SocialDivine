import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cre.dsmac import peaks  # noqa: E402


@pytest.mark.parametrize("seed,r", [(0, 3.0), (1, 12.5), (2, 40.0)])
def test_separable_peaks_identical(seed, r):
    g = torch.Generator().manual_seed(seed)
    S = torch.nn.functional.avg_pool2d(torch.rand(1, 1, 300, 260, generator=g), 9, 1, 4)[0, 0]
    S[50:60, 70:90] = S.max()          # plateaus: ties must resolve the same way
    ok = torch.rand(300, 260, generator=g) > 0.2
    assert peaks(S, ok, r, 50, separable=True) == peaks(S, ok, r, 50, separable=False)


def test_query_exact_size():
    from fusion_sweep.online_bench import preview_gsd, query_exact
    rng = np.random.default_rng(0)
    prep = {"image": rng.random((600, 800)).astype(np.float32), "valid": np.ones((600, 800), bool),
            "info": {"shape": (600, 800), "gsd": 0.5}}
    g0 = preview_gsd(prep)
    assert g0 == pytest.approx(800 * 0.5 / 256)
    qg, qv = query_exact(prep, g0)
    assert qg.shape == (192, 256) and qv.shape == qg.shape and qg.dtype == np.float32
