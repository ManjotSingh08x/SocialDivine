"""fix-orin-issues: stage-3 PnP veto, host-memory policy, diagnostics (none of the policy/diag pieces changes values).

    python -m pytest -q tests/test_fixorin.py
"""
import os
import sys
import tempfile
import types

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from sd import diag, hostmem, settings  # noqa: E402
from sd.localise import Localiser  # noqa: E402


class _Pnp:
    def __init__(self, used, reason="ok", raise_=False):
        self.used, self.reason, self.raise_, self.calls = used, reason, raise_, 0

    def __call__(self, *a):
        self.calls += 1
        if self.raise_:
            raise RuntimeError("boom")
        return types.SimpleNamespace(used_pnp=self.used, reason=self.reason)


def _veto(pnp, r=None):
    loc = Localiser.__new__(Localiser)
    loc.pnp, loc._tl, loc._t0 = pnp, [], 0.0
    G = {"rw": 10, "rh": 10, "g_m": 1.0, "wc": 20, "hc": 20}
    r = r or {"_p0": np.zeros((20, 2)), "_p1": np.zeros((20, 2)), "_crop": (G, 27.0, 71.0), "lat": 27.0, "lon": 71.0}
    return loc._pnp_veto({}, {"info": {}}, r)


def test_veto_refuses_when_pnp_gates_fail():
    assert _veto(_Pnp(False, "alt_rel=0.33>0.25")) == "alt_rel=0.33>0.25"


def test_veto_keeps_when_pnp_passes_or_cannot_run():
    assert _veto(_Pnp(True)) is None
    assert _veto(_Pnp(False, raise_=True)) is None           # PnP error: the pick stands (as before)
    assert _veto(None) is None                                # PnP off
    p = _Pnp(False)
    assert _veto(p, {"lat": 1.0, "lon": 2.0}) is None and p.calls == 0   # no inliers kept


def test_drop_file_cache_is_harmless():
    with tempfile.NamedTemporaryFile() as f:
        f.write(b"x" * 100000)
        f.flush()
        hostmem.drop_file_cache([f.name, "/nonexistent/file"])
        assert open(f.name, "rb").read() == b"x" * 100000


def test_numpy_hugepage_switch_keeps_values():
    import numpy.core.multiarray as ma
    a = np.random.default_rng(0).random((2048, 2048)).astype(np.float32)
    ref = (a @ a[:, :8]).copy()
    old = ma._set_madvise_hugepage(False)
    try:
        b = np.array(a)
        assert np.array_equal(b @ b[:, :8], ref)
    finally:
        ma._set_madvise_hugepage(old)


def test_diag_frame_record_without_cuda():
    diag.frame_start()
    with diag.Read("render", (1.0, 4, 4)):
        pass
    info = {}
    diag.frame_end(info)
    diag.frame_idle()
    d = info["diag"]
    assert d["reads"] >= 1 and "vm" in d and "host_mb" in d
