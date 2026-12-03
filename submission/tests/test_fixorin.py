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


def test_pyramid_in_ram_renders_identically(tmp_path):
    """MapSource with PYRAMID_IN_RAM renders bit-identically to the memory-mapped pyramid (synthetic GeoTIFF)."""
    import rasterio
    from rasterio.transform import from_origin
    from sd import mapsrc
    rng = np.random.default_rng(1)
    W = H = 2048
    tif = tmp_path / "m.tif"
    with rasterio.open(tif, "w", driver="GTiff", width=W, height=H, count=1, dtype="uint16", nodata=0,
                       crs="EPSG:32642", transform=from_origin(735400.0, 3014400.0, 0.28, 0.28), tiled=True) as d:
        d.write(rng.integers(1, 4000, (1, H, W), dtype=np.uint16))
    pyr = {}
    for f in (4, 8, 16):
        a = rng.integers(0, 256, (H // f, W // f), dtype=np.uint8)
        pyr[f] = str(tmp_path / f"p{f}.npy")
        np.save(pyr[f], a)
    old = settings.PYRAMID_IN_RAM
    try:
        out = []
        for flag in (False, True):
            settings.PYRAMID_IN_RAM = flag
            ms = mapsrc.MapSet([mapsrc.MapSource(str(tif), (100.0, 3000.0), pyr)])
            assert isinstance(ms.sources[0].pyramid[4], np.memmap) != flag
            lat0, lon0 = ms.sources[0].bounds_wgs84[1] + 0.0015, ms.sources[0].bounds_wgs84[0] + 0.0015
            out.append([ms.render(lat0, lon0, g, 300, 200) for g in (0.3, 0.8, 1.5, 2.5, 4.0)])
        for (i0, v0), (i1, v1) in zip(*out):
            assert np.array_equal(i0, i1) and np.array_equal(v0, v1)
    finally:
        settings.PYRAMID_IN_RAM = old


NEW_SETTINGS_OFF = {"FALLBACK_PNP_VETO": False, "MAP_PAGECACHE_DROP": False, "NUMPY_HUGEPAGE": True,
                    "CUFFT_PLAN_CACHE_MAX": None, "CUDA_EMPTY_CACHE_MB": None, "PYRAMID_IN_RAM": False,
                    "DIAG": False, "DIAG_STDERR_TEE": False, "FALLBACK_STUDY": False}


def test_every_new_setting_can_be_switched_off_by_overrides(tmp_path):
    """SD_OVERRIDES / code/overrides.json turn each fix-orin-issues setting off (= disk-lg-jetson behaviour)."""
    import json
    import subprocess
    p = tmp_path / "ov.json"
    p.write_text(json.dumps(NEW_SETTINGS_OFF))
    code = ("import json; from sd import settings as s; "
            f"print(json.dumps({{k: getattr(s, k) for k in {sorted(NEW_SETTINGS_OFF)!r}}}))")
    out = subprocess.run([sys.executable, "-c", code], cwd=os.path.join(HERE, "..", "code"), check=True,
                         capture_output=True, text=True, env=dict(os.environ, SD_OVERRIDES=str(p))).stdout
    assert json.loads(out.strip().splitlines()[-1]) == NEW_SETTINGS_OFF


def test_policy_off_changes_nothing():
    old = {k: getattr(settings, k) for k in NEW_SETTINGS_OFF}
    try:
        for k, v in NEW_SETTINGS_OFF.items():
            setattr(settings, k, v)
        import numpy.core.multiarray as ma
        before = ma._set_madvise_hugepage(True)
        ma._set_madvise_hugepage(before)
        assert "numpy_hugepage" not in hostmem.apply_process_policy(lambda *a: None)
        assert hostmem.after_frame(types.SimpleNamespace()) == {}
        info = {}
        diag.frame_end(info)
        assert info == {}
    finally:
        for k, v in old.items():
            setattr(settings, k, v)
