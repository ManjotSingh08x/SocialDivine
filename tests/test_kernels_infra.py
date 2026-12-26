"""thermal_geoloc.kernels: prebuilt extension loading and graceful Python fallback when absent.

    python3 -m pytest -q tests/test_kernels_infra.py      (CUDA tests skip without a GPU / built library)
"""
import os

import pytest

torch = pytest.importorskip("torch")

from thermal_geoloc import kernels, settings

CUDA = torch.cuda.is_available()
HAS_LIB = CUDA and os.path.isfile(kernels.lib_path())
needs_lib = pytest.mark.skipif(
    not HAS_LIB, reason="no CUDA or no built thermal_geoloc/kernels/lib/_sdk_<arch>.so"
)


def _fresh():
    kernels._state.update(tried=False, ops=None, error=None)


@needs_lib
def test_load_and_ping_exact():
    _fresh()
    ops = kernels.load()
    assert ops is not None, kernels.error()
    x = torch.randn(1 << 20, device="cuda")
    y = ops.ping(x)
    assert torch.equal(y, x + 1)


def test_missing_library_falls_back(tmp_path, monkeypatch):
    _fresh()
    monkeypatch.setattr(kernels, "LIB_DIR", str(tmp_path))
    assert kernels.load() is None
    assert kernels.error() is not None
    monkeypatch.setitem(settings.KERNELS, "ping", True)
    assert not kernels.enabled("ping")
    _fresh()


@needs_lib
def test_enabled_needs_setting():
    _fresh()
    assert not kernels.enabled("ping")          # a name not in settings.KERNELS is off
    settings.KERNELS["ping"] = True
    try:
        assert kernels.enabled("ping")
    finally:
        settings.KERNELS.pop("ping")
