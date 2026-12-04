"""sd.kernels: the prebuilt library loads in this torch and its kernels run; without it the loader falls back.

    python -m pytest -q tests/test_kernels_infra.py      (CUDA tests skip without a GPU / built library)
"""
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

from sd import kernels, settings  # noqa: E402

CUDA = torch.cuda.is_available()
HAS_LIB = CUDA and os.path.isfile(kernels.lib_path())
needs_lib = pytest.mark.skipif(not HAS_LIB, reason="no CUDA or no built sd/kernels/lib/_sdk_<arch>.so")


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
    assert not kernels.enabled("ping")          # KERNELS is empty by default: nothing switches on by itself
    settings.KERNELS["ping"] = True
    try:
        assert kernels.enabled("ping")
    finally:
        settings.KERNELS.pop("ping")
