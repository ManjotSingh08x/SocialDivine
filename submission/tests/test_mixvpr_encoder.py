"""RETRIEVAL_ENCODER = "mixvpr": its own weights and query mean, and tiles built with one encoder never serve queries
from the other (index RETRIEVAL_ENCODER check + the query mean's "encoder" key).

    python -m pytest -q tests/test_mixvpr_encoder.py
"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

from sd import centring, settings  # noqa: E402


def test_query_mean_paths_and_labels():
    assert centring.query_mean_path("mixvpr") == settings.MIXVPR_QUERY_MEAN
    assert centring.query_mean_path("caevl") == settings.CAEVL_QUERY_MEAN
    mu = centring.load_thermal_mean(settings.MIXVPR_QUERY_MEAN, 1024, "mixvpr")
    assert mu.shape == (1024,) and np.isfinite(mu).all()
    with pytest.raises(ValueError):            # a MixVPR mean can never centre CAEVL queries, and the other way round
        centring.load_thermal_mean(settings.MIXVPR_QUERY_MEAN, 1024, "caevl")
    with pytest.raises(ValueError):
        centring.load_thermal_mean(settings.CAEVL_QUERY_MEAN, 1024, "mixvpr")
    d = json.load(open(settings.MIXVPR_QUERY_MEAN))
    assert d["frames"] == 100 and d["frames_file"] == "tune100.txt"


def test_preset_selects_mixvpr(monkeypatch):
    p = os.path.join(HERE, "..", "configs", "mixvpr.json")
    assert json.load(open(p)) == {"RETRIEVAL_ENCODER": "mixvpr"}


@pytest.mark.skipif(not os.path.isfile(settings.MIXVPR_WEIGHTS), reason="MixVPR weights not in models/")
def test_mixvpr_encoder_loads():
    from sd.models import make_encoder
    enc = make_encoder("mixvpr", device="cpu")
    d = enc(np.zeros((2, 256, 256), np.uint8), query=True)
    assert d.shape == (2, 1024) and np.allclose(np.linalg.norm(d, axis=1), 1, atol=1e-4)
