"""Centred retrieval descriptors (sd/centring.py): no GPU, no map.

    python -m pytest -q tests/test_centring.py
"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

from sd import centring, settings  # noqa: E402


def fake_index(seed=0, n=50, d=16):
    rng = np.random.default_rng(seed)
    levels = np.repeat([0.8, 1.6, 3.2], n)
    tiles = np.c_[levels, rng.uniform(size=(3 * n, 2)), np.ones(3 * n)]
    tokens = centring.unit(rng.normal(size=(3 * n, d)) + 2.0).astype(np.float16)  # large common component
    return tiles, tokens


def test_level_means_match_per_level_mean():
    tiles, tokens = fake_index()
    lv, means = centring.level_means(tiles, tokens)
    assert list(lv) == [0.8, 1.6, 3.2] and means.dtype == np.float32
    for i, g in enumerate(lv):
        np.testing.assert_array_equal(means[i], tokens[tiles[:, 0] == g].astype(np.float32).mean(0))


def test_sat_means_file_roundtrip_and_fallback(tmp_path):
    tiles, tokens = fake_index()
    centring.write_sat_means(str(tmp_path), tiles, tokens)
    got = centring.load_sat_means(str(tmp_path), tiles, tokens)
    lv, means = centring.level_means(tiles, tokens)
    for i, g in enumerate(lv):
        np.testing.assert_array_equal(got[g], means[i])
    msgs = []
    got2 = centring.load_sat_means(str(tmp_path / "missing"), tiles, tokens, msgs.append)
    assert msgs and all(np.array_equal(got2[g], got[g]) for g in got)
    # a stale file (other levels) is ignored, not used
    np.savez(tmp_path / centring.SAT_MEANS_FILE, levels=np.array([1.0]), means=np.zeros((1, tokens.shape[1]), np.float32))
    msgs = []
    got3 = centring.load_sat_means(str(tmp_path), tiles, tokens, msgs.append)
    assert msgs and all(np.array_equal(got3[g], got[g]) for g in got)


def test_centred_vectors_are_unit_and_remove_the_mean():
    tiles, tokens = fake_index()
    lv, means = centring.level_means(tiles, tokens)
    t = centring.unit(tokens[tiles[:, 0] == lv[0]].astype(np.float32) - means[0])
    np.testing.assert_allclose(np.linalg.norm(t, axis=1), 1, rtol=1e-5)
    raw = tokens.astype(np.float32) @ tokens[0].astype(np.float32)
    cen = t @ t[0]
    assert raw[1:].min() > 0.5 > cen[1:].mean()  # raw cosines all similar (common component), centred spread out


def test_shipped_thermal_mean():
    if not settings.CENTRE_DESCRIPTORS:
        pytest.skip("centring off")
    mu = centring.load_thermal_mean(settings.THERMAL_MEAN, 1024)
    assert mu.dtype == np.float32 and 0.3 < np.linalg.norm(mu) < 1.0  # mean of unit vectors
    with pytest.raises(ValueError):
        centring.load_thermal_mean(settings.THERMAL_MEAN, 768)


def _write_mean(path, dim, encoder=None):
    d = {"mean": [0.1] * dim, "dim": dim}
    if encoder:
        d["encoder"] = encoder
    with open(path, "w") as f:
        json.dump(d, f)


def test_query_mean_path_follows_encoder():
    assert centring.query_mean_path("dinov3") == settings.THERMAL_MEAN
    assert centring.query_mean_path("caevl") == settings.CAEVL_QUERY_MEAN
    assert settings.THERMAL_MEAN != settings.CAEVL_QUERY_MEAN


def test_query_mean_encoder_checked(tmp_path):
    legacy, caevl = str(tmp_path / "legacy.json"), str(tmp_path / "caevl.json")
    _write_mean(legacy, 8)                     # pre-CAEVL file: no "encoder" key -> DINOv3
    _write_mean(caevl, 8, "caevl")
    assert centring.load_thermal_mean(legacy, 8, "dinov3").shape == (8,)
    assert centring.load_thermal_mean(caevl, 8, "caevl").shape == (8,)
    with pytest.raises(ValueError):            # same dimension, wrong encoder: must not centre silently
        centring.load_thermal_mean(legacy, 8, "caevl")
    with pytest.raises(ValueError):
        centring.load_thermal_mean(caevl, 8, "dinov3")
    with pytest.raises(FileNotFoundError):
        centring.load_thermal_mean(str(tmp_path / "missing.json"), 8, "caevl")


def test_shipped_thermal_mean_is_dinov3():
    mu = centring.load_thermal_mean(settings.THERMAL_MEAN, 1024, "dinov3")
    assert mu.shape == (1024,)
