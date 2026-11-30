"""Map-model fitting, feature-store building, resume, --limit and the Jetson guard. CPU only, fake extractor.

The fake extractor's tokens depend only on the tile pixels and the layer, so a resumed build must reproduce a clean
build exactly."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os

import numpy as np
import pytest
import torch

from cre.index import FeatureStore, sha1_file
from cre.pca import PCAModel, project_patches
from cre.scorers import ClsScorer, GemScorer, VladScorer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fit = _load("fit_map_models", "scripts/fit_map_models.py")
bf = _load("build_features", "scripts/build_features.py")
jt = _load("jetson_timing", "scripts/jetson_timing.py")

D = 32
GRID = 4
N_TILES = 40
TILE = 256


class FakeExtractor:
    """Deterministic random tokens per (tile pixels, layer). fail_on_call raises on that (1-based) call."""

    def __init__(self, fail_on_call=None):
        self.calls = 0
        self.fail_on_call = fail_on_call

    def __call__(self, images, layers):
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise RuntimeError("simulated interruption")
        images = np.asarray(images)
        out = {}
        for l in layers:
            cls, pat = [], []
            for img in images:
                seed = int.from_bytes(hashlib.sha1(np.ascontiguousarray(img).tobytes() + str(l).encode()).digest()[:8],
                                      "little")
                rng = np.random.default_rng(seed)
                p = rng.standard_normal((GRID, GRID, D)).astype(np.float32)
                c = rng.standard_normal(D).astype(np.float32)
                cls.append(c / np.linalg.norm(c))
                pat.append(p)
            out[l] = (torch.from_numpy(np.stack(cls)), torch.from_numpy(np.stack(pat)))
        return out


def make_processed(root) -> str:
    p = str(root / "processed")
    os.makedirs(p)
    rng = np.random.default_rng(0)
    tiles = np.zeros((N_TILES, 5))
    tiles[:, 0] = np.repeat([0.57, 0.8], N_TILES // 2)
    tiles[:, 1] = 12.9 + rng.random(N_TILES) * 0.01
    tiles[:, 2] = 77.5 + rng.random(N_TILES) * 0.01
    tiles[:, 3] = 1.0
    np.save(os.path.join(p, "tiles.npy"), tiles)
    u8 = rng.integers(0, 256, size=(N_TILES, TILE, TILE), dtype=np.uint8)
    np.save(os.path.join(p, "tiles_u8.npy"), u8)
    with open(os.path.join(p, "map_index.json"), "w") as f:
        json.dump({"version": 1, "tiles_sha1": sha1_file(os.path.join(p, "tiles.npy")),
                   "priors_sha1": "f" * 40}, f)
    return p


def fit_tiny(p, extractor=None):
    return fit.fit_map_models(p, extractor or FakeExtractor(), n_sample=24, layers=(20, 24), vlad_layers=(20, 24),
                              clusters=(4,), patches_per_tile=8, batch=8, kmax_pca=16, k_in=8, vlad_kmax=16,
                              kmeans_iters=5, device="cpu")


SPECS = [bf.normalise_spec(s) for s in [
    {"kind": "cls", "layer": 24},
    {"kind": "gem", "layer": 24},
    {"kind": "vlad", "layer": 20, "clusters": 4, "k_in": 8, "d_out": 16},
    {"kind": "patch", "layer": 24, "k": 8, "pool": 1},
    {"kind": "patch", "layer": 24, "k": 8, "pool": 2},
]]


@pytest.fixture
def fitted(tmp_path):
    p = make_processed(tmp_path)
    fit_tiny(p)
    return p


# ---------------------------------------------------------------- fit_map_models
def test_stratified_sample_quota_and_cap():
    levels = np.array([0.57] * 20 + [0.8] * 20)
    rows = fit.stratified_sample(levels, 24, seed=0)
    assert len(rows) == 24 and np.all(np.diff(rows) > 0)
    assert np.sum(levels[rows] == 0.57) == 12
    # a level with 3 tiles is capped at 3; the remainder goes to the larger level
    levels = np.array([0.57] * 3 + [0.8] * 40)
    rows = fit.stratified_sample(levels, 20, seed=0)
    assert np.sum(levels[rows] == 0.57) == 3 and np.sum(levels[rows] == 0.8) == 17


def test_fit_produces_models_with_shapes(fitted):
    models = os.path.join(fitted, "models")
    for l in (20, 24):
        pca = PCAModel.load(os.path.join(models, f"pca_L{l}.npz"))
        assert pca.components.shape == (16, D) and pca.mean.shape == (D,) and pca.n == 24 * GRID * GRID
        with np.load(os.path.join(models, f"vocab_L{l}_c4.npz")) as z:
            assert z["centroids"].shape == (4, 8)
            np.testing.assert_allclose(np.linalg.norm(z["centroids"], axis=1), 1.0, atol=1e-5)
        vp = PCAModel.load(os.path.join(models, f"vladproj_L{l}_c4.npz"))
        assert vp.components.shape == (16, 4 * 8)
    man = json.load(open(os.path.join(models, "fit_manifest.json")))
    assert man["tiles_sha1"] == json.load(open(os.path.join(fitted, "map_index.json")))["tiles_sha1"]
    assert man["layers"] == [20, 24] and man["n_sample"] == 24 and len(man["sample_rows_sha1"]) == 40


def test_fit_skips_existing_outputs(fitted):
    path = os.path.join(fitted, "models", "pca_L20.npz")
    before = os.path.getmtime(path)
    ext = FakeExtractor()
    fit_tiny(fitted, ext)
    assert os.path.getmtime(path) == before     # nothing recomputed (no --force)
    assert ext.calls == 0


# ---------------------------------------------------------------- build_features
def _expected(p):
    """Scorer encode() of the fake tokens for every tile, computed in one call."""
    u8 = np.load(os.path.join(p, "tiles_u8.npy"))
    out = FakeExtractor()(u8, [20, 24])
    return out


def test_build_rows_equal_scorer_encode(fitted):
    status = bf.build_features(fitted, FakeExtractor(), SPECS, batch=7)
    assert set(status.values()) == {"complete"}
    tok = _expected(fitted)
    cls24, pat24 = tok[24]
    cls20, pat20 = tok[20]
    models = os.path.join(fitted, "models")
    exp = {
        "cls_L24": ClsScorer(24).encode(cls24, pat24, None).numpy(),
        "gem_L24": GemScorer(24).encode(cls24, pat24, None).numpy(),
        "vlad_L20_c4": VladScorer(20, clusters=4, k_in=8, d_out=16, models_dir=models).encode(
            cls20, pat20, None).numpy(),
        "patch_L24_pca8_g16": project_patches(pat24.numpy(), PCAModel.load(os.path.join(models, "pca_L24.npz")),
                                              8, 1),
        "patch_L24_pca8_g8": project_patches(pat24.numpy(), PCAModel.load(os.path.join(models, "pca_L24.npz")),
                                             8, 2),
    }
    for name, e in exp.items():
        st = FeatureStore(fitted, name)
        assert st.manifest["complete"] is True
        assert st.manifest["tiles_sha1"] == json.load(open(os.path.join(fitted, "map_index.json")))["tiles_sha1"]
        assert st.shape[0] == N_TILES and st.shape[1:] == e.shape[1:], name
        got = np.asarray(st.data, dtype=np.float32)
        np.testing.assert_allclose(got, e, atol=2e-3, err_msg=name)
    assert FeatureStore(fitted, "patch_L24_pca8_g8").manifest["grid"] == [2, 2]
    assert FeatureStore(fitted, "vlad_L20_c4").manifest["vlad"]["k_in"] == 8


def test_resume_after_interruption_is_identical(fitted, tmp_path):
    clean = make_processed(tmp_path / "clean")
    fit_tiny(clean)
    bf.build_features(clean, FakeExtractor(), SPECS, batch=7)

    with pytest.raises(RuntimeError, match="simulated"):
        bf.build_features(fitted, FakeExtractor(fail_on_call=4), SPECS, batch=7)
    prog = json.load(open(os.path.join(fitted, "stores", "cls_L24", "progress.json")))
    assert 0 < prog["rows_done"] < N_TILES
    assert json.load(open(os.path.join(fitted, "stores", "cls_L24", "manifest.json")))["complete"] is False

    status = bf.build_features(fitted, FakeExtractor(), SPECS, batch=7)
    assert set(status.values()) == {"complete"}
    for spec in SPECS:
        a = np.load(os.path.join(fitted, "stores", spec["name"], "data.npy"))
        b = np.load(os.path.join(clean, "stores", spec["name"], "data.npy"))
        np.testing.assert_array_equal(a, b, err_msg=spec["name"])
        assert not os.path.exists(os.path.join(fitted, "stores", spec["name"], "progress.json"))


def test_limit_leaves_stores_incomplete(fitted):
    status = bf.build_features(fitted, FakeExtractor(), SPECS, batch=7, limit=10)
    assert set(status.values()) == {"partial"}
    for spec in SPECS:
        m = json.load(open(os.path.join(fitted, "stores", spec["name"], "manifest.json")))
        assert m["complete"] is False
        assert json.load(open(os.path.join(fitted, "stores", spec["name"], "progress.json")))["rows_done"] == 10
        with pytest.raises(ValueError, match="incomplete"):
            FeatureStore(fitted, spec["name"]).check(m["tiles_sha1"], m["priors_sha1"])
    # a later full run resumes from row 10 and completes the stores
    status = bf.build_features(fitted, FakeExtractor(), SPECS, batch=7)
    assert set(status.values()) == {"complete"}


# ---------------------------------------------------------------- jetson_timing guard
def _fake_tegra(tmp_path):
    p = tmp_path / "nv_tegra_release"
    p.write_text("# R36 (release)\n")
    return str(p)


def test_guard_refuses_when_nvpmodel_missing_on_jetson(tmp_path, monkeypatch):
    monkeypatch.setattr(jt, "TEGRA_RELEASE", _fake_tegra(tmp_path))
    monkeypatch.setattr(jt.shutil, "which", lambda name: None)
    with pytest.raises(jt.GuardError, match="nvpmodel not found"):
        jt.enforce_guard(allow_non_jetson=False)
    # the flag is ignored when the tegra file exists
    with pytest.raises(jt.GuardError):
        jt.enforce_guard(allow_non_jetson=True)
    assert jt.main(["--check-only", "--allow-non-jetson"]) == 2


def test_guard_refuses_locked_clocks_and_wrong_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(jt, "TEGRA_RELEASE", _fake_tegra(tmp_path))
    monkeypatch.setattr(jt.shutil, "which", lambda name: "/usr/sbin/nvpmodel")

    class Done:
        stdout = "NV Power Mode: 15W\n0\n"

    monkeypatch.setattr(jt.subprocess, "run", lambda *a, **k: Done())
    gdir = tmp_path / "devfreq" / "17000000.gpu"
    gdir.mkdir(parents=True)
    (gdir / "min_freq").write_text("306000000\n")
    (gdir / "max_freq").write_text("1000000000\n")
    cdir = tmp_path / "cpufreq"
    cdir.mkdir()
    (cdir / "scaling_min_freq").write_text("729600\n")
    (cdir / "scaling_max_freq").write_text("1497600\n")
    monkeypatch.setattr(jt, "DEVFREQ_GLOB", str(tmp_path / "devfreq" / "17000000.g*"))
    monkeypatch.setattr(jt, "CPU0_FREQ_DIR", str(cdir))
    info = jt.enforce_guard(False)
    assert info["jetson"] is True and info["power_mode"] == "15W"

    Done.stdout = "NV Power Mode: 25W\n"
    with pytest.raises(jt.GuardError, match="25W"):
        jt.enforce_guard(False)

    Done.stdout = "NV Power Mode: 15W\n"
    (gdir / "min_freq").write_text("1000000000\n")       # GPU clock locked
    with pytest.raises(jt.GuardError, match="locked"):
        jt.enforce_guard(False)


def test_guard_passes_with_allow_non_jetson_on_non_jetson(tmp_path, monkeypatch):
    monkeypatch.setattr(jt, "TEGRA_RELEASE", str(tmp_path / "absent"))
    info = jt.enforce_guard(allow_non_jetson=True)
    assert info["label"] == "not a Jetson" and info["jetson"] is False
    assert jt.main(["--check-only", "--allow-non-jetson"]) == 0
    with pytest.raises(jt.GuardError):
        jt.enforce_guard(allow_non_jetson=False)
