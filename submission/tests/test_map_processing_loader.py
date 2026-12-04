"""Tests for map_processing/README.md Jetson inference loader TODOs:
  1. Pre-centred tokens.npy (index['tokens_centred'] + index['level_slices']): pure mmap_mode='r' views,
     no double-centring even when sat_means.npz exists, no full-file isfinite scan, query-side centring intact,
     raises when CENTRE_DESCRIPTORS=False, legacy uncentred path unchanged.
  2. GPU models loaded & warmed up BEFORE opening MapSet / tiles.npy / tokens.npy; XoFTR kept when needed.
  3. PYRAMID_IN_RAM_MAX_MB auto-fallback to mmap_mode='r' on large maps (prevents 16.3 GiB OOM at 10,000 km2).
  4. Multi-tile DEM loading from index['dem'] for both Localiser._t_dem() and PnPRefiner.

    python -m pytest -v tests/test_map_processing_loader.py
"""
import json
import os
import sys
import types

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

from sd import centring, dem as D, localise as L, mapsrc, pnp, settings  # noqa: E402


def _write_query_mean(path, dim, encoder="caevl"):
    mu = np.linspace(-0.2, 0.2, dim, dtype=np.float32)
    path.write_text(json.dumps({"encoder": encoder, "mean": mu.tolist()}))
    return mu


def test_precentred_tokens_use_mmap_no_double_centre(monkeypatch, tmp_path):
    """tokens_centred=True keeps pure mmap_mode='r' slices, skips sat_means subtraction, keeps query mean."""
    dim = 16
    rng = np.random.default_rng(7)
    raw0 = rng.standard_normal((12, dim)).astype(np.float32)
    raw1 = rng.standard_normal((8, dim)).astype(np.float32)
    pre0 = centring.unit(raw0 - raw0.mean(0)).astype(np.float16)
    pre1 = centring.unit(raw1 - raw1.mean(0)).astype(np.float16)
    toks_disk = np.vstack([pre0, pre1])
    tiles = np.zeros((20, 4), dtype=np.float64)
    tiles[:12, 0] = 1.6
    tiles[12:, 0] = 3.2
    tiles[:, 1] = np.linspace(27.0, 27.2, 20)
    tiles[:, 2] = np.linspace(71.4, 71.5, 20)
    np.save(tmp_path / "tiles.npy", tiles)
    np.save(tmp_path / "tokens.npy", toks_disk)
    # Deliberately write non-zero sat_means.npz (as map_processing/embed.py does) to prove NO double-centring!
    np.savez(tmp_path / "sat_means.npz", levels=np.array([1.6, 3.2]),
             means=np.stack([np.ones(dim, np.float32) * 0.5, np.ones(dim, np.float32) * -0.5]))

    qm_path = tmp_path / "qmean.json"
    expected_qmean = _write_query_mean(qm_path, dim, "caevl")
    monkeypatch.setattr(settings, "RETRIEVAL_ENCODER", "caevl")
    monkeypatch.setattr(settings, "CAEVL_QUERY_MEAN", str(qm_path))
    monkeypatch.setattr(settings, "CENTRE_DESCRIPTORS", True)

    # Guard: np.isfinite must NOT be called on the full tokens array (avoids faulting 7.75 GB on Orin)
    orig_isfinite = np.isfinite

    def _forbid_full_isfinite(x, *a, **kw):
        if isinstance(x, np.ndarray) and x.shape == (20, dim):
            raise AssertionError("tokens.npy must not be scanned with np.isfinite when tokens_centred=True")
        return orig_isfinite(x, *a, **kw)

    monkeypatch.setattr(np, "isfinite", _forbid_full_isfinite)

    loc = L.Localiser.__new__(L.Localiser)
    loc.index = {
        "settings": {"RETRIEVAL_ENCODER": "caevl"},
        "tokens_centred": True,
        "level_slices": {"1.6": [0, 12], "3.2": [12, 20]},
    }
    loc.maps = types.SimpleNamespace(sources=[])
    loc.levels = [1.6, 3.2]
    loc.thermal_mean = None
    loc.by_level = {}

    loc._load_tokens(str(tmp_path), tiles, 0.0)

    assert np.allclose(loc.thermal_mean, expected_qmean)
    for g, expected in ((1.6, pre0), (3.2, pre1)):
        lats, lons, view = loc.by_level[g]
        assert isinstance(view, np.memmap), f"level {g} tokens must stay an mmap view"
        assert np.array_equal(np.asarray(view), expected), f"level {g} tokens were altered (double-centred?)"
        assert len(lats) == len(expected) and len(lons) == len(expected)

    # Disabling CENTRE_DESCRIPTORS on pre-centred tokens must raise ValueError
    monkeypatch.setattr(settings, "CENTRE_DESCRIPTORS", False)
    with pytest.raises(ValueError, match="pre-centred"):
        loc._load_tokens(str(tmp_path), tiles, 0.0)


def test_legacy_uncentred_tokens_still_centred(monkeypatch, tmp_path):
    """Without tokens_centred=True, _load_tokens still subtracts sat_means and L2-normalises (backward compat)."""
    dim = 16
    rng = np.random.default_rng(11)
    raw = (rng.standard_normal((10, dim)) + 2.0).astype(np.float16)
    tiles = np.zeros((10, 4), dtype=np.float64)
    tiles[:, 0] = 1.6
    np.save(tmp_path / "tiles.npy", tiles)
    np.save(tmp_path / "tokens.npy", raw)
    mu_sat = raw.astype(np.float32).mean(0)
    np.savez(tmp_path / "sat_means.npz", levels=np.array([1.6]), means=mu_sat[None, :])

    qm_path = tmp_path / "qmean.json"
    _write_query_mean(qm_path, dim, "caevl")
    monkeypatch.setattr(settings, "RETRIEVAL_ENCODER", "caevl")
    monkeypatch.setattr(settings, "CAEVL_QUERY_MEAN", str(qm_path))
    monkeypatch.setattr(settings, "CENTRE_DESCRIPTORS", True)

    loc = L.Localiser.__new__(L.Localiser)
    loc.index = {"settings": {"RETRIEVAL_ENCODER": "caevl"}}
    loc.maps = types.SimpleNamespace(sources=[])
    loc.levels = [1.6]
    loc.thermal_mean = None
    loc.by_level = {}

    loc._load_tokens(str(tmp_path), tiles, 0.0)
    expected = centring.unit(raw.astype(np.float32) - mu_sat).astype(settings.TOKENS_DTYPE)
    assert np.array_equal(loc.by_level[1.6][2], expected)


@pytest.mark.parametrize("schedule,expect_xoftr", [("legacy_final", True), ("t9", False), ("t11", False)])
def test_gpu_models_loaded_before_maps_and_tokens(monkeypatch, tmp_path, schedule, expect_xoftr):
    """GPU models + warmup must execute BEFORE MapSet.from_index and _load_tokens; XoFTR kept when needed."""
    import sd.disklg as disklg_mod

    np.save(tmp_path / "tiles.npy", np.array([[1.6, 27.1, 71.45, 1.0]], dtype=np.float64))
    events = []

    monkeypatch.setattr(L, "load_index", lambda pre: {"settings": {"RETRIEVAL_ENCODER": settings.RETRIEVAL_ENCODER}})
    monkeypatch.setattr(L, "make_encoder", lambda device="auto": (events.append("encoder"), "ENC")[1])
    monkeypatch.setattr(L, "XoFTRMatcher", lambda **kw: (events.append("xoftr"), "XOFTR")[1])
    monkeypatch.setattr(disklg_mod, "DiskLG", lambda *a, **kw: (events.append("disklg"), "DISKLG")[1])
    monkeypatch.setattr(L, "warmup", lambda enc, m, log_fn=print: events.append(f"warmup:{m}"))
    monkeypatch.setattr(L.MapSet, "from_index", staticmethod(
        lambda idx, m, p: (events.append("maps"), types.SimpleNamespace(sources=[]))[1]
    ))
    monkeypatch.setattr(L.Localiser, "_load_tokens", lambda self, pre, tiles, t: events.append("tokens"))
    monkeypatch.setattr(L, "make_reranker", lambda *a, **kw: None)
    monkeypatch.setattr(L, "make_dsmac", lambda *a, **kw: None)
    monkeypatch.setattr(L, "pick_device", lambda d="auto": "cpu")
    monkeypatch.setattr(L.Localiser, "_t_dem", classmethod(lambda cls, *a, **kw: cls._FlatDem()))
    monkeypatch.setattr(settings, "FINE_SCHEDULE", schedule)
    monkeypatch.setattr(settings, "PNP", False)

    loc = L.Localiser(preprocess_dir=str(tmp_path), map_dir=str(tmp_path), device="cpu")
    assert (loc.matcher is not None) == expect_xoftr
    maps_idx = events.index("maps")
    tokens_idx = events.index("tokens")
    for gpu_ev in [e for e in events if e.startswith(("encoder", "xoftr", "disklg", "warmup:"))]:
        assert events.index(gpu_ev) < maps_idx < tokens_idx, f"{gpu_ev} loaded after maps/tokens: {events}"


def test_pyramid_in_ram_max_mb_cap(monkeypatch, tmp_path, capsys):
    """MapSet.from_index auto-switches to mmap_mode='r' when total pyramid bytes exceed PYRAMID_IN_RAM_MAX_MB."""
    import rasterio
    from rasterio.transform import from_origin

    rng = np.random.default_rng(2)
    W = H = 1024
    tif = tmp_path / "scene.tif"
    with rasterio.open(tif, "w", driver="GTiff", width=W, height=H, count=1, dtype="uint16", nodata=0,
                       crs="EPSG:32642", transform=from_origin(735400.0, 3014400.0, 0.28, 0.28), tiled=True) as ds:
        ds.write(rng.integers(1, 4000, (1, H, W), dtype=np.uint16))
    p4 = tmp_path / "m0_d4.npy"
    np.save(p4, rng.integers(1, 255, (H // 4, W // 4), dtype=np.uint8))   # ~64 KiB
    idx = {"maps": [{"file": "scene.tif", "stretch": [100.0, 3000.0], "pyramid": {"4": "m0_d4.npy"}}]}

    monkeypatch.setattr(settings, "PYRAMID_IN_RAM", True)
    # Large cap: loads into RAM
    monkeypatch.setattr(settings, "PYRAMID_IN_RAM_MAX_MB", 10)
    ms_ram = mapsrc.MapSet.from_index(idx, str(tmp_path), str(tmp_path))
    assert not isinstance(ms_ram.sources[0].pyramid[4], np.memmap)

    # Tiny cap (0.01 MiB < 64 KiB): warns and falls back to mmap_mode='r' with bit-identical render
    monkeypatch.setattr(settings, "PYRAMID_IN_RAM_MAX_MB", 0.01)
    ms_mm = mapsrc.MapSet.from_index(idx, str(tmp_path), str(tmp_path))
    assert isinstance(ms_mm.sources[0].pyramid[4], np.memmap)
    err = capsys.readouterr().err
    assert "WARNING:" in err and "PYRAMID_IN_RAM_MAX_MB" in err

    lat0, lon0 = ms_ram.sources[0].bounds_wgs84[1] + 0.001, ms_ram.sources[0].bounds_wgs84[0] + 0.001
    i0, v0 = ms_ram.render(lat0, lon0, 2.0, 128, 128)
    i1, v1 = ms_mm.render(lat0, lon0, 2.0, 128, 128)
    assert np.array_equal(i0, i1) and np.array_equal(v0, v1)


def _write_dem_tif(path, lon_min, lat_max, elev_m, w=20, h=20, deg=0.05):
    import rasterio
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(lon_min, lat_max, deg, deg)) as ds:
        ds.write(np.full((1, h, w), elev_m, dtype=np.float32))


def test_multitile_dem_from_index_for_ttiers_and_pnp(monkeypatch, tmp_path):
    """Both Localiser._t_dem() and PnPRefiner load multi-tile DEMs from index['dem'] with exact tile routing."""
    dem_dir = tmp_path / "dem"
    dem_dir.mkdir()
    # Two adjacent 1x1 deg tiles: tile A lon=[75,76], lat=[33,34] (elev 200 m); tile B lon=[76,77], lat=[33,34] (350 m)
    _write_dem_tif(dem_dir / "tile_a.tif", 75.0, 34.0, 200.0)
    _write_dem_tif(dem_dir / "tile_b.tif", 76.0, 34.0, 350.0)

    index = {"dem": [{"file": "dem/tile_a.tif"}, {"file": "dem/tile_b.tif"}]}
    # Point legacy PNP_DEM at a nonexistent file to prove index['dem'] takes precedence
    monkeypatch.setattr(settings, "PNP_DEM", str(tmp_path / "nonexistent_pokhran.tif"))

    # 1. Localiser T-tier multi-tile DEM
    loc = L.Localiser.__new__(L.Localiser)
    loc.tdem = loc._t_dem(index=index, preprocess_dir=str(tmp_path))
    loc.tdem_bounds = loc._dem_bounds(loc.tdem)
    loc._tdem_oob_warned = False
    assert isinstance(loc.tdem, D.MultiDemSampler)
    assert loc.tdem_bounds == pytest.approx((75.0, 33.0, 77.0, 34.0))

    # Scalar & vectorized sampling across both tiles
    assert loc.tdem.sample(33.5, 75.5) == pytest.approx(200.0)
    assert loc.tdem.sample(33.5, 76.5) == pytest.approx(350.0)
    arr = loc.tdem.sample(np.array([33.5, 33.5]), np.array([75.5, 76.5]))
    assert np.allclose(arr, [200.0, 350.0])

    # In-bounds vs out-of-bounds checks
    assert loc._t_dem_for(33.5, 75.5)[1:] == (True, "ok")
    assert loc._t_dem_for(33.5, 76.5)[1:] == (True, "ok")
    assert loc._t_dem_for(27.1, 71.45)[1:] == (False, "out_of_bounds")

    # 2. PnPRefiner multi-tile DEM (ignores Pokhran PNP_DEM_BBOX when loaded from index['dem'])
    refiner = pnp.PnPRefiner(log=lambda *a: None, index=index, preprocess_dir=str(tmp_path))
    assert isinstance(refiner.dem, D.MultiDemSampler)
    assert refiner.dem_for(33.5, 75.5) is refiner.dem
    assert refiner.dem_for(33.5, 76.5) is refiner.dem
    assert refiner.dem_for(27.1, 71.45) is None


def test_build_run_end_to_end_feeds_localiser_mmap_and_dem(monkeypatch, tmp_path):
    """sd.build.run (code/preprocess -> sd/map_proc) builds newest-first maps, dem/, pre-centred mmap tokens,
    and passes verification, then loads cleanly into Localiser & PnPRefiner with pure mmap views and auto DEM."""
    import rasterio
    from rasterio.transform import from_origin
    import torch
    from sd import build
    from sd.map_proc.encoders import CaevlCNN

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    out_dir = tmp_path / "artefacts"

    rng = np.random.default_rng(42)
    W = H = 640
    # Two dated overlapping scenes: newer 20240316 must sort BEFORE older 20230310
    prof = dict(driver="GTiff", width=W, height=H, count=1, dtype="uint16", nodata=0,
                crs="EPSG:32643", transform=from_origin(500000.0, 3700000.0, 1.0, 1.0))
    for name in ("cartosat3_pan_20230310_old.tif", "cartosat3_pan_20240316_new.tif"):
        with rasterio.open(raw_dir / name, "w", **prof) as ds:
            ds.write(rng.integers(200, 1800, (1, H, W), dtype=np.uint16))

    # One DEM tile covering the UTM 43N scene (~lat 33.43, lon 75.0)
    _write_dem_tif(raw_dir / "Copernicus_DSM_N33_E075_DEM.tif", 74.5, 34.0, 425.0, w=20, h=20, deg=0.05)

    # Tiny valid CaevlCNN checkpoint
    ckpt_path = tmp_path / "caevl.pt"
    net = CaevlCNN(size=256, width=8, latent=32)
    torch.save({"config": net.config(), "encoder": net.state_dict()}, ckpt_path)
    qm_path = tmp_path / "caevl_qmean.json"
    _write_query_mean(qm_path, 32, "caevl")

    monkeypatch.setattr(settings, "RETRIEVAL_ENCODER", "caevl")
    monkeypatch.setattr(settings, "CAEVL_WEIGHTS", str(ckpt_path))
    monkeypatch.setattr(settings, "CAEVL_QUERY_MEAN", str(qm_path))
    monkeypatch.setattr(settings, "TILE_GSD_LEVELS", (1.6, 3.2))
    monkeypatch.setattr(settings, "PYRAMID_FACTORS", (4, 8))
    monkeypatch.setattr(settings, "PREPROCESS_WORKERS", 2)
    monkeypatch.setattr(settings, "PREPROCESS_COPY_WORKERS", 2)
    monkeypatch.setattr(settings, "PREPROCESS_PYR_WORKERS", 2)
    monkeypatch.setattr(settings, "PREPROCESS_BATCH_SIZE", 8)
    monkeypatch.setattr(settings, "PREPROCESS_VERIFY", True)
    monkeypatch.setattr(settings, "PNP_DEM", str(tmp_path / "missing_pokhran.tif"))

    idx = build.run(map_dir=str(raw_dir), out_dir=str(out_dir), device="cpu", copy_map=True)

    # 1. Newest scene first + DEM separated from satellite maps
    assert [m["file"] for m in idx["maps"]] == ["cartosat3_pan_20240316_new.tif", "cartosat3_pan_20230310_old.tif"]
    assert len(idx["dem"]) == 1 and idx["dem"][0]["file"] == "dem/Copernicus_DSM_N33_E075_DEM.tif"
    assert idx["tokens_centred"] is True and idx["level_slices"]

    # 2. Localiser loads pre-centred mmap views + auto DEM from index['dem']
    tiles = np.load(out_dir / "tiles.npy")
    loc = L.Localiser.__new__(L.Localiser)
    loc.index = idx
    loc.maps = mapsrc.MapSet.from_index(idx, str(out_dir / "map"), str(out_dir))
    loc.levels = sorted(set(float(g) for g in tiles[:, 0]))
    loc.thermal_mean = None
    loc.by_level = {}
    loc._load_tokens(str(out_dir), tiles, 0.0)
    assert all(isinstance(v[2], np.memmap) for v in loc.by_level.values())

    loc.tdem = loc._t_dem(idx, str(out_dir))
    loc.tdem_bounds = loc._dem_bounds(loc.tdem)
    loc._tdem_oob_warned = False
    assert loc._t_dem_for(33.43, 75.0)[1:] == (True, "ok")
    assert loc.tdem.sample(33.43, 75.0) == pytest.approx(425.0)

    refiner = pnp.PnPRefiner(log=lambda *a: None, index=idx, preprocess_dir=str(out_dir))
    assert refiner.dem_for(33.43, 75.0) is not None


def test_10k_safe_defaults_and_scenes_index_date_sort(tmp_path):
    """10,000 km2-safe defaults: PYRAMID_IN_RAM is False, PREPROCESS_PRE_CENTRE is True; scenes_index.csv sorts newest-first."""
    import rasterio
    from rasterio.transform import from_origin
    from sd.map_proc.raster_ops import discover_rasters

    assert settings.PYRAMID_IN_RAM is False
    assert settings.PREPROCESS_PRE_CENTRE is True
    assert settings.MAP_PAGECACHE_DROP is True
    assert settings.NUMPY_HUGEPAGE is False

    raw = tmp_path / "cartosat"
    for folder in ("scene_old", "scene_mid", "scene_new"):
        d = raw / folder
        d.mkdir(parents=True)
        with rasterio.open(d / "BAND.tif", "w", driver="GTiff", width=64, height=64, count=1, dtype="uint16",
                           crs="EPSG:32642", transform=from_origin(735000.0, 3014000.0, 1.0, 1.0)) as ds:
            ds.write(np.ones((1, 64, 64), dtype=np.uint16))
    (raw / "scenes_index.csv").write_text(
        "folder,product_id,date_of_pass\n"
        "scene_old,1,11-Dec-2021\n"
        "scene_mid,2,10-Mar-2023\n"
        "scene_new,3,27-Mar-2024\n"
    )
    sats, dems = discover_rasters(str(raw))
    assert dems == []
    assert sats == ["scene_new/BAND.tif", "scene_mid/BAND.tif", "scene_old/BAND.tif"]

