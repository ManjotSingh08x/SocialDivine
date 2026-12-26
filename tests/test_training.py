"""End-to-end verification suite for the unified scripts/train/ training pipeline.

Covers:
  1. TOML/preset/CLI config precedence, anti-leakage bbox/frame-CSV exclusion, buffered spatial val split.
  2. Multi-region prepare_region_data (DEFLATE tiling, d4..d256 pyramids, SharedDemMosaic + FlatDem,
     zero-GeoTIFF-read ShardPatchStore, disjoint hard-distractor anchor lookup).
  3. 3,000 m AGL + 22 deg steep-bank 3D DEM raymarch, Pass-1/Pass-2 <0.5 px round-trip correspondence,
     verbatim thermal views (raw/ff_clahe/ff_dde), and strict 3-zone cloud visibility masks.
  4. Coarse CAEVL/MixVPR invariants (LocalConvExpander 8x8 equivariance, masked_local_vicreg_loss zero
     cloud gradients, frozen MixVPREncoder BN stat invariance, 1-step export & query_mean SHA round-trip).
  5. Fine DISK (path_up) -> LightGlue chain (native bf16 SDPA without .half() downcast, gt_assignment_3d
     cloud-to-dustbin, 0.40x negative weight at batch_size=1, DISK.from_pretrained & DiskLG round-trip).
  6. LocalCheckpointManager atomic .part -> replace writes, rolling keep_last_n pruning, milestones,
     best/export saving, and latest checkpoint resolution.
  7. run_finetune.py CLI (--dry-run sequential/parallel/gpu-map, lightglue,disk DAG enforcement)
     and neutral-naming source hygiene across scripts/train/.
"""
from __future__ import annotations

import base64
import csv
import getpass
import json
import math
import re
import signal
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
rasterio = pytest.importorskip("rasterio")
torch = pytest.importorskip("torch")
pytest.importorskip("scipy")
pytest.importorskip("kornia")
import torch.nn as nn
import torch.nn.functional as F
from rasterio.transform import from_bounds

from scripts.train import run_finetune, train_coarse, train_disk, train_lightglue
from scripts.train.geo_config import (
    BBoxRule,
    GeoRegionConfig,
    assign_spatial_val_split,
    build_frozen_manifest,
    filter_points_by_regions,
    load_toml_config,
    m_per_deg,
)
from scripts.train.prepare_data import (
    FlatDem,
    PreparedDataHandle,
    ShardPatchStore,
    SharedDemMosaic,
    prepare_region_data,
    sample_hard_distractor_anchor,
)
from scripts.train.settings import (
    LightGlueTrainConfig,
    LocalCheckpointManager,
    PhysicsConfig,
    RunConfig,
    apply_preset,
    atomic_torch_save,
    atomic_write_json,
    sha256_file,
)
from scripts.train.sim_physics import (
    R_BODY_FROM_CAM,
    FinePair,
    body_to_ned,
    generate_fine_pair,
    generate_negative_fine_pair,
    make_pinhole_K,
    place_camera_for_footprint,
    raymarch_dem_perspective,
    synthesize_thermal_and_clouds,
)
from thermal_geoloc import centring as geoloc_centring
from thermal_geoloc.caevl import load_encoder as geoloc_load_encoder
from thermal_geoloc.disklg import DiskLG
from thermal_geoloc.disklg.disk import DISK
from thermal_geoloc.mixvpr import MixVPREncoder
from thermal_geoloc.thermal_preproc import restore_thermal_frame

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TRAIN_DIR = _REPO_ROOT / "scripts" / "train"


# ---- Synthetic Raster, DEM & Signal-Restore Helpers ----------------------------------------------


def _make_textured_uint8(h: int, w: int, seed: int = 0) -> np.ndarray:
    """Fast deterministic multi-scale textured grayscale uint8 map in [20, 225] (no nodata/clouds)."""
    rng = np.random.default_rng(seed)
    x = np.arange(w, dtype=np.float32)
    y = np.arange(h, dtype=np.float32)
    p1 = np.sin(x / 11.0 + 0.3)[None, :] * np.cos(y / 13.0 - 0.2)[:, None]
    p2 = np.sin((x * 0.037))[None, :] + np.cos((y * 0.041))[:, None]
    grid = ((((x.astype(np.int32) // 48) + (y.astype(np.int32) // 48)[:, None]) & 1) * 2 - 1).astype(np.float32)
    roads = (((x.astype(np.int32) % 97) < 4)[None, :] | ((y.astype(np.int32) % 89) < 4)[:, None]).astype(np.float32)
    gh, gw = max(16, h // 8), max(16, w // 8)
    coarse = rng.uniform(-1.0, 1.0, size=(gh, gw)).astype(np.float32)
    fine = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_NEAREST)
    img = 122.0 + 36.0 * p1 + 22.0 * p2 + 24.0 * grid + 34.0 * roads + 18.0 * fine
    return np.clip(np.rint(img), 20.0, 225.0).astype(np.uint8)


def _write_geotiff_u8(path: Path, arr: np.ndarray, bounds_wgs84: Tuple[float, float, float, float]) -> None:
    h, w = arr.shape
    tf = from_bounds(*bounds_wgs84, width=w, height=h)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=tf,
        nodata=0,
    ) as ds:
        ds.write(arr, 1)


def _analytic_dem(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth rugged analytical terrain (z_m, dz_dEast, dz_dNorth) centered at (lat0, lon0)."""
    m_lat, m_lon = m_per_deg(lat0)
    east = (np.asarray(lon, dtype=np.float64) - float(lon0)) * m_lon
    north = (np.asarray(lat, dtype=np.float64) - float(lat0)) * m_lat
    k = 2.0 * math.pi / 3000.0
    amp = 55.0
    z = 500.0 + 0.12 * east - 0.09 * north + amp * np.sin(k * east) * np.cos(k * north)
    dz_de = 0.12 + amp * k * np.cos(k * east) * np.cos(k * north)
    dz_dn = -0.09 - amp * k * np.sin(k * east) * np.sin(k * north)
    return z, dz_de, dz_dn


def _write_dem_geotiff(
    path: Path,
    bounds_wgs84: Tuple[float, float, float, float],
    lat0: float,
    lon0: float,
    res_m: float = 30.0,
) -> None:
    w, s, e, n = bounds_wgs84
    m_lat, m_lon = m_per_deg(0.5 * (s + n))
    width = max(32, int(math.ceil((e - w) * m_lon / res_m)))
    height = max(32, int(math.ceil((n - s) * m_lat / res_m)))
    tf = from_bounds(w, s, e, n, width=width, height=height)
    cols = np.arange(width, dtype=np.float64) + 0.5
    rows = np.arange(height, dtype=np.float64) + 0.5
    lons = tf.c + cols * tf.a
    lats = tf.f + rows * tf.e
    lon_g, lat_g = np.meshgrid(lons, lats)
    z, _, _ = _analytic_dem(lat_g, lon_g, lat0, lon0)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=tf,
        nodata=-9999.0,
    ) as ds:
        ds.write(z.astype(np.float32), 1)


def _restore_signals(prev: Dict[int, Any]) -> None:
    for sig_num, handler in prev.items():
        try:
            signal.signal(sig_num, handler)
        except (ValueError, OSError):
            pass


def _save_signals() -> Dict[int, Any]:
    out: Dict[int, Any] = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            out[int(sig)] = signal.getsignal(sig)
        except (ValueError, OSError):
            pass
    return out


@pytest.fixture(scope="module")
def prepared_two_region_env(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Any]:
    """Build a reusable 2-region synthetic satellite + rugged DEM dataset and run prepare_region_data."""
    base = tmp_path_factory.mktemp("prepared_two_region")
    map_dir = base / "raw_maps"
    work_dir = base / "work"
    map_dir.mkdir(parents=True, exist_ok=True)

    # Region 0: 4096x4096 at 2.0 m/px (~8.192 km x 8.192 km) -> builds full d4..d256 pyramids + rugged DEM
    lat0, lon0 = 45.0, 10.0
    m_lat0, m_lon0 = m_per_deg(lat0)
    span0_m = 4096 * 2.0
    dlat0 = (0.5 * span0_m) / m_lat0
    dlon0 = (0.5 * span0_m) / m_lon0
    bounds0 = (lon0 - dlon0, lat0 - dlat0, lon0 + dlon0, lat0 + dlat0)

    sat0 = _make_textured_uint8(4096, 4096, seed=11)
    _write_geotiff_u8(map_dir / "region0_sat.tif", sat0, bounds0)

    pad_m = 2500.0
    dem_bounds0 = (
        bounds0[0] - pad_m / m_lon0,
        bounds0[1] - pad_m / m_lat0,
        bounds0[2] + pad_m / m_lon0,
        bounds0[3] + pad_m / m_lat0,
    )
    _write_dem_geotiff(map_dir / "region0_dem.tif", dem_bounds0, lat0=lat0, lon0=lon0, res_m=30.0)

    # Region 1: 512x512 at 2.0 m/px (~1.024 km), placed ~110 km East with NO overlapping DEM -> FlatDem fallback
    lat1, lon1 = 45.0, 11.40
    m_lat1, m_lon1 = m_per_deg(lat1)
    span1_m = 512 * 2.0
    dlat1 = (0.5 * span1_m) / m_lat1
    dlon1 = (0.5 * span1_m) / m_lon1
    bounds1 = (lon1 - dlon1, lat1 - dlat1, lon1 + dlon1, lat1 + dlat1)
    sat1 = _make_textured_uint8(512, 512, seed=29)
    _write_geotiff_u8(map_dir / "region1_sat.tif", sat1, bounds1)

    cfg = apply_preset(RunConfig(), "smoke_cpu")
    cfg.data_prep.copy_maps = True
    cfg.data_prep.pyramid_factors = (4, 8, 16, 32, 64, 128, 256)
    cfg.data_prep.storage_mode = "shard_cache"
    cfg.data_prep.shard_target_count = 48
    cfg.data_prep.shard_size = 16
    cfg.data_prep.shard_patch_px = 256
    cfg.data_prep.cell_spacing_m = 250.0
    cfg.data_prep.use_shm_if_fits_gb = 0.0
    cfg.data_prep.num_prep_workers = 2

    geo_cfg = GeoRegionConfig(val_block_km=3.0, val_fraction=0.20, val_seed=42)
    summary = prepare_region_data(
        map_dir=str(map_dir),
        work_dir=str(work_dir),
        cfg=cfg,
        geo_cfg=geo_cfg,
        force=True,
        log=lambda _m: None,
    )

    return {
        "map_dir": map_dir,
        "work_dir": work_dir,
        "cfg": cfg,
        "geo_cfg": geo_cfg,
        "summary": summary,
        "lat0": lat0,
        "lon0": lon0,
        "bounds0": bounds0,
        "lat1": lat1,
        "lon1": lon1,
        "bounds1": bounds1,
    }


# ---- Test 1: Config Precedence, Anti-Leakage Filtering & Spatial Split ---------------------------


def test_geo_config_and_bbox_exclusion(tmp_path: Path) -> None:
    example_toml = _TRAIN_DIR / "config.example.toml"
    assert example_toml.is_file()

    # 1. Parse config.example.toml + verify CLI override precedence
    cfg, geo_cfg = load_toml_config(
        str(example_toml),
        cli_overrides={
            "preset": "single_gpu",
            "seed": 99,
            "disk.steps": 123,
            "geo.val_block_km": 12.0,
            "checkpoint.keep_last_n": 5,
        },
    )
    assert cfg.run_name == "thermal_geoloc_train_v1"
    assert cfg.preset == "single_gpu"
    assert cfg.seed == 99
    assert cfg.disk.steps == 123
    assert cfg.checkpoint.keep_last_n == 5
    assert geo_cfg.val_block_km == 12.0
    assert cfg.data_prep.val_block_km == 12.0

    # Verify strict 4-level precedence: defaults -> preset -> TOML -> CLI
    custom_toml = tmp_path / "custom.toml"
    custom_toml.write_text(
        "[run]\npreset = 'smoke_cpu'\nseed = 7\n[disk]\nsteps = 777\n",
        encoding="utf-8",
    )
    cfg_toml, _ = load_toml_config(str(custom_toml))
    assert cfg_toml.preset == "smoke_cpu"
    assert cfg_toml.disk.batch_size == 2  # from smoke_cpu preset
    assert cfg_toml.disk.steps == 777     # TOML beats preset (10)

    cfg_cli, geo_cli = load_toml_config(str(custom_toml), cli_overrides={"disk.steps": 42})
    assert cfg_cli.disk.steps == 42       # CLI beats TOML (777)

    man1 = build_frozen_manifest(cfg_cli, geo_cli, toml_path=str(custom_toml))
    man2 = build_frozen_manifest(cfg_cli, geo_cli, toml_path=str(custom_toml))
    assert len(man1["manifest_sha256"]) == 64
    assert man1["manifest_sha256"] == man2["manifest_sha256"]

    # 2. filter_points_by_regions: include_bboxes + expanded exclude_bboxes + dynamic AGL exclude_frames_csv
    lat_ref = 45.0
    m_lat, m_lon = m_per_deg(lat_ref)

    frames_csv = tmp_path / "heldout_frames.csv"
    with open(frames_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame_id", "gt_lat", "gt_lon", "agl_m"])
        w.writerow(["low_alt", 45.25, 10.20, 200.0])
        w.writerow(["high_alt", 45.25, 10.75, 2500.0])

    g_rules = GeoRegionConfig(
        include_bboxes=(BBoxRule("inc", (10.0, 44.5, 11.0, 45.5), buffer_km=0.0),),
        exclude_bboxes=(BBoxRule("exc", (10.40, 44.90, 10.50, 45.00), buffer_km=2.0),),
        exclude_frames_csv=(str(frames_csv),),
        exclude_frame_base_radius_m=1000.0,
        exclude_frame_tan_fov_deg=45.0,
        exclude_frame_margin_m=200.0,
    )
    fp_r = 1000.0
    pts_lat = np.array(
        [
            44.20,                    # 0: outside include bbox -> False
            44.95,                    # 1: inside exclude bbox -> False
            45.00 + 2500.0 / m_lat,   # 2: 2.5 km north of exclude bbox (< 3.0 km expansion) -> False
            45.00 + 3500.0 / m_lat,   # 3: 3.5 km north of exclude bbox (> 3.0 km expansion) -> True
            45.25,                    # 4: 2.1 km east of low_alt frame (< 2.4 km r) -> False
            45.25,                    # 5: 2.7 km east of low_alt frame (> 2.4 km r) -> True
            45.25,                    # 6: 4.2 km east of high_alt frame (< 4.7 km r) -> False
            45.25,                    # 7: 5.2 km east of high_alt frame (> 4.7 km r) -> True
        ],
        dtype=np.float64,
    )
    pts_lon = np.array(
        [
            10.50,
            10.45,
            10.45,
            10.45,
            10.20 + 2100.0 / m_lon,
            10.20 + 2700.0 / m_lon,
            10.75 + 4200.0 / m_lon,
            10.75 + 5200.0 / m_lon,
        ],
        dtype=np.float64,
    )
    keep = filter_points_by_regions(pts_lat, pts_lon, g_rules, footprint_radius_m=fp_r)
    assert keep.tolist() == [False, False, False, True, False, True, False, True]

    # Missing exclude_frames_csv must raise (never silently bypass exclusion)
    bad_geo = GeoRegionConfig(exclude_frames_csv=(str(tmp_path / "does_not_exist.csv"),))
    with pytest.raises(FileNotFoundError):
        filter_points_by_regions(np.array([45.0]), np.array([10.5]), bad_geo)

    # 3. assign_spatial_val_split metric buffer separation: min_dist(train, val) >= buffer_m
    buffer_m = 2500.0
    xs_m = np.linspace(0.0, 56_000.0, 38)
    ys_m = np.linspace(0.0, 56_000.0, 38)
    em, nm = np.meshgrid(xs_m, ys_m)
    grid_lats = (lat_ref + nm / m_lat).ravel()
    grid_lons = (10.2 + em / m_lon).ravel()

    split_code, block_ids = assign_spatial_val_split(
        grid_lats,
        grid_lons,
        val_block_km=10.0,
        val_fraction=0.20,
        seed=42,
        buffer_m=buffer_m,
    )
    tr = split_code == 0
    va = split_code == 1
    bf = split_code == -1
    assert tr.any() and va.any() and bf.any()
    assert np.intersect1d(block_ids[tr], block_ids[va]).size == 0

    mid_m_lat, mid_m_lon = m_per_deg(float(np.mean(grid_lats)))
    dn = (grid_lats[tr, None] - grid_lats[None, va]) * mid_m_lat
    de = (grid_lons[tr, None] - grid_lons[None, va]) * mid_m_lon
    min_dist_m = float(np.hypot(dn, de).min())
    assert min_dist_m >= buffer_m, f"Train/val separation {min_dist_m:.1f} m < buffer {buffer_m:.1f} m"

    split_code2, block_ids2 = assign_spatial_val_split(
        grid_lats, grid_lons, val_block_km=10.0, val_fraction=0.20, seed=42, buffer_m=buffer_m
    )
    assert np.array_equal(split_code, split_code2)
    assert np.array_equal(block_ids, block_ids2)


# ---- Test 2: Multi-Region Data Prep, DEM Mosaic + FlatDem, ShardPatchStore & Distractors ---------


def test_prepare_data_multi_region_and_shard_store(
    prepared_two_region_env: Dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    summary = prepared_two_region_env["summary"]
    work_dir = prepared_two_region_env["work_dir"]
    lat0 = prepared_two_region_env["lat0"]
    lon0 = prepared_two_region_env["lon0"]
    bounds0 = prepared_two_region_env["bounds0"]

    regions = summary["regions"]
    assert len(regions) == 2

    eff_map_dir = Path(summary["effective_map_dir"])
    full_pyr_found = False
    for ent in summary["maps"]:
        tif_path = eff_map_dir / ent["file"]
        assert tif_path.is_file()
        with rasterio.open(tif_path) as ds:
            assert ds.profile.get("tiled") is True
            assert ds.compression is not None and ds.compression.name.lower() == "deflate"
            assert ds.block_shapes[0] == (256, 256)
        if ent["shape"] == [4096, 4096]:
            expected_factors = {"4", "8", "16", "32", "64", "128", "256"}
            assert set(ent["pyramid"].keys()) == expected_factors
            for rel_p in ent["pyramid"].values():
                assert (Path(summary["prep_dir"]) / rel_p).is_file()
            full_pyr_found = True
    assert full_pyr_found

    handle = PreparedDataHandle.open(str(work_dir))
    dem_regs = [r for r in regions if not r["dem_is_flat"]]
    flat_regs = [r for r in regions if r["dem_is_flat"]]
    assert len(dem_regs) == 1 and len(flat_regs) == 1

    dem = handle.open_dem(dem_regs[0]["region_id"])
    assert isinstance(dem, SharedDemMosaic)
    assert dem.coverage_pct > 95.0

    w0, s0, e0, n0 = bounds0
    test_lats = np.linspace(s0 + 0.2 * (n0 - s0), n0 - 0.2 * (n0 - s0), 7) + 1.37e-5
    test_lons = np.linspace(w0 + 0.2 * (e0 - w0), e0 - 0.2 * (e0 - w0), 7) + 2.19e-5
    z_got, dz_de_got, dz_dn_got = dem.sample_with_grad(test_lats, test_lons)
    z_ref, dz_de_ref, dz_dn_ref = _analytic_dem(test_lats, test_lons, lat0, lon0)
    assert float(np.max(np.abs(z_got - z_ref))) < 1.0
    assert float(np.max(np.abs(dz_de_got - dz_de_ref))) < 0.02
    assert float(np.max(np.abs(dz_dn_got - dz_dn_ref))) < 0.02

    m_lat, m_lon = m_per_deg(lat0)
    eps_m = 0.5
    fd_de = (dem.sample(test_lats, test_lons + eps_m / m_lon) - dem.sample(test_lats, test_lons - eps_m / m_lon)) / (2.0 * eps_m)
    fd_dn = (dem.sample(test_lats + eps_m / m_lat, test_lons) - dem.sample(test_lats - eps_m / m_lat, test_lons)) / (2.0 * eps_m)
    assert float(np.median(np.abs(dz_de_got - fd_de))) < 1e-3
    assert float(np.median(np.abs(dz_dn_got - fd_dn))) < 1e-3

    flat_dem = handle.open_dem(flat_regs[0]["region_id"])
    assert isinstance(flat_dem, FlatDem)
    assert flat_dem.sample(45.0, 11.40) == 0.0
    assert flat_dem.sample_with_grad(45.0, 11.40) == (0.0, 0.0, 0.0)

    store = handle.open_store(split="train", storage_mode="shard_cache")
    assert isinstance(store, ShardPatchStore)
    assert len(store) > 0

    def _forbid_rasterio_open(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("ShardPatchStore must not perform any rasterio/GeoTIFF reads")

    monkeypatch.setattr(rasterio, "open", _forbid_rasterio_open)
    for idx in range(min(8, len(store))):
        s = store.get_sample(idx)
        assert s["sat_f32"].shape == (256, 256) and s["sat_f32"].dtype == np.float32
        assert s["valid"].shape == (256, 256) and s["valid"].dtype == np.bool_
        assert s["dem_rel_m"].shape == (256, 256) and s["dem_rel_m"].dtype == np.float32
        assert np.isfinite(s["sat_f32"]).all() and np.isfinite(s["dem_rel_m"]).all()

    anc = handle.load_anchors()
    rid_dem = int(dem_regs[0]["region_id"])
    r0_train = np.flatnonzero((anc["region_id"] == rid_dem) & (anc["split"] == 0))
    assert r0_train.size >= 20
    rng = np.random.default_rng(123)
    checked = 0
    for q_idx in r0_train[:: max(1, r0_train.size // 10)]:
        d_idx = sample_hard_distractor_anchor(
            anc["lat"],
            anc["lon"],
            anc["region_id"],
            anc["split"],
            query_lat=float(anc["lat"][q_idx]),
            query_lon=float(anc["lon"][q_idx]),
            region_id=rid_dem,
            split=0,
            rng=rng,
            min_dist_m=1000.0,
            max_dist_m=5000.0,
        )
        assert d_idx is not None
        assert d_idx != int(q_idx)
        assert int(anc["region_id"][d_idx]) == rid_dem
        assert int(anc["split"][d_idx]) == 0
        ml, mn = m_per_deg(float(anc["lat"][q_idx]))
        dist_m = math.hypot(
            (float(anc["lat"][d_idx]) - float(anc["lat"][q_idx])) * ml,
            (float(anc["lon"][d_idx]) - float(anc["lon"][q_idx])) * mn,
        )
        assert 1000.0 <= dist_m <= 5000.0
        checked += 1
    assert checked >= 5


# ---- Test 3: 3D DEM Raymarch (3,000 m + 22 deg), Round-Trip Correspondences & Cloud Zones --------


def _measure_roundtrip_error_px(pair: FinePair) -> Tuple[np.ndarray, int]:
    """Compute round-trip pixel error ||corr_1to0(corr_0to1(u0, v0)) - (u0, v0)|| on smooth interior."""
    h1, w1 = pair.img1.shape[:2]
    c01 = pair.corr_0to1
    c10 = pair.corr_1to0

    fin01 = pair.vis_pos0 & np.isfinite(c01[..., 0]) & np.isfinite(c01[..., 1])
    ys, xs = np.nonzero(fin01)
    if ys.size == 0:
        return np.empty(0, dtype=np.float32), 0

    u1 = c01[ys, xs, 0].astype(np.float64)
    v1 = c01[ys, xs, 1].astype(np.float64)
    in1 = (u1 >= 1.0) & (u1 <= w1 - 2.0) & (v1 >= 1.0) & (v1 <= h1 - 2.0)
    xs, ys, u1, v1 = xs[in1], ys[in1], u1[in1], v1[in1]
    if xs.size == 0:
        return np.empty(0, dtype=np.float32), 0

    x0 = np.floor(u1).astype(np.int64)
    y0 = np.floor(v1).astype(np.int64)
    wx = u1 - x0
    wy = v1 - y0
    c00 = c10[y0, x0]
    c01_c = c10[y0, x0 + 1]
    c10_c = c10[y0 + 1, x0]
    c11 = c10[y0 + 1, x0 + 1]
    corners = np.stack([c00, c01_c, c10_c, c11], axis=1)
    all_fin = np.isfinite(corners).all(axis=(1, 2))
    c_safe = np.where(all_fin[:, None, None], corners, 0.0)
    span = c_safe.max(axis=1) - c_safe.min(axis=1)
    smooth = all_fin & (span[:, 0] <= 3.0) & (span[:, 1] <= 3.0)
    if not smooth.any():
        return np.empty(0, dtype=np.float32), 0

    wx_s = wx[smooth, None]
    wy_s = wy[smooth, None]
    top = (1.0 - wx_s) * c_safe[smooth, 0] + wx_s * c_safe[smooth, 1]
    bot = (1.0 - wx_s) * c_safe[smooth, 2] + wx_s * c_safe[smooth, 3]
    rt = (1.0 - wy_s) * top + wy_s * bot
    err = np.hypot(rt[:, 0] - xs[smooth], rt[:, 1] - ys[smooth]).astype(np.float32)
    return err, int(err.size)


def test_sim_physics_3d_dem_and_cloud_zones() -> None:
    P = 512
    gsd_m = 28.0
    sat_u8 = _make_textured_uint8(P, P, seed=77)
    sat_f32 = sat_u8.astype(np.float32) / 255.0
    valid = np.ones((P, P), dtype=bool)
    yy, xx = np.mgrid[0:P, 0:P].astype(np.float32)
    dx, dy = xx - P * 0.5, yy - P * 0.5
    dem_rel_m = (
        95.0 * np.sin(dx / 55.0) * np.cos(dy / 60.0)
        + 120.0 * np.exp(-0.5 * (dx * dx + dy * dy) / (75.0 * 75.0))
    ).astype(np.float32)

    w_cam, h_cam = 320, 256
    K = make_pinhole_K(w_cam, h_cam, hfov_deg=55.0)
    R_cam2ned = body_to_ned(yaw_deg=37.0, pitch_deg=3.0, roll_deg=22.0) @ R_BODY_FROM_CAM
    C_ned = place_camera_for_footprint(R_cam2ned, agl_m=3000.0, dem_rel_m=dem_rel_m, gsd_m=gsd_m)

    I_persp, valid_persp, P_ned, corr_sat_uv, terrain_vis = raymarch_dem_perspective(
        sat_f32, valid, dem_rel_m, gsd_m, K, w_cam, h_cam, R_cam2ned, C_ned
    )
    assert valid_persp.mean() > 0.85
    assert np.array_equal(valid_persp, terrain_vis)
    assert np.isfinite(P_ned[valid_persp]).all()
    assert np.isfinite(corr_sat_uv[valid_persp]).all()
    assert np.isnan(corr_sat_uv[~valid_persp]).all()

    Xc = np.einsum("ij,hwj->hwi", R_cam2ned.T, P_ned.astype(np.float64) - C_ned.reshape(1, 1, 3))
    u_reproj = K[0, 0] * (Xc[..., 0] / Xc[..., 2]) + K[0, 2]
    v_reproj = K[1, 1] * (Xc[..., 1] / Xc[..., 2]) + K[1, 2]
    ug, vg = np.meshgrid(np.arange(w_cam, dtype=np.float64), np.arange(h_cam, dtype=np.float64))
    reproj_err = np.hypot(u_reproj[valid_persp] - ug[valid_persp], v_reproj[valid_persp] - vg[valid_persp])
    assert float(reproj_err.max()) < 1e-2

    z_sampled = cv2.remap(
        dem_rel_m,
        corr_sat_uv[..., 0],
        corr_sat_uv[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    elev_err = np.abs((-P_ned[..., 2])[valid_persp] - z_sampled[valid_persp])
    assert float(np.percentile(elev_err, 99.0)) < 0.5

    z_center = float(-P_ned[h_cam // 2, w_cam // 2, 2])
    agl_measured = float((-C_ned[2]) - z_center)
    assert abs(agl_measured - 3000.0) < 25.0

    phys_cfg = PhysicsConfig(
        alt_min_m=3000.0,
        alt_max_m=3000.0,
        steep_bank_prob=1.0,
        steep_bank_range_deg=(22.0, 22.0),
        partial_cloud_prob=1.0,
        partial_cloud_area_range=(0.20, 0.35),
        airframe_strut_prob=0.5,
        use_dem_raymarch=True,
    )
    therm = synthesize_thermal_and_clouds(
        I_persp,
        valid_persp,
        dem_patch=(-P_ned[..., 2]),
        gsd_m=gsd_m,
        cam_pos_ned=C_ned,
        P_ned=P_ned,
        cfg=phys_cfg,
        rng=np.random.default_rng(101),
        views=("raw", "ff", "ff_clahe", "ff_dde"),
    )
    mode_map = {"raw": "raw", "ff": "flatfield", "ff_clahe": "flatfield_clahe", "ff_dde": "flatfield_dde"}
    for v_key, pre_mode in mode_map.items():
        got_v = therm["views"][v_key]
        ref_v = restore_thermal_frame(therm["raw_u16"], valid_persp, mode=pre_mode)
        assert got_v.dtype == np.float32
        assert np.isfinite(got_v).all()
        assert np.allclose(got_v, ref_v, atol=1e-6), f"View {v_key} diverged from restore_thermal_frame"
    assert not np.allclose(therm["views"]["raw"], therm["views"]["ff_clahe"])
    assert not np.allclose(therm["views"]["ff_clahe"], therm["views"]["ff_dde"])

    sample = {
        "sat_f32": sat_f32,
        "valid": valid,
        "dem_rel_m": dem_rel_m,
        "gsd": gsd_m,
        "alt_hint": 3000.0,
        "lat": 45.0,
        "lon": 10.0,
    }
    lg_cfg = LightGlueTrainConfig(crop_buckets=(256,), valid_margin_px=3)

    for seed_i, regime in ((201, "pass1_northup"), (202, "pass2_dem_persp")):
        pair = generate_fine_pair(
            sample,
            phys_cfg=phys_cfg,
            train_cfg=lg_cfg,
            rng=np.random.default_rng(seed_i),
            regime=regime,
            view_mode="ff_clahe",
            crop_bucket=256,
        )
        assert pair.meta["regime"] == regime
        assert pair.meta["alt_m"] >= 2900.0

        err, n_rt = _measure_roundtrip_error_px(pair)
        assert n_rt > 500, f"{regime}: too few round-trip points ({n_rt})"
        assert float(np.median(err)) < 0.25, f"{regime}: median round-trip error {np.median(err):.3f} px"
        assert float(np.percentile(err, 95.0)) < 0.50, f"{regime}: p95 round-trip error {np.percentile(err, 95):.3f} px"

        alpha0 = pair.meta["alpha0"]
        vis_ign0 = pair.meta["vis_ignore0"]
        assert not np.any(pair.vis_pos0 & pair.vis_occ0), "vis_pos0 and vis_occ0 must be strictly disjoint"
        assert not np.any(pair.vis_pos0 & vis_ign0)
        assert not np.any(pair.vis_occ0 & vis_ign0)
        assert np.array_equal(pair.vis_pos0 | pair.vis_occ0 | vis_ign0, pair.mask0)
        assert pair.vis_pos0.any() and pair.vis_occ0.any()
        assert float(alpha0[pair.vis_pos0].max()) <= phys_cfg.cloud_pos_max_alpha + 1e-6
        assert float(alpha0[pair.vis_occ0].min()) >= phys_cfg.cloud_occ_min_alpha - 1e-6

    neg_cloud = generate_negative_fine_pair(
        sample, None, phys_cfg=phys_cfg, train_cfg=lg_cfg, rng=np.random.default_rng(203), neg_type="cloud_negative", crop_bucket=256
    )
    assert neg_cloud.meta["is_negative"] is True
    assert not neg_cloud.vis_pos0.any()
    assert np.array_equal(neg_cloud.vis_occ0, neg_cloud.mask0)
    assert np.isnan(neg_cloud.corr_0to1).all()


# ---- Test 4: Coarse CAEVL & MixVPR Architecture / Loss / Export Invariants -----------------------


def test_coarse_caevl_and_mixvpr_invariants(
    prepared_two_region_env: Dict[str, Any],
    tmp_path: Path,
) -> None:
    torch.manual_seed(0)
    loc_exp = train_coarse.LocalConvExpander(in_channels=32, hidden_dim=64, out_dim=64).eval()
    f = torch.randn(2, 32, 8, 8)
    y = loc_exp(f).view(2, 8, 8, 64)
    f_roll = torch.roll(f, shifts=(3, -2), dims=(2, 3))
    y_roll = loc_exp(f_roll).view(2, 8, 8, 64)
    assert torch.allclose(y_roll, torch.roll(y, shifts=(3, -2), dims=(1, 2)), atol=1e-5)

    f_pert = f.clone()
    f_pert[:, :, 0, 0] += 5.0
    diff = (loc_exp(f_pert).view(2, 8, 8, 64) - y).detach().abs().max(dim=-1).values
    assert float(diff[:, 0, 0].min().item()) > 1e-4
    mask_other = torch.ones((2, 8, 8), dtype=torch.bool)
    mask_other[:, 0, 0] = False
    assert float(diff[mask_other].max().item()) == 0.0

    m1 = torch.randn(2, 64, 32, requires_grad=True)
    m2 = torch.randn(2, 64, 32, requires_grad=True)
    xs = (np.arange(8, dtype=np.float32) + 0.5) * 32.0 - 0.5
    gx, gy = np.meshgrid(xs, xs)
    cell1 = torch.from_numpy(np.stack([gx, gy], axis=-1).reshape(-1, 2))
    loc2 = cell1[None].expand(2, 64, 2).clone()
    valid2 = torch.ones((2, 64), dtype=torch.bool)
    valid2[0, :18] = False
    valid2[1, 42:60] = False
    loc2[~valid2] = float("nan")

    loss_loc = train_coarse.masked_local_vicreg_loss(m1, m2, loc2, valid2, cell1, k_loc=20, k_feat=20)
    assert torch.isfinite(loss_loc)
    loss_loc.backward()
    assert m2.grad is not None and torch.isfinite(m2.grad).all()
    assert torch.all(m2.grad[~valid2] == 0.0), "Masked cloud cells must receive strictly zero gradient"
    assert float(m2.grad[valid2].abs().sum().item()) > 0.0

    enc_mv = MixVPREncoder(size=256, out_channels=256, out_rows=4, pretrained=False, frozen=2)
    wrap_mv = train_coarse.VICRegLWrapper(enc_mv, tile_px=256, global_proj_dim=128, local_proj_dim=64)

    frozen_bns = [
        (name, mod)
        for stage in (enc_mv.stem, enc_mv.layer1, enc_mv.layer2)
        for name, mod in stage.named_modules()
        if isinstance(mod, nn.BatchNorm2d)
    ]
    trainable_bns = [
        (name, mod)
        for name, mod in enc_mv.layer3.named_modules()
        if isinstance(mod, nn.BatchNorm2d)
    ]
    assert len(frozen_bns) > 0 and len(trainable_bns) > 0

    snap_frozen = [
        (m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone())
        for _, m in frozen_bns
    ]
    snap_train_cnt = [int(m.num_batches_tracked.item()) for _, m in trainable_bns]

    wrap_mv.train(True)
    for stage in (enc_mv.stem, enc_mv.layer1, enc_mv.layer2):
        assert stage.training is False
    assert enc_mv.layer3.training is True

    x_mv = torch.rand(4, 1, 256, 256) * 4.0 + 1.0
    _ = enc_mv(x_mv)
    for (_, m), (rm, rv, nbt) in zip(frozen_bns, snap_frozen):
        assert torch.equal(m.running_mean, rm)
        assert torch.equal(m.running_var, rv)
        assert torch.equal(m.num_batches_tracked, nbt)
    assert all(int(m.num_batches_tracked.item()) > prev for (_, m), prev in zip(trainable_bns, snap_train_cnt))

    # 1-step CAEVL export round-trip via thermal_geoloc.caevl.load_encoder + centring.load_thermal_mean
    work_dir = prepared_two_region_env["work_dir"]
    run_dir = tmp_path / "coarse_caevl_run"
    small_caevl_toml = tmp_path / "small_caevl.toml"
    small_caevl_toml.write_text(
        "[caevl]\nwidth = 16\nlatent_dim = 64\nglobal_proj_dim = 128\nlocal_proj_dim = 64\n",
        encoding="utf-8",
    )
    prev_sigs = _save_signals()
    try:
        rc = train_coarse.main(
            [
                "--work-dir",
                str(work_dir),
                "--run-dir",
                str(run_dir),
                "--config",
                str(small_caevl_toml),
                "--arch",
                "cnn",
                "--preset",
                "smoke_cpu",
                "--stage",
                "both",
                "--max-steps",
                "1",
                "--epochs-ae",
                "1",
                "--epochs-vicregl",
                "1",
                "--batch-size",
                "2",
            ]
        )
    finally:
        _restore_signals(prev_sigs)
    assert rc == 0

    export_pt = run_dir / "exports" / "caevl.pt"
    qmean_json = run_dir / "exports" / "caevl_query_mean.json"
    assert export_pt.is_file() and qmean_json.is_file()

    loaded_enc, ck = geoloc_load_encoder(str(export_pt), torch.device("cpu"))
    assert ck["config"]["arch"] == "cnn"
    with torch.inference_mode():
        desc = loaded_enc(torch.zeros(2, 1, 256, 256))
    assert desc.shape == (2, 64) and torch.isfinite(desc).all()

    mu = geoloc_centring.load_thermal_mean(
        str(qmean_json),
        dim=64,
        encoder="caevl",
        weights_path=str(export_pt),
        require_sha_match=True,
    )
    assert mu.shape == (64,) and np.isfinite(mu).all()

    bad_qmean = tmp_path / "bad_qmean.json"
    doc = json.loads(qmean_json.read_text(encoding="utf-8"))
    doc["weights_sha256"] = "0" * 64
    bad_qmean.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError):
        geoloc_centring.load_thermal_mean(
            str(bad_qmean),
            dim=64,
            encoder="caevl",
            weights_path=str(export_pt),
            require_sha_match=True,
        )


# ---- Test 5: DISK (path_up) -> LightGlue Chain, Native bf16 SDPA, Cloud Dustbin & 0.40x Neg ------


def test_disk_to_lightglue_chain_and_bf16_sdpa(
    prepared_two_region_env: Dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work_dir = prepared_two_region_env["work_dir"]

    torch.manual_seed(17)
    init_disk = DISK(desc_dim=128)
    init_down_sd = {k: v.detach().cpu().clone() for k, v in init_disk.unet.path_down.state_dict().items()}
    init_up_sd = {k: v.detach().cpu().clone() for k, v in init_disk.unet.path_up.state_dict().items()}
    init_disk_pt = tmp_path / "init_disk.pt"
    atomic_torch_save({"extractor": init_disk.state_dict()}, init_disk_pt)

    groups = train_disk._configure_disk_scope(init_disk, "path_up", lr_decoder=1e-4, lr_encoder=2e-5, weight_decay=1e-4)
    assert len(groups) == 1 and groups[0]["name"] == "decoder_path_up"
    assert all(not p.requires_grad for p in init_disk.unet.path_down.parameters())
    assert all(p.requires_grad for p in init_disk.unet.path_up.parameters())

    disk_run_dir = tmp_path / "disk_run"
    prev_sigs = _save_signals()
    try:
        rc_disk = train_disk.main(
            [
                "--work-dir",
                str(work_dir),
                "--run-dir",
                str(disk_run_dir),
                "--preset",
                "smoke_cpu",
                "--init-weights",
                str(init_disk_pt),
                "--trainable-scope",
                "path_up",
                "--steps",
                "1",
                "--batch-size",
                "2",
            ]
        )
    finally:
        _restore_signals(prev_sigs)
    assert rc_disk == 0

    disk_pt = disk_run_dir / "exports" / "disk.pt"
    assert disk_pt.is_file()

    disk_loaded = DISK.from_pretrained(str(disk_pt), device=torch.device("cpu"))
    raw_disk_ck = torch.load(disk_pt, map_location="cpu", weights_only=False)
    disk_strict = DISK(desc_dim=128)
    disk_strict.load_state_dict(raw_disk_ck["extractor"], strict=True)

    for k, v0 in init_down_sd.items():
        assert torch.equal(disk_loaded.unet.path_down.state_dict()[k], v0), f"Frozen path_down.{k} changed!"
    up_changed = any(
        not torch.equal(disk_loaded.unet.path_up.state_dict()[k], v0) for k, v0 in init_up_sd.items()
    )
    assert up_changed, "Expected trainable path_up weights to update after 1 optimizer step"

    use_cuda_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    sdpa_dev = torch.device("cuda" if use_cuda_bf16 else "cpu")
    lg_sdpa, _ = train_lightglue._load_lightglue_model(None, sdpa_dev)
    wrap_sdpa = train_lightglue._LightGlueTrainWrapper(lg_sdpa).to(sdpa_dev).eval()

    orig_sdpa = F.scaled_dot_product_attention
    recorded_dtypes: List[Tuple[torch.dtype, torch.dtype, torch.dtype]] = []

    def _spy_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        recorded_dtypes.append((q.dtype, k.dtype, v.dtype))
        return orig_sdpa(q, k, v, *args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", _spy_sdpa)
    if use_cuda_bf16:
        k0 = torch.rand(1, 16, 2, device=sdpa_dev) * 2.0 - 1.0
        k1 = torch.rand(1, 16, 2, device=sdpa_dev) * 2.0 - 1.0
        d0 = F.normalize(torch.randn(1, 16, 128, device=sdpa_dev), dim=-1)
        d1 = F.normalize(torch.randn(1, 16, 128, device=sdpa_dev), dim=-1)
        m0 = torch.ones(1, 16, dtype=torch.bool, device=sdpa_dev)
        m1 = torch.ones(1, 16, dtype=torch.bool, device=sdpa_dev)
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            scores_bf16, _ = wrap_sdpa(k0, k1, d0, d1, m0, m1)
        assert len(scores_bf16) == 9
        assert len(recorded_dtypes) >= 18
        assert all(dt == (torch.bfloat16, torch.bfloat16, torch.bfloat16) for dt in recorded_dtypes)
        assert all(torch.float16 not in dt for dt in recorded_dtypes)
    else:
        attn0 = lg_sdpa.transformers[0].self_attn.inner_attn
        q_bf = torch.randn(1, 4, 16, 64, dtype=torch.bfloat16)
        k_bf = torch.randn(1, 4, 16, 64, dtype=torch.bfloat16)
        v_bf = torch.randn(1, 4, 16, 64, dtype=torch.bfloat16)
        out_bf = attn0(q_bf, k_bf, v_bf)
        assert out_bf.dtype == torch.bfloat16
        assert recorded_dtypes == [(torch.bfloat16, torch.bfloat16, torch.bfloat16)]
    monkeypatch.setattr(F, "scaled_dot_product_attention", orig_sdpa)

    H, W = 64, 64
    ug, vg = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    corr_id = np.stack([ug, vg], axis=-1)
    mask_all = np.ones((H, W), dtype=bool)
    vis_pos = np.zeros((H, W), dtype=bool)
    vis_ign = np.zeros((H, W), dtype=bool)
    vis_occ = np.zeros((H, W), dtype=bool)
    vis_pos[:, :24] = True
    vis_ign[:, 24:40] = True
    vis_occ[:, 40:] = True

    syn_pair = FinePair(
        img0=np.zeros((H, W), dtype=np.float32),
        mask0=mask_all,
        img1=np.zeros((H, W), dtype=np.float32),
        mask1=mask_all,
        corr_0to1=corr_id,
        corr_1to0=corr_id,
        vis_pos0=vis_pos,
        vis_occ0=vis_occ,
        meta={"is_negative": False, "vis_ignore0": vis_ign},
    )
    kp0_t = torch.tensor(
        [
            [10.0, 20.0],  # clear ground, exact match with kp1[0] -> 0
            [12.0, 48.0],  # clear ground, unmatched (>5 px) -> -1
            [32.0, 32.0],  # translucent cloud boundary -> -2
            [52.0, 32.0],  # opaque cloud -> -1
        ],
        dtype=torch.float32,
    )
    kp1_t = torch.tensor(
        [
            [10.0, 20.0],  # matches kp0[0] -> 0
            [32.0, 32.0],  # projects into vis_ignore0 -> -2
            [52.0, 32.0],  # projects into vis_occ0 -> -1
        ],
        dtype=torch.float32,
    )
    gt0, gt1 = train_lightglue.gt_assignment_3d(kp0_t, kp1_t, syn_pair, th_pos=3.0, th_neg=5.0)
    assert gt0.tolist() == [0, -1, -2, -1]
    assert gt1.tolist() == [0, -2, -1]

    lg_cpu, _ = train_lightglue._load_lightglue_model(None, torch.device("cpu"))
    wrap_cpu = train_lightglue._LightGlueTrainWrapper(lg_cpu).eval()
    neg_pair = FinePair(
        img0=np.zeros((H, W), dtype=np.float32),
        mask0=mask_all,
        img1=np.zeros((H, W), dtype=np.float32),
        mask1=mask_all,
        corr_0to1=np.full((H, W, 2), np.nan, dtype=np.float32),
        corr_1to0=np.full((H, W, 2), np.nan, dtype=np.float32),
        vis_pos0=np.zeros((H, W), dtype=bool),
        vis_occ0=mask_all,
        meta={"is_negative": True, "neg_type": "cloud_negative"},
    )
    torch.manual_seed(5)
    f0_neg = {
        "keypoints": torch.rand(1, 12, 2) * 50.0 + 5.0,
        "descriptors": F.normalize(torch.randn(1, 12, 128), dim=-1),
        "image_size": torch.tensor([[float(W), float(H)]], dtype=torch.float32),
    }
    f1_neg = {
        "keypoints": torch.rand(1, 12, 2) * 50.0 + 5.0,
        "descriptors": F.normalize(torch.randn(1, 12, 128), dim=-1),
        "image_size": torch.tensor([[float(W), float(H)]], dtype=torch.float32),
    }
    lg_cfg = LightGlueTrainConfig()
    loss_040, st_040 = train_lightglue.compute_lightglue_batch_loss(
        wrap_cpu, [f0_neg], [f1_neg], [neg_pair], lg_cfg, 0.40, torch.device("cpu"), False, torch.float32
    )
    loss_100, _ = train_lightglue.compute_lightglue_batch_loss(
        wrap_cpu, [f0_neg], [f1_neg], [neg_pair], lg_cfg, 1.00, torch.device("cpu"), False, torch.float32
    )
    assert float(loss_100.item()) > 0.0 and float(loss_040.item()) > 0.0
    assert abs(float(loss_040.item()) / float(loss_100.item()) - 0.40) < 1e-5
    assert st_040[0]["is_neg"] == 1.0

    lg_run_dir = tmp_path / "lg_run"
    prev_sigs = _save_signals()
    try:
        rc_lg = train_lightglue.main(
            [
                "--work-dir",
                str(work_dir),
                "--run-dir",
                str(lg_run_dir),
                "--preset",
                "smoke_cpu",
                "--disk-weights",
                str(disk_pt),
                "--init-lg",
                "random",
                "--steps",
                "1",
                "--batch-size",
                "1",
                "--amp-dtype",
                "bf16" if use_cuda_bf16 else "fp32",
            ]
        )
    finally:
        _restore_signals(prev_sigs)
    assert rc_lg == 0

    lg_pt = lg_run_dir / "exports" / "lg_disk.pt"
    assert lg_pt.is_file()

    matcher = DiskLG(str(disk_pt), str(lg_pt), device="cpu", adaptive=False, load_adaptive=True)
    assert matcher.ckpt_meta.get("disk_weights_sha256") == sha256_file(disk_pt)
    img_test = _make_textured_uint8(128, 128, seed=99).astype(np.float32) / 255.0
    mask_test = np.ones((128, 128), dtype=bool)
    f_ext = matcher.extract_exact(img_test, mask_test)
    assert f_ext["descriptors"].shape[-1] == 128


# ---- Test 6: LocalCheckpointManager Atomic Writes, Pruning, Milestones & Resume ------------------


def test_local_checkpoint_manager(tmp_path: Path) -> None:
    atom_dir = tmp_path / "atomic_check"
    pt_file = atom_dir / "weights.pt"
    digest = atomic_torch_save({"w": torch.tensor([1.0, 2.0])}, pt_file)
    assert pt_file.is_file()
    assert sha256_file(pt_file) == digest
    atomic_write_json(atom_dir / "meta.json", {"ok": True})
    assert not any(p.name.endswith(".part") for p in atom_dir.iterdir())

    run_dir = tmp_path / "local_run"
    mgr = LocalCheckpointManager(run_dir=run_dir, keep_last_n=2)
    assert mgr.resolve_latest_checkpoint() is None

    for st in (1, 2, 3, 4):
        info = mgr.save_checkpoint(
            {"step": st, "val": st * 10},
            step=st,
            seen=st * 4,
            is_best=(st == 3),
            is_milestone=(st == 2),
            export_payload={"export_step": st} if st == 4 else None,
            export_name="exports/model.pt" if st == 4 else None,
            metrics={"loss": 1.0 / st},
        )
        assert Path(info["ckpt_file"]).is_file()
        assert sha256_file(info["ckpt_file"]) == info["ckpt_sha256"]

    # Rolling retention keeps only last 2 steps (3 & 4); milestone (step 2), best.pt, and export preserved
    kept = sorted(p.name for p in mgr.ckpt_dir.glob("ckpt_step_*.pt"))
    assert kept == ["ckpt_step_00000003.pt", "ckpt_step_00000004.pt"]
    assert (mgr.milestones_dir / "ckpt_step_00000002.pt").is_file()
    assert (run_dir / "best.pt").is_file()
    assert torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)["step"] == 3
    assert (run_dir / "exports" / "model.pt").is_file()
    assert not any(p.name.endswith(".part") for p in mgr.ckpt_dir.iterdir())

    latest = mgr.resolve_latest_checkpoint()
    assert latest is not None and latest.name == "ckpt_step_00000004.pt"
    assert torch.load(latest, map_location="cpu", weights_only=False)["step"] == 4


# ---- Test 7: Orchestrator CLI (--dry-run, --parallel, DAG order) & Naming Hygiene ----------------


def test_orchestrator_cli_and_hygiene(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    work_dir = tmp_path / "w"
    run_dir = tmp_path / "r"

    # 1. --dry-run --sequential
    rc_seq = run_finetune.main(
        [
            "--dry-run",
            "--sequential",
            "--gpus",
            "0",
            "--work-dir",
            str(work_dir),
            "--run-dir",
            str(run_dir),
        ]
    )
    out_seq = capsys.readouterr().out
    assert rc_seq == 0
    assert "DRY-RUN EXECUTION PLAN" in out_seq
    assert "requested=sequential -> effective=sequential" in out_seq
    assert "manifest_sha256" in out_seq
    assert "[coarse:caevl]" in out_seq
    assert "[fine:disk]" in out_seq
    assert "[fine:lightglue]" in out_seq
    assert str(run_dir / "disk" / "exports" / "disk.pt") in out_seq

    # 2. --dry-run --parallel --gpu-map "coarse=0,1;fine=2,3"
    rc_par = run_finetune.main(
        [
            "--dry-run",
            "--parallel",
            "--gpus",
            "0,1,2,3",
            "--gpu-map",
            "coarse=0,1;fine=2,3",
            "--work-dir",
            str(work_dir),
            "--run-dir",
            str(run_dir),
        ]
    )
    out_par = capsys.readouterr().out
    assert rc_par == 0
    assert "requested=parallel -> effective=parallel" in out_par
    assert "launcher=torchrun nproc=2" in out_par
    assert "CUDA_VISIBLE_DEVICES='0,1'" in out_par
    assert "CUDA_VISIBLE_DEVICES='2,3'" in out_par

    # 3. --models lightglue,disk strict DAG ordering enforcement (disk always before lightglue)
    ordered, coarse_m, fine_m, reordered = run_finetune.parse_models_spec("lightglue,disk")
    assert ordered == ["disk", "lightglue"] and coarse_m == [] and fine_m == ["disk", "lightglue"]
    assert reordered is True

    rc_dag = run_finetune.main(
        [
            "--dry-run",
            "--models",
            "lightglue,disk",
            "--gpus",
            "0",
            "--work-dir",
            str(work_dir),
            "--run-dir",
            str(run_dir),
        ]
    )
    out_dag = capsys.readouterr().out
    assert rc_dag == 0
    assert "disk -> lightglue" in out_dag
    assert out_dag.index("[fine:disk]") < out_dag.index("[fine:lightglue]")
    assert "depends_on=['disk']" in out_dag

    # 4. Neutral-naming hygiene check across scripts/train/*.py, config.example.toml, and this test
    encoded_forbidden = (
        "bWFuam90",
        "Y2xhdWRl",
        "YW50aHJvcGlj",
        "b3BlbmFp",
        "Y2hhdGdwdA==",
        "Z2VtaW5p",
        "ZGVlcG1pbmQ=",
        "Y29waWxvdA==",
        "Y3Vyc29y",
        "YW50aWdyYXZpdHk=",
        "c29ubmV0",
        "b3B1cw==",
        "Z3B0LTQ=",
        "Z3B0NA==",
        "Z3B0NQ==",
        "bGxhbWE=",
        "bWlzdHJhbA==",
    )
    forbidden_tokens = [base64.b64decode(tok).decode("ascii") for tok in encoded_forbidden]
    cur_user = getpass.getuser().strip().lower()
    if cur_user and cur_user not in {"root", "runner", "ubuntu", "user", "nobody", "ci", "admin", "docker"}:
        if cur_user not in forbidden_tokens:
            forbidden_tokens.append(cur_user)

    pat = re.compile(
        r"(?<![a-z0-9])(" + "|".join(re.escape(t) for t in forbidden_tokens) + r")(?![a-z0-9])",
        re.IGNORECASE,
    )
    target_files = sorted(_TRAIN_DIR.glob("*.py")) + [
        _TRAIN_DIR / "config.example.toml",
        Path(__file__).resolve(),
    ]
    assert len(target_files) >= 10
    violations: List[str] = []
    for fpath in target_files:
        text = fpath.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if pat.search(line):
                violations.append(f"{fpath.relative_to(_REPO_ROOT)}:{lineno}")
    assert not violations, f"Forbidden personal/model-vendor naming found at: {violations}"
