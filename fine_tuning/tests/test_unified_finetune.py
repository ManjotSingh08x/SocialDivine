"""End-to-end verification suite for the unified fine_tuning/ pipeline.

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
  6. DriveCheckpointManager atomic/hardlink/mock-rclone/receipt-gated pruning/resume resolution and
     NodeHeartbeatAgent leases, stale takeover, drain signals, and cluster status table formatting.
  7. run_finetune.py CLI (--dry-run sequential/parallel/gpu-map, lightglue,disk DAG enforcement, --status)
     and neutral-naming source hygiene across all new fine_tuning/ files.
"""
from __future__ import annotations

import base64
import csv
import datetime as _dt
import getpass
import json
import math
import os
import re
import signal
import stat
import sys
import textwrap
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pytest
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from rasterio.transform import from_bounds

_TESTS_DIR = Path(__file__).resolve().parent
_FINE_TUNING_DIR = _TESTS_DIR.parent
_REPO_ROOT = _FINE_TUNING_DIR.parent
_SUBMISSION_CODE = _REPO_ROOT / "submission" / "code"
for _p in (str(_REPO_ROOT), str(_SUBMISSION_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fine_tuning import run_finetune, train_coarse, train_disk, train_lightglue  # noqa: E402
from fine_tuning.checkpoint_drive import (  # noqa: E402
    DriveCheckpointManager,
    atomic_torch_save,
    atomic_write_json,
    read_sha256_sidecar,
    sha256_file,
)
from fine_tuning.cluster_monitor import (  # noqa: E402
    NodeHeartbeatAgent,
    clear_drain,
    fetch_cluster_state,
    format_cluster_table,
    request_drain,
)
from fine_tuning.geo_config import (  # noqa: E402
    BBoxRule,
    GeoRegionConfig,
    assign_spatial_val_split,
    build_frozen_manifest,
    filter_points_by_regions,
    load_toml_config,
    m_per_deg,
)
from fine_tuning.prepare_data import (  # noqa: E402
    FlatDem,
    PreparedDataHandle,
    ShardPatchStore,
    SharedDemMosaic,
    prepare_region_data,
    sample_hard_distractor_anchor,
)
from fine_tuning.settings import (  # noqa: E402
    LightGlueTrainConfig,
    PhysicsConfig,
    RunConfig,
    apply_preset,
)
from fine_tuning.sim_physics import (  # noqa: E402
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
from sd import centring as sd_centring  # noqa: E402
from sd.caevl import load_encoder as sd_load_encoder  # noqa: E402
from sd.disklg import DiskLG  # noqa: E402
from sd.disklg.disk import DISK  # noqa: E402
from sd.mixvpr import MixVPREncoder  # noqa: E402
from sd.thermal_preproc import restore_thermal_frame  # noqa: E402


# ---- Synthetic Raster, DEM, Signal-Restore & Mock rclone Helpers ---------------------------------


def _make_textured_uint8(h: int, w: int, seed: int = 0) -> np.ndarray:
    """Fast deterministic multi-scale textured grayscale uint8 map in [20, 225] (no nodata/clouds)."""
    rng = np.random.default_rng(seed)
    x = np.arange(w, dtype=np.float32)
    y = np.arange(h, dtype=np.float32)
    p1 = np.sin(x / 11.0 + 0.3)[None, :] * np.cos(y / 13.0 - 0.2)[:, None]
    p2 = np.sin((x * 0.037))[None, :] + np.cos((y * 0.041))[:, None]
    grid = ((((x.astype(np.int32) // 48) + (y.astype(np.int32) // 48)[:, None]) & 1) * 2 - 1).astype(np.float32)
    roads = (((x.astype(np.int32) % 97) < 4)[None, :] | ((y.astype(np.int32) % 89) < 4)[:, None]).astype(np.float32)
    # Coarse deterministic noise upsampled for crisp multi-scale edges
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


def _make_mock_rclone(tmp_path: Path) -> Tuple[Path, Path, Path, Path]:
    """Create a local-filesystem mock rclone CLI backed by tmp_path (never touches live gdrive:)."""
    remote_root = tmp_path / "mock_remote_store"
    remote_root.mkdir(parents=True, exist_ok=True)
    trace_log = tmp_path / "rclone_trace.jsonl"
    fail_flag = tmp_path / "rclone_fail.flag"
    script_path = tmp_path / "mock_rclone"

    body = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import fnmatch
        import hashlib
        import json
        import os
        import shutil
        import sys
        import time
        from pathlib import Path

        REMOTE_ROOT = Path({str(remote_root)!r})
        TRACE_LOG = Path({str(trace_log)!r})
        FAIL_FLAG = Path({str(fail_flag)!r})

        def resolve(spec: str) -> Path:
            if spec.startswith("mockdrive:"):
                rel = spec[len("mockdrive:"):].lstrip("/")
                return REMOTE_ROOT / rel
            if ":" in spec and not os.path.isabs(spec):
                sys.stderr.write(f"FORBIDDEN remote in test: {{spec}}\\n")
                sys.exit(99)
            return Path(spec)

        def log_call(cmd: str, rest):
            with open(TRACE_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps({{"t": time.time(), "cmd": cmd, "args": list(rest)}}) + "\\n")

        def strip_flags(args):
            pos = []
            flags = {{}}
            i = 0
            while i < len(args):
                a = args[i]
                if a in ("--retries", "--low-level-retries", "--include"):
                    flags[a] = args[i + 1] if i + 1 < len(args) else ""
                    i += 2
                elif a.startswith("--"):
                    flags[a] = True
                    i += 1
                else:
                    pos.append(a)
                    i += 1
            return pos, flags

        def main():
            if len(sys.argv) < 2:
                sys.exit(2)
            cmd = sys.argv[1]
            rest = sys.argv[2:]
            log_call(cmd, rest)
            pos, flags = strip_flags(rest)

            if cmd == "copyto":
                if FAIL_FLAG.exists():
                    sys.stderr.write("injected copyto failure\\n")
                    sys.exit(1)
                src, dst = resolve(pos[0]), resolve(pos[1])
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                sys.exit(0)

            if cmd == "moveto":
                src, dst = resolve(pos[0]), resolve(pos[1])
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src, dst)
                sys.exit(0)

            if cmd == "lsjson":
                p = resolve(pos[0])
                if not p.exists():
                    sys.stderr.write("not found\\n")
                    sys.exit(3)
                data = p.read_bytes()
                entry = {{
                    "Name": p.name,
                    "Size": len(data),
                    "Hashes": {{
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "md5": hashlib.md5(data).hexdigest(),
                    }},
                }}
                sys.stdout.write(json.dumps([entry]))
                sys.exit(0)

            if cmd == "cat":
                p = resolve(pos[0])
                if not p.is_file():
                    sys.stderr.write("not found\\n")
                    sys.exit(3)
                sys.stdout.write(p.read_text(encoding="utf-8"))
                sys.exit(0)

            if cmd == "copy":
                src_dir, dst_dir = resolve(pos[0]), resolve(pos[1])
                inc = flags.get("--include")
                if not src_dir.is_dir():
                    sys.exit(0)
                for root, _, files in os.walk(src_dir):
                    for fn in files:
                        if inc and not fnmatch.fnmatch(fn, inc):
                            continue
                        sp = Path(root) / fn
                        rel = sp.relative_to(src_dir)
                        dp = dst_dir / rel
                        dp.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(sp, dp)
                sys.exit(0)

            if cmd == "deletefile":
                p = resolve(pos[0])
                if p.is_file():
                    p.unlink()
                    sys.exit(0)
                sys.exit(3)

            sys.stderr.write(f"unsupported mock rclone cmd: {{cmd}}\\n")
            sys.exit(2)

        if __name__ == "__main__":
            main()
        """
    )
    script_path.write_text(body, encoding="utf-8")
    script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script_path, remote_root, trace_log, fail_flag


@pytest.fixture(scope="module")
def prepared_two_region_env(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Any]:
    """Build a reusable 2-region synthetic satellite + rugged DEM dataset and run prepare_region_data."""
    base = tmp_path_factory.mktemp("prepared_two_region")
    map_dir = base / "raw_maps"
    work_dir = base / "work"
    map_dir.mkdir(parents=True, exist_ok=True)

    # Region 0: 4096x4096 at 2.0 m/px (~8.192 km x 8.192 km) -> builds full d4..d256 pyramids + rugged DEM
    lat0, lon0 = 27.0, 71.0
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
    lat1, lon1 = 27.0, 72.15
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
    example_toml = _FINE_TUNING_DIR / "config.example.toml"
    assert example_toml.is_file()

    # 1. Parse config.example.toml + verify CLI override precedence
    cfg, geo_cfg = load_toml_config(
        str(example_toml),
        cli_overrides={
            "preset": "kratos_1gpu",
            "seed": 99,
            "disk.steps": 123,
            "geo.val_block_km": 12.0,
            "checkpoint.drive_enabled": False,
        },
    )
    assert cfg.run_name == "unified_finetune_v1"
    assert cfg.preset == "kratos_1gpu"
    assert cfg.seed == 99
    assert cfg.disk.steps == 123
    assert cfg.checkpoint.drive_enabled is False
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
    assert cfg_toml.disk.steps == 777  # TOML beats preset (10)

    cfg_cli, geo_cli = load_toml_config(str(custom_toml), cli_overrides={"disk.steps": 42})
    assert cfg_cli.disk.steps == 42  # CLI beats TOML (777)

    man1 = build_frozen_manifest(cfg_cli, geo_cli, toml_path=str(custom_toml))
    man2 = build_frozen_manifest(cfg_cli, geo_cli, toml_path=str(custom_toml))
    assert len(man1["manifest_sha256"]) == 64
    assert man1["manifest_sha256"] == man2["manifest_sha256"]

    # 2. filter_points_by_regions: include_bboxes + expanded exclude_bboxes + dynamic AGL exclude_frames_csv
    lat_ref = 27.0
    m_lat, m_lon = m_per_deg(lat_ref)

    frames_csv = tmp_path / "heldout_frames.csv"
    with open(frames_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame_id", "gt_lat", "gt_lon", "agl_m"])
        w.writerow(["low_alt", 27.25, 71.20, 200.0])
        w.writerow(["high_alt", 27.25, 71.75, 2500.0])

    # Exclude bbox [71.40, 26.90, 71.50, 27.00] with buffer_km=2.0 + footprint_radius_m=1000.0 -> 3000 m expansion
    # Frame discs with base=1000, tan(45)=1.0, margin=200, fp=300:
    #   low_alt (200 m)  -> r = 1000 + 200 + 200 + 300 = 1700 m (Wait: footprint_radius_m=1000 below -> 2400 m)
    #   high_alt (2500 m) -> r = 1000 + 2500 + 200 + 1000 = 4700 m
    g_rules = GeoRegionConfig(
        include_bboxes=(BBoxRule("inc", (71.0, 26.5, 72.0, 27.5), buffer_km=0.0),),
        exclude_bboxes=(BBoxRule("exc", (71.40, 26.90, 71.50, 27.00), buffer_km=2.0),),
        exclude_frames_csv=(str(frames_csv),),
        exclude_frame_base_radius_m=1000.0,
        exclude_frame_tan_fov_deg=45.0,
        exclude_frame_margin_m=200.0,
    )
    fp_r = 1000.0
    pts_lat = np.array(
        [
            26.20,  # 0: outside include bbox -> False
            26.95,  # 1: inside exclude bbox -> False
            27.00 + 2500.0 / m_lat,  # 2: 2.5 km north of exclude bbox (< 3.0 km expansion) -> False
            27.00 + 3500.0 / m_lat,  # 3: 3.5 km north of exclude bbox (> 3.0 km expansion) -> True
            27.25,  # 4: 2.1 km east of low_alt frame (< 2.4 km r) -> False
            27.25,  # 5: 2.7 km east of low_alt frame (> 2.4 km r) -> True
            27.25,  # 6: 4.2 km east of high_alt frame (< 4.7 km r) -> False
            27.25,  # 7: 5.2 km east of high_alt frame (> 4.7 km r) -> True
        ],
        dtype=np.float64,
    )
    pts_lon = np.array(
        [
            71.50,
            71.45,
            71.45,
            71.45,
            71.20 + 2100.0 / m_lon,
            71.20 + 2700.0 / m_lon,
            71.75 + 4200.0 / m_lon,
            71.75 + 5200.0 / m_lon,
        ],
        dtype=np.float64,
    )
    keep = filter_points_by_regions(pts_lat, pts_lon, g_rules, footprint_radius_m=fp_r)
    assert keep.tolist() == [False, False, False, True, False, True, False, True]

    # Missing exclude_frames_csv must raise (never silently bypass exclusion)
    bad_geo = GeoRegionConfig(exclude_frames_csv=(str(tmp_path / "does_not_exist.csv"),))
    with pytest.raises(FileNotFoundError):
        filter_points_by_regions(np.array([27.0]), np.array([71.5]), bad_geo)

    # 3. assign_spatial_val_split metric buffer separation: min_dist(train, val) >= buffer_m
    buffer_m = 2500.0
    xs_m = np.linspace(0.0, 56_000.0, 38)
    ys_m = np.linspace(0.0, 56_000.0, 38)
    em, nm = np.meshgrid(xs_m, ys_m)
    grid_lats = (lat_ref + nm / m_lat).ravel()
    grid_lons = (71.2 + em / m_lon).ravel()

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

    # Exact pairwise WGS84 metric check between all surviving train and val points
    mid_m_lat, mid_m_lon = m_per_deg(float(np.mean(grid_lats)))
    dn = (grid_lats[tr, None] - grid_lats[None, va]) * mid_m_lat
    de = (grid_lons[tr, None] - grid_lons[None, va]) * mid_m_lon
    min_dist_m = float(np.hypot(dn, de).min())
    assert min_dist_m >= buffer_m, f"Train/val separation {min_dist_m:.1f} m < buffer {buffer_m:.1f} m"

    # Deterministic re-run check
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

    # 1. Two disconnected regions clustered separately
    regions = summary["regions"]
    assert len(regions) == 2

    # 2. Lossless tiled DEFLATE copies + d4..d256 pyramids on the 4096x4096 scene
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

    # 3. SharedDemMosaic bilinear & gradient accuracy + FlatDem fallback
    handle = PreparedDataHandle.open(str(work_dir))
    dem_regs = [r for r in regions if not r["dem_is_flat"]]
    flat_regs = [r for r in regions if r["dem_is_flat"]]
    assert len(dem_regs) == 1 and len(flat_regs) == 1

    dem = handle.open_dem(dem_regs[0]["region_id"])
    assert isinstance(dem, SharedDemMosaic)
    assert dem.coverage_pct > 95.0

    # Sample at non-grid fractional interior points inside Region 0
    w0, s0, e0, n0 = bounds0
    test_lats = np.linspace(s0 + 0.2 * (n0 - s0), n0 - 0.2 * (n0 - s0), 7) + 1.37e-5
    test_lons = np.linspace(w0 + 0.2 * (e0 - w0), e0 - 0.2 * (e0 - w0), 7) + 2.19e-5
    z_got, dz_de_got, dz_dn_got = dem.sample_with_grad(test_lats, test_lons)
    z_ref, dz_de_ref, dz_dn_ref = _analytic_dem(test_lats, test_lons, lat0, lon0)
    assert float(np.max(np.abs(z_got - z_ref))) < 1.0
    assert float(np.max(np.abs(dz_de_got - dz_de_ref))) < 0.02
    assert float(np.max(np.abs(dz_dn_got - dz_dn_ref))) < 0.02

    # Finite-difference consistency check against bilinear dem.sample()
    m_lat, m_lon = m_per_deg(lat0)
    eps_m = 0.5
    fd_de = (dem.sample(test_lats, test_lons + eps_m / m_lon) - dem.sample(test_lats, test_lons - eps_m / m_lon)) / (2.0 * eps_m)
    fd_dn = (dem.sample(test_lats + eps_m / m_lat, test_lons) - dem.sample(test_lats - eps_m / m_lat, test_lons)) / (2.0 * eps_m)
    assert float(np.median(np.abs(dz_de_got - fd_de))) < 1e-3
    assert float(np.median(np.abs(dz_dn_got - fd_dn))) < 1e-3

    flat_dem = handle.open_dem(flat_regs[0]["region_id"])
    assert isinstance(flat_dem, FlatDem)
    assert flat_dem.sample(27.0, 72.15) == 0.0
    assert flat_dem.sample_with_grad(27.0, 72.15) == (0.0, 0.0, 0.0)

    # 4. ShardPatchStore zero-GeoTIFF-read streaming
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

    # 5. sample_hard_distractor_anchor disjointness (same region, same split, 1-5 km distance)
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
    h0, w0 = pair.img0.shape[:2]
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
    # Build high-relief 512x512 raw patch spanning ~14.3 km (fits 3,000 m AGL + 22 deg steep bank cleanly)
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

    # 1. Direct 3,000 m AGL + 22 deg steep-bank raymarch verification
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

    # Verify exact ray reprojection back into camera (< 1e-2 px) and DEM elevation consistency (< 0.5 m)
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

    # Verify principal-ray AGL is ~3,000 m
    z_center = float(-P_ned[h_cam // 2, w_cam // 2, 2])
    agl_measured = float((-C_ned[2]) - z_center)
    assert abs(agl_measured - 3000.0) < 25.0

    # 2. Verbatim raw / ff_clahe / ff_dde views via sd.thermal_preproc.restore_thermal_frame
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
        assert np.allclose(got_v, ref_v, atol=1e-6), f"View {v_key} diverged from verbatim restore_thermal_frame"
    assert not np.allclose(therm["views"]["raw"], therm["views"]["ff_clahe"])
    assert not np.allclose(therm["views"]["ff_clahe"], therm["views"]["ff_dde"])

    # 3. Pass-1 & Pass-2 round-trip correspondence < 0.5 px + strict 3-zone cloud visibility masks
    sample = {
        "sat_f32": sat_f32,
        "valid": valid,
        "dem_rel_m": dem_rel_m,
        "gsd": gsd_m,
        "alt_hint": 3000.0,
        "lat": 27.0,
        "lon": 71.0,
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

        # Strict 3-zone cloud visibility partition
        alpha0 = pair.meta["alpha0"]
        vis_ign0 = pair.meta["vis_ignore0"]
        assert not np.any(pair.vis_pos0 & pair.vis_occ0), "vis_pos0 and vis_occ0 must be strictly disjoint"
        assert not np.any(pair.vis_pos0 & vis_ign0)
        assert not np.any(pair.vis_occ0 & vis_ign0)
        assert np.array_equal(pair.vis_pos0 | pair.vis_occ0 | vis_ign0, pair.mask0)
        assert pair.vis_pos0.any() and pair.vis_occ0.any()
        assert float(alpha0[pair.vis_pos0].max()) <= phys_cfg.cloud_pos_max_alpha + 1e-6
        assert float(alpha0[pair.vis_occ0].min()) >= phys_cfg.cloud_occ_min_alpha - 1e-6

    # Cloud negative pair check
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
    # 1. LocalConvExpander 8x8 spatial equivariance + zero cross-cell leakage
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

    # 2. masked_local_vicreg_loss zero gradient on masked cloud cells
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

    # 3. Frozen MixVPREncoder BatchNorm running-stat invariance after .train()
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

    # 4. 1-step CAEVL export round-trip via sd.caevl.load_encoder + sd.centring.load_thermal_mean(require_sha_match=True)
    # Use compact width/dims via config.toml so checkpoint I/O stays < 15 MB on tmpfs while exercising full export path.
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
                "--no-drive",
            ]
        )
    finally:
        _restore_signals(prev_sigs)
    assert rc == 0

    export_pt = run_dir / "exports" / "caevl.pt"
    qmean_json = run_dir / "exports" / "caevl_query_mean.json"
    assert export_pt.is_file() and qmean_json.is_file()

    loaded_enc, ck = sd_load_encoder(str(export_pt), torch.device("cpu"))
    assert ck["config"]["arch"] == "cnn"
    with torch.inference_mode():
        desc = loaded_enc(torch.zeros(2, 1, 256, 256))
    assert desc.shape == (2, 64) and torch.isfinite(desc).all()

    mu = sd_centring.load_thermal_mean(
        str(qmean_json),
        dim=64,
        encoder="caevl",
        weights_path=str(export_pt),
        require_sha_match=True,
    )
    assert mu.shape == (64,) and np.isfinite(mu).all()

    # Tampered weights_sha256 must fail strict SHA check
    bad_qmean = tmp_path / "bad_qmean.json"
    doc = json.loads(qmean_json.read_text(encoding="utf-8"))
    doc["weights_sha256"] = "0" * 64
    bad_qmean.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError):
        sd_centring.load_thermal_mean(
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

    # 1. Verify path_up freezing & 1-step train_disk.py -> native disk.pt via DISK.from_pretrained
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
                "--no-drive",
            ]
        )
    finally:
        _restore_signals(prev_sigs)
    assert rc_disk == 0

    disk_pt = disk_run_dir / "exports" / "disk.pt"
    assert disk_pt.is_file()

    # Round-trip load via Kornia DISK.from_pretrained AND explicit strict=True verification
    disk_loaded = DISK.from_pretrained(str(disk_pt), device=torch.device("cpu"))
    raw_disk_ck = torch.load(disk_pt, map_location="cpu", weights_only=False)
    disk_strict = DISK(desc_dim=128)
    disk_strict.load_state_dict(raw_disk_ck["extractor"], strict=True)

    # Confirm path_down stayed bit-identical (frozen) while path_up updated
    for k, v0 in init_down_sd.items():
        assert torch.equal(disk_loaded.unet.path_down.state_dict()[k], v0), f"Frozen path_down.{k} changed!"
    up_changed = any(
        not torch.equal(disk_loaded.unet.path_up.state_dict()[k], v0) for k, v0 in init_up_sd.items()
    )
    assert up_changed, "Expected trainable path_up weights to update after 1 optimizer step"

    # 2. Verify native bf16 SDPA patch (zero .half() downcast)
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
        # CPU fallback: directly verify patched Attention preserves bf16 with zero fp16 downcast
        attn0 = lg_sdpa.transformers[0].self_attn.inner_attn
        q_bf = torch.randn(1, 4, 16, 64, dtype=torch.bfloat16)
        k_bf = torch.randn(1, 4, 16, 64, dtype=torch.bfloat16)
        v_bf = torch.randn(1, 4, 16, 64, dtype=torch.bfloat16)
        out_bf = attn0(q_bf, k_bf, v_bf)
        assert out_bf.dtype == torch.bfloat16
        assert recorded_dtypes == [(torch.bfloat16, torch.bfloat16, torch.bfloat16)]
    monkeypatch.setattr(F, "scaled_dot_product_attention", orig_sdpa)

    # 3. Verify gt_assignment_3d cloud-to-dustbin (-1), ignore-zone (-2), and clear match (>= 0)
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
            [52.0, 32.0],  # projects into vis_occ0 -> -1 (cloud dustbin!)
        ],
        dtype=torch.float32,
    )
    gt0, gt1 = train_lightglue.gt_assignment_3d(kp0_t, kp1_t, syn_pair, th_pos=3.0, th_neg=5.0)
    assert gt0.tolist() == [0, -1, -2, -1]
    assert gt1.tolist() == [0, -2, -1]

    # 4. Verify exact 0.40x negative pair loss weighting at batch_size=1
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

    # 5. 1-step train_lightglue.py consuming disk.pt -> native lg_disk.pt verified via sd.disklg.DiskLG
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
                "--no-drive",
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


# ---- Test 6: DriveCheckpointManager & Kubernetes-Style NodeHeartbeatAgent ------------------------


def test_checkpoint_drive_and_k8s_monitor(tmp_path: Path) -> None:
    mock_rclone, remote_root, trace_log, fail_flag = _make_mock_rclone(tmp_path)

    # 1. Atomic .tmp -> replace + SHA-256 sidecar (zero leftover .tmp files)
    atom_dir = tmp_path / "atomic_check"
    pt_file = atom_dir / "weights.pt"
    digest = atomic_torch_save({"w": torch.tensor([1.0, 2.0])}, pt_file)
    assert pt_file.is_file()
    assert read_sha256_sidecar(Path(f"{pt_file}.sha256")) == digest
    assert sha256_file(pt_file) == digest
    atomic_write_json(atom_dir / "meta.json", {"ok": True})
    assert not any(p.name.endswith(".tmp") for p in atom_dir.iterdir())

    # 2. Hardlink snapshot + single-worker mock rclone .part -> moveto -> latest.json ordering
    run1 = tmp_path / "run_upload"
    remote_exp1 = "mockdrive:exp1"
    mgr = DriveCheckpointManager(
        run_dir=run1,
        drive_remote=remote_exp1,
        drive_enabled=True,
        keep_last_n=2,
        rclone_bin=str(mock_rclone),
        retry_backoff_s=(0.02,),
        auto_atexit=False,
    )
    assert mgr._worker is not None and mgr._worker.is_alive()

    # Verify true hardlink isolation in _stage_snapshot
    src_link_test = run1 / "link_probe.bin"
    src_link_test.write_bytes(b"immutable-payload-v1")
    snap_probe = mgr._stage_snapshot(src_link_test, "probe")
    assert os.stat(snap_probe).st_ino == os.stat(src_link_test).st_ino
    src_link_test.unlink()
    assert snap_probe.read_bytes() == b"immutable-payload-v1"
    snap_probe.unlink()

    info1 = mgr.save_checkpoint(
        {"step": 1, "val": 10},
        step=1,
        seen=8,
        is_best=True,
        export_payload={"export": 1},
        export_name="exports/model.pt",
        metrics={"loss": 0.5},
    )
    assert mgr.flush_and_close(timeout_s=15.0) is True
    assert mgr.stats()["failed"] == 0 and mgr.stats()["completed"] >= 1

    # Verify strict .part -> moveto -> lsjson -> latest.json remote commit order
    trace = [json.loads(line) for line in trace_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    idx_ckpt_part = next(i for i, e in enumerate(trace) if e["cmd"] == "copyto" and e["args"][1].endswith("ckpt_step000001.pt.part"))
    idx_ckpt_move = next(i for i, e in enumerate(trace) if e["cmd"] == "moveto" and e["args"][1].endswith("ckpt_step000001.pt"))
    idx_ckpt_ls = next(i for i, e in enumerate(trace) if e["cmd"] == "lsjson" and e["args"][-1].endswith("ckpt_step000001.pt"))
    idx_latest_part = next(i for i, e in enumerate(trace) if e["cmd"] == "copyto" and e["args"][1].endswith("latest.json.part"))
    idx_latest_move = next(i for i, e in enumerate(trace) if e["cmd"] == "moveto" and e["args"][1].endswith("latest.json"))
    assert idx_ckpt_part < idx_ckpt_move < idx_ckpt_ls < idx_latest_part < idx_latest_move

    rem_exp1 = remote_root / "exp1"
    assert (rem_exp1 / "ckpt_step000001.pt").is_file()
    assert (rem_exp1 / "ckpt_step000001.pt.sha256").is_file()
    assert (rem_exp1 / "best.pt").is_file()
    assert (rem_exp1 / "exports" / "model.pt").is_file()
    assert json.loads((rem_exp1 / "latest.json").read_text(encoding="utf-8"))["sha256"] == info1["sha256"]

    # 3. Receipt-gated keep_last_n pruning (refuse prune on upload failure; prune after verified receipt)
    run_fail = tmp_path / "run_fail_prune"
    fail_flag.write_text("1", encoding="utf-8")
    mgr_fail = DriveCheckpointManager(
        run_dir=run_fail,
        drive_remote="mockdrive:exp_fail",
        drive_enabled=True,
        keep_last_n=2,
        max_retries=1,
        retry_backoff_s=(0.01,),
        rclone_bin=str(mock_rclone),
        auto_atexit=False,
    )
    for st in (1, 2, 3, 4):
        mgr_fail.save_checkpoint({"step": st}, step=st, seen=st * 4)
    assert mgr_fail.flush_and_close(timeout_s=15.0) is True
    assert mgr_fail._prune_old_checkpoints() == []
    for st in (1, 2, 3, 4):
        assert (run_fail / f"ckpt_step{st:06d}.pt").is_file()
        assert not (run_fail / f"ckpt_step{st:06d}.pt.uploaded").exists()
    fail_flag.unlink()

    run_prune = tmp_path / "run_ok_prune"
    mgr_p = DriveCheckpointManager(
        run_dir=run_prune,
        drive_remote="mockdrive:exp_prune",
        drive_enabled=True,
        keep_last_n=2,
        rclone_bin=str(mock_rclone),
        retry_backoff_s=(0.02,),
        auto_atexit=False,
    )
    for st in (1, 2, 3, 4, 5):
        mgr_p.save_checkpoint({"step": st}, step=st, seen=st * 4, is_milestone=(st == 2))
        # Wait for single worker to write receipt before next step so coalescing doesn't skip receipts
        receipt = run_prune / f"ckpt_step{st:06d}.pt.uploaded"
        t_end = time.monotonic() + 10.0
        while not receipt.exists() and time.monotonic() < t_end:
            time.sleep(0.02)
        assert receipt.exists(), f"Missing upload receipt for step {st}"
    assert mgr_p.flush_and_close(timeout_s=15.0) is True
    assert not (run_prune / "ckpt_step000001.pt").exists()
    assert (run_prune / "ckpt_step000002.pt").is_file()  # milestone protected
    assert not (run_prune / "ckpt_step000003.pt").exists()
    assert (run_prune / "ckpt_step000004.pt").is_file()  # keep_last_n=2
    assert (run_prune / "ckpt_step000005.pt").is_file()  # keep_last_n=2

    # 4. Newest-verified resolve_latest_checkpoint (pulls newer remote, rejects corrupted remote)
    run_pull = tmp_path / "run_pull"
    mgr_pull = DriveCheckpointManager(
        run_dir=run_pull,
        drive_remote="mockdrive:exp_prune",
        drive_enabled=True,
        rclone_bin=str(mock_rclone),
        auto_atexit=False,
    )
    resolved = mgr_pull.resolve_latest_checkpoint(prefer_drive=True)
    assert resolved is not None and resolved.name == "ckpt_step000005.pt"
    assert torch.load(resolved, map_location="cpu", weights_only=False)["step"] == 5
    mgr_pull.flush_and_close(timeout_s=10.0)

    # Corrupt remote ckpt_step000005.pt -> fresh node with valid local step 3 must keep local step 3
    (remote_root / "exp_prune" / "ckpt_step000005.pt").write_bytes(b"corrupted-bytes")
    run_fallback = tmp_path / "run_fallback"
    mgr_local_seed = DriveCheckpointManager(
        run_dir=run_fallback, drive_remote=None, drive_enabled=False, auto_atexit=False
    )
    mgr_local_seed.save_checkpoint({"step": 3}, step=3, seen=12)
    mgr_local_seed.flush_and_close()

    mgr_fb = DriveCheckpointManager(
        run_dir=run_fallback,
        drive_remote="mockdrive:exp_prune",
        drive_enabled=True,
        rclone_bin=str(mock_rclone),
        auto_atexit=False,
    )
    resolved_fb = mgr_fb.resolve_latest_checkpoint(prefer_drive=True)
    assert resolved_fb is not None and resolved_fb.name == "ckpt_step000003.pt"
    mgr_fb.flush_and_close(timeout_s=10.0)

    # 5. NodeHeartbeatAgent: lease acquire, concurrent refusal, stale takeover, drain -> should_drain, table
    ctrl_run = tmp_path / "cluster_run"
    ctrl_remote = "mockdrive:cluster_exp"

    agent_a = NodeHeartbeatAgent(
        run_dir=ctrl_run,
        node_id="node-alpha",
        drive_remote=ctrl_remote,
        drive_enabled=True,
        track="disk",
        stage="disk_stage1",
        heartbeat_interval_s=10.0,
        lease_ttl_s=60.0,
        rclone_bin=str(mock_rclone),
    )
    agent_b = NodeHeartbeatAgent(
        run_dir=ctrl_run,
        node_id="node-beta",
        drive_remote=ctrl_remote,
        drive_enabled=True,
        track="disk",
        stage="disk_stage1",
        heartbeat_interval_s=10.0,
        lease_ttl_s=60.0,
        rclone_bin=str(mock_rclone),
    )

    assert agent_a.acquire_lease(track="disk", takeover_stale=False) is True
    # Concurrent acquisition while node-alpha lease is live must be refused
    assert agent_b.acquire_lease(track="disk", takeover_stale=True) is False

    # Expire node-alpha's lease in both local & mock remote control planes
    past = (_dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    for lp in (ctrl_run / "control" / "leases" / "disk.json", remote_root / "cluster_exp" / "control" / "leases" / "disk.json"):
        doc = json.loads(lp.read_text(encoding="utf-8"))
        doc["lease_expires_utc"] = past
        atomic_write_json(lp, doc)

    # Stale lease rejected when takeover_stale=False, accepted when takeover_stale=True
    assert agent_b.acquire_lease(track="disk", takeover_stale=False) is False
    assert agent_b.acquire_lease(track="disk", takeover_stale=True) is True
    lease_after = json.loads((ctrl_run / "control" / "leases" / "disk.json").read_text(encoding="utf-8"))
    remote_lease_after = json.loads(
        (remote_root / "cluster_exp" / "control" / "leases" / "disk.json").read_text(encoding="utf-8")
    )
    assert lease_after["owner_node_id"] == "node-beta" and lease_after["state"] == "ACTIVE"
    assert remote_lease_after["owner_node_id"] == "node-beta" and remote_lease_after["state"] == "ACTIVE"
    assert lease_after["lease_expires_utc"] > past

    agent_b.update_metrics(step=50, seen=400, total_steps=1000, samples_per_s=12.5, loss=0.42, last_ckpt="ckpt_step000050.pt")
    agent_b.beat_once(gpus=[{"index": 0, "name": "MockGPU", "util_pct": 85.0, "vram_used_mb": 4096, "vram_total_mb": 16384, "temp_c": 62}])

    # Remote-only drain signal -> agent_b.should_drain(check_remote=True)
    assert agent_b.should_drain(check_remote=True) is None
    request_drain(None, node_id="node-beta", drive_remote=ctrl_remote, reason="gpu_handoff", rclone_bin=str(mock_rclone))
    assert agent_b.should_drain(check_remote=True) == "gpu_handoff"

    state = fetch_cluster_state(
        run_dir=ctrl_run,
        drive_remote=ctrl_remote,
        heartbeat_interval_s=10.0,
        lease_ttl_s=60.0,
        rclone_bin=str(mock_rclone),
    )
    table = format_cluster_table(state)
    assert "CLUSTER STATUS" in table
    assert "ACTIVE LEASES" in table
    assert "CONTROL SIGNALS" in table
    assert "node-beta" in table
    assert "disk" in table
    assert "gpu_handoff" in table

    assert clear_drain(ctrl_run, node_id="node-beta", drive_remote=ctrl_remote, rclone_bin=str(mock_rclone)) is True
    agent_b.beat_once(gpus=[])
    assert agent_b.should_drain(check_remote=True) is None
    agent_b.release_lease(final_status="COMPLETED")


# ---- Test 7: Orchestrator CLI (--dry-run, --parallel, DAG order, --status) & Naming Hygiene ------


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
            "--no-drive",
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
            "--no-drive",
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
            "--no-drive",
        ]
    )
    out_dag = capsys.readouterr().out
    assert rc_dag == 0
    assert "disk -> lightglue" in out_dag
    assert out_dag.index("[fine:disk]") < out_dag.index("[fine:lightglue]")
    assert "depends_on=['disk']" in out_dag

    # 4. --status (ASCII table + JSON output)
    status_run = tmp_path / "status_run"
    hb = NodeHeartbeatAgent(
        run_dir=status_run / "disk",
        node_id="status-probe-node",
        drive_enabled=False,
        track="disk",
        stage="disk_stage1",
    )
    assert hb.acquire_lease(track="disk") is True
    hb.update_metrics(step=10, total_steps=100, status="RUNNING")
    hb.beat_once(gpus=[])

    rc_st = run_finetune.main(["--status", "--run-dir", str(status_run), "--no-drive"])
    out_st = capsys.readouterr().out
    assert rc_st == 0
    assert "CLUSTER STATUS" in out_st
    assert "ACTIVE LEASES" in out_st
    assert "status-probe-node" in out_st

    rc_st_json = run_finetune.main(["--status", "--status-json", "--run-dir", str(status_run), "--no-drive"])
    parsed_st = json.loads(capsys.readouterr().out)
    assert rc_st_json == 0
    assert any(n["node_id"] == "status-probe-node" for n in parsed_st["nodes"])
    assert any(le["track"] == "disk" for le in parsed_st["leases"])
    hb.release_lease(final_status="COMPLETED")

    # 5. Neutral-naming hygiene linter across all new fine_tuning/*.py, config.example.toml, and this test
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
    target_files = sorted(_FINE_TUNING_DIR.glob("*.py")) + [
        _FINE_TUNING_DIR / "config.example.toml",
        Path(__file__).resolve(),
    ]
    assert len(target_files) >= 12
    violations: List[str] = []
    for fpath in target_files:
        text = fpath.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if pat.search(line):
                violations.append(f"{fpath.relative_to(_REPO_ROOT)}:{lineno}")
    assert not violations, f"Forbidden personal/model-vendor naming found at: {violations}"
