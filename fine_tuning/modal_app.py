"""Modal functions, detached GDrive downloader, 10k km^2 verifier & web dashboard for SocialDivine fine-tuning.

Deployed Modal functions (shared persistent volume `socialdivine-finetune` -> `/vol`):
  - `dashboard`             : Always-on FastAPI web dashboard tracking runs, downloads, and issues
  - `download_gdrive_folder`: Detached maximal-speed rclone GDrive -> `/vol/raw_zips` + parallel unzip -> `/vol/maps` + lat/lon inventory
  - `verify_10k_scale`      : Verifies 10,000 km^2 scale readiness (IO, RAM, DEM/shard prep, CAEVL/DISK/LightGlue CUDA smoke)
  - `prepare_data`          : CPU container (16 vCPU, 64 GiB RAM) running `prepare_region_data` (`copy_maps=False`)
  - `train_coarse`          : GPU container running `fine_tuning/train_coarse.py` (CAEVL / MixVPR)
  - `train_disk`            : GPU container running `fine_tuning/train_disk.py`
  - `train_lightglue`       : GPU container running `fine_tuning/train_lightglue.py`
  - `train_dinov3`          : GPU container running `fine_tuning/fine_tuning_script/dinov3_thermal_rgb/train.py`
  - `smoke_check`           : GPU container verifying CUDA, imports, and `/vol`

Deploy once (makes dashboard live & allows fully detached `.spawn()` from laptop):
    .venv/bin/modal deploy fine_tuning/modal_app.py

Spawn detached download (safe to close laptop immediately):
    .venv/bin/python -c 'import modal; fn = modal.Function.from_name("socialdivine-finetune", "download_gdrive_folder"); print(fn.spawn("1yXQjlGZo5ugOV63FwzawYfMkH8M503xi").object_id)'
"""
from __future__ import annotations

import base64
import concurrent.futures
import datetime as _dt
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import modal

_REPO_ROOT = Path(__file__).resolve().parent.parent
_APP_ROOT = "/app"
_DINOV3_DIR = f"{_APP_ROOT}/fine_tuning/fine_tuning_script/dinov3_thermal_rgb"

GPU = os.environ.get("MODAL_GPU", "B200:1")
TRAIN_CPU = float(os.environ.get("MODAL_TRAIN_CPU", "32"))
TRAIN_MEM_MB: Tuple[int, int] = (
    int(os.environ.get("MODAL_TRAIN_MEM_MB", "32768")),
    int(os.environ.get("MODAL_TRAIN_MEM_BURST_MB", "98304")),
)
PREP_CPU = float(os.environ.get("MODAL_PREP_CPU", "32"))
PREP_MEM_MB = int(os.environ.get("MODAL_PREP_MEM_MB", "131072"))
TIMEOUT_S = int(os.environ.get("MODAL_TIMEOUT", str(24 * 3600)))
VOLUME_NAME = os.environ.get("MODAL_VOLUME", "socialdivine-finetune")
COMMIT_INTERVAL_S = int(os.environ.get("MODAL_COMMIT_INTERVAL_S", "30"))
DETACH = os.environ.get("MODAL_DETACH", "0") == "1"

# ponytail: single shared image for unified + DINOv3 + dashboard + rclone; split if pins ever diverge.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libglib2.0-0")
    .pip_install(
        "torch==2.9.1",
        "torchvision==0.24.1",
        index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "transformers==4.56.2",
        "huggingface-hub>=0.34,<1.0",
        "tokenizers>=0.22,<0.23",
        "numpy>=1.26,<3",
        "scipy",
        "opencv-python-headless>=4.10,<5",
        "pillow>=10,<13",
        "pyyaml>=6,<7",
        "rasterio>=1.3",
        "pyproj>=3.6",
        "kornia",
        "einops",
        "safetensors",
    )
    .apt_install("libexpat1")
    .apt_install("rclone", "unzip")
    .pip_install("fastapi[standard]")
    .pip_install("matplotlib")
    .env(
        {
            "HF_HOME": "/vol/hf_cache",
            "TORCH_HOME": "/vol/torch_cache",
            "SD_MODELS": "/vol/models",
            "PYTHONPATH": f"{_APP_ROOT}:{_APP_ROOT}/submission/code",
        }
    )
    .add_local_dir(
        _REPO_ROOT / "fine_tuning",
        f"{_APP_ROOT}/fine_tuning",
        ignore=["qa_samples", "weights", "runs", "*.ipynb", "__pycache__", "*.pyc", ".pytest_cache"],
    )
    .add_local_dir(
        _REPO_ROOT / "map_processing",
        f"{_APP_ROOT}/map_processing",
        ignore=["__pycache__", "*.pyc"],
    )
    .add_local_dir(
        _REPO_ROOT / "submission" / "code",
        f"{_APP_ROOT}/submission/code",
        ignore=["__pycache__", "*.pyc"],
    )
    .add_local_dir(
        _REPO_ROOT / "parameter_gen",
        f"{_APP_ROOT}/parameter_gen",
        ignore=["results", "plots", "weights_eval", "__pycache__", "*.pyc"],
    )
)

app = modal.App("socialdivine-finetune")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_secrets() -> List[modal.Secret]:
    secret_name = os.environ.get("MODAL_HF_SECRET", "").strip()
    if secret_name:
        return [modal.Secret.from_name(secret_name)]
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    return [modal.Secret.from_dict({"HF_TOKEN": hf_token})] if hf_token else []


# ---- Local-side CLI argument helpers -------------------------------------------------------------

def strip_flag(argv: Sequence[str], flag: str) -> List[str]:
    return [a for a in argv if a != flag]


def extract_local_config(argv: Sequence[str]) -> Tuple[List[str], Optional[str]]:
    """Read local `--config` file content so callers don't need to upload configs to `/vol` first."""
    args = list(argv)
    for i, tok in enumerate(args):
        if tok == "--config" and i + 1 < len(args):
            raw_path = args[i + 1]
        elif tok.startswith("--config="):
            raw_path = tok.split("=", 1)[1]
        else:
            continue
        if raw_path.startswith("/vol/") or raw_path.startswith(f"{_APP_ROOT}/"):
            return args, None
        p = Path(raw_path).expanduser()
        if p.is_file():
            return args, p.read_text(encoding="utf-8")
    return args, None


def _rewrite_config_arg(argv: Sequence[str], materialized_path: str) -> List[str]:
    out = list(argv)
    for i, tok in enumerate(out):
        if tok == "--config" and i + 1 < len(out):
            out[i + 1] = materialized_path
            return out
        if tok.startswith("--config="):
            out[i] = f"--config={materialized_path}"
            return out
    return out + ["--config", materialized_path]


# ---- Remote container helpers --------------------------------------------------------------------

def _start_periodic_commit(stop_event: threading.Event, interval_s: Optional[int] = None) -> Optional[threading.Thread]:
    every = COMMIT_INTERVAL_S if interval_s is None else interval_s
    if every <= 0:
        return None

    def _loop() -> None:
        while not stop_event.wait(every):
            try:
                vol.commit()
            except Exception as exc:
                print(f"[modal] periodic vol.commit warning: {exc}", file=sys.stderr, flush=True)

    t = threading.Thread(target=_loop, name="modal-vol-commit", daemon=True)
    t.start()
    return t


def _extract_arg_value(argv: Sequence[str], flag: str) -> Optional[str]:
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(f"{flag}="):
            return tok.split("=", 1)[1]
    return None


def _run_trainer_script(
    script_path: str,
    argv: Sequence[str],
    *,
    cwd: str = _APP_ROOT,
    config_text: Optional[str] = None,
    config_dest: str = "/tmp/modal_config.toml",
    ensure_no_drive: bool = True,
    multi_gpu: bool = True,
) -> int:
    from collections import deque
    import torch

    vol.reload()
    args = list(argv)
    if config_text is not None:
        Path(config_dest).write_text(config_text, encoding="utf-8")
        args = _rewrite_config_arg(args, config_dest)
    if ensure_no_drive and "--no-drive" not in args and "--drive-remote" not in args:
        args.append("--no-drive")

    run_dir_arg = _extract_arg_value(args, "--run-dir")
    live_log_path: Optional[Path] = None
    if run_dir_arg:
        Path(run_dir_arg).mkdir(parents=True, exist_ok=True)
        live_log_path = Path(run_dir_arg) / "live_tail.log"

    n_gpus = torch.cuda.device_count() if (multi_gpu and torch.cuda.is_available()) else 0
    if n_gpus > 1:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={n_gpus}",
            script_path,
            *args,
        ]
    else:
        cmd = [sys.executable, "-u", script_path, *args]

    stop_ev = threading.Event()
    _start_periodic_commit(stop_ev)
    tail_buf: deque[str] = deque(maxlen=80)
    last_flush = 0.0
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            tail_buf.append(line.rstrip("\r\n"))
            now = time.monotonic()
            if live_log_path is not None and (now - last_flush >= 10.0):
                try:
                    tmp = live_log_path.with_suffix(".tmp")
                    tmp.write_text("\n".join(tail_buf) + "\n", encoding="utf-8")
                    tmp.replace(live_log_path)
                    last_flush = now
                except OSError:
                    pass
        rc = int(proc.wait())
        if live_log_path is not None and tail_buf:
            try:
                tmp = live_log_path.with_suffix(".tmp")
                tmp.write_text("\n".join(tail_buf) + "\n", encoding="utf-8")
                tmp.replace(live_log_path)
            except OSError:
                pass
        return rc
    finally:
        stop_ev.set()
        vol.commit()


def _inventory_geotiffs(maps_dir: Path) -> Dict[str, Any]:
    """Inspect all GeoTIFFs under `maps_dir` and report WGS84 lat/lon bounds and area km^2."""
    import math
    import rasterio
    from rasterio.warp import transform_bounds

    known_sites = {
        "pokhran": (71.20, 26.80, 71.80, 27.40),
        "dahisar": (72.75, 18.95, 73.35, 19.35),
    }

    rasters: List[Dict[str, Any]] = []
    total_area_km2 = 0.0
    for tif in sorted(maps_dir.rglob("*.tif*")):
        if tif.suffix.lower() not in (".tif", ".tiff") or not tif.is_file():
            continue
        try:
            with rasterio.open(tif) as ds:
                w, s, e, n = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds, densify_pts=16) if ds.crs else ds.bounds
                mid_lat = 0.5 * (s + n)
                km_lat = (n - s) * 111.32
                km_lon = (e - w) * 111.32 * math.cos(math.radians(mid_lat))
                area_km2 = round(max(0.0, km_lat * km_lon), 2)
                total_area_km2 += area_km2
                matches = [
                    name
                    for name, (kw, ks, ke, kn) in known_sites.items()
                    if not (e < kw or w > ke or n < ks or s > kn)
                ]
                rasters.append(
                    {
                        "path": str(tif.relative_to(maps_dir)),
                        "size_mb": round(tif.stat().st_size / (1024 * 1024), 1),
                        "crs": str(ds.crs),
                        "shape": [ds.count, ds.height, ds.width],
                        "dtype": str(ds.dtypes[0]),
                        "wgs84_bbox": [round(w, 5), round(s, 5), round(e, 5), round(n, 5)],
                        "center_latlon": [round(mid_lat, 5), round(0.5 * (w + e), 5)],
                        "area_km2": area_km2,
                        "known_site_overlap": matches or ["NEW_LOCATION"],
                    }
                )
        except Exception as exc:
            rasters.append({"path": str(tif.relative_to(maps_dir)), "error": str(exc)})

    return {
        "updated_utc": _utc_now_iso(),
        "maps_dir": str(maps_dir),
        "raster_count": len(rasters),
        "total_area_km2_sum": round(total_area_km2, 2),
        "rasters": rasters,
    }


# ---- Web Dashboard (always-on after `modal deploy`) ----------------------------------------------

@app.function(
    image=image,
    cpu=0.25,
    memory=256,
    max_containers=1,
    scaledown_window=30,
    volumes={"/vol": vol},
)
@modal.asgi_app(label="socialdivine-dashboard")
def dashboard() -> Any:
    from fine_tuning.modal_dashboard import create_app

    return create_app("/vol", reload_fn=vol.reload)


# ---- Detached Maximal-Speed Google Drive Downloader ----------------------------------------------

@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=TIMEOUT_S,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-checkpoints")],
)
def upload_dataset_to_hf(
    repo_id: str = "chaye23/socialdivine-satara-dataset",
    zips_dir: str = "/vol/raw_zips",
) -> Dict[str, Any]:
    """Detached CPU uploader pushing ONLY dataset .zip archives from `/vol/raw_zips` to a private HF dataset."""
    from huggingface_hub import CommitOperationAdd, HfApi
    from fine_tuning.checkpoint_drive import atomic_write_json

    vol.reload()
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("Missing HF_TOKEN in Modal secret 'hf-checkpoints'.")

    api = HfApi(token=tok)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    existing = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    zips = sorted(Path(zips_dir).glob("*.zip"))
    if not zips:
        raise RuntimeError(f"No .zip files found in {zips_dir}")

    job_id = f"hf_zips_{time.strftime('%Y%m%d_%H%M%S')}"
    status_path = Path("/vol/runs/_downloads") / f"{job_id}.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)

    state: Dict[str, Any] = {
        "job_id": job_id,
        "folder_id": repo_id,
        "status": "RUNNING",
        "stage": "uploading_zips",
        "pct": 0,
        "zips_done": 0,
        "zips_total": len(zips),
        "started_utc": _utc_now_iso(),
        "updated_utc": _utc_now_iso(),
        "progress_line": f"Uploading {len(zips)} zip archive(s) -> https://huggingface.co/datasets/{repo_id}",
    }

    def _save() -> None:
        state["updated_utc"] = _utc_now_iso()
        atomic_write_json(status_path, state)
        vol.commit()

    _save()
    t0 = time.monotonic()
    try:
        for idx, zpath in enumerate(zips, start=1):
            sz_gb = round(zpath.stat().st_size / (1024 ** 3), 2)
            if zpath.name in existing:
                state["zips_done"] = idx
                state["pct"] = round(100.0 * idx / len(zips), 1)
                state["progress_line"] = f"Skipped existing {zpath.name} ({idx}/{len(zips)})"
                _save()
                continue
            state["progress_line"] = f"Uploading {zpath.name} ({sz_gb} GiB) [{idx}/{len(zips)}]..."
            _save()
            print(f"[modal:hf-dataset] {state['progress_line']}", flush=True)
            api.create_commit(
                repo_id=repo_id,
                repo_type="dataset",
                operations=[CommitOperationAdd(path_in_repo=zpath.name, path_or_fileobj=str(zpath))],
                commit_message=f"Upload dataset archive {zpath.name} ({sz_gb} GiB)",
            )
            state["zips_done"] = idx
            state["pct"] = round(100.0 * idx / len(zips), 1)
            state["progress_line"] = f"Uploaded {zpath.name} ({idx}/{len(zips)}, {round(time.monotonic() - t0, 1)}s elapsed)"
            _save()

        state["status"] = "COMPLETED"
        state["stage"] = "done"
        state["pct"] = 100
        state["total_elapsed_s"] = round(time.monotonic() - t0, 1)
        state["summary"] = f"Uploaded {len(zips)} zip file(s) to https://huggingface.co/datasets/{repo_id} in {state['total_elapsed_s']}s"
        state["progress_line"] = state["summary"]
        _save()
        return state
    except Exception as exc:
        state["status"] = "FAILED"
        state["error"] = str(exc)
        _save()
        raise


@app.function(
    image=image,
    cpu=8,
    memory=16384,
    timeout=TIMEOUT_S,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("gdrive-rclone")],
)
def download_gdrive_folder(
    folder_id: str,
    dest_zips: str = "/vol/raw_zips",
    dest_maps: str = "/vol/maps",
    extract: bool = True,
    transfers: int = 9,
    multi_thread_streams: int = 16,
) -> Dict[str, Any]:
    """Download a Google Drive folder at maximal speed to `/vol`, unzip in parallel, and inventory GeoTIFFs."""
    vol.reload()
    job_id = f"gdrive_{folder_id[:8]}_{time.strftime('%Y%m%d_%H%M%S')}"
    status_path = Path("/vol/runs/_downloads") / f"{job_id}.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    zips_dir = Path(dest_zips)
    maps_dir = Path(dest_maps)
    zips_dir.mkdir(parents=True, exist_ok=True)
    maps_dir.mkdir(parents=True, exist_ok=True)

    state: Dict[str, Any] = {
        "job_id": job_id,
        "folder_id": folder_id,
        "dest_zips": dest_zips,
        "dest_maps": dest_maps,
        "status": "RUNNING",
        "stage": "downloading",
        "started_utc": _utc_now_iso(),
        "updated_utc": _utc_now_iso(),
        "progress_line": "initializing rclone...",
    }

    def _save_state() -> None:
        state["updated_utc"] = _utc_now_iso()
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(status_path)

    _save_state()
    vol.commit()

    conf_b64 = os.environ.get("RCLONE_CONF_B64", "").strip()
    if not conf_b64:
        state["status"] = "FAILED"
        state["error"] = "Missing RCLONE_CONF_B64 in Modal secret 'gdrive-rclone'."
        _save_state()
        vol.commit()
        raise RuntimeError(state["error"])

    rclone_conf = Path("/tmp/rclone.conf")
    rclone_conf.write_bytes(base64.b64decode(conf_b64))
    os.chmod(rclone_conf, 0o600)

    cmd = [
        "rclone",
        "copy",
        f"--config={rclone_conf}",
        f"--drive-root-folder-id={folder_id}",
        f"--transfers={transfers}",
        "--checkers=16",
        f"--multi-thread-streams={multi_thread_streams}",
        "--multi-thread-cutoff=32M",
        "--drive-chunk-size=128M",
        "--buffer-size=128M",
        "--fast-list",
        "--stats=15s",
        "--stats-one-line",
        "-v",
        "gdrive:",
        str(zips_dir),
    ]

    stop_ev = threading.Event()
    _start_periodic_commit(stop_ev, interval_s=20)
    t0 = time.monotonic()
    try:
        from fine_tuning.modal_dashboard import parse_rclone_progress

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.strip()
            if s:
                print(f"[modal:download] {s}", flush=True)
                parsed = parse_rclone_progress(s)
                if parsed:
                    state["progress_line"] = s
                    state.update(parsed)
                    _save_state()
                elif "Transferred:" in s or "Copied" in s:
                    state["progress_line"] = s
                    _save_state()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"rclone copy exited with rc={rc}")

        state["download_elapsed_s"] = round(time.monotonic() - t0, 1)
        state["pct"] = 100
        state["stage"] = "committing_zips"
        _save_state()
        vol.commit()

        if extract:
            state["stage"] = "extracting"
            zips = sorted(zips_dir.glob("*.zip"))
            state["zips_total"] = len(zips)
            state["zips_done"] = 0
            state["pct"] = 0
            state["progress_line"] = f"Extracting 0/{len(zips)} zip archive(s)..."
            _save_state()
            vol.commit()

            lock = threading.Lock()

            def _extract_one(zp: Path) -> str:
                marker = maps_dir / f".extracted_{zp.stem}.ok"
                if marker.is_file():
                    msg = f"{zp.name}: skipped (already extracted)"
                else:
                    with zipfile.ZipFile(zp, "r") as zf:
                        zf.extractall(maps_dir)
                    marker.write_text(_utc_now_iso(), encoding="utf-8")
                    msg = f"{zp.name}: extracted"
                with lock:
                    state["zips_done"] = int(state.get("zips_done", 0)) + 1
                    state["pct"] = round(100.0 * state["zips_done"] / max(1, len(zips)), 1)
                    state["progress_line"] = f"Extracted {state['zips_done']}/{len(zips)} ({zp.name})"
                    _save_state()
                return msg

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, max(1, len(zips)))) as ex:
                extract_notes = list(ex.map(_extract_one, zips))
            state["extract_notes"] = extract_notes
            state["pct"] = 100

            state["stage"] = "inventorying"
            inv = _inventory_geotiffs(maps_dir)
            (maps_dir / "_inventory.json").write_text(json.dumps(inv, indent=2), encoding="utf-8")
            state["summary"] = (
                f"{inv['raster_count']} GeoTIFFs, sum_area={inv['total_area_km2_sum']} km^2 "
                f"in {round(time.monotonic() - t0, 1)}s"
            )
            state["progress_line"] = state["summary"]

        state["status"] = "COMPLETED"
        state["stage"] = "done"
        state["total_elapsed_s"] = round(time.monotonic() - t0, 1)
        _save_state()
        return state
    except Exception as exc:
        state["status"] = "FAILED"
        state["error"] = str(exc)
        _save_state()
        raise
    finally:
        stop_ev.set()
        try:
            rclone_conf.unlink(missing_ok=True)
        except OSError:
            pass
        vol.commit()


# ---- Copernicus GLO-30 DEM Fetch + Dataset Visualization -----------------------------------------

@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=1800,
    volumes={"/vol": vol},
)
def fetch_dem_and_visualize(
    maps_dir: str = "/vol/maps",
    dem_dir: str = "/vol/dem",
    viz_dir: str = "/vol/runs/_viz",
) -> Dict[str, Any]:
    """Fetch Copernicus GLO-30 30m DEM covering `/vol/maps` and generate overview & sample visualizations."""
    import math
    import urllib.request
    import numpy as np
    import rasterio
    from rasterio.windows import Window, from_bounds as win_from_bounds
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.colors import LightSource

    vol.reload()
    maps_p = Path(maps_dir)
    dem_p = Path(dem_dir)
    viz_p = Path(viz_dir)
    dem_p.mkdir(parents=True, exist_ok=True)
    viz_p.mkdir(parents=True, exist_ok=True)

    inv_path = maps_p / "_inventory.json"
    inv = json.loads(inv_path.read_text(encoding="utf-8")) if inv_path.is_file() else _inventory_geotiffs(maps_p)
    rasters = [r for r in (inv.get("rasters") or []) if "wgs84_bbox" in r]
    if not rasters:
        raise RuntimeError(f"No valid GeoTIFF rasters found in {maps_dir}")

    # 1. Determine required 1x1 deg Copernicus GLO-30 tiles
    w_all = min(r["wgs84_bbox"][0] for r in rasters)
    s_all = min(r["wgs84_bbox"][1] for r in rasters)
    e_all = max(r["wgs84_bbox"][2] for r in rasters)
    n_all = max(r["wgs84_bbox"][3] for r in rasters)

    lat_tiles = range(int(math.floor(s_all)), int(math.floor(n_all)) + 1)
    lon_tiles = range(int(math.floor(w_all)), int(math.floor(e_all)) + 1)

    dem_files: List[Path] = []
    for lat_i in lat_tiles:
        for lon_i in lon_tiles:
            ns = "N" if lat_i >= 0 else "S"
            ew = "E" if lon_i >= 0 else "W"
            stem = f"Copernicus_DSM_COG_10_{ns}{abs(lat_i):02d}_00_{ew}{abs(lon_i):03d}_00_DEM"
            url = f"https://copernicus-dem-30m.s3.amazonaws.com/{stem}/{stem}.tif"
            dest = dem_p / f"{stem}.tif"
            if not dest.is_file() or dest.stat().st_size < 1024:
                print(f"[modal:dem] Downloading {url} -> {dest}", flush=True)
                tmp = dest.with_suffix(".part")
                urllib.request.urlretrieve(url, tmp)
                tmp.replace(dest)
            dem_files.append(dest)

    # 2. Read DEM crop over union bbox (+0.05 deg pad) and compute stats + slope
    pad = 0.05
    pw, ps, pe, pn = w_all - pad, s_all - pad, e_all + pad, n_all + pad
    # Merge/read primary DEM tile (all 9 Satara tiles fit inside a single 1x1 deg tile, support multi-tile too)
    from rasterio.merge import merge as rio_merge

    srcs = [rasterio.open(p) for p in dem_files]
    try:
        dem_arr, dem_tr = rio_merge(srcs, bounds=(pw, ps, pe, pn))
        dem_2d = dem_arr[0].astype(np.float32)
        dem_crs = str(srcs[0].crs)
    finally:
        for s in srcs:
            s.close()

    valid_mask = np.isfinite(dem_2d) & (dem_2d > -500.0)
    valid_vals = dem_2d[valid_mask]
    mid_lat = 0.5 * (s_all + n_all)
    dx_m = abs(dem_tr.a) * 111320.0 * math.cos(math.radians(mid_lat))
    dy_m = abs(dem_tr.e) * 111320.0
    gy, gx = np.gradient(np.where(valid_mask, dem_2d, float(np.median(valid_vals))), dy_m, dx_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)

    # Per-tile DEM & GSD metadata
    per_tile_stats: List[Dict[str, Any]] = []
    for r in rasters:
        tif_p = maps_p / r["path"]
        tw, ts, te, tn = r["wgs84_bbox"]
        with rasterio.open(tif_p) as ds:
            gsd_m = round(0.5 * (abs(ds.res[0]) + abs(ds.res[1])), 3)
        # Slice DEM inside tile bbox
        c0 = max(0, int((tw - pw) / abs(dem_tr.a)))
        c1 = min(dem_2d.shape[1], int((te - pw) / abs(dem_tr.a)))
        r0 = max(0, int((pn - tn) / abs(dem_tr.e)))
        r1 = min(dem_2d.shape[0], int((pn - ts) / abs(dem_tr.e)))
        sub = dem_2d[r0:r1, c0:c1]
        sub_s = slope_deg[r0:r1, c0:c1]
        sub_v = sub[np.isfinite(sub) & (sub > -500.0)]
        per_tile_stats.append(
            {
                "tile": Path(r["path"]).parent.name,
                "path": r["path"],
                "gsd_m": gsd_m,
                "area_km2": r["area_km2"],
                "center_latlon": r["center_latlon"],
                "wgs84_bbox": r["wgs84_bbox"],
                "elev_min_m": round(float(np.min(sub_v)), 1) if sub_v.size else None,
                "elev_med_m": round(float(np.median(sub_v)), 1) if sub_v.size else None,
                "elev_max_m": round(float(np.max(sub_v)), 1) if sub_v.size else None,
                "relief_m": round(float(np.max(sub_v) - np.min(sub_v)), 1) if sub_v.size else None,
                "slope_p95_deg": round(float(np.percentile(sub_s, 95)), 1) if sub_s.size else None,
            }
        )

    union_km_ns = round((n_all - s_all) * 111.32, 2)
    union_km_ew = round((e_all - w_all) * 111.32 * math.cos(math.radians(mid_lat)), 2)
    dem_inv: Dict[str, Any] = {
        "updated_utc": _utc_now_iso(),
        "source": "Copernicus GLO-30 (30 m DSM COG)",
        "dem_files": [{"name": p.name, "size_mb": round(p.stat().st_size / (1024 * 1024), 2)} for p in dem_files],
        "crs": dem_crs,
        "union_wgs84_bbox": [round(w_all, 5), round(s_all, 5), round(e_all, 5), round(n_all, 5)],
        "union_span_km": [union_km_ns, union_km_ew],
        "union_bbox_area_km2": round(union_km_ns * union_km_ew, 1),
        "coverage_pct": round(100.0 * float(np.mean(valid_mask)), 2),
        "elev_min_m": round(float(np.min(valid_vals)), 1),
        "elev_p05_m": round(float(np.percentile(valid_vals, 5)), 1),
        "elev_median_m": round(float(np.median(valid_vals)), 1),
        "elev_p95_m": round(float(np.percentile(valid_vals, 95)), 1),
        "elev_max_m": round(float(np.max(valid_vals)), 1),
        "total_relief_m": round(float(np.max(valid_vals) - np.min(valid_vals)), 1),
        "slope_mean_deg": round(float(np.mean(slope_deg[valid_mask])), 2),
        "slope_p95_deg": round(float(np.percentile(slope_deg[valid_mask], 95)), 2),
        "per_tile": per_tile_stats,
    }
    (dem_p / "_dem_inventory.json").write_text(json.dumps(dem_inv, indent=2), encoding="utf-8")

    # ---- Plot 1: DEM Shaded Relief + 9 Footprints + Slope + Histogram ----
    plt.style.use("dark_background")
    ls = LightSource(azdeg=315, altdeg=42)
    extent = [pw, pe, ps, pn]
    rgb_dem = ls.shade(
        np.where(valid_mask, dem_2d, float(np.median(valid_vals))),
        cmap=plt.cm.terrain,
        vert_exag=2.5,
        blend_mode="soft",
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 7.2), dpi=140)
    fig.patch.set_facecolor("#0d1117")
    ax0, ax1 = axes

    ax0.imshow(rgb_dem, extent=extent, origin="upper", aspect="auto")
    sm = plt.cm.ScalarMappable(cmap=plt.cm.terrain, norm=plt.Normalize(vmin=dem_inv["elev_min_m"], vmax=dem_inv["elev_max_m"]))
    cb0 = fig.colorbar(sm, ax=ax0, fraction=0.042, pad=0.02)
    cb0.set_label("Elevation (m ASL)", color="#e6edf3")

    for t in per_tile_stats:
        tw, ts, te, tn = t["wgs84_bbox"]
        is_hi = (t["gsd_m"] or 1.0) < 0.45
        col = "#38bdf8" if is_hi else "#fbbf24"
        rect = mpatches.Rectangle((tw, ts), te - tw, tn - ts, fill=False, edgecolor=col, linewidth=1.8, linestyle="-" if is_hi else "--")
        ax0.add_patch(rect)
        ax0.text(
            0.5 * (tw + te),
            0.5 * (ts + tn),
            f"{t['tile']}\n{t['gsd_m']}m",
            color="#ffffff",
            fontsize=7.5,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="#0d1117", ec=col, alpha=0.72, lw=0.8),
        )
    ax0.set_title(
        f"Copernicus GLO-30 DEM + 9 Tile Footprints\nSatara / Phaltan, Maharashtra (Relief: {dem_inv['total_relief_m']} m)",
        fontsize=11,
        fontweight="bold",
    )
    ax0.set_xlabel("Longitude (°E)")
    ax0.set_ylabel("Latitude (°N)")
    ax0.grid(alpha=0.2, linestyle=":")

    im1 = ax1.imshow(np.clip(slope_deg, 0, 35), extent=extent, origin="upper", cmap="magma", aspect="auto")
    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.042, pad=0.02)
    cb1.set_label("Terrain Slope (°)", color="#e6edf3")
    for t in per_tile_stats:
        tw, ts, te, tn = t["wgs84_bbox"]
        ax1.add_patch(mpatches.Rectangle((tw, ts), te - tw, tn - ts, fill=False, edgecolor="#94a3b8", linewidth=0.9, alpha=0.7))
    ax1.set_title(
        f"Terrain Slope (mean {dem_inv['slope_mean_deg']}°, p95 {dem_inv['slope_p95_deg']}°)\n"
        f"Elev: {dem_inv['elev_min_m']}–{dem_inv['elev_max_m']} m (med {dem_inv['elev_median_m']} m)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("Longitude (°E)")
    ax1.set_ylabel("Latitude (°N)")
    ax1.grid(alpha=0.2, linestyle=":")

    # Inset elevation histogram
    ax_in = ax1.inset_axes([0.05, 0.06, 0.36, 0.24])
    ax_in.set_facecolor("#0d1117cc")
    ax_in.hist(valid_vals.ravel()[::4], bins=40, color="#38bdf8", alpha=0.85, edgecolor="none")
    ax_in.set_title("Elev Hist (m)", fontsize=8)
    ax_in.tick_params(labelsize=7)
    ax_in.set_yticks([])

    fig.tight_layout()
    p_overview = viz_p / "footprint_dem_overview.png"
    fig.savefig(p_overview, facecolor=fig.get_facecolor())
    plt.close(fig)

    # ---- Plot 2: Geographic Satellite Quicklook Mosaic vs DEM Hillshade ----
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.2), dpi=140)
    fig.patch.set_facecolor("#0d1117")
    hill = ls.hillshade(np.where(valid_mask, dem_2d, float(np.median(valid_vals))), vert_exag=2.5)
    axes[0].set_facecolor("#090c10")
    axes[0].imshow(hill, extent=extent, origin="upper", cmap="gray", alpha=0.28, aspect="auto")

    for t in per_tile_stats:
        tw, ts, te, tn = t["wgs84_bbox"]
        tile_dir = (maps_p / t["path"]).parent
        jpg_p = tile_dir / "BAND.jpg"
        if jpg_p.is_file():
            arr = np.asarray(Image.open(jpg_p).convert("L"), dtype=np.float32)
            # Robust stretch on non-zero swath pixels and mask black borders transparent
            nz = arr > 4
            if np.any(nz):
                lo, hi = np.percentile(arr[nz], [2, 98])
                norm = np.clip((arr - lo) / max(hi - lo, 1.0), 0.0, 1.0)
                rgba = np.zeros((*arr.shape, 4), dtype=np.float32)
                rgba[..., 0] = norm
                rgba[..., 1] = norm
                rgba[..., 2] = norm
                rgba[..., 3] = nz.astype(np.float32) * 0.92
                axes[0].imshow(rgba, extent=[tw, te, ts, tn], origin="upper", aspect="auto")
        axes[0].add_patch(mpatches.Rectangle((tw, ts), te - tw, tn - ts, fill=False, edgecolor="#38bdf8", linewidth=0.8, alpha=0.6))
    axes[0].set_xlim(pw, pe)
    axes[0].set_ylim(ps, pn)
    axes[0].set_title("Georeferenced Satellite Quicklook Mosaic (9 PAN Tiles)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Longitude (°E)")
    axes[0].set_ylabel("Latitude (°N)")
    axes[0].grid(alpha=0.2, linestyle=":")

    axes[1].imshow(hill, extent=extent, origin="upper", cmap="gray", aspect="auto")
    axes[1].imshow(np.where(valid_mask, dem_2d, np.nan), extent=extent, origin="upper", cmap="terrain", alpha=0.45, aspect="auto")
    for t in per_tile_stats:
        tw, ts, te, tn = t["wgs84_bbox"]
        axes[1].add_patch(mpatches.Rectangle((tw, ts), te - tw, tn - ts, fill=False, edgecolor="#38bdf8", linewidth=1.0, alpha=0.75))
    axes[1].set_title("Matching Copernicus GLO-30 Hillshade + Elevation", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Longitude (°E)")
    axes[1].set_ylabel("Latitude (°N)")
    axes[1].grid(alpha=0.2, linestyle=":")

    fig.tight_layout()
    p_mosaic = viz_p / "satellite_mosaic_preview.png"
    fig.savefig(p_mosaic, facecolor=fig.get_facecolor())
    plt.close(fig)

    # ---- Plot 3: 3x3 Native-Resolution (1:1 pixel) 512x512 Sample Crops from BAND.tif ----
    fig, axes = plt.subplots(3, 3, figsize=(14, 14), dpi=130)
    fig.patch.set_facecolor("#0d1117")
    for idx, ax in enumerate(axes.flat):
        ax.set_facecolor("#090c10")
        if idx >= len(per_tile_stats):
            ax.axis("off")
            continue
        t = per_tile_stats[idx]
        tif_p = maps_p / t["path"]
        crop = None
        with rasterio.open(tif_p) as ds:
            H, W = ds.height, ds.width
            sz = min(512, H, W)
            # Probe center then offsets for a high-valid native crop
            candidates = [(0.5, 0.5), (0.4, 0.5), (0.6, 0.5), (0.5, 0.4), (0.5, 0.6), (0.35, 0.35), (0.65, 0.65)]
            best_frac = -1.0
            for fy, fx in candidates:
                r0 = max(0, min(H - sz, int(fy * H) - sz // 2))
                c0 = max(0, min(W - sz, int(fx * W) - sz // 2))
                w_arr = ds.read(1, window=Window(c0, r0, sz, sz)).astype(np.float32)
                vf = float(np.mean(w_arr > 0))
                if vf > best_frac:
                    best_frac = vf
                    crop = w_arr
                if vf >= 0.98:
                    break
        assert crop is not None
        nz = crop > 0
        if np.any(nz):
            lo, hi = np.percentile(crop[nz], [2, 98])
            vis = np.clip((crop - lo) / max(hi - lo, 1.0), 0.0, 1.0)
        else:
            vis = np.zeros_like(crop)
        ax.imshow(vis, cmap="gray", vmin=0, vmax=1)
        ax.set_title(
            f"{t['tile']} · {t['gsd_m']} m/px · {round(512 * t['gsd_m'])}m×{round(512 * t['gsd_m'])}m\n"
            f"({t['center_latlon'][0]:.3f}°N, {t['center_latlon'][1]:.3f}°E) · Elev {t['elev_min_m']}–{t['elev_max_m']}m",
            fontsize=9,
            fontweight="bold",
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("Native-Resolution 512×512 Panchromatic Crops (2–98% Stretch) Across All 9 Tiles", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p_samples = viz_p / "tile_samples_grid.png"
    fig.savefig(p_samples, facecolor=fig.get_facecolor())
    plt.close(fig)

    viz_manifest = {
        "updated_utc": _utc_now_iso(),
        "images": [
            {
                "filename": "footprint_dem_overview.png",
                "title": "Copernicus GLO-30 DEM, Tile Footprints & Terrain Slope",
                "caption": f"Relief {dem_inv['total_relief_m']} m ({dem_inv['elev_min_m']}–{dem_inv['elev_max_m']} m ASL), p95 slope {dem_inv['slope_p95_deg']}°, 100% DEM coverage.",
                "size_kb": round(p_overview.stat().st_size / 1024, 1),
            },
            {
                "filename": "satellite_mosaic_preview.png",
                "title": "Georeferenced Satellite Quicklook Mosaic vs DEM Hillshade",
                "caption": "All 9 panchromatic tiles composited in WGS84 alongside the matching Copernicus 30 m hillshade.",
                "size_kb": round(p_mosaic.stat().st_size / 1024, 1),
            },
            {
                "filename": "tile_samples_grid.png",
                "title": "Native-Resolution 512×512 Crops (All 9 Tiles)",
                "caption": "1:1 pixel crops showing true sharpness (~0.28 m GSD for 7 large tiles, ~0.6 m GSD for 2 smaller tiles).",
                "size_kb": round(p_samples.stat().st_size / 1024, 1),
            },
        ],
    }
    (viz_p / "manifest.json").write_text(json.dumps(viz_manifest, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[modal:viz] Generated 3 visualizations + DEM inventory -> {viz_p}", flush=True)
    return {"dem": dem_inv, "viz": viz_manifest}


# ---- 10,000 km^2 Scale Readiness Verification ----------------------------------------------------

# Use single-GPU for smoke/verify probes unless overridden
@app.function(
    image=image,
    gpu=os.environ.get("MODAL_SMOKE_GPU", "L40S"),
    cpu=8,
    memory=32768,
    timeout=1800,
    volumes={"/vol": vol},
)
def verify_10k_scale() -> Dict[str, Any]:
    """Verify Modal GPU, RAM, /vol I/O, 10,000 km^2 geo/shard math, and CAEVL/DISK/LightGlue CUDA steps."""
    import numpy as np
    import rasterio
    from rasterio.transform import from_bounds
    import torch
    from fine_tuning.geo_config import GeoRegionConfig, assign_spatial_val_split, filter_points_by_regions
    from fine_tuning.prepare_data import prepare_region_data, set_single_thread_env
    from fine_tuning.settings import RunConfig

    vol.reload()
    errors: List[str] = []
    report: Dict[str, Any] = {
        "timestamp_utc": _utc_now_iso(),
        "overall_ok": False,
        "hardware": {
            "cuda": torch.cuda.is_available(),
            "gpu_count": torch.cuda.device_count(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
            if torch.cuda.is_available()
            else 0.0,
            "cpu_count": os.cpu_count(),
            "shm_free_gb": round(shutil.disk_usage("/dev/shm").free / (1024 ** 3), 2)
            if os.path.isdir("/dev/shm")
            else 0.0,
            "tmp_free_gb": round(shutil.disk_usage("/tmp").free / (1024 ** 3), 2),
        },
        "checks": {},
        "errors": errors,
    }

    # 1. /vol sequential write & read throughput (256 MiB probe)
    io_probe = Path("/vol/runs/_verify/_io_probe.bin")
    io_probe.parent.mkdir(parents=True, exist_ok=True)
    buf = os.urandom(64 * 1024 * 1024)
    t0 = time.monotonic()
    with io_probe.open("wb") as f:
        for _ in range(4):
            f.write(buf)
        f.flush()
        os.fsync(f.fileno())
    w_s = max(1e-3, time.monotonic() - t0)
    t1 = time.monotonic()
    _ = io_probe.read_bytes()
    r_s = max(1e-3, time.monotonic() - t1)
    io_probe.unlink(missing_ok=True)
    report["checks"]["vol_io_256mb"] = {
        "write_mb_s": round(256.0 / w_s, 1),
        "read_mb_s": round(256.0 / r_s, 1),
    }

    # 2. 10,000 km^2 (100 km x 100 km) geographic split & exclusion math benchmark (160,000 grid cells @ 250 m spacing)
    t_geo = time.monotonic()
    rng = np.random.default_rng(42)
    # 100 km x 100 km around 27.0N, 71.5E -> ~0.90 deg lat x 1.01 deg lon
    n_pts = 160_000
    lats = rng.uniform(26.5, 27.40, size=n_pts)
    lons = rng.uniform(71.0, 72.01, size=n_pts)
    geo_cfg = GeoRegionConfig(val_block_km=18.0, val_fraction=0.10, val_seed=42)
    keep = filter_points_by_regions(lats, lons, geo_cfg, footprint_radius_m=1500.0)
    splits, _ = assign_spatial_val_split(
        lats[keep],
        lons[keep],
        val_block_km=geo_cfg.val_block_km,
        val_fraction=geo_cfg.val_fraction,
        seed=geo_cfg.val_seed,
        buffer_m=1500.0,
    )
    report["checks"]["geo_10k_km2_grid"] = {
        "n_cells_250m": n_pts,
        "train_cells": int(np.sum(splits == 0)),
        "val_cells": int(np.sum(splits == 1)),
        "buffer_dropped": int(np.sum(splits == -1)),
        "elapsed_s": round(time.monotonic() - t_geo, 3),
        "projected_40k_shards_gb": round(40_000 * (512 * 512 * 4) / (1024 ** 3), 2),
        "projected_dem_mosaic_30m_mb": round(((100_000 / 30.0) ** 2 * 4) / (1024 ** 2), 1),
    }

    # 3. Real end-to-end prepare_region_data -> CAEVL + DISK -> LightGlue CUDA smoke run
    with tempfile.TemporaryDirectory(prefix="sd_10k_verify_") as td:
        td_p = Path(td)
        map_d = td_p / "maps"
        dem_d = td_p / "dem"
        work_d = td_p / "work"
        run_d = td_p / "run"
        map_d.mkdir()
        dem_d.mkdir()

        # Synthetic 1024x1024 RGB satellite GeoTIFF (~2.0 km x 2.0 km @ 2m GSD) + DEM
        h, w = 1024, 1024
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        sat = np.stack(
            [
                np.clip(120 + 60 * np.sin(xx / 17.0) * np.cos(yy / 19.0) + rng.normal(0, 12, (h, w)), 10, 245),
                np.clip(115 + 55 * np.cos(xx / 23.0 + yy / 29.0) + rng.normal(0, 12, (h, w)), 10, 245),
                np.clip(110 + 50 * np.sin((xx + yy) / 13.0) + rng.normal(0, 12, (h, w)), 10, 245),
            ],
            axis=0,
        ).astype(np.uint8)
        tr_sat = from_bounds(71.40, 27.00, 71.42, 27.02, w, h)
        with rasterio.open(
            map_d / "synth_sat.tif",
            "w",
            driver="GTiff",
            height=h,
            width=w,
            count=3,
            dtype="uint8",
            crs="EPSG:4326",
            transform=tr_sat,
        ) as dst:
            dst.write(sat)

        dem = (250.0 + 40.0 * np.sin(xx[:128, :128] / 20.0) + 25.0 * np.cos(yy[:128, :128] / 25.0)).astype(np.float32)
        tr_dem = from_bounds(71.39, 26.99, 71.43, 27.03, 128, 128)
        with rasterio.open(
            dem_d / "synth_dem.tif",
            "w",
            driver="GTiff",
            height=128,
            width=128,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=tr_dem,
        ) as dst:
            dst.write(dem, 1)

        cfg = RunConfig()
        cfg.data_prep.copy_maps = False
        cfg.data_prep.storage_mode = "shard_cache"
        cfg.data_prep.shard_target_count = 64
        cfg.data_prep.shard_size = 32
        cfg.data_prep.num_prep_workers = 2
        cfg.data_prep.cell_spacing_m = 200.0
        cfg.data_prep.min_edge_density = 0.0
        cfg.checkpoint.drive_enabled = False
        cfg.monitor.sync_heartbeat_to_drive = False
        set_single_thread_env(cfg.data_prep.gdal_cache_mb)

        t_prep = time.monotonic()
        prep_geo = GeoRegionConfig(val_block_km=0.8, val_fraction=0.25, val_seed=42)
        prep_sum = prepare_region_data(
            map_dir=str(map_d),
            work_dir=str(work_d),
            cfg=cfg,
            geo_cfg=prep_geo,
            dem_dir=str(dem_d),
            force=True,
        )
        report["checks"]["prepare_region_data"] = {
            "ok": True,
            "elapsed_s": round(time.monotonic() - t_prep, 2),
            "n_anchors_total": prep_sum.get("n_anchors_total"),
            "storage_mode": prep_sum.get("storage_mode"),
        }

        # GPU micro-training checks: CAEVL -> DISK -> LightGlue
        stages = [
            (
                "caevl_cuda",
                [
                    sys.executable, "-u", f"{_APP_ROOT}/fine_tuning/train_coarse.py",
                    "--arch", "cnn", "--work-dir", str(work_d), "--run-dir", str(run_d / "caevl"),
                    "--epochs-ae", "1", "--epochs-vicregl", "1", "--max-steps", "2",
                    "--batch-size", "4", "--no-drive",
                ],
            ),
            (
                "disk_cuda",
                [
                    sys.executable, "-u", f"{_APP_ROOT}/fine_tuning/train_disk.py",
                    "--work-dir", str(work_d), "--run-dir", str(run_d / "disk"),
                    "--init-weights", "random", "--steps", "2", "--batch-size", "2", "--no-drive",
                ],
            ),
            (
                "lightglue_cuda",
                [
                    sys.executable, "-u", f"{_APP_ROOT}/fine_tuning/train_lightglue.py",
                    "--work-dir", str(work_d), "--run-dir", str(run_d / "lightglue"),
                    "--disk-weights", str(run_d / "disk" / "exports" / "disk.pt"),
                    "--init-lg", "random", "--steps", "2", "--batch-size", "2", "--no-drive",
                ],
            ),
        ]
        for name, cmd in stages:
            ts = time.monotonic()
            proc = subprocess.run(cmd, cwd=_APP_ROOT, capture_output=True, text=True)
            ok = proc.returncode == 0
            report["checks"][name] = {
                "ok": ok,
                "returncode": proc.returncode,
                "elapsed_s": round(time.monotonic() - ts, 2),
                "tail": "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-8:]),
            }
            if not ok:
                errors.append(f"{name} failed rc={proc.returncode}")
                if name == "disk_cuda":
                    break

    report["overall_ok"] = len(errors) == 0 and report["hardware"]["cuda"]
    out_p = Path("/vol/runs/_verify/10k_scale_report.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[modal:verify_10k] overall_ok={report['overall_ok']} errors={errors}", flush=True)
    return report


# ---- Per-stage Modal functions -------------------------------------------------------------------

@app.function(
    image=image,
    gpu=os.environ.get("MODAL_SMOKE_GPU", "L40S"),
    timeout=600,
    volumes={"/vol": vol},
    secrets=_resolve_secrets(),
)
def smoke_check() -> Dict[str, Any]:
    import cv2
    import kornia
    import pyproj
    import rasterio
    import scipy
    import torch
    import transformers
    import fine_tuning
    import sd

    vol.reload()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    info = {
        "cuda": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count(),
        "gpu_name": gpu_name,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "rasterio": rasterio.__version__,
        "pyproj": pyproj.__version__,
        "cv2": cv2.__version__,
        "scipy": scipy.__version__,
        "kornia": kornia.__version__,
        "hf_token_set": bool(os.environ.get("HF_TOKEN")),
        "vol_entries": sorted(p.name for p in Path("/vol").iterdir()) if Path("/vol").is_dir() else [],
        "fine_tuning_file": fine_tuning.__file__,
        "sd_file": sd.__file__,
    }
    print(f"[modal:smoke] {info}", flush=True)
    return info


@app.function(
    image=image,
    cpu=PREP_CPU,
    memory=PREP_MEM_MB,
    timeout=TIMEOUT_S,
    volumes={"/vol": vol},
)
def prepare_data(
    map_dir: str,
    work_dir: str,
    dem_dir: Optional[str] = None,
    run_dir: Optional[str] = None,
    config_path: Optional[str] = None,
    config_text: Optional[str] = None,
    preset: Optional[str] = None,
    force: bool = False,
) -> Dict[str, Any]:
    from collections import deque
    import re
    from fine_tuning.checkpoint_drive import atomic_write_json
    from fine_tuning.geo_config import build_frozen_manifest, load_toml_config
    from fine_tuning.prepare_data import prepare_region_data, set_single_thread_env

    vol.reload()
    eff_config = config_path
    if config_text is not None:
        eff_config = "/tmp/modal_prep_config.toml"
        Path(eff_config).write_text(config_text, encoding="utf-8")

    overrides: Dict[str, Any] = {
        "map_dir": map_dir,
        "work_dir": work_dir,
        "data_prep.copy_maps": False,  # /vol/maps is already on the persistent Modal Volume
        "checkpoint.drive_enabled": False,
        "monitor.sync_heartbeat_to_drive": False,
    }
    if dem_dir:
        overrides["dem_dir"] = dem_dir
    if preset:
        overrides["preset"] = preset

    cfg, geo_cfg = load_toml_config(eff_config, cli_overrides=overrides)
    set_single_thread_env(cfg.data_prep.gdal_cache_mb)

    prep_prog_path: Optional[Path] = (Path(run_dir) / "prepare_progress.json") if run_dir else None
    prep_logs: deque[str] = deque(maxlen=60)
    prep_state: Dict[str, Any] = {
        "status": "RUNNING",
        "phase": "initializing",
        "pct": 5.0,
        "pyramids_done": 0,
        "pyramids_total": 0,
        "started_utc": _utc_now_iso(),
        "updated_utc": _utc_now_iso(),
        "last_message": "Starting prepare_region_data...",
        "recent_logs": [],
    }
    t_prep0 = time.monotonic()

    def _write_prep_state() -> None:
        if prep_prog_path is None:
            return
        prep_state["updated_utc"] = _utc_now_iso()
        prep_state["elapsed_s"] = round(time.monotonic() - t_prep0, 1)
        prep_state["recent_logs"] = list(prep_logs)
        atomic_write_json(prep_prog_path, prep_state)

    def _on_prep_log(msg: str) -> None:
        print(f"[modal:prepare] {msg}", flush=True)
        prep_logs.append(msg)
        prep_state["last_message"] = msg
        low = msg.lower()
        if "pyramid m" in low:
            prep_state["phase"] = "pyramids"
            prep_state["pyramids_done"] = int(prep_state["pyramids_done"]) + 1
            tot = max(int(prep_state["pyramids_total"] or 9), int(prep_state["pyramids_done"]))
            prep_state["pct"] = round(10.0 + 45.0 * min(1.0, prep_state["pyramids_done"] / tot), 1)
        elif "pyramids:" in low:
            prep_state["phase"] = "dem_mosaic"
            prep_state["pct"] = 58.0
        elif "dem region" in low:
            prep_state["phase"] = "anchors"
            prep_state["pct"] = 68.0
        elif "anchors.npz" in low:
            prep_state["phase"] = "shard_cache"
            prep_state["pct"] = 76.0
        elif "shard " in low or "shard cache" in low:
            prep_state["phase"] = "shard_cache"
            m_sh = re.search(r"(\d+)\s*/\s*(\d+)", msg)
            if m_sh:
                done_s, tot_s = int(m_sh.group(1)), max(1, int(m_sh.group(2)))
                prep_state["pct"] = round(76.0 + 22.0 * min(1.0, done_s / tot_s), 1)
            else:
                prep_state["pct"] = 96.0
        elif "complete in" in low:
            prep_state["phase"] = "done"
            prep_state["pct"] = 100.0
        _write_prep_state()

    stop_ev = threading.Event()
    _start_periodic_commit(stop_ev, interval_s=20)
    try:
        if run_dir:
            run_p = Path(run_dir)
            run_p.mkdir(parents=True, exist_ok=True)
            manifest = build_frozen_manifest(cfg, geo_cfg, toml_path=eff_config)
            atomic_write_json(run_p / "run_manifest.json", manifest)
            # Count rasters for accurate pyramid progress
            n_tifs = sum(1 for p in Path(map_dir).rglob("*.tif*") if p.suffix.lower() in (".tif", ".tiff")) if Path(map_dir).is_dir() else 0
            prep_state["pyramids_total"] = n_tifs
            _write_prep_state()
            vol.commit()

        summary = prepare_region_data(
            map_dir=map_dir,
            work_dir=work_dir,
            cfg=cfg,
            geo_cfg=geo_cfg,
            dem_dir=dem_dir,
            force=force,
            log=_on_prep_log,
        )
        _unpack_shard_mmaps(work_dir, workers=min(16, max(4, int(PREP_CPU))))
        prep_state["status"] = "COMPLETED"
        prep_state["phase"] = "done"
        prep_state["pct"] = 100.0
        prep_state["summary"] = {
            k: summary.get(k) for k in ("n_anchors_total", "storage_mode", "n_scenes", "n_regions") if k in summary
        }
        _write_prep_state()
        return dict(summary)
    except Exception as exc:
        prep_state["status"] = "FAILED"
        prep_state["error"] = str(exc)
        _write_prep_state()
        raise
    finally:
        stop_ev.set()
        vol.commit()


def _unpack_shard_mmaps(work_dir: str, workers: int = 16) -> Dict[str, Any]:
    """Unpack shard_*.npz files into zero-CRC32 memory-mapped .npy directories for ShardPatchStore."""
    import numpy as np

    shards_dir = Path(work_dir) / "prep" / "shards"
    mmap_root = shards_dir / "mmap"
    mmap_root.mkdir(parents=True, exist_ok=True)
    shard_files = sorted(shards_dir.glob("shard_*.npz"))
    keys = ("sat_u8", "valid_u8", "dem_rel_i16", "meta_f32", "latlon_f64")

    def _one(sf: Path) -> Tuple[str, bool]:
        out_dir = mmap_root / sf.stem
        if all((out_dir / f"{k}.npy").is_file() for k in keys):
            return sf.name, False
        tmp_dir = mmap_root / f".{sf.stem}.tmp"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with np.load(sf) as npz:
            for k in keys:
                np.save(tmp_dir / f"{k}.npy", npz[k])
        if out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)
        tmp_dir.replace(out_dir)
        return sf.name, True

    t0 = time.monotonic()
    unpacked = 0
    skipped = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for name, did in ex.map(_one, shard_files):
            if did:
                unpacked += 1
            else:
                skipped += 1
    dt = round(time.monotonic() - t0, 2)
    res = {
        "work_dir": work_dir,
        "total_shards": len(shard_files),
        "unpacked": unpacked,
        "skipped": skipped,
        "elapsed_s": dt,
    }
    print(f"[modal:mmap] {res}", flush=True)
    return res


@app.function(
    image=image,
    cpu=16,
    memory=16384,
    timeout=1800,
    volumes={"/vol": vol},
)
def build_shard_mmaps(work_dir: str = "/vol/work/satara_v1") -> Dict[str, Any]:
    """One-shot CPU job converting .npz shards to zero-CRC32 mmap .npy directories on /vol."""
    vol.reload()
    res = _unpack_shard_mmaps(work_dir, workers=16)
    vol.commit()
    return res


@app.function(
    image=image,
    gpu=GPU,
    cpu=TRAIN_CPU,
    memory=TRAIN_MEM_MB,
    timeout=TIMEOUT_S,
    volumes={"/vol": vol},
)
def train_coarse(argv: List[str], config_text: Optional[str] = None) -> int:
    return _run_trainer_script(
        f"{_APP_ROOT}/fine_tuning/train_coarse.py",
        argv,
        config_text=config_text,
    )


@app.function(
    image=image,
    gpu=GPU,
    cpu=TRAIN_CPU,
    memory=TRAIN_MEM_MB,
    timeout=TIMEOUT_S,
    volumes={"/vol": vol},
)
def train_disk(argv: List[str], config_text: Optional[str] = None) -> int:
    return _run_trainer_script(
        f"{_APP_ROOT}/fine_tuning/train_disk.py",
        argv,
        config_text=config_text,
    )


@app.function(
    image=image,
    gpu=GPU,
    cpu=TRAIN_CPU,
    memory=TRAIN_MEM_MB,
    timeout=TIMEOUT_S,
    volumes={"/vol": vol},
)
def train_lightglue(argv: List[str], config_text: Optional[str] = None) -> int:
    return _run_trainer_script(
        f"{_APP_ROOT}/fine_tuning/train_lightglue.py",
        argv,
        config_text=config_text,
    )


@app.function(
    image=image,
    gpu=GPU,
    timeout=TIMEOUT_S,
    volumes={"/vol": vol},
    secrets=_resolve_secrets(),
)
def train_dinov3(argv: List[str], config_text: Optional[str] = None) -> int:
    vol.reload()
    vol_runs = Path("/vol/runs/dinov3")
    vol_runs.mkdir(parents=True, exist_ok=True)
    link = Path(_DINOV3_DIR) / "runs"
    if not link.exists() and not link.is_symlink():
        link.symlink_to(vol_runs)
    return _run_trainer_script(
        f"{_DINOV3_DIR}/train.py",
        argv,
        cwd=_DINOV3_DIR,
        config_text=config_text,
        config_dest=f"{_DINOV3_DIR}/_modal_config.yaml",
        ensure_no_drive=False,
        multi_gpu=False,
    )


_TEN_PCT_SUFFIXES = tuple(f"_p{pct:02d}.pt" for pct in range(10, 110, 10)) + tuple(
    f"_p{pct:02d}.pt.sha256" for pct in range(10, 110, 10)
)
_FINAL_EXPORT_NAMES = {
    "caevl.pt",
    "caevl.pt.sha256",
    "mixvpr.pt",
    "mixvpr.pt.sha256",
    "disk.pt",
    "disk.pt.sha256",
    "lightglue.pt",
    "lightglue.pt.sha256",
    "lg_disk.pt",
    "lg_disk.pt.sha256",
    "lg_disk_best.pt",
    "lg_disk_best.pt.sha256",
}


def _is_10pct_export_rel(rel: str) -> bool:
    """Return True only for 10%-increment exports (p10..p100), best/final exports, and their .sha256 sidecars."""
    if "/exports/" not in f"/{rel}":
        return False
    name = Path(rel).name
    if name in _FINAL_EXPORT_NAMES or name.endswith("_query_mean.json"):
        return True
    return name.endswith(_TEN_PCT_SUFFIXES)


def _hf_sync_once(
    run_p: Path,
    repo_id: str,
    uploaded_sig: Dict[str, Tuple[int, int]],
    sync_state: Dict[str, Any],
    api: Any,
    *,
    force_metrics_only: bool = False,
    hf_repo_subdir: Optional[str] = None,
) -> int:
    """Batch-commit 10%-increment exports (p10..p100), best/final exports, & .sha256 sidecars to HF Hub."""
    from huggingface_hub import CommitOperationAdd
    from fine_tuning.checkpoint_drive import atomic_write_json

    now_m = time.monotonic()
    backoff_until = float(sync_state.get("_backoff_until_mono", 0.0))
    if not force_metrics_only and now_m < backoff_until:
        return 0

    ops: List[Any] = []
    pending_sigs: Dict[str, Tuple[int, int]] = {}
    has_ckpt_change = False
    run_prefix = run_p.name

    for p in sorted(run_p.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(run_p).as_posix()
        if rel.endswith((".tmp", ".part", ".lock")) or "/control/" in f"/{rel}":
            continue
        is_ckpt = _is_10pct_export_rel(rel) or rel.endswith("final_exports_manifest.json")
        is_meta = rel.endswith(("metrics.jsonl", "run_manifest.json", "manifest.json"))
        if not (is_ckpt or is_meta):
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        if st.st_size <= 0:
            continue
        sig = (int(st.st_mtime), int(st.st_size))
        if uploaded_sig.get(rel) == sig:
            continue
        if is_ckpt:
            has_ckpt_change = True
        if hf_repo_subdir:
            repo_path = f"{hf_repo_subdir.strip('/')}/{p.name}"
        else:
            repo_path = f"{run_prefix}/{rel}"
        ops.append(CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(p)))
        pending_sigs[rel] = sig

    # Commit only when a 10%-increment / final export changed (or final flush)
    if not ops or (not has_ckpt_change and not force_metrics_only):
        return 0

    try:
        api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=ops,
            commit_message=f"[{run_prefix}] sync {len(ops)} 10%-export/metric file(s) @ {_utc_now_iso()}",
        )
        uploaded_sig.update(pending_sigs)
        sync_state["status"] = "SYNCED"
        sync_state["files_uploaded"] = len(uploaded_sig)
        sync_state["commits"] = int(sync_state.get("commits", 0)) + 1
        sync_state["last_files"] = sorted(pending_sigs.keys())[-8:]
        sync_state["last_sync_utc"] = _utc_now_iso()
        sync_state["last_error"] = None
        sync_state.pop("_backoff_until_mono", None)
        atomic_write_json(run_p / "hf_sync.json", {k: v for k, v in sync_state.items() if not k.startswith("_")})
        print(f"[modal:hf-sync] Committed {len(ops)} file(s) -> https://huggingface.co/{repo_id}", flush=True)
        return len(ops)
    except Exception as exc:
        err_s = str(exc)
        if "403" in err_s and "storage limit" in err_s.lower():
            sync_state["_backoff_until_mono"] = time.monotonic() + 1800.0
            sync_state["status"] = "STORAGE_FULL"
            sync_state["last_error"] = "HF Free 100 GB private storage cap reached; delete raw maps from private HF dataset or upgrade to PRO (backing off 30m)."
        elif "429" in err_s or "rate limit" in err_s.lower():
            sync_state["_backoff_until_mono"] = time.monotonic() + 330.0
            sync_state["status"] = "RATE_LIMITED"
            sync_state["last_error"] = "HF 429 rate limit (1000 req/5min); backing off 5.5m."
        else:
            sync_state["_backoff_until_mono"] = time.monotonic() + 180.0
            sync_state["status"] = "ERROR"
            sync_state["last_error"] = err_s[:400]
        sync_state["last_sync_utc"] = _utc_now_iso()
        atomic_write_json(run_p / "hf_sync.json", {k: v for k, v in sync_state.items() if not k.startswith("_")})
        print(f"[modal:hf-sync] WARNING: commit deferred: {sync_state['last_error']}", file=sys.stderr, flush=True)
        return 0


@app.function(
    image=image,
    cpu=2,
    memory=2048,
    timeout=1800,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-checkpoints")],
)
def upload_10pct_checkpoints_to_hf(
    run_dir: str = "/vol/runs/satara_b200_v2",
    repo_id: str = "chaye23/socialdivine-satara-checkpoints",
) -> Dict[str, Any]:
    """On-demand CPU job uploading ONLY 10%-increment exports (p10..p100) + final exports to HF Hub."""
    from huggingface_hub import HfApi

    vol.reload()
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("Missing HF_TOKEN in Modal secret 'hf-checkpoints'.")
    api = HfApi(token=tok)
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    sync_state: Dict[str, Any] = {"repo_id": repo_id, "status": "READY", "files_uploaded": 0, "commits": 0}
    n = _hf_sync_once(Path(run_dir), repo_id, {}, sync_state, api, force_metrics_only=False)
    vol.commit()
    return {"uploaded": n, "state": {k: v for k, v in sync_state.items() if not k.startswith("_")}}


def _start_hf_sync_thread(
    run_p: Path,
    repo_id: Optional[str],
    stop_event: threading.Event,
    interval_s: int = 60,
) -> Tuple[Optional[threading.Thread], Callable[[], None]]:
    """Start periodic batched HuggingFace Hub checkpoint uploader; returns `(thread, final_flush_fn)`."""
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not repo_id or not tok:
        return None, (lambda: None)

    from huggingface_hub import HfApi
    from fine_tuning.checkpoint_drive import atomic_write_json

    api = HfApi(token=tok)
    uploaded_sig: Dict[str, Tuple[int, int]] = {}
    sync_state: Dict[str, Any] = {
        "repo_id": repo_id,
        "status": "INITIALIZING",
        "files_uploaded": 0,
        "commits": 0,
        "last_files": [],
        "last_sync_utc": _utc_now_iso(),
        "last_error": None,
    }
    try:
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
        sync_state["status"] = "READY"
    except Exception as exc:
        sync_state["status"] = "ERROR"
        sync_state["last_error"] = str(exc)
        print(f"[modal:hf-sync] WARNING: create_repo({repo_id}) failed: {exc}", file=sys.stderr, flush=True)
    atomic_write_json(run_p / "hf_sync.json", sync_state)

    lock = threading.Lock()

    def _flush(final: bool = False) -> None:
        with lock:
            _hf_sync_once(run_p, repo_id, uploaded_sig, sync_state, api, force_metrics_only=final)

    def _loop() -> None:
        while not stop_event.wait(interval_s):
            _flush(final=False)

    t = threading.Thread(target=_loop, name="modal-hf-sync", daemon=True)
    t.start()
    return t, (lambda: _flush(final=True))


def _collect_sys_telemetry_sample(
    prev_cpu: Optional[Dict[str, Any]],
    prev_proc_ticks: Dict[int, Tuple[int, float]],
    history: Dict[str, List[float]],
    mem_limit_gb: float = 64.0,
    alloc_cpus: float = 32.0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Collect accurate cgroup + /proc/meminfo + btop CPU/RAM/process + multi-sample GPU stats."""
    now_mono = time.monotonic()

    # 1. Exact container CPU utilization via cgroup cpuacct.usage + per-core bars from /proc/stat
    cur_cpu: Dict[str, Any] = {"_mono": now_mono}
    try:
        cur_cpu["_cgroup_ns"] = int(Path("/sys/fs/cgroup/cpuacct/cpuacct.usage").read_text(encoding="utf-8").strip())
    except Exception:
        pass
    try:
        for line in Path("/proc/stat").read_text(encoding="utf-8").splitlines():
            if line.startswith("cpu"):
                parts = line.split()
                vals = [int(x) for x in parts[1:]]
                idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                cur_cpu[parts[0]] = (sum(vals), idle)
    except OSError:
        pass

    cpu_stat_total = 0.0
    per_core: List[float] = []
    if prev_cpu:
        for k, val in cur_cpu.items():
            if k.startswith("_") or k not in prev_cpu:
                continue
            tot, idle = val
            dt = tot - prev_cpu[k][0]
            di = idle - prev_cpu[k][1]
            pct = round(max(0.0, min(100.0, 100.0 * (dt - di) / max(1, dt))), 1) if dt > 0 else 0.0
            if k == "cpu":
                cpu_stat_total = pct
            elif k[3:].isdigit():
                per_core.append(pct)
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        load1 = load5 = load15 = 0.0

    # 2. Container process list
    clk_tck = os.sysconf(os.sysconf_names["SC_CLK_TCK"]) if hasattr(os, "sysconf") else 100
    procs: List[Dict[str, Any]] = []
    total_rss_kb = 0
    proc_cpu_sum = 0.0
    seen_pids: set[int] = set()
    for pid_s in os.listdir("/proc"):
        if not pid_s.isdigit():
            continue
        pid = int(pid_s)
        seen_pids.add(pid)
        try:
            st_txt = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
            rss_kb = 0
            data_kb = 0
            for ln in st_txt.splitlines():
                if ln.startswith("VmRSS:"):
                    rss_kb = int(ln.split()[1])
                elif ln.startswith("VmData:"):
                    data_kb = int(ln.split()[1])
            stat_parts = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace").rsplit(")", 1)[-1].split()
            ticks = int(stat_parts[11]) + int(stat_parts[12])
            p_cpu = 0.0
            if pid in prev_proc_ticks:
                old_t, old_m = prev_proc_ticks[pid]
                dt_s = max(0.05, now_mono - old_m)
                p_cpu = round(max(0.0, 100.0 * (ticks - old_t) / (clk_tck * dt_s)), 1)
            prev_proc_ticks[pid] = (ticks, now_mono)
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace").strip()
            if not cmd:
                cmd = f"[{pid}]"
            total_rss_kb += rss_kb
            proc_cpu_sum += p_cpu
            if rss_kb > 0 or p_cpu > 0:
                procs.append(
                    {
                        "pid": pid,
                        "cpu_pct": p_cpu,
                        "anon_mb": round((data_kb or rss_kb) / 1024.0, 1),
                        "rss_mb": round(rss_kb / 1024.0, 1),
                        "cmd": cmd[:110],
                    }
                )
        except Exception:
            continue
    for old_pid in list(prev_proc_ticks):
        if old_pid not in seen_pids:
            prev_proc_ticks.pop(old_pid, None)
    procs.sort(key=lambda x: (x["cpu_pct"], x["rss_mb"]), reverse=True)

    # Prefer cgroup cpuacct delta for exact container CPU utilization (relative to allocated vCPUs)
    eff_cpus = max(1.0, float(alloc_cpus or (os.cpu_count() or 1)))
    cores_used = round(proc_cpu_sum / 100.0, 2)
    cpu_total = cpu_stat_total
    if prev_cpu and "_cgroup_ns" in cur_cpu and "_cgroup_ns" in prev_cpu:
        dt_s = max(0.05, now_mono - float(prev_cpu.get("_mono", now_mono - 1.0)))
        d_ns = max(0, int(cur_cpu["_cgroup_ns"]) - int(prev_cpu["_cgroup_ns"]))
        cg_cores = (d_ns / 1e9) / dt_s
        cores_used = round(cg_cores, 2)
        cpu_total = round(max(0.0, min(100.0, 100.0 * cg_cores / eff_cpus)), 1)
    elif proc_cpu_sum > 0:
        cpu_total = round(max(0.0, min(100.0, proc_cpu_sum / eff_cpus)), 1)

    # 3. True container RAM from cgroup memory + /proc/meminfo (avoids 24x shared mmap double-counting)
    meminfo_kb: Dict[str, int] = {}
    try:
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ":" in ln:
                k_m, rest_m = ln.split(":", 1)
                toks = rest_m.strip().split()
                if toks and toks[0].isdigit():
                    meminfo_kb[k_m.strip()] = int(toks[0])
    except OSError:
        pass

    cg_used_b = cg_lim_b = 0
    try:
        cg_used_b = int(Path("/sys/fs/cgroup/memory/memory.usage_in_bytes").read_text(encoding="utf-8").strip())
        cg_lim_b = int(Path("/sys/fs/cgroup/memory/memory.limit_in_bytes").read_text(encoding="utf-8").strip())
    except Exception:
        pass

    mi_total_gb = meminfo_kb.get("MemTotal", 0) / (1024 * 1024)
    mi_free_gb = meminfo_kb.get("MemFree", 0) / (1024 * 1024)
    mi_avail_gb = meminfo_kb.get("MemAvailable", meminfo_kb.get("MemFree", 0)) / (1024 * 1024)
    mi_cached_gb = meminfo_kb.get("Cached", 0) / (1024 * 1024)
    mi_anon_gb = (meminfo_kb.get("Active(anon)", 0) + meminfo_kb.get("Inactive(anon)", 0)) / (1024 * 1024)

    limit_gb = round(cg_lim_b / (1024 ** 3), 1) if (0 < cg_lim_b < (1 << 50)) else round(mi_total_gb or mem_limit_gb, 1)
    used_gb = round(cg_used_b / (1024 ** 3), 2) if cg_used_b > 0 else round(max(0.0, mi_total_gb - mi_free_gb), 2)
    priv_gb = round(mi_anon_gb, 2) if mi_anon_gb > 0 else used_gb
    cached_gb = round(mi_cached_gb, 2)
    avail_gb = round(mi_avail_gb if mi_avail_gb > 0 else max(0.0, limit_gb - used_gb), 2)
    ram_used_pct = round(max(0.0, min(100.0, 100.0 * used_gb / max(0.1, limit_gb))), 1)

    # 4. Multi-sample GPU window probe (10 samples x 0.25s = 2.5s window to smooth sub-second burst spikes)
    gpu_acc: Dict[int, Dict[str, Any]] = {}
    for _ in range(10):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks.current.sm,clocks.current.memory",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3.0,
            )
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 11:
                    continue
                idx = int(parts[0])
                rec = gpu_acc.setdefault(
                    idx,
                    {
                        "index": idx,
                        "name": parts[1],
                        "utils": [],
                        "mutils": [],
                        "pwrs": [],
                        "vram_used_mb": 0,
                        "vram_total_mb": 0,
                        "temp_c": 0.0,
                        "power_limit_w": 0.0,
                        "sm_clk_mhz": 0,
                        "mem_clk_mhz": 0,
                    },
                )
                rec["utils"].append(float(parts[2]))
                rec["mutils"].append(float(parts[3]))
                rec["vram_used_mb"] = int(float(parts[4]))
                rec["vram_total_mb"] = int(float(parts[5]))
                rec["temp_c"] = round(float(parts[6]), 1)
                rec["pwrs"].append(float(parts[7]))
                rec["power_limit_w"] = round(float(parts[8]), 1)
                rec["sm_clk_mhz"] = int(float(parts[9]))
                rec["mem_clk_mhz"] = int(float(parts[10]))
        except Exception:
            break
        time.sleep(0.25)

    def _push_hist(key: str, val: float, maxlen: int = 90, ema_alpha: float = 0.55) -> float:
        arr = history.setdefault(key, [])
        sm = round(ema_alpha * val + (1.0 - ema_alpha) * arr[-1], 2) if arr else round(val, 2)
        arr.append(sm)
        if len(arr) > maxlen:
            del arr[:-maxlen]
        return sm

    gpus_out: List[Dict[str, Any]] = []
    for idx in sorted(gpu_acc):
        r = gpu_acc[idx]
        u_max = round(max(r["utils"]), 1) if r["utils"] else 0.0
        u_avg = round(sum(r["utils"]) / len(r["utils"]), 1) if r["utils"] else 0.0
        mu_avg = round(sum(r["mutils"]) / len(r["mutils"]), 1) if r["mutils"] else 0.0
        p_avg = round(sum(r["pwrs"]) / len(r["pwrs"]), 1) if r["pwrs"] else 0.0
        p_peak = round(max(r["pwrs"]), 1) if r["pwrs"] else 0.0
        vram_gb = round(r["vram_used_mb"] / 1024.0, 2)
        u_sm = _push_hist(f"gpu{idx}_util", u_avg)
        _push_hist(f"gpu{idx}_util_avg", u_avg)
        _push_hist(f"gpu{idx}_mem_util", mu_avg)
        p_sm = _push_hist(f"gpu{idx}_pwr", p_avg)
        _push_hist(f"gpu{idx}_vram_gb", vram_gb, ema_alpha=0.8)
        gpus_out.append(
            {
                "index": idx,
                "name": r["name"],
                "util_pct": round(u_sm, 1),
                "util_peak_pct": u_max,
                "util_avg_pct": u_avg,
                "mem_util_pct": mu_avg,
                "vram_used_mb": r["vram_used_mb"],
                "vram_total_mb": r["vram_total_mb"],
                "temp_c": r["temp_c"],
                "power_w": round(p_sm, 1),
                "power_peak_w": p_peak,
                "power_limit_w": r["power_limit_w"],
                "sm_clk_mhz": r["sm_clk_mhz"],
                "mem_clk_mhz": r["mem_clk_mhz"],
            }
        )

    shm_used_gb = shm_tot_gb = 0.0
    if os.path.isdir("/dev/shm"):
        du = shutil.disk_usage("/dev/shm")
        shm_used_gb = round(du.used / (1024 ** 3), 2)
        shm_tot_gb = round(du.total / (1024 ** 3), 1)

    cpu_sm = _push_hist("cpu_pct", cpu_total)
    _push_hist("ram_used_gb", used_gb, ema_alpha=0.7)
    _push_hist("ram_gb", priv_gb, ema_alpha=0.7)
    _push_hist("ram_pct", ram_used_pct, ema_alpha=0.7)

    snap = {
        "updated_utc": _utc_now_iso(),
        "interval_s": 12,
        "nproc": int(round(eff_cpus)),
        "cpu": {
            "total_pct": round(cpu_sm, 1),
            "raw_pct": cpu_total,
            "cores_used": cores_used,
            "per_core": per_core[:64],
            "loadavg": [round(load1, 2), round(load5, 2), round(load15, 2)],
        },
        "memory": {
            "used_gb": used_gb,
            "used_pct": ram_used_pct,
            "private_gb": priv_gb,
            "cached_gb": cached_gb,
            "avail_gb": avail_gb,
            "rss_sum_gb": round(total_rss_kb / (1024 * 1024), 2),
            "limit_gb": limit_gb,
            "shm_used_gb": shm_used_gb,
            "shm_total_gb": shm_tot_gb,
        },
        "gpus": gpus_out,
        "top_procs": procs[:12],
        "history": dict(history),
    }
    return snap, cur_cpu


def _start_sys_telemetry_thread(
    run_p: Path,
    stop_event: threading.Event,
    interval_s: int = 10,
) -> threading.Thread:
    from fine_tuning.checkpoint_drive import atomic_write_json

    out_p = run_p / "sys_telemetry.json"
    history: Dict[str, List[float]] = {}
    prev_proc: Dict[int, Tuple[int, float]] = {}

    mem_lim_gb = (TRAIN_MEM_MB[1] if isinstance(TRAIN_MEM_MB, tuple) else TRAIN_MEM_MB) / 1024.0

    def _loop() -> None:
        _, prev_cpu = _collect_sys_telemetry_sample(
            None, prev_proc, history, mem_limit_gb=mem_lim_gb, alloc_cpus=TRAIN_CPU
        )
        while not stop_event.wait(interval_s):
            try:
                snap, prev_cpu = _collect_sys_telemetry_sample(
                    prev_cpu, prev_proc, history, mem_limit_gb=mem_lim_gb, alloc_cpus=TRAIN_CPU
                )
                atomic_write_json(out_p, snap)
            except Exception:
                pass

    t = threading.Thread(target=_loop, name="modal-sys-telemetry", daemon=True)
    t.start()
    return t


@app.function(
    image=image,
    gpu=GPU,
    cpu=TRAIN_CPU,
    memory=TRAIN_MEM_MB,
    timeout=TIMEOUT_S,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-checkpoints")],
)
def train_parallel_4gpu(
    *,
    models: str = "caevl,disk,lightglue",
    map_dir: str = "/vol/maps",
    dem_dir: Optional[str] = "/vol/dem",
    work_dir: str = "/vol/work/satara_v1",
    run_dir: str = "/vol/runs/satara_b200_v2",
    config_text: Optional[str] = None,
    gpu_map: Optional[str] = None,
    parallel: bool = False,
    resume: bool = True,
    node_id: str = "modal-b200-1gpu",
    hf_repo_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Run unified fine-tuning (sequential on 1x B200 or partitioned across multi-GPU) with live telemetry & HF sync."""
    from collections import deque
    from fine_tuning.checkpoint_drive import atomic_write_json
    from fine_tuning.run_finetune import parse_models_spec

    os.environ["HF_HOME"] = "/tmp/hf_cache"
    try:
        vol.reload()
    except RuntimeError:
        pass
    run_p = Path(run_dir)
    run_p.mkdir(parents=True, exist_ok=True)
    cfg_dest = "/tmp/modal_parallel_4gpu.toml"
    if config_text is not None:
        Path(cfg_dest).write_text(config_text, encoding="utf-8")

    selected, coarse_models, fine_models, _ = parse_models_spec(models)
    for m in selected:
        (run_p / m).mkdir(parents=True, exist_ok=True)
        # Clear orphaned lease & stale node files left by a previously cancelled Modal container
        for lf in (run_p / m / "control" / "leases").glob("*.json"):
            lf.unlink(missing_ok=True)
        for nf in (run_p / m / "control" / "nodes").glob("*.json"):
            nf.unlink(missing_ok=True)
    for lf in (run_p / "control" / "leases").glob("*.json"):
        lf.unlink(missing_ok=True)
    # Remove any stale failed/previous final export manifest on launch/resume
    (run_p / "final_exports_manifest.json").unlink(missing_ok=True)

    initial_running = (coarse_models[:1] + fine_models[:1]) if parallel else selected[:1]
    state_p = run_p / "pipeline_state.json"
    _mem_lo = (TRAIN_MEM_MB[0] if isinstance(TRAIN_MEM_MB, tuple) else TRAIN_MEM_MB) // 1024
    _mem_hi = (TRAIN_MEM_MB[1] if isinstance(TRAIN_MEM_MB, tuple) else TRAIN_MEM_MB) // 1024
    pstate: Dict[str, Any] = {
        "run_name": run_p.name,
        "run_dir": run_dir,
        "work_dir": work_dir,
        "map_dir": map_dir,
        "dem_dir": dem_dir,
        "gpu": f"{GPU} ({gpu_map})" if (parallel and gpu_map) else f"{GPU} ({int(TRAIN_CPU)} vCPU, {_mem_lo}-{_mem_hi} GiB RAM)",
        "gpu_map": gpu_map,
        "parallel": parallel,
        "models": selected,
        "coarse_models": coarse_models,
        "fine_models": fine_models,
        "status": "RUNNING",
        "started_utc": _utc_now_iso(),
        "updated_utc": _utc_now_iso(),
        "stages": {
            "prepare": "COMPLETED",
            **{m: ("RUNNING" if m in initial_running else "PENDING") for m in selected},
        },
    }

    def _save() -> None:
        pstate["updated_utc"] = _utc_now_iso()
        atomic_write_json(state_p, pstate)

    _save()
    vol.commit()

    cmd = [
        sys.executable,
        "-u",
        f"{_APP_ROOT}/fine_tuning/run_finetune.py",
        "--models",
        models,
        "--map-dir",
        map_dir,
        "--work-dir",
        work_dir,
        "--run-dir",
        run_dir,
        "--skip-prepare",
        "--takeover-stale",
        "--no-drive",
        "--node-id",
        node_id,
    ]
    if parallel:
        cmd.append("--parallel")
        if gpu_map:
            cmd.extend(["--gpu-map", gpu_map])
    else:
        cmd.append("--sequential")
    if dem_dir:
        cmd.extend(["--dem-dir", dem_dir])
    if config_text is not None:
        cmd.extend(["--config", cfg_dest])
    if resume:
        cmd.append("--resume")

    tails: Dict[str, deque[str]] = {m: deque(maxlen=80) for m in selected}
    active_fine = fine_models[0] if fine_models else None
    active_coarse = coarse_models[0] if coarse_models else None

    stop_ev = threading.Event()
    _start_periodic_commit(stop_ev, interval_s=15)
    _start_sys_telemetry_thread(run_p, stop_ev, interval_s=10)
    if hf_repo_id:
        _, hf_final_flush = _start_hf_sync_thread(run_p, hf_repo_id, stop_ev, interval_s=120)
    else:
        hf_final_flush = lambda: None
        atomic_write_json(
            run_p / "hf_sync.json",
            {
                "repo_id": "chaye23/socialdivine-satara-checkpoints",
                "status": "DISABLED",
                "files_uploaded": 0,
                "commits": 0,
                "last_files": [],
                "last_sync_utc": _utc_now_iso(),
                "last_error": None,
            },
        )
    last_flush = 0.0
    run_env = dict(os.environ)
    # Zero-copy mmap/ .npy shards live directly on /vol; never mirror 25 GB .npz into /dev/shm on Modal
    run_env["SD_DISABLE_SHM"] = "1"
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=_APP_ROOT,
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            s = line.rstrip("\r\n")
            changed = False
            if s.startswith("[coarse] "):
                if "Launching model=" in s:
                    for m in coarse_models:
                        if f"model={m}" in s:
                            active_coarse = m
                            pstate["stages"][m] = "RUNNING"
                            changed = True
                elif "Finished model=" in s:
                    for m in coarse_models:
                        if f"model={m}" in s:
                            pstate["stages"][m] = "COMPLETED" if "rc=0" in s else "FAILED"
                            changed = True
                if active_coarse:
                    tails[active_coarse].append(s)
            elif s.startswith("[fine] "):
                if "Launching model=" in s:
                    for m in fine_models:
                        if f"model={m}" in s:
                            active_fine = m
                            pstate["stages"][m] = "RUNNING"
                            changed = True
                elif "Finished model=" in s:
                    for m in fine_models:
                        if f"model={m}" in s:
                            pstate["stages"][m] = "COMPLETED" if "rc=0" in s else "FAILED"
                            changed = True
                if active_fine:
                    tails[active_fine].append(s)

            now = time.monotonic()
            if changed:
                _save()
            if now - last_flush >= 10.0:
                for m, buf in tails.items():
                    if buf:
                        lp = run_p / m / "live_tail.log"
                        tmp = lp.with_suffix(".tmp")
                        tmp.write_text("\n".join(buf) + "\n", encoding="utf-8")
                        tmp.replace(lp)
                last_flush = now

        rc = int(proc.wait())
        for m, buf in tails.items():
            if buf:
                lp = run_p / m / "live_tail.log"
                tmp = lp.with_suffix(".tmp")
                tmp.write_text("\n".join(buf) + "\n", encoding="utf-8")
                tmp.replace(lp)
        pstate["status"] = "COMPLETED" if rc == 0 else "FAILED"
        pstate["overall_returncode"] = rc
        pstate["completed_utc"] = _utc_now_iso()
        _save()
        return pstate
    except Exception as exc:
        pstate["status"] = "FAILED"
        pstate["error"] = str(exc)
        _save()
        raise
    finally:
        stop_ev.set()
        try:
            hf_final_flush()
        except Exception:
            pass
        vol.commit()


@app.function(
    image=image,
    cpu=1,
    memory=1024,
    timeout=TIMEOUT_S,
    volumes={"/vol": vol},
)
def run_pipeline_detached(
    *,
    models: str = "caevl,disk,lightglue",
    map_dir: str = "/vol/maps",
    dem_dir: Optional[str] = "/vol/dem",
    work_dir: str = "/vol/work/satara_v1",
    run_dir: str = "/vol/runs/satara_modal_v1",
    config_path: Optional[str] = None,
    config_text: Optional[str] = None,
    preset: Optional[str] = None,
    disk_weights: Optional[str] = None,
    parallel: bool = True,
    skip_prepare: bool = False,
    force_prepare: bool = False,
    resume: bool = False,
    takeover_stale: bool = False,
    node_id: Optional[str] = "modal",
) -> Dict[str, Any]:
    """Server-side Modal DAG orchestrator: runs 100% detached from laptop and updates pipeline_state.json."""
    from fine_tuning.checkpoint_drive import atomic_write_json
    from fine_tuning.run_finetune import _collect_final_exports, parse_models_spec

    os.environ["HF_HOME"] = "/tmp/hf_cache"
    try:
        vol.reload()
    except RuntimeError:
        pass
    run_p = Path(run_dir)
    run_p.mkdir(parents=True, exist_ok=True)
    state_p = run_p / "pipeline_state.json"

    selected, coarse_models, fine_models, _ = parse_models_spec(models)
    pstate: Dict[str, Any] = {
        "run_name": run_p.name,
        "run_dir": run_dir,
        "work_dir": work_dir,
        "map_dir": map_dir,
        "dem_dir": dem_dir,
        "gpu": GPU,
        "parallel": parallel,
        "models": selected,
        "coarse_models": coarse_models,
        "fine_models": fine_models,
        "status": "RUNNING",
        "started_utc": _utc_now_iso(),
        "updated_utc": _utc_now_iso(),
        "stages": {
            "prepare": "SKIPPED" if skip_prepare else "PENDING",
            **{m: "PENDING" for m in selected},
        },
        "returncodes": {},
    }

    def _save() -> None:
        pstate["updated_utc"] = _utc_now_iso()
        atomic_write_json(state_p, pstate)
        vol.commit()

    _save()

    def _argv_for(m: str) -> List[str]:
        return _build_model_argv(
            m,
            work_dir=work_dir,
            run_dir=run_dir,
            all_selected_models=selected,
            config_path=config_path,
            preset=preset,
            disk_weights=disk_weights,
            resume=resume,
            takeover_stale=takeover_stale,
            drive_remote=None,
            no_drive=True,
            node_id=node_id,
        )

    overall_rc = 0
    try:
        if not skip_prepare:
            pstate["stages"]["prepare"] = "RUNNING"
            _save()
            prepare_data.remote(
                map_dir=map_dir,
                work_dir=work_dir,
                dem_dir=dem_dir,
                run_dir=run_dir,
                config_path=config_path,
                config_text=config_text,
                preset=preset,
                force=force_prepare,
            )
            vol.reload()
            pstate["stages"]["prepare"] = "COMPLETED"
            _save()

        if parallel and coarse_models and fine_models:
            coarse_calls = []
            for m in coarse_models:
                pstate["stages"][m] = "RUNNING"
                coarse_calls.append((m, train_coarse.spawn(_argv_for(m), config_text=config_text)))
            if "disk" in fine_models:
                pstate["stages"]["disk"] = "RUNNING"
            _save()

            fine_rc = 0
            if "disk" in fine_models:
                fine_rc = int(train_disk.remote(_argv_for("disk"), config_text=config_text))
                pstate["returncodes"]["disk"] = fine_rc
                pstate["stages"]["disk"] = "COMPLETED" if fine_rc == 0 else "FAILED"
                _save()
            if fine_rc == 0 and "lightglue" in fine_models:
                pstate["stages"]["lightglue"] = "RUNNING"
                _save()
                fine_rc = int(train_lightglue.remote(_argv_for("lightglue"), config_text=config_text))
                pstate["returncodes"]["lightglue"] = fine_rc
                pstate["stages"]["lightglue"] = "COMPLETED" if fine_rc == 0 else "FAILED"
                _save()
            elif "lightglue" in fine_models:
                pstate["stages"]["lightglue"] = "SKIPPED"
                _save()

            overall_rc = fine_rc
            for m, call in coarse_calls:
                rc = int(call.get())
                pstate["returncodes"][m] = rc
                pstate["stages"][m] = "COMPLETED" if rc == 0 else "FAILED"
                _save()
                if rc != 0 and overall_rc == 0:
                    overall_rc = rc
        else:
            for m in coarse_models:
                pstate["stages"][m] = "RUNNING"
                _save()
                rc = int(train_coarse.remote(_argv_for(m), config_text=config_text))
                pstate["returncodes"][m] = rc
                pstate["stages"][m] = "COMPLETED" if rc == 0 else "FAILED"
                _save()
                if rc != 0:
                    overall_rc = rc
                    break
            if overall_rc == 0 and "disk" in fine_models:
                pstate["stages"]["disk"] = "RUNNING"
                _save()
                rc = int(train_disk.remote(_argv_for("disk"), config_text=config_text))
                pstate["returncodes"]["disk"] = rc
                pstate["stages"]["disk"] = "COMPLETED" if rc == 0 else "FAILED"
                _save()
                overall_rc = rc
            if overall_rc == 0 and "lightglue" in fine_models:
                pstate["stages"]["lightglue"] = "RUNNING"
                _save()
                rc = int(train_lightglue.remote(_argv_for("lightglue"), config_text=config_text))
                pstate["returncodes"]["lightglue"] = rc
                pstate["stages"]["lightglue"] = "COMPLETED" if rc == 0 else "FAILED"
                _save()
                overall_rc = rc

        vol.reload()
        exports = _collect_final_exports(run_p, selected)
        atomic_write_json(
            run_p / "final_exports_manifest.json",
            {
                "completed_utc": _utc_now_iso(),
                "models_requested": selected,
                "all_succeeded": overall_rc == 0,
                "overall_returncode": overall_rc,
                "exports": exports,
            },
        )
        pstate["status"] = "COMPLETED" if overall_rc == 0 else "FAILED"
        pstate["overall_returncode"] = overall_rc
        pstate["completed_utc"] = _utc_now_iso()
        _save()
        return pstate
    except Exception as exc:
        pstate["status"] = "FAILED"
        pstate["error"] = str(exc)
        _save()
        raise


# ---- Client-side dispatchers (used by `--modal` in each trainer & by `modal run`) ----------------

_STAGE_FNS = {
    "coarse": train_coarse,
    "disk": train_disk,
    "lightglue": train_lightglue,
    "dinov3": train_dinov3,
}


def dispatch_remote(stage: str, argv: Sequence[str]) -> int:
    """Invoke a single Modal training function from a fine-tuning script's `--modal` flag."""
    if stage not in _STAGE_FNS:
        raise ValueError(f"Unknown stage {stage!r}; expected one of: {', '.join(_STAGE_FNS)}")
    clean_args, cfg_text = extract_local_config(strip_flag(argv, "--modal"))
    fn = _STAGE_FNS[stage]
    with modal.enable_output(), app.run(detach=DETACH):
        return int(fn.remote(clean_args, config_text=cfg_text))


def _build_model_argv(
    model: str,
    *,
    work_dir: str,
    run_dir: str,
    all_selected_models: Sequence[str],
    config_path: Optional[str],
    preset: Optional[str],
    disk_weights: Optional[str],
    resume: bool,
    takeover_stale: bool,
    drive_remote: Optional[str],
    no_drive: bool,
    node_id: Optional[str],
) -> List[str]:
    model_run_dir = f"{run_dir.rstrip('/')}/{model}"
    args: List[str] = []
    if model == "caevl":
        args.extend(["--arch", "cnn"])
    elif model == "mixvpr":
        args.extend(["--arch", "mixvpr"])

    args.extend(["--work-dir", work_dir, "--run-dir", model_run_dir])

    if model == "lightglue":
        if "disk" in all_selected_models:
            args.extend(["--disk-weights", f"{run_dir.rstrip('/')}/disk/exports/disk.pt"])
        elif disk_weights:
            args.extend(["--disk-weights", disk_weights])

    if config_path:
        args.extend(["--config", config_path])
    if preset:
        args.extend(["--preset", preset])
    if resume:
        args.append("--resume")
    if takeover_stale:
        args.append("--takeover-stale")
    if drive_remote and not no_drive:
        args.extend(["--drive-remote", f"{drive_remote.rstrip('/')}/{model}"])
    else:
        args.append("--no-drive")
    if node_id:
        args.extend(["--node-id", f"{node_id}-{model}"])
    return args


def run_pipeline_on_modal(
    *,
    models: str,
    map_dir: Optional[str],
    dem_dir: Optional[str],
    work_dir: str,
    run_dir: str,
    config_path: Optional[str] = None,
    preset: Optional[str] = None,
    disk_weights: Optional[str] = None,
    parallel: bool = False,
    skip_prepare: bool = False,
    force_prepare: bool = False,
    resume: bool = False,
    takeover_stale: bool = False,
    drive_remote: Optional[str] = None,
    no_drive: bool = True,
    node_id: Optional[str] = None,
    in_modal_context: bool = False,
) -> int:
    """Run the unified fine-tuning DAG across Modal CPU (prepare) and GPU (train) containers."""
    from fine_tuning.run_finetune import parse_models_spec

    selected, coarse_models, fine_models, _ = parse_models_spec(models)
    cfg_text: Optional[str] = None
    if config_path and not (config_path.startswith("/vol/") or config_path.startswith(f"{_APP_ROOT}/")):
        p = Path(config_path).expanduser()
        if p.is_file():
            cfg_text = p.read_text(encoding="utf-8")

    def _argv_for(m: str) -> List[str]:
        return _build_model_argv(
            m,
            work_dir=work_dir,
            run_dir=run_dir,
            all_selected_models=selected,
            config_path=config_path,
            preset=preset,
            disk_weights=disk_weights,
            resume=resume,
            takeover_stale=takeover_stale,
            drive_remote=drive_remote,
            no_drive=no_drive,
            node_id=node_id,
        )

    def _execute() -> int:
        if not skip_prepare:
            if not map_dir:
                raise ValueError("--map-dir is required unless --skip-prepare is set.")
            print(f"[modal:pipeline] Stage 0: prepare_data on CPU ({PREP_CPU} vCPU, {PREP_MEM_MB} MiB)", flush=True)
            prepare_data.remote(
                map_dir=map_dir,
                work_dir=work_dir,
                dem_dir=dem_dir,
                run_dir=run_dir,
                config_path=config_path,
                config_text=cfg_text,
                preset=preset,
                force=force_prepare,
            )

        if parallel and coarse_models and fine_models:
            print(
                f"[modal:pipeline] Fanning out coarse={coarse_models} || fine={fine_models} on GPU={GPU}",
                flush=True,
            )
            coarse_calls = [
                (m, train_coarse.spawn(_argv_for(m), config_text=cfg_text)) for m in coarse_models
            ]
            fine_rc = 0
            if "disk" in fine_models:
                fine_rc = int(train_disk.remote(_argv_for("disk"), config_text=cfg_text))
            if fine_rc == 0 and "lightglue" in fine_models:
                fine_rc = int(train_lightglue.remote(_argv_for("lightglue"), config_text=cfg_text))

            overall_rc = fine_rc
            for m, call in coarse_calls:
                rc = int(call.get())
                print(f"[modal:pipeline] coarse:{m} exited rc={rc}", flush=True)
                if rc != 0 and overall_rc == 0:
                    overall_rc = rc
            return overall_rc

        for m in coarse_models:
            rc = int(train_coarse.remote(_argv_for(m), config_text=cfg_text))
            if rc != 0:
                return rc
        if "disk" in fine_models:
            rc = int(train_disk.remote(_argv_for("disk"), config_text=cfg_text))
            if rc != 0:
                return rc
        if "lightglue" in fine_models:
            rc = int(train_lightglue.remote(_argv_for("lightglue"), config_text=cfg_text))
            if rc != 0:
                return rc
        return 0

    if in_modal_context:
        return _execute()
    with modal.enable_output(), app.run(detach=DETACH):
        return _execute()


@app.function(
    image=image,
    gpu="L4:1",
    cpu=16,
    memory=32768,
    timeout=3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-checkpoints"), modal.Secret.from_name("gdrive-rclone")],
)
def eval_cross_site_modal(
    site: str,
    work_dir: str,
    config_path: str,
    models_spec: Dict[str, Any],
    out_dir: str = "/vol/runs/satara_b200_v2/eval",
    storage_mode: Optional[str] = None,
    stage_dahisar_from_gdrive: bool = False,
    hf_repo: Optional[str] = "chaye23/socialdivine-satara-checkpoints",
) -> Dict[str, Any]:
    """Run held-out CAEVL/DISK/LightGlue validation on an L4 GPU and stream results to `/vol` & stdout."""
    vol.reload()
    work_p = Path(work_dir)

    if stage_dahisar_from_gdrive and not (work_p / "prepared_manifest.json").is_file():
        print(f"[{site}] Staging val-only Dahisar shards from gdrive -> {work_dir}...", flush=True)
        conf_b64 = os.environ.get("RCLONE_CONF_B64", "").strip()
        if not conf_b64:
            raise RuntimeError("Missing RCLONE_CONF_B64 in Modal secret 'gdrive-rclone'.")
        rclone_cfg_p = Path("/tmp/rclone_eval.conf")
        rclone_cfg_p.write_bytes(base64.b64decode(conf_b64))
        os.chmod(rclone_cfg_p, 0o600)
        rclone_cfg = str(rclone_cfg_p)
        remote = "gdrive:socialdivine/dahiser/finetune_work"
        work_p.mkdir(parents=True, exist_ok=True)
        (work_p / "prep" / "shards").mkdir(parents=True, exist_ok=True)
        (work_p / "prep" / "dem_mosaics").mkdir(parents=True, exist_ok=True)

        def _rc_copy(src: str, dst: str, extra: Sequence[str] = ()) -> None:
            cmd = ["rclone", "copy", "--config", rclone_cfg, "--transfers=8", "--checkers=16", *extra, src, dst]
            subprocess.run(cmd, check=True)

        _rc_copy(remote, str(work_p), ["--include", "prepared_manifest.json"])
        _rc_copy(f"{remote}/prep", str(work_p / "prep"), ["--include", "anchors.npz", "--include", "rasters_index.json"])
        _rc_copy(f"{remote}/prep/dem_mosaics", str(work_p / "prep" / "dem_mosaics"))
        _rc_copy(
            f"{remote}/prep/shards",
            str(work_p / "prep" / "shards"),
            ["--include", "manifest.json", "--include", "index.npz", "--include", "shard_val_*.npz"],
        )
        # Rewrite absolute paths inside prepared_manifest.json & shards/manifest.json for Modal work_dir
        man_p = work_p / "prepared_manifest.json"
        man = json.loads(man_p.read_text(encoding="utf-8"))
        old_work = str(man.get("work_dir", ""))
        man["work_dir"] = str(work_p)
        man["prep_dir"] = str(work_p / "prep")
        man["anchors_path"] = str(work_p / "prep" / "anchors.npz")
        man["shards_manifest_path"] = str(work_p / "prep" / "shards" / "manifest.json")
        for reg in man.get("regions", []):
            dmp = str(reg.get("dem_meta_path", ""))
            if dmp:
                reg["dem_meta_path"] = str(work_p / "prep" / "dem_mosaics" / Path(dmp).name)
        man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")

        sh_man_p = work_p / "prep" / "shards" / "manifest.json"
        if sh_man_p.is_file():
            sh_text = sh_man_p.read_text(encoding="utf-8")
            if old_work and old_work in sh_text:
                sh_man_p.write_text(sh_text.replace(old_work, str(work_p)), encoding="utf-8")
        vol.commit()
        print(f"[{site}] Dahisar val-only staging complete -> {work_dir}", flush=True)

    spec_file = Path(f"/tmp/eval_spec_{site}.json")
    spec_file.write_text(json.dumps(models_spec, indent=2), encoding="utf-8")

    cmd = [
        sys.executable,
        "-u",
        f"{_APP_ROOT}/fine_tuning/eval_cross_site.py",
        "--site",
        site,
        "--work-dir",
        work_dir,
        "--config",
        config_path,
        "--spec-json",
        str(spec_file),
        "--out-dir",
        out_dir,
        "--num-workers",
        "8",
    ]
    if storage_mode:
        cmd.extend(["--storage-mode", storage_mode])

    stop_ev = threading.Event()
    _start_periodic_commit(stop_ev, interval_s=30)
    try:
        proc = subprocess.Popen(cmd, cwd=_APP_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = int(proc.wait())
        if rc != 0:
            raise RuntimeError(f"eval_cross_site.py exited with rc={rc}")
    finally:
        stop_ev.set()
        vol.commit()

    out_p = Path(out_dir) / f"{site}_eval.json"
    result = json.loads(out_p.read_text(encoding="utf-8"))

    if hf_repo and os.environ.get("HF_TOKEN"):
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=os.environ["HF_TOKEN"])
            for fn in (f"{site}_eval.json", f"{site}_eval_stream.jsonl"):
                fp = Path(out_dir) / fn
                if fp.is_file():
                    api.upload_file(
                        path_or_fileobj=str(fp),
                        path_in_repo=f"eval/{fn}",
                        repo_id=hf_repo,
                        repo_type="model",
                        commit_message=f"Add {site} cross-site evaluation {fn}",
                    )
            print(f"[{site}] Uploaded eval results to HF {hf_repo}:eval/", flush=True)
        except Exception as exc:
            print(f"[{site}] HF eval upload warning (saved safely on /vol): {exc}", flush=True)

    return result


@app.function(
    image=image,
    gpu="L4:1",
    cpu=24,
    memory=(32768, 65536),
    timeout=7200,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-checkpoints")],
)
def run_satara_param_gen_7tile(
    lg_ckpt_path: str = "/vol/runs/satara_b200_v2/lightglue/exports/lg_disk.pt",
    caevl_ckpt_path: str = "/vol/runs/satara_b200_v2/caevl/exports/caevl.pt",
    disk_ckpt_path: str = "/vol/runs/satara_b200_v2/disk/exports/disk.pt",
    n_low: int = 100,
    n_high: int = 100,
    seed: int = 2026,
    force_rebuild_store: bool = False,
    hf_repo: Optional[str] = "chaye23/socialdivine-satara-checkpoints",
) -> Dict[str, Any]:
    """Build 7-tile (0.28 m/px-only) Satara store with Satara FT weights and run 200-frame synthetic parameter_gen."""
    vol.reload()

    # 1. Symlink ONLY the 7 Cartosat-3 0.28 m/px tiles (strictly exclude 0.60 m/px tiles 269278811 & 269336011)
    maps_root = Path("/vol/maps")
    excluded_ids = ("269278811", "269336011")
    clean_map_dir = Path("/tmp/satara_maps_7tile")
    if clean_map_dir.exists():
        shutil.rmtree(clean_map_dir)
    clean_map_dir.mkdir(parents=True)

    selected: List[Path] = []
    for tif in sorted(maps_root.rglob("*.tif*")):
        if tif.suffix.lower() not in (".tif", ".tiff") or not tif.is_file():
            continue
        if any(ex in str(tif) for ex in excluded_ids):
            print(f"[param_gen] EXCLUDING 0.60 m/px tile: {tif}", flush=True)
            continue
        selected.append(tif)
        dst_link = clean_map_dir / f"{tif.parent.name}_{tif.name}"
        dst_link.symlink_to(tif)

    assert len(selected) == 7, f"Expected exactly 7 0.28 m/px Satara tiles, found {len(selected)}: {selected}"
    print(f"[param_gen] Verified {len(selected)} 0.28 m/px Satara tiles staged in {clean_map_dir}", flush=True)

    # 2. Stage Satara fine-tuned models where sd.build & sd.localise expect them
    models_dir = Path("/tmp/satara_models")
    if models_dir.exists():
        shutil.rmtree(models_dir)
    (models_dir / "caevl").mkdir(parents=True)
    (models_dir / "disklg").mkdir(parents=True)
    shutil.copy2(caevl_ckpt_path, models_dir / "caevl" / "caevl.pt")
    qmean_src = Path(caevl_ckpt_path).parent / "caevl_query_mean.json"
    if qmean_src.is_file():
        shutil.copy2(qmean_src, models_dir / "caevl" / "caevl_query_mean.json")
    shutil.copy2(disk_ckpt_path, models_dir / "disklg" / "epipolar-save.pth")
    shutil.copy2(lg_ckpt_path, models_dir / "disklg" / "lg_disk_epipolar_v1_p100.pt")
    os.environ["SD_MODELS"] = str(models_dir)
    os.environ["SD_MAP"] = str(clean_map_dir)
    print(
        f"[param_gen] Staged Satara FT weights: CAEVL={caevl_ckpt_path} (qmean={qmean_src.is_file()}), DISK={disk_ckpt_path}, LG={lg_ckpt_path}",
        flush=True,
    )

    # 3. Build 7-tile production store on /vol/work/satara_store_7tile_ft
    store_dir = Path("/vol/work/satara_store_7tile_ft")
    idx_path = store_dir / "index.json"
    if qmean_src.is_file():
        store_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(qmean_src, store_dir / "query_mean.json")
        (store_dir / "models").mkdir(parents=True, exist_ok=True)
        shutil.copy2(qmean_src, store_dir / "models" / "caevl_query_mean.json")
    need_build = force_rebuild_store or not (idx_path.is_file() and (store_dir / "tokens.npy").is_file())
    if not need_build:
        idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
        if len(idx_data.get("maps", [])) != 7:
            need_build = True
    if need_build:
        print(f"[param_gen] Building 7-tile Satara tile store -> {store_dir}...", flush=True)
        store_dir.mkdir(parents=True, exist_ok=True)
        (store_dir / "models").mkdir(exist_ok=True)
        shutil.copy2(caevl_ckpt_path, store_dir / "models" / "caevl.pt")
        sys.path.insert(0, f"{_APP_ROOT}/submission/code")
        from sd import build as sd_build

        sd_build.run(
            map_dir=str(clean_map_dir),
            out_dir=str(store_dir),
            device="cuda",
            copy_map=False,
            dem_dir="/vol/dem",
        )
        vol.commit()
    else:
        print(f"[param_gen] Reusing existing 7-tile store at {store_dir}", flush=True)

    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    assert len(idx_data.get("maps", [])) == 7, f"Store has {len(idx_data.get('maps', []))} maps, expected 7"
    for m in idx_data["maps"]:
        assert not any(ex in str(m.get("file", "")) for ex in excluded_ids), f"Excluded tile leaked into store: {m}"
    print(f"[param_gen] Store verified: {len(idx_data['maps'])} maps, DEM={idx_data.get('dem')}", flush=True)

    # 4. Run parameter_gen/predict_map_params.py with n_low=100, n_high=100
    out_dir = Path("/vol/runs/satara_b200_v2/parameter_gen_7tile")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-u",
        f"{_APP_ROOT}/parameter_gen/predict_map_params.py",
        "--site",
        "satara",
        "--store-dir",
        str(store_dir),
        "--map-dir",
        str(clean_map_dir),
        "--models-dir",
        str(models_dir),
        "--submission-dir",
        f"{_APP_ROOT}/submission",
        "--repo-root",
        _APP_ROOT,
        "--out-dir",
        str(out_dir),
        "--n-low",
        str(n_low),
        "--n-high",
        str(n_high),
        "--seed",
        str(seed),
    ]
    log_p = out_dir / "run.log"
    tail_lines: List[str] = []
    stop_ev = threading.Event()
    _start_periodic_commit(stop_ev, interval_s=30)
    try:
        with log_p.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, cwd=_APP_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
                lf.flush()
                tail_lines.append(line.rstrip("\r\n"))
                if len(tail_lines) > 40:
                    tail_lines.pop(0)
            rc = int(proc.wait())
        if rc != 0:
            raise RuntimeError(f"predict_map_params.py exited with rc={rc}\n--- tail ---\n" + "\n".join(tail_lines))
    finally:
        stop_ev.set()
        vol.commit()

    syn_params = json.loads((out_dir / "satara_syn_params.json").read_text(encoding="utf-8"))
    syn_params["weights_used"] = {
        "caevl": caevl_ckpt_path,
        "disk": disk_ckpt_path,
        "lightglue": lg_ckpt_path,
        "n_tiles": 7,
        "excluded_06m_tiles": list(excluded_ids),
    }
    (out_dir / "satara_syn_params.json").write_text(json.dumps(syn_params, indent=2), encoding="utf-8")
    vol.commit()

    if hf_repo and os.environ.get("HF_TOKEN"):
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=os.environ["HF_TOKEN"])
            uploads = [
                (out_dir / "satara_syn_params.json", "eval/parameter_gen_7tile/satara_syn_params.json"),
                (out_dir / "satara_predicted_overrides.json", "eval/parameter_gen_7tile/satara_predicted_overrides.json"),
                (out_dir / "satara_query_mean_syn.json", "eval/parameter_gen_7tile/satara_query_mean_syn.json"),
                (Path("/vol/runs/satara_b200_v2/eval/pokhran_eval.json"), "eval/pokhran_eval.json"),
                (Path("/vol/runs/satara_b200_v2/eval/pokhran_eval_stream.jsonl"), "eval/pokhran_eval_stream.jsonl"),
                (Path("/vol/runs/satara_b200_v2/lightglue/exports/lg_disk_best_step1500.pt"), "models/lightglue/lg_disk_best_step1500.pt"),
            ]
            for fp, dst in uploads:
                if fp.is_file():
                    api.upload_file(
                        path_or_fileobj=str(fp),
                        path_in_repo=dst,
                        repo_id=hf_repo,
                        repo_type="model",
                        commit_message=f"Add {dst}",
                    )
            print(f"[param_gen] Uploaded parameter_gen, pokhran_eval, and lg_disk_best_step1500.pt to HF {hf_repo}", flush=True)
        except Exception as exc:
            print(f"[param_gen] HF upload warning (saved safely on /vol): {exc}", flush=True)

    return syn_params


@app.function(
    image=image,
    gpu="L4:1",
    cpu=16,
    memory=(32768, 65536),
    timeout=7200,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-checkpoints")],
)
def run_satara_sim_500_modal(
    profile: str = "satara_sim_pokhran500",
    lg_ckpt_path: str = "/vol/runs/satara_b200_v2/lightglue/exports/lg_disk_best_step1500.pt",
    caevl_ckpt_path: str = "/vol/runs/satara_b200_v2/caevl/exports/caevl.pt",
    disk_ckpt_path: str = "/vol/runs/satara_b200_v2/disk/exports/disk.pt",
    weights_tag: str = "satara_ft_best_step1500",
    modes: Sequence[str] = ("full_syn", "qmean_syn_t13"),
    seed: int = 202601,
    hf_repo: Optional[str] = "chaye23/socialdivine-satara-checkpoints",
) -> Dict[str, Any]:
    """Run full end-to-end T13+ cascade on 500 simulated Satara LWIR drone frames (7-tile 0.28 m/px)."""
    vol.reload()

    maps_root = Path("/vol/maps")
    excluded_ids = ("269278811", "269336011")
    clean_map_dir = Path("/tmp/satara_maps_7tile")
    if clean_map_dir.exists():
        shutil.rmtree(clean_map_dir)
    clean_map_dir.mkdir(parents=True)
    for tif in sorted(maps_root.rglob("*.tif*")):
        if tif.suffix.lower() not in (".tif", ".tiff") or not tif.is_file():
            continue
        if any(ex in str(tif) for ex in excluded_ids):
            continue
        (clean_map_dir / f"{tif.parent.name}_{tif.name}").symlink_to(tif)

    models_dir = Path("/tmp/satara_models")
    if models_dir.exists():
        shutil.rmtree(models_dir)
    (models_dir / "caevl").mkdir(parents=True)
    (models_dir / "disklg").mkdir(parents=True)
    shutil.copy2(caevl_ckpt_path, models_dir / "caevl" / "caevl.pt")
    shutil.copy2(disk_ckpt_path, models_dir / "disklg" / "epipolar-save.pth")
    shutil.copy2(lg_ckpt_path, models_dir / "disklg" / "lg_disk_epipolar_v1_p100.pt")

    store_dir = Path("/vol/work/satara_store_7tile_ft")
    pg_dir = Path("/vol/runs/satara_b200_v2/parameter_gen_7tile")
    ovr_json = pg_dir / "satara_predicted_overrides.json"
    qm_json = pg_dir / "satara_query_mean_syn.json"
    assert (store_dir / "tokens.npy").is_file(), f"Missing 7-tile store {store_dir}"
    assert ovr_json.is_file() and qm_json.is_file(), f"Missing Satara param_gen outputs in {pg_dir}"
    shutil.copy2(qm_json, models_dir / "caevl" / "caevl_query_mean.json")

    sim_dir = Path(f"/tmp/{profile}")
    out_dir = Path("/vol/runs/satara_b200_v2/eval/weights_eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    stop_ev = threading.Event()
    _start_periodic_commit(stop_ev, interval_s=30)
    results: Dict[str, Any] = {}
    try:
        for mode in modes:
            cmd = [
                sys.executable, "-u", f"{_APP_ROOT}/parameter_gen/scripts/eval_satara_sim_500.py",
                "--profile", profile,
                "--weights-tag", weights_tag,
                "--param-mode", mode,
                "--store-dir", str(store_dir),
                "--map-dir", str(clean_map_dir),
                "--models-dir", str(models_dir),
                "--submission-dir", f"{_APP_ROOT}/submission",
                "--repo-root", _APP_ROOT,
                "--sim-dir", str(sim_dir),
                "--out-dir", str(out_dir),
                "--overrides-json", str(ovr_json),
                "--query-mean-json", str(qm_json),
                "--seed", str(seed),
            ]
            tail_l: List[str] = []
            proc = subprocess.Popen(cmd, cwd=_APP_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                tail_l.append(line.rstrip("\r\n"))
                if len(tail_l) > 40:
                    tail_l.pop(0)
            rc = int(proc.wait())
            if rc != 0:
                raise RuntimeError(f"eval_satara_sim_500.py ({profile}, {mode}) exited rc={rc}\n--- tail ---\n" + "\n".join(tail_l))
            vol.commit()
            sm_p = out_dir / f"summary_{profile}_{weights_tag}_{mode}.json"
            results[mode] = json.loads(sm_p.read_text(encoding="utf-8"))
    finally:
        stop_ev.set()
        vol.commit()

    if hf_repo and os.environ.get("HF_TOKEN"):
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=os.environ["HF_TOKEN"])
            for mode in modes:
                for pref, ext in (("summary_", ".json"), ("frames_", ".jsonl")):
                    fp = out_dir / f"{pref}{profile}_{weights_tag}_{mode}{ext}"
                    if fp.is_file():
                        api.upload_file(
                            path_or_fileobj=str(fp),
                            path_in_repo=f"eval/weights_eval/{fp.name}",
                            repo_id=hf_repo,
                            repo_type="model",
                            commit_message=f"Add {fp.name}",
                        )
        except Exception as exc:
            print(f"[{profile}] HF upload warning: {exc}", flush=True)

    return results


_CLEAN_7_SATARA_TILES = (
    "268234811",
    "268234821",
    "268234831",
    "268234841",
    "268234851",
    "268234861",
    "268234871",
)
_EXCLUDED_06M_SATARA_TILES = ("269278811", "269336011")


@app.function(
    image=image,
    cpu=16,
    memory=(32768, 49152),
    timeout=7200,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-checkpoints")],
)
def bootstrap_satara_7tile_from_hf(
    dataset_repo: str = "chaye23/socialdivine-satara-dataset",
    ckpt_repo: str = "chaye23/socialdivine-satara-checkpoints",
    config_text: Optional[str] = None,
    force_prepare: bool = False,
) -> Dict[str, Any]:
    """Bootstrap clean 7-tile (0.28 m/px-only) Satara maps, DEM, Satara CAEVL/DISK, base LG, and shard cache."""
    import hashlib
    import math
    import urllib.request
    import zipfile
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    from huggingface_hub import hf_hub_download

    try:
        vol.reload()
    except RuntimeError:
        pass
    token = os.environ["HF_TOKEN"]
    maps_dir = Path("/vol/maps_7tile")
    zips_dir = Path("/vol/raw_zips_7tile")
    dem_dir = Path("/vol/dem")
    sat_models_dir = Path("/vol/models/satara_ft")
    disklg_dir = Path("/vol/models/disklg")
    pg_dir = Path("/vol/runs/satara_lg_v2/parameter_gen_7tile")
    work_dir = Path("/vol/work/satara_7tile_v2")
    for d in (maps_dir, zips_dir, dem_dir, sat_models_dir, disklg_dir, pg_dir, work_dir):
        d.mkdir(parents=True, exist_ok=True)

    def _sha256(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for ch in iter(lambda: f.read(1 << 20), b""):
                h.update(ch)
        return h.hexdigest()

    # 1. Download & extract ONLY the 7 clean 0.28 m/px Satara zips
    for bad in _EXCLUDED_06M_SATARA_TILES:
        bad_d = maps_dir / bad
        if bad_d.exists():
            shutil.rmtree(bad_d)

    for tid in _CLEAN_7_SATARA_TILES:
        marker = maps_dir / f".extracted_{tid}.ok"
        if marker.is_file() and (maps_dir / tid).is_dir():
            print(f"[bootstrap] tile {tid}: already extracted", flush=True)
            continue
        zip_name = f"{tid}.zip"
        print(f"[bootstrap] downloading {dataset_repo}:{zip_name} ...", flush=True)
        local_zip = Path(
            hf_hub_download(
                repo_id=dataset_repo,
                repo_type="dataset",
                filename=zip_name,
                token=token,
                local_dir=str(zips_dir),
            )
        )
        dst_tile = maps_dir / tid
        dst_tile.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(local_zip, "r") as zf:
            zf.extractall(dst_tile)
        marker.write_text("ok\n", encoding="utf-8")
        # Remove raw zip after extraction to save volume space
        try:
            local_zip.unlink()
        except OSError:
            pass
        print(f"[bootstrap] extracted {tid} -> {dst_tile}", flush=True)

    inv = _inventory_geotiffs(maps_dir)
    (maps_dir / "_inventory.json").write_text(json.dumps(inv, indent=2), encoding="utf-8")
    rasters = [r for r in (inv.get("rasters") or []) if "wgs84_bbox" in r]
    for r in rasters:
        for bad in _EXCLUDED_06M_SATARA_TILES:
            assert bad not in r["path"], f"Excluded 0.60 m/px tile leaked into maps_7tile: {r['path']}"
    assert len(rasters) == 7, f"Expected strictly 7 GeoTIFF tiles in maps_7tile, found {len(rasters)}"
    print(f"[bootstrap] verified strictly 7 clean 0.28 m/px GeoTIFFs in {maps_dir}", flush=True)

    # 2. Download Copernicus GLO-30 DEM tiles covering the 7 tiles
    w_all = min(r["wgs84_bbox"][0] for r in rasters)
    s_all = min(r["wgs84_bbox"][1] for r in rasters)
    e_all = max(r["wgs84_bbox"][2] for r in rasters)
    n_all = max(r["wgs84_bbox"][3] for r in rasters)
    dem_files: List[str] = []
    for lat_i in range(int(math.floor(s_all)), int(math.floor(n_all)) + 1):
        for lon_i in range(int(math.floor(w_all)), int(math.floor(e_all)) + 1):
            ns = "N" if lat_i >= 0 else "S"
            ew = "E" if lon_i >= 0 else "W"
            stem = f"Copernicus_DSM_COG_10_{ns}{abs(lat_i):02d}_00_{ew}{abs(lon_i):03d}_00_DEM"
            url = f"https://copernicus-dem-30m.s3.amazonaws.com/{stem}/{stem}.tif"
            dest = dem_dir / f"{stem}.tif"
            if not dest.is_file() or dest.stat().st_size < 1024:
                print(f"[bootstrap] downloading DEM {url} -> {dest}", flush=True)
                tmp = dest.with_suffix(".part")
                urllib.request.urlretrieve(url, tmp)
                tmp.replace(dest)
            dem_files.append(str(dest))

    # 3. Download Satara CAEVL, Satara DISK, param_gen_7tile outputs from HF & verify SHA-256
    hf_files = [
        ("models/caevl/caevl.pt", sat_models_dir / "caevl.pt", "ca037fac2748348c26065c732ac2ae19d4c17e072408f3a9399890a04f059f30"),
        ("models/disk/disk.pt", sat_models_dir / "disk.pt", "893dfa9b517666cb546143b460ab096a229b6298d1e636a68f255c13785ce6cb"),
        ("eval/parameter_gen_7tile/satara_query_mean_syn.json", pg_dir / "satara_query_mean_syn.json", None),
        ("eval/parameter_gen_7tile/satara_predicted_overrides.json", pg_dir / "satara_predicted_overrides.json", None),
        ("eval/parameter_gen_7tile/satara_syn_params.json", pg_dir / "satara_syn_params.json", None),
    ]
    verified_shas: Dict[str, str] = {}
    for repo_fn, dst_p, expected_sha in hf_files:
        if not dst_p.is_file() or dst_p.stat().st_size < 16:
            dl_p = Path(
                hf_hub_download(
                    repo_id=ckpt_repo,
                    repo_type="model",
                    filename=repo_fn,
                    token=token,
                )
            )
            shutil.copy2(dl_p, dst_p)
        actual = _sha256(dst_p)
        if expected_sha is not None:
            assert actual == expected_sha, f"SHA-256 mismatch for {dst_p}: got {actual}, expected {expected_sha}"
        verified_shas[dst_p.name] = actual
        print(f"[bootstrap] staged {dst_p} (sha256={actual[:12]})", flush=True)

    # 4. Download base LightGlue v0.1_arxiv weights if missing
    base_lg = disklg_dir / "disk_lightglue_v0-1_arxiv.pth"
    if not base_lg.is_file() or base_lg.stat().st_size < 10_000_000:
        lg_url = "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/disk_lightglue.pth"
        print(f"[bootstrap] downloading base LightGlue {lg_url} -> {base_lg}", flush=True)
        tmp = base_lg.with_suffix(".part")
        urllib.request.urlretrieve(lg_url, tmp)
        tmp.replace(base_lg)
    verified_shas[base_lg.name] = _sha256(base_lg)
    vol.commit()

    # 5. Prepare clean 7-tile shard cache (24,000 patches)
    cfg_path = Path("/tmp/satara_lg_v2_modal.toml")
    if config_text:
        cfg_path.write_text(config_text, encoding="utf-8")
    else:
        cfg_path = Path(f"{_APP_ROOT}/fine_tuning/configs/satara_lg_v2_modal.toml")

    prep_cmd = [
        sys.executable, "-u", "-m", "fine_tuning.prepare_data",
        "--config", str(cfg_path),
        "--map-dir", str(maps_dir),
        "--dem-dir", str(dem_dir),
        "--work-dir", str(work_dir),
    ]
    if force_prepare:
        prep_cmd.append("--force")
    print(f"[bootstrap] running prepare_data.py: {' '.join(prep_cmd)}", flush=True)
    proc = subprocess.Popen(prep_cmd, cwd=_APP_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    tail: List[str] = []
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        tail.append(line.rstrip("\r\n"))
        if len(tail) > 40:
            tail.pop(0)
    rc = int(proc.wait())
    if rc != 0:
        raise RuntimeError(f"prepare_data.py failed rc={rc}\n" + "\n".join(tail))
    vol.commit()
    return {
        "ok": True,
        "tiles": len(rasters),
        "dem_files": dem_files,
        "verified_shas": verified_shas,
        "work_dir": str(work_dir),
    }


@app.function(
    image=image,
    cpu=16,
    memory=(32768, 49152),
    timeout=7200,
    volumes={"/vol": vol},
)
def prep_satara_7tile_v2(
    config_text: Optional[str] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Build clean 7-tile (0.28 m/px-only) shard cache /vol/work/satara_7tile_v2 on 16 vCPU / 32-48 GiB."""
    from fine_tuning.geo_config import build_frozen_manifest, load_toml_config
    from fine_tuning.prepare_data import prepare_region_data, set_single_thread_env

    os.environ["HF_HOME"] = "/tmp/hf_cache"
    try:
        vol.reload()
    except RuntimeError:
        pass
    set_single_thread_env()
    cfg_path = Path("/tmp/satara_lg_v2_modal.toml")
    if config_text:
        cfg_path.write_text(config_text, encoding="utf-8")
    else:
        cfg_path = Path(f"{_APP_ROOT}/fine_tuning/configs/satara_lg_v2_modal.toml")

    cfg, geo_cfg = load_toml_config(
        str(cfg_path),
        cli_overrides={
            "map_dir": "/vol/maps_7tile",
            "dem_dir": "/vol/dem",
            "work_dir": "/vol/work/satara_7tile_v2",
            "data_prep.copy_maps": False,
            "data_prep.num_prep_workers": 14,
        },
    )
    t0 = time.monotonic()
    summary = prepare_region_data(
        map_dir="/vol/maps_7tile",
        work_dir="/vol/work/satara_7tile_v2",
        cfg=cfg,
        geo_cfg=geo_cfg,
        dem_dir="/vol/dem",
        force=bool(force),
        log=lambda msg: print(f"[prep_7tile_v2] {msg}", flush=True),
    )
    _unpack_shard_mmaps("/vol/work/satara_7tile_v2", workers=14)
    vol.commit()
    return {
        "ok": True,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "work_dir": "/vol/work/satara_7tile_v2",
        "summary": {k: summary.get(k) for k in ("n_anchors_total", "storage_mode", "n_scenes", "n_regions") if k in summary},
    }


@app.function(
    image=image,
    gpu="B200:1",
    cpu=24,
    memory=(49152, 65536),
    timeout=14400,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-checkpoints")],
)
def train_lightglue_v2_b200(
    config_text: Optional[str] = None,
    run_dir: str = "/vol/runs/satara_lg_v2/lightglue",
    work_dir: str = "/vol/work/satara_7tile_v2",
    hf_repo: str = "chaye23/socialdivine-satara-checkpoints",
    hf_repo_subdir: str = "models/lightglue_v2",
    steps_override: Optional[int] = None,
    val_every_override: Optional[int] = None,
    resume: bool = True,
    upload_to_hf: bool = True,
) -> Dict[str, Any]:
    """Train Satara LightGlue v2 on 1x B200 (fp16 + GradScaler + torch.compile) with live HF + SHA-256 sync."""
    import hashlib
    from huggingface_hub import HfApi

    os.environ["HF_HOME"] = "/tmp/hf_cache"
    try:
        vol.reload()
    except RuntimeError:
        pass
    run_p = Path(run_dir)
    run_p.mkdir(parents=True, exist_ok=True)
    # Clear orphaned lease files from any previously preempted/OOM container on this dedicated Modal run dir
    leases_d = run_p / "control" / "leases"
    if leases_d.is_dir():
        for lf in leases_d.glob("*.json"):
            try:
                lf.unlink()
            except OSError:
                pass
    cfg_path = Path("/tmp/satara_lg_v2_modal.toml")
    if config_text:
        cfg_path.write_text(config_text, encoding="utf-8")
    else:
        cfg_path = Path(f"{_APP_ROOT}/fine_tuning/configs/satara_lg_v2_modal.toml")

    cmd = [
        sys.executable, "-u", f"{_APP_ROOT}/fine_tuning/train_lightglue.py",
        "--config", str(cfg_path),
        "--work-dir", str(work_dir),
        "--run-dir", str(run_p),
        "--disk-weights", "/vol/models/satara_ft/disk.pt",
        "--init-lg", "/vol/models/disklg/disk_lightglue_v0-1_arxiv.pth",
        "--no-drive",
        "--takeover-stale",
    ]
    if resume:
        cmd.append("--resume")
    if steps_override is not None:
        cmd.extend(["--steps", str(int(steps_override))])
    if val_every_override is not None:
        cmd.extend(["--val-every-steps", str(int(val_every_override))])

    stop_ev = threading.Event()
    _start_periodic_commit(stop_ev, interval_s=30)

    uploaded_sig: Dict[str, Tuple[int, int]] = {}
    sync_state: Dict[str, Any] = {"status": "INIT", "repo": hf_repo, "subdir": hf_repo_subdir, "commits": 0, "files_uploaded": 0}
    api = HfApi(token=os.environ["HF_TOKEN"]) if (upload_to_hf and os.environ.get("HF_TOKEN")) else None

    def _hf_sync_loop() -> None:
        while not stop_ev.is_set():
            if api is not None:
                _hf_sync_once(
                    run_p,
                    hf_repo,
                    uploaded_sig,
                    sync_state,
                    api,
                    force_metrics_only=False,
                    hf_repo_subdir=hf_repo_subdir,
                )
            stop_ev.wait(25.0)

    sync_thr = threading.Thread(target=_hf_sync_loop, daemon=True)
    if api is not None:
        sync_thr.start()

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{_APP_ROOT}:{_APP_ROOT}/submission/code"
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", "/vol/.cache/torch_inductor_b200")
    print(f"[train_lg_v2] launching: {' '.join(cmd)}", flush=True)

    tail: List[str] = []
    t0 = time.monotonic()
    rc = 1
    try:
        proc = subprocess.Popen(cmd, cwd=_APP_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            tail.append(line.rstrip("\r\n"))
            if len(tail) > 50:
                tail.pop(0)
        rc = int(proc.wait())
    finally:
        stop_ev.set()
        if api is not None:
            sync_thr.join(timeout=15.0)
            _hf_sync_once(
                run_p,
                hf_repo,
                uploaded_sig,
                sync_state,
                api,
                force_metrics_only=True,
                hf_repo_subdir=hf_repo_subdir,
            )
        vol.commit()

    if rc != 0:
        raise RuntimeError(f"train_lightglue.py failed rc={rc}\n--- tail ---\n" + "\n".join(tail))

    exports_summary: Dict[str, str] = {}
    exp_dir = run_p / "exports"
    if exp_dir.is_dir():
        for p in sorted(exp_dir.glob("*.pt")):
            h = hashlib.sha256()
            with p.open("rb") as f:
                for ch in iter(lambda: f.read(1 << 20), b""):
                    h.update(ch)
            exports_summary[p.name] = h.hexdigest()

    return {
        "ok": True,
        "rc": rc,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "run_dir": str(run_p),
        "hf_repo": hf_repo,
        "hf_repo_subdir": hf_repo_subdir,
        "hf_sync": {k: v for k, v in sync_state.items() if not k.startswith("_")},
        "exports_sha256": exports_summary,
    }


@app.function(
    image=image,
    gpu="L4:1",
    cpu=12,
    memory=(24576, 32768),
    timeout=7200,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("hf-checkpoints")],
)
def eval_satara_sim_v2_modal(
    profile: str = "satara_sim_pokhran500",
    weights_tag: str = "satara_ft_lg_v2",
    lg_ckpt_path: str = "/vol/runs/satara_lg_v2/lightglue/exports/lg_disk.pt",
    modes: List[str] = ["qmean_syn_t13"],
    seed: int = 42,
    hf_repo: str = "chaye23/socialdivine-satara-checkpoints",
) -> Dict[str, Any]:
    """Build (if needed) clean 7-tile CAEVL store on varunmallya-ayden and run Satara 500 simulated benchmark."""
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    try:
        vol.reload()
    except RuntimeError:
        pass
    maps_dir = Path("/vol/maps_7tile")
    dem_dir = Path("/vol/dem")
    sat_models = Path("/vol/models/satara_ft")
    pg_dir = Path("/vol/runs/satara_lg_v2/parameter_gen_7tile")
    store_dir = Path("/vol/work/satara_store_7tile_ft")
    ovr_json = pg_dir / "satara_predicted_overrides.json"
    qm_json = pg_dir / "satara_query_mean_syn.json"

    models_dir = Path(f"/tmp/satara_sim_v2_models_{profile}")
    if models_dir.exists():
        shutil.rmtree(models_dir)
    (models_dir / "caevl").mkdir(parents=True)
    (models_dir / "disklg").mkdir(parents=True)
    shutil.copy2(sat_models / "caevl.pt", models_dir / "caevl" / "caevl.pt")
    shutil.copy2(qm_json, models_dir / "caevl" / "caevl_query_mean.json")
    shutil.copy2(sat_models / "disk.pt", models_dir / "disklg" / "epipolar-save.pth")
    shutil.copy2(lg_ckpt_path, models_dir / "disklg" / "lg_disk_epipolar_v1_p100.pt")

    clean_map_dir = Path(f"/tmp/satara_7tile_clean_{profile}")
    if clean_map_dir.exists():
        shutil.rmtree(clean_map_dir)
    clean_map_dir.mkdir(parents=True)
    for tif in sorted(maps_dir.rglob("*.tif*")):
        if tif.suffix.lower() not in (".tif", ".tiff") or not tif.is_file():
            continue
        if any(ex in str(tif) for ex in _EXCLUDED_06M_SATARA_TILES):
            continue
        (clean_map_dir / f"{tif.parent.name}_{tif.name}").symlink_to(tif)

    os.environ["SD_MODELS"] = str(models_dir)
    os.environ["SD_MAP"] = str(clean_map_dir)

    if not (store_dir / "tokens.npy").is_file():
        print(f"[eval_sim_v2] building clean 7-tile CAEVL store -> {store_dir}", flush=True)
        store_dir.mkdir(parents=True, exist_ok=True)
        (store_dir / "models").mkdir(exist_ok=True)
        shutil.copy2(sat_models / "caevl.pt", store_dir / "models" / "caevl.pt")
        shutil.copy2(qm_json, store_dir / "query_mean.json")
        shutil.copy2(qm_json, store_dir / "models" / "caevl_query_mean.json")
        if f"{_APP_ROOT}/submission/code" not in sys.path:
            sys.path.insert(0, f"{_APP_ROOT}/submission/code")
        from sd import build as sd_build

        sd_build.run(
            map_dir=str(clean_map_dir),
            out_dir=str(store_dir),
            device="cuda",
            copy_map=False,
            dem_dir=str(dem_dir),
        )
        vol.commit()

    sim_dir = Path(f"/tmp/{profile}")
    out_dir = Path("/vol/runs/satara_lg_v2/eval/weights_eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    stop_ev = threading.Event()
    _start_periodic_commit(stop_ev, interval_s=30)
    results: Dict[str, Any] = {}
    try:
        for mode in modes:
            cmd = [
                sys.executable, "-u", f"{_APP_ROOT}/parameter_gen/scripts/eval_satara_sim_500.py",
                "--profile", profile,
                "--weights-tag", weights_tag,
                "--param-mode", mode,
                "--store-dir", str(store_dir),
                "--map-dir", str(clean_map_dir),
                "--models-dir", str(models_dir),
                "--submission-dir", f"{_APP_ROOT}/submission",
                "--repo-root", _APP_ROOT,
                "--sim-dir", str(sim_dir),
                "--out-dir", str(out_dir),
                "--overrides-json", str(ovr_json),
                "--query-mean-json", str(qm_json),
                "--seed", str(seed),
            ]
            proc = subprocess.Popen(cmd, cwd=_APP_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            assert proc.stdout is not None
            tail_l: List[str] = []
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                tail_l.append(line.rstrip("\r\n"))
                if len(tail_l) > 40:
                    tail_l.pop(0)
            rc = int(proc.wait())
            if rc != 0:
                raise RuntimeError(f"eval_satara_sim_500.py ({profile}, {mode}) rc={rc}\n" + "\n".join(tail_l))
            vol.commit()
            sm_p = out_dir / f"summary_{profile}_{weights_tag}_{mode}.json"
            results[mode] = json.loads(sm_p.read_text(encoding="utf-8"))
    finally:
        stop_ev.set()
        vol.commit()

    if hf_repo and os.environ.get("HF_TOKEN"):
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=os.environ["HF_TOKEN"])
            for mode in modes:
                for pref, ext in (("summary_", ".json"), ("frames_", ".jsonl")):
                    fp = out_dir / f"{pref}{profile}_{weights_tag}_{mode}{ext}"
                    if fp.is_file():
                        api.upload_file(
                            path_or_fileobj=str(fp),
                            path_in_repo=f"eval/weights_eval/{fp.name}",
                            repo_id=hf_repo,
                            repo_type="model",
                            commit_message=f"Add {fp.name}",
                        )
        except Exception as exc:
            print(f"[eval_sim_v2] HF upload warning: {exc}", flush=True)
    return results


@app.function(
    image=image,
    gpu="L40S:1",
    cpu=16,
    memory=(32768, 49152),
    timeout=7200,
    volumes={"/vol": vol},
    secrets=[
        modal.Secret.from_name("hf-checkpoints"),
        modal.Secret.from_name("gdrive-rclone"),
    ],
)
def eval_real_drone_lg_v2_modal(
    site: str = "pokhran",
    query_mean_text: str = "",
    lg_ckpt_path: str = "/vol/runs/satara_lg_v2/lightglue/exports/lg_disk.pt",
    run_b7_ab: bool = True,
    hf_repo: str = "chaye23/socialdivine-satara-checkpoints",
) -> Dict[str, Any]:
    """Stage Pokhran or Dahisar real-drone data from GDrive onto /vol, build Satara-CAEVL store, and run 500-frame LightGlue v2 (b7=OFF & b7=ON) in parallel on L40S."""
    import base64
    import urllib.request
    import zipfile

    os.environ["HF_HOME"] = "/tmp/hf_cache"
    try:
        vol.reload()
    except RuntimeError:
        pass

    assert site in ("pokhran", "dahisar"), f"Unsupported site: {site}"
    rconf = Path("/tmp/rclone_real_eval.conf")
    rconf.write_bytes(base64.b64decode(os.environ["RCLONE_CONF_B64"]))

    def _rcopy(src: str, dst: Path) -> None:
        dst.mkdir(parents=True, exist_ok=True)
        cmd = [
            "rclone", "copy", "--config", str(rconf),
            "--transfers", "8", "--checkers", "16", "--drive-chunk-size", "64M",
            src, str(dst),
        ]
        print(f"[real_eval:{site}] rclone copy {src} -> {dst}", flush=True)
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            raise RuntimeError(f"rclone copy failed ({rc}): {src}")

    site_root = Path(f"/vol/real_drone_eval/{site}")
    maps_dir = site_root / "maps"
    dem_dir = site_root / "dem"
    frames_root = site_root / "frames_raw"
    splits_dir = site_root / "splits"
    store_dir = site_root / "store_satara_caevl"
    out_dir = Path("/vol/runs/satara_lg_v2/eval/weights_eval")
    for d in (maps_dir, dem_dir, frames_root, splits_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Stage maps, DEM, and 500 real drone frames (cached on /vol)
    if site == "pokhran":
        if not (maps_dir / ".maps_ready.ok").is_file():
            zdir = Path("/tmp/pokhran_map_zips")
            _rcopy("gdrive:socialdivine/maps", zdir)
            for zp in sorted(zdir.glob("*.zip")):
                print(f"[real_eval:pokhran] extracting {zp.name}...", flush=True)
                with zipfile.ZipFile(zp, "r") as zf:
                    zf.extractall(maps_dir / zp.stem)
                zp.unlink()
            (maps_dir / ".maps_ready.ok").write_text("ok\n")
            vol.commit()
        dem_tif = dem_dir / "Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif"
        if not dem_tif.is_file() or dem_tif.stat().st_size < 1024:
            url = "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N27_00_E071_00_DEM/Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif"
            print(f"[real_eval:pokhran] downloading DEM {url}", flush=True)
            urllib.request.urlretrieve(url, dem_tif.with_suffix(".part"))
            dem_tif.with_suffix(".part").replace(dem_tif)
        if not (frames_root / ".d1_ready.ok").is_file():
            dz = Path("/tmp/pokhran_d1")
            _rcopy("gdrive:socialdivine/data/d1.zip", dz)
            with zipfile.ZipFile(dz / "d1.zip", "r") as zf:
                zf.extractall(frames_root)
            (frames_root / ".d1_ready.ok").write_text("ok\n")
            vol.commit()
    else:
        if not (maps_dir / ".maps_ready.ok").is_file():
            zdir = Path("/tmp/dahisar_map_zips")
            _rcopy("gdrive:socialdivine/dahiser/sat_imagery", zdir)
            for zp in sorted(zdir.glob("*.zip")):
                print(f"[real_eval:dahisar] extracting {zp.name}...", flush=True)
                with zipfile.ZipFile(zp, "r") as zf:
                    zf.extractall(maps_dir / zp.stem)
                zp.unlink()
            (maps_dir / ".maps_ready.ok").write_text("ok\n")
            vol.commit()
        dem_tif = dem_dir / "dahiser_copernicus_glo30_merged.tif"
        if not dem_tif.is_file() or dem_tif.stat().st_size < 1024:
            _rcopy("gdrive:socialdivine/dahiser/dem/dahiser_copernicus_glo30_merged.tif", dem_dir)
        if not (frames_root / ".d1_ready.ok").is_file():
            dz = Path("/tmp/dahisar_d1")
            _rcopy("gdrive:socialdivine/dahiser/d1.zip", dz)
            with zipfile.ZipFile(dz / "d1.zip", "r") as zf:
                zf.extractall(frames_root)
            (frames_root / ".d1_ready.ok").write_text("ok\n")
            vol.commit()
        if not (splits_dir / "test400" / "metadata.csv").is_file():
            _rcopy("gdrive:socialdivine/dahiser/splits", splits_dir)
            vol.commit()

    # Locate extracted metadata.csv and images directory
    meta_candidates = sorted(frames_root.rglob("metadata.csv"))
    assert meta_candidates, f"No metadata.csv found under {frames_root}"
    main_meta = meta_candidates[0]
    images_dir = main_meta.parent
    if site == "dahisar" and (splits_dir / "tune100" / "metadata.csv").is_file() and (splits_dir / "test400" / "metadata.csv").is_file():
        tune_csv = splits_dir / "tune100" / "metadata.csv"
        test_csv = splits_dir / "test400" / "metadata.csv"
    else:
        tune_csv = main_meta
        test_csv = main_meta

    # Flat symlink dir of all GeoTIFFs for sd.build and eval_drone_full_matrix
    flat_maps = Path(f"/tmp/{site}_flat_maps")
    if flat_maps.exists():
        shutil.rmtree(flat_maps)
    flat_maps.mkdir(parents=True)
    tifs = [p for p in sorted(maps_dir.rglob("*.tif*")) if p.suffix.lower() in (".tif", ".tiff") and p.is_file()]
    assert tifs, f"No GeoTIFFs found under {maps_dir}"
    for tif in tifs:
        (flat_maps / f"{tif.parent.name}_{tif.name}").symlink_to(tif)
    print(f"[real_eval:{site}] staged {len(tifs)} GeoTIFFs, images_dir={images_dir}", flush=True)

    # 2. Stage Satara CAEVL + DISK + LightGlue v2 models + verified site synthetic query_mean
    qm_src = Path(f"/tmp/{site}_satara_query_mean_syn.json")
    assert query_mean_text.strip(), "query_mean_text must be provided"
    qm_src.write_text(query_mean_text, encoding="utf-8")
    sat_models = Path("/vol/models/satara_ft")
    models_dir = Path(f"/tmp/real_eval_models_{site}")
    if models_dir.exists():
        shutil.rmtree(models_dir)
    (models_dir / "caevl").mkdir(parents=True)
    (models_dir / "disklg").mkdir(parents=True)
    shutil.copy2(sat_models / "caevl.pt", models_dir / "caevl" / "caevl.pt")
    shutil.copy2(qm_src, models_dir / "caevl" / "caevl_query_mean.json")
    shutil.copy2(sat_models / "disk.pt", models_dir / "disklg" / "epipolar-save.pth")
    shutil.copy2(lg_ckpt_path, models_dir / "disklg" / "lg_disk_epipolar_v1_p100.pt")

    os.environ["SD_MODELS"] = str(models_dir)
    os.environ["SD_MAP"] = str(flat_maps)

    # 3. Build Satara-CAEVL store once on /vol
    if not (store_dir / "tokens.npy").is_file():
        print(f"[real_eval:{site}] building Satara-CAEVL store -> {store_dir}", flush=True)
        store_dir.mkdir(parents=True, exist_ok=True)
        (store_dir / "models").mkdir(exist_ok=True)
        shutil.copy2(sat_models / "caevl.pt", store_dir / "models" / "caevl.pt")
        shutil.copy2(qm_src, store_dir / "query_mean.json")
        shutil.copy2(qm_src, store_dir / "models" / "caevl_query_mean.json")
        if f"{_APP_ROOT}/submission/code" not in sys.path:
            sys.path.insert(0, f"{_APP_ROOT}/submission/code")
        from sd import build as sd_build

        sd_build.run(
            map_dir=str(flat_maps),
            out_dir=str(store_dir),
            device="cuda",
            copy_map=False,
            dem_dir=str(dem_dir),
        )
        vol.commit()

    # 4. Run b7=OFF and (optionally) b7=ON in parallel on this 48 GB L40S
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{_APP_ROOT}:{_APP_ROOT}/submission/code"
    env["PYTHONUNBUFFERED"] = "1"
    runs_spec = [("satara_ft_lg_v2", False)]
    if run_b7_ab:
        runs_spec.append(("satara_ft_lg_v2_b7on", True))

    stop_ev = threading.Event()
    _start_periodic_commit(stop_ev, interval_s=30)
    procs: List[Tuple[str, subprocess.Popen, Path]] = []
    results: Dict[str, Any] = {}
    try:
        for tag, enable_b7 in runs_spec:
            cmd = [
                sys.executable, "-u", f"{_APP_ROOT}/parameter_gen/scripts/eval_drone_full_matrix.py",
                "--site", site,
                "--weights-tag", tag,
                "--param-mode", "qmean_syn_t13",
                "--store-dir", str(store_dir),
                "--map-dir", str(flat_maps),
                "--models-dir", str(models_dir),
                "--images-dir", str(images_dir),
                "--tune-csv", str(tune_csv),
                "--test-csv", str(test_csv),
                "--submission-dir", f"{_APP_ROOT}/submission",
                "--query-mean-json", str(qm_src),
                "--out-dir", str(out_dir),
            ]
            if enable_b7:
                cmd.append("--enable-b7")
            log_p = out_dir / f"modal_{site}_{tag}.log"
            lf = log_p.open("w", encoding="utf-8")
            print(f"[real_eval:{site}] launching {tag} (enable_b7={enable_b7})", flush=True)
            p = subprocess.Popen(cmd, cwd=_APP_ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
            procs.append((tag, p, log_p))

        for tag, p, log_p in procs:
            rc = int(p.wait())
            if rc != 0:
                tail = "\n".join(log_p.read_text(encoding="utf-8", errors="ignore").splitlines()[-40:])
                raise RuntimeError(f"eval_drone_full_matrix ({site}, {tag}) rc={rc}\n--- tail ---\n{tail}")
            sm_p = out_dir / f"summary_{site}_{tag}_qmean_syn_t13.json"
            results[tag] = json.loads(sm_p.read_text(encoding="utf-8"))
            a = results[tag]["all"]
            print(
                f"[real_eval:{site}] DONE {tag}: pts={a['pts_out_of_10']:.3f}/10 acc={a['acc_pct']}% W={a['wrong']} NM={a['no_match']} med={a['med_err_m']}m",
                flush=True,
            )
    finally:
        stop_ev.set()
        vol.commit()

    if hf_repo and os.environ.get("HF_TOKEN"):
        try:
            from huggingface_hub import HfApi, CommitOperationAdd

            api = HfApi(token=os.environ["HF_TOKEN"])
            ops = []
            for tag, _ in runs_spec:
                for pref, ext in (("summary_", ".json"), ("frames_", ".jsonl")):
                    fp = out_dir / f"{pref}{site}_{tag}_qmean_syn_t13{ext}"
                    if fp.is_file():
                        ops.append(CommitOperationAdd(path_in_repo=f"eval/weights_eval/{fp.name}", path_or_fileobj=str(fp)))
            if ops:
                api.create_commit(
                    repo_id=hf_repo,
                    repo_type="model",
                    operations=ops,
                    commit_message=f"Add Modal L40S {site} LightGlue v2 + b7 A/B eval results",
                )
                print(f"[real_eval:{site}] synced {len(ops)} files to HF", flush=True)
        except Exception as exc:
            print(f"[real_eval:{site}] HF upload warning: {exc}", flush=True)

    return results


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=900,
    volumes={"/vol": vol},
)
def render_pokhran_forensic_viz(spec_json: str) -> Dict[str, Any]:
    """Render high-res side-by-side thermal + aligned satellite forensic panels for Pokhran 1000m+ failures & refs."""
    import csv
    import math
    import cv2
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.environ["HF_HOME"] = "/tmp/hf_cache"
    try:
        vol.reload()
    except RuntimeError:
        pass

    spec = json.loads(spec_json)
    site_root = Path("/vol/real_drone_eval/pokhran")
    maps_dir = site_root / "maps"
    frames_root = site_root / "frames_raw"
    out_dir = Path("/vol/runs/satara_lg_v2/eval/visuals")
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_p = sorted(frames_root.rglob("metadata.csv"))[0]
    img_dir = meta_p.parent
    meta_by_id: Dict[str, Dict[str, str]] = {}
    with meta_p.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            meta_by_id[row["filename"]] = row

    flat_maps = Path("/tmp/pokhran_viz_flat_maps")
    if flat_maps.exists():
        shutil.rmtree(flat_maps)
    flat_maps.mkdir(parents=True)
    for tif in sorted(maps_dir.rglob("*.tif*")):
        if tif.suffix.lower() in (".tif", ".tiff") and tif.is_file():
            (flat_maps / f"{tif.parent.name}_{tif.name}").symlink_to(tif)

    if f"{_APP_ROOT}/submission/code" not in sys.path:
        sys.path.insert(0, f"{_APP_ROOT}/submission/code")
    from sd import geo, mapsrc as sd_maps, query as sd_query

    store_dir = site_root / "store_satara_caevl"
    mset = sd_maps.MapSet.from_index(
        sd_maps.load_index(str(store_dir)),
        map_dir=str(flat_maps),
        preprocess_dir=str(store_dir),
    )

    def _prepare_pair(item: Dict[str, Any]) -> Dict[str, Any]:
        fid = item["frame_id"]
        meta = meta_by_id[fid]
        img_path = str(img_dir / fid)
        raw = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raw = np.zeros((256, 320), dtype=np.uint8)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(raw)
        edges_q = cv2.Canny(clahe, 40, 110)
        q_edge_pct = float((edges_q > 0).mean() * 100.0)
        q_std = float(raw.astype(np.float32).std())
        q_p5, q_p95 = np.percentile(raw, [5, 95])
        lap_var = float(cv2.Laplacian(clahe, cv2.CV_64F).var())

        qinfo = sd_query.prepare(meta, img_path)
        gt_lat = float(meta["lat_gtruth"])
        gt_lon = float(meta["lon_gtruth"])
        alt_m = float(meta["alt"])
        yaw = float(meta.get("yaw", 0.0))
        pitch = float(meta.get("pitch", 0.0))
        roll = float(meta.get("roll", 0.0))
        ce, cn = qinfo["centre_offset_m"]
        fp_lat, fp_lon = geo.local_to_latlon(ce, cn, gt_lat, gt_lon)
        gsd = max(0.35, float(qinfo["preview_gsd"]))
        # Render north-up crop wide enough to include both GT footprint and any 130m drift
        crop_px = 384
        sat_u8, sat_v = mset.render(fp_lat, fp_lon, gsd, crop_px, crop_px)
        if sat_u8 is None:
            sat_u8 = np.zeros((crop_px, crop_px), dtype=np.uint8)
        else:
            sat_f = sat_u8.astype(np.float32)
            if float(sat_f.max()) <= 1.5:
                sat_f = sat_f * 255.0
            sat_u8 = np.clip(sat_f, 0, 255).astype(np.uint8)
        sat_clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(sat_u8)
        sat_edges = cv2.Canny(sat_clahe, 40, 110)
        s_edge_pct = float((sat_edges > 0).mean() * 100.0)
        s_std = float(sat_u8.astype(np.float32).std())

        # Compute pixel offsets on north-up satellite crop (center = footprint center)
        cx, cy = crop_px / 2.0, crop_px / 2.0
        m_lat, m_lon = geo.m_per_deg(fp_lat)
        def _to_px(la: float, lo: float) -> Tuple[float, float]:
            return (cx + (lo - fp_lon) * m_lon / gsd, cy - (la - fp_lat) * m_lat / gsd)
        gt_px = _to_px(gt_lat, gt_lon)
        v2_px = _to_px(float(item["v2_lat"]), float(item["v2_lon"])) if (item.get("v2_lat") is not None and item.get("v2_lon") is not None) else None
        dah_px = _to_px(float(item["dah_lat"]), float(item["dah_lon"])) if (item.get("dah_lat") is not None and item.get("dah_lon") is not None) else None

        # Rotate satellite crop by yaw so it aligns visually with the drone's forward direction
        # Also keep north-up version with GT/V2/DAH markers
        M_rot = cv2.getRotationMatrix2D((cx, cy), yaw, 1.0)
        sat_aligned = cv2.warpAffine(sat_clahe, M_rot, (crop_px, crop_px), flags=cv2.INTER_LINEAR, borderValue=0)

        return {
            "raw": raw,
            "clahe": clahe,
            "edges_q": edges_q,
            "sat_clahe": sat_clahe,
            "sat_aligned": sat_aligned,
            "sat_edges": sat_edges,
            "gt_px": gt_px,
            "v2_px": v2_px,
            "dah_px": dah_px,
            "gsd": gsd,
            "alt_m": alt_m,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
            "q_std": q_std,
            "q_dyn": float(q_p95 - q_p5),
            "q_edge_pct": q_edge_pct,
            "lap_var": lap_var,
            "s_std": s_std,
            "s_edge_pct": s_edge_pct,
        }

    metrics_out: Dict[str, Any] = {}

    def _render_detailed_panel(items: List[Dict[str, Any]], title: str, out_name: str) -> None:
        nrows = len(items)
        fig, axes = plt.subplots(nrows, 4, figsize=(20, 3.6 * nrows), dpi=130)
        if nrows == 1:
            axes = np.expand_dims(axes, axis=0)
        fig.suptitle(title, fontsize=15, fontweight="bold", y=0.995)
        col_titles = [
            "1. Real Thermal Drone (Raw)",
            "2. Thermal Enhanced (CLAHE)",
            "3. Heading-Aligned Satellite Crop",
            "4. North-Up Satellite + Error Overlay",
        ]
        for ci, ct in enumerate(col_titles):
            axes[0, ci].set_title(ct, fontsize=11, fontweight="bold")

        for ri, it in enumerate(items):
            d = _prepare_pair(it)
            fid = it["frame_id"]
            metrics_out[fid] = {
                "group": it["group"],
                "alt_m": round(d["alt_m"], 1),
                "pitch_deg": round(d["pitch"], 1),
                "roll_deg": round(d["roll"], 1),
                "yaw_deg": round(d["yaw"], 1),
                "gsd_m": round(d["gsd"], 2),
                "q_std": round(d["q_std"], 1),
                "q_dyn_p5_95": round(d["q_dyn"], 1),
                "q_edge_pct": round(d["q_edge_pct"], 2),
                "q_lap_var": round(d["lap_var"], 1),
                "s_std": round(d["s_std"], 1),
                "s_edge_pct": round(d["s_edge_pct"], 2),
            }
            ax0, ax1, ax2, ax3 = axes[ri]
            ax0.imshow(d["raw"], cmap="inferno")
            ax0.set_ylabel(
                f"{it['group']}\n{fid[:10]}\nalt={d['alt_m']:.0f}m\np={d['pitch']:.1f}° r={d['roll']:.1f}°",
                fontsize=9,
                fontweight="bold",
            )
            ax0.set_xlabel(f"std={d['q_std']:.1f} dyn={d['q_dyn']:.0f} edge={d['q_edge_pct']:.1f}% lap={d['lap_var']:.0f}", fontsize=8.5)

            ax1.imshow(d["clahe"], cmap="gray")
            ax1.set_xlabel(it["v2_summary"], fontsize=8.5, color=("darkred" if "WRONG" in it["v2_summary"] else ("darkorange" if "NM" in it["v2_summary"] else "darkgreen")))

            ax2.imshow(d["sat_aligned"], cmap="gray")
            ax2.set_xlabel(f"gsd={d['gsd']:.2f}m/px | sat std={d['s_std']:.1f} edge={d['s_edge_pct']:.1f}%", fontsize=8.5)

            ax3.imshow(d["sat_clahe"], cmap="gray")
            gx, gy = d["gt_px"]
            ax3.plot(gx, gy, "+", color="lime", markersize=12, markeredgewidth=2.2, label="GT")
            if d["v2_px"] is not None:
                vx, vy = d["v2_px"]
                ax3.plot([gx, vx], [gy, vy], "-", color="red", linewidth=1.6)
                ax3.plot(vx, vy, "o", color="red", markersize=7, fillstyle="none", markeredgewidth=2.0, label="v2")
            if d["dah_px"] is not None:
                dx, dy = d["dah_px"]
                ax3.plot(dx, dy, "^", color="cyan", markersize=7, label="dah")
            ax3.set_xlim(0, d["sat_clahe"].shape[1])
            ax3.set_ylim(d["sat_clahe"].shape[0], 0)
            ax3.set_xlabel(f"dah: {it['dah_summary']} | pok: {it['pok_summary']}", fontsize=8)
            if ri == 0:
                ax3.legend(loc="upper right", fontsize=8, framealpha=0.75)

            for ax in (ax0, ax1, ax2, ax3):
                ax.set_xticks([])
                ax.set_yticks([])

        plt.tight_layout(rect=[0, 0, 1, 0.975])
        dst = out_dir / out_name
        fig.savefig(dst, dpi=130)
        plt.close(fig)

    _render_detailed_panel(
        spec["wrong_and_refs"],
        "Pokhran 500 (Satara LightGlue v2): 3 Wrong Answers (>100m) vs Low-Reproj Accepted Refs (1500m & 700m)",
        "pokhran_v2_wrong_and_refs.png",
    )
    _render_detailed_panel(
        spec["nm_solvable"],
        "Pokhran 500 (Satara LightGlue v2 >=1000m): 5 LG-Solvable / Mixed No-Matches (Solved by Dahisar or Pokhran)",
        "pokhran_v2_nomatch_solvable.png",
    )

    # Compact 4x3 paired grid for the 12 ALL3_NM image-hard frames
    hard_items = spec["nm_all3_hard"]
    ncols_p = 3
    nrows_p = math.ceil(len(hard_items) / ncols_p)
    fig, axes = plt.subplots(nrows_p, ncols_p * 2, figsize=(21, 3.6 * nrows_p), dpi=130)
    fig.suptitle(
        "Pokhran 500 (>=1000m): All 12 No-Matches Where ALL 3 Models Failed (Satara v2 + Dahisar + Pokhran) — Paired Thermal CLAHE | Heading-Aligned Satellite",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    for idx_h, it in enumerate(hard_items):
        r_i = idx_h // ncols_p
        c_i = (idx_h % ncols_p) * 2
        d = _prepare_pair(it)
        fid = it["frame_id"]
        metrics_out[fid] = {
            "group": it["group"],
            "alt_m": round(d["alt_m"], 1),
            "pitch_deg": round(d["pitch"], 1),
            "roll_deg": round(d["roll"], 1),
            "yaw_deg": round(d["yaw"], 1),
            "gsd_m": round(d["gsd"], 2),
            "q_std": round(d["q_std"], 1),
            "q_dyn_p5_95": round(d["q_dyn"], 1),
            "q_edge_pct": round(d["q_edge_pct"], 2),
            "q_lap_var": round(d["lap_var"], 1),
            "s_std": round(d["s_std"], 1),
            "s_edge_pct": round(d["s_edge_pct"], 2),
        }
        ax_t = axes[r_i, c_i]
        ax_s = axes[r_i, c_i + 1]
        ax_t.imshow(d["clahe"], cmap="gray")
        ax_t.set_title(f"{fid[:10]} | {d['alt_m']:.0f}m (p={d['pitch']:.0f}° r={d['roll']:.0f}°)", fontsize=9, fontweight="bold")
        ax_t.set_xlabel(f"q_std={d['q_std']:.1f} edge={d['q_edge_pct']:.1f}% lap={d['lap_var']:.0f}", fontsize=8)
        ax_s.imshow(d["sat_aligned"], cmap="gray")
        ax_s.set_title(f"{it['v2_short']} | s_edge={d['s_edge_pct']:.1f}%", fontsize=8.5)
        ax_s.set_xlabel(f"gsd={d['gsd']:.2f}m/px | s_std={d['s_std']:.1f}", fontsize=8)
        ax_t.set_xticks([]); ax_t.set_yticks([])
        ax_s.set_xticks([]); ax_s.set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_dir / "pokhran_v2_nomatch_all3_hard.png", dpi=130)
    plt.close(fig)
    (out_dir / "pokhran_v2_forensic_stats.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    vol.commit()
    return {"ok": True, "stats": metrics_out}


@app.function(
    image=image,
    gpu="L4:1",
    cpu=4,
    memory=16384,
    timeout=900,
    volumes={"/vol": vol},
)
def trace_pokhran_pipeline_viz(
    frame_specs_json: str,
    query_mean_text: str,
    lg_ckpt_path: str = "/vol/runs/satara_lg_v2/lightglue/exports/lg_disk.pt",
) -> Dict[str, Any]:
    """Run exact Satara v2 T13+ pipeline with full step-by-step instrumentation on selected Pokhran frames
    and render high-res keypoint / matching / fallback / spatial-spread forensic panels."""
    import csv
    import math
    import cv2
    import numpy as np
    import torch
    from scipy.spatial import ConvexHull
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon

    os.environ["HF_HOME"] = "/tmp/hf_cache"
    try:
        vol.reload()
    except RuntimeError:
        pass

    specs = json.loads(frame_specs_json)
    site_root = Path("/vol/real_drone_eval/pokhran")
    maps_dir = site_root / "maps"
    frames_root = site_root / "frames_raw"
    store_dir = site_root / "store_satara_caevl"
    out_dir = Path("/vol/runs/satara_lg_v2/eval/visuals")
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_p = sorted(frames_root.rglob("metadata.csv"))[0]
    img_dir = meta_p.parent
    meta_by_id: Dict[str, Dict[str, str]] = {}
    with meta_p.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            meta_by_id[row["filename"]] = row

    flat_maps = Path("/tmp/pokhran_trace_flat_maps")
    if flat_maps.exists():
        shutil.rmtree(flat_maps)
    flat_maps.mkdir(parents=True)
    for tif in sorted(maps_dir.rglob("*.tif*")):
        if tif.suffix.lower() in (".tif", ".tiff") and tif.is_file():
            (flat_maps / f"{tif.parent.name}_{tif.name}").symlink_to(tif)

    # Stage exact Satara v2 models (CAEVL + DISK + LG v2 + synthetic query_mean)
    sat_models = Path("/vol/models/satara_ft")
    models_dir = Path("/tmp/pokhran_trace_models")
    if models_dir.exists():
        shutil.rmtree(models_dir)
    (models_dir / "caevl").mkdir(parents=True)
    (models_dir / "disklg").mkdir(parents=True)
    qm_p = models_dir / "caevl" / "caevl_query_mean.json"
    qm_p.write_text(query_mean_text, encoding="utf-8")
    shutil.copy2(sat_models / "caevl.pt", models_dir / "caevl" / "caevl.pt")
    shutil.copy2(sat_models / "disk.pt", models_dir / "disklg" / "epipolar-save.pth")
    shutil.copy2(lg_ckpt_path, models_dir / "disklg" / "lg_disk_epipolar_v1_p100.pt")

    ovr_p = Path("/tmp/pokhran_trace_ovr.json")
    ovr_p.write_text(json.dumps({"FINE_SCHEDULE": "t13"}), encoding="utf-8")
    os.environ["SD_OVERRIDES"] = str(ovr_p)
    os.environ["SD_MODELS"] = str(models_dir)
    os.environ["SD_MAP"] = str(flat_maps)

    if f"{_APP_ROOT}/submission/code" not in sys.path:
        sys.path.insert(0, f"{_APP_ROOT}/submission/code")
    for mod_name in list(sys.modules):
        if mod_name == "sd" or mod_name.startswith("sd."):
            del sys.modules[mod_name]

    from sd import geo, localise, query as sd_query, settings, ttiers, t12_ops
    assert settings.FINE_SCHEDULE == "t13", settings.FINE_SCHEDULE
    loc = localise.Localiser(str(store_dir), map_dir=str(flat_maps), device="cuda")

    # Helpers for spatial spread & drawing
    def _u8(img: np.ndarray) -> np.ndarray:
        a = np.asarray(img, dtype=np.float32)
        if a.size == 0:
            return np.zeros((32, 32), dtype=np.uint8)
        lo, hi = np.percentile(a, [1, 99])
        if hi <= lo + 1e-6:
            lo, hi = float(a.min()), float(a.max())
        if hi <= lo + 1e-6:
            return np.zeros(a.shape, dtype=np.uint8)
        out = np.clip((a - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
        return out

    def _clahe_u8(img: np.ndarray) -> np.ndarray:
        u = _u8(img)
        return cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8)).apply(u)

    def _spread_stats(pts: np.ndarray, w: int, h: int) -> Dict[str, Any]:
        pts = np.asarray(pts, dtype=np.float64)
        if pts.ndim != 2 or len(pts) == 0:
            return {
                "n": 0, "occ_4x4": 0.0, "hull_area_pct": 0.0,
                "std_x_pct": 0.0, "std_y_pct": 0.0,
                "centroid_dx_px": 0.0, "centroid_dy_px": 0.0, "centroid_shift_pct": 0.0,
                "hull_xy": [], "cell_counts": [0] * 16,
            }
        gx = np.clip((pts[:, 0] / max(1.0, float(w)) * 4.0).astype(int), 0, 3)
        gy = np.clip((pts[:, 1] / max(1.0, float(h)) * 4.0).astype(int), 0, 3)
        cells = gy * 4 + gx
        counts = [int((cells == c).sum()) for c in range(16)]
        occ = float(sum(1 for c in counts if c > 0)) / 16.0
        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        dx, dy = cx - w / 2.0, cy - h / 2.0
        shift_pct = float(math.hypot(dx, dy) / max(1.0, math.hypot(w / 2.0, h / 2.0)) * 100.0)
        sx_pct = float(pts[:, 0].std() / max(1.0, float(w)) * 100.0)
        sy_pct = float(pts[:, 1].std() / max(1.0, float(h)) * 100.0)
        hull_area_pct = 0.0
        hull_xy: List[List[float]] = []
        if len(pts) >= 3:
            try:
                hull = ConvexHull(pts)
                hull_area_pct = float(hull.volume / max(1.0, float(w * h)) * 100.0)
                hull_xy = pts[hull.vertices].tolist()
            except Exception:
                pass
        return {
            "n": int(len(pts)),
            "occ_4x4": round(occ, 4),
            "hull_area_pct": round(hull_area_pct, 2),
            "std_x_pct": round(sx_pct, 2),
            "std_y_pct": round(sy_pct, 2),
            "centroid_dx_px": round(dx, 1),
            "centroid_dy_px": round(dy, 1),
            "centroid_shift_pct": round(shift_pct, 2),
            "hull_xy": hull_xy,
            "cell_counts": counts,
        }

    def _decode_fail(fv: int) -> str:
        if fv == 0:
            return "OK"
        if fv == -2:
            return "NOFIT"
        if fv == -3:
            return "ERR"
        names = []
        for bit, nm in [(1, "INL"), (2, "SCALE"), (4, "ROT"), (8, "INSIDE"), (16, "PRIOR"), (32, "RATIO")]:
            if fv & bit:
                names.append(nm)
        return "|".join(names) if names else str(fv)

    # Active per-frame capture container
    CAP: Dict[str, Any] = {}

    orig_extract = ttiers.extract_disk_features
    orig_match = ttiers.match_preextracted_disk
    orig_eval_match = ttiers._eval_match_result
    orig_pass1 = ttiers.solve_pass1_from_northup
    orig_pass2 = ttiers.run_pass2_dual_render_compare
    orig_solve_pnp = ttiers.solve_dem_map_pnp
    orig_bigpatch = loc.matcher2.extract_bigpatch_corners
    orig_match_batch = loc.matcher2.match_feats_batch

    def hooked_extract(matcher, img, mask, subpixel=False):
        feat = orig_extract(matcher, img, mask, subpixel=subpixel)
        if CAP.get("active") and feat is not None:
            kp = feat["keypoints"][0].detach().cpu().numpy().copy()
            sc = feat["keypoint_scores"][0].detach().cpu().numpy().copy()
            CAP["feat_meta"][id(feat)] = {
                "img": np.asarray(img).copy(),
                "mask": np.asarray(mask).copy(),
                "kp": kp,
                "sc": sc,
                "subpixel": bool(subpixel),
                "shape": tuple(img.shape),
            }
        return feat

    def hooked_bigpatch(bimg_s, bmask_s, corners, amp=False):
        feats = orig_bigpatch(bimg_s, bmask_s, corners, amp=amp)
        if CAP.get("active") and feats is not None:
            for (x0, y0, wc_t, hc_t), f in zip(corners, feats):
                if f is not None:
                    kp = f["keypoints"][0].detach().cpu().numpy().copy()
                    sc = f["keypoint_scores"][0].detach().cpu().numpy().copy()
                    CAP["feat_meta"][id(f)] = {
                        "img": np.asarray(bimg_s[y0: y0 + hc_t, x0: x0 + wc_t]).copy(),
                        "mask": np.asarray(bmask_s[y0: y0 + hc_t, x0: x0 + wc_t]).copy(),
                        "kp": kp,
                        "sc": sc,
                        "subpixel": False,
                        "shape": (hc_t, wc_t),
                    }
        return feats

    def hooked_match(matcher, q_feat, s_feat, filter_threshold=0.10):
        mm = orig_match(matcher, q_feat, s_feat, filter_threshold=filter_threshold)
        if CAP.get("active"):
            rec = {
                "q_id": id(q_feat),
                "s_id": id(s_feat),
                "n_q_kp": int(q_feat["keypoints"].shape[1]) if q_feat is not None else 0,
                "n_s_kp": int(s_feat["keypoints"].shape[1]) if s_feat is not None else 0,
                "p0": mm["p0"].copy(),
                "p1": mm["p1"].copy(),
                "scores": mm["scores"].copy(),
                "ft": float(filter_threshold),
            }
            CAP["last_mm"] = rec
            if CAP.get("in_pass2"):
                CAP["pass2_cur_matches"].append(rec)
        return mm

    def hooked_match_batch(q_feat, s_feats, filter_threshold=0.10, amp=False):
        outs = orig_match_batch(q_feat, s_feats, filter_threshold=filter_threshold, amp=amp)
        if CAP.get("active"):
            CAP["batch_mm_queue"] = []
            for sf, mm in zip(s_feats, outs):
                CAP["batch_mm_queue"].append({
                    "q_id": id(q_feat),
                    "s_id": id(sf) if sf is not None else -1,
                    "n_q_kp": int(q_feat["keypoints"].shape[1]) if q_feat is not None else 0,
                    "n_s_kp": int(sf["keypoints"].shape[1]) if sf is not None else 0,
                    "p0": mm["p0"].copy(),
                    "p1": mm["p1"].copy(),
                    "scores": mm["scores"].copy(),
                    "ft": float(filter_threshold),
                })
        return outs

    def hooked_eval_match(env, mm, qmask, cmask, geo_d, lat_c, lon_c, lat_sc, lon_sc):
        res, detail = orig_eval_match(env, mm, qmask, cmask, geo_d, lat_c, lon_c, lat_sc, lon_sc)
        if CAP.get("active"):
            mm_rec = None
            if CAP.get("batch_mm_queue"):
                # Match by identical p0 length/first row
                for bi, cand_mm in enumerate(CAP["batch_mm_queue"]):
                    if len(cand_mm["p0"]) == len(mm["p0"]) and (len(mm["p0"]) == 0 or np.allclose(cand_mm["p0"][0], mm["p0"][0])):
                        mm_rec = CAP["batch_mm_queue"].pop(bi)
                        break
            if mm_rec is None:
                mm_rec = CAP.get("last_mm")
            gt_lat, gt_lon = CAP["gt_lat"], CAP["gt_lon"]
            fp_lat, fp_lon = CAP["fp_lat"], CAP["fp_lon"]
            cand_dist_fp = float(geo.haversine_m(float(lat_c), float(lon_c), fp_lat, fp_lon))
            err_m = float(geo.haversine_m(float(res["est_lat"]), float(res["est_lon"]), gt_lat, gt_lon)) if math.isfinite(res["est_lat"]) else None
            ev = {
                "seq": len(CAP["nu_events"]),
                "lat_c": float(lat_c),
                "lon_c": float(lon_c),
                "cand_dist_fp_m": round(cand_dist_fp, 1),
                "rw": int(geo_d["rw"]),
                "rh": int(geo_d["rh"]),
                "wc": int(geo_d["wc"]),
                "hc": int(geo_d["hc"]),
                "g_m": round(float(geo_d["g_m"]), 3),
                "n_q_kp": mm_rec["n_q_kp"] if mm_rec else 0,
                "n_s_kp": mm_rec["n_s_kp"] if mm_rec else 0,
                "n_raw_matches": int(len(mm["p0"])),
                "n_inliers": int(res["inliers"]),
                "fail": int(res["fail"]),
                "fail_str": _decode_fail(int(res["fail"])),
                "err_m": round(err_m, 1) if err_m is not None else None,
                "q_id": mm_rec["q_id"] if mm_rec else -1,
                "s_id": mm_rec["s_id"] if mm_rec else -1,
                "raw_p0": mm["p0"].copy(),
                "raw_p1": mm["p1"].copy(),
                "inl_p0": detail["p0"].copy(),
                "inl_p1": detail["p1"].copy(),
            }
            CAP["nu_events"].append(ev)
        return res, detail

    def hooked_pass1(res, detail, geo_d, q_info, K, lat_c, lon_c, yaw_i, pitch_i, roll_i, alt_i, dem, cfg, s_cam=1.0):
        pnp, R_init, z_asl = orig_pass1(res, detail, geo_d, q_info, K, lat_c, lon_c, yaw_i, pitch_i, roll_i, alt_i, dem, cfg, s_cam=s_cam)
        if CAP.get("active"):
            gt_lat, gt_lon = CAP["gt_lat"], CAP["gt_lon"]
            err_hom = float(geo.haversine_m(float(res["est_lat"]), float(res["est_lon"]), gt_lat, gt_lon)) if math.isfinite(res["est_lat"]) else None
            err_p1 = float(geo.haversine_m(float(pnp.est_lat), float(pnp.est_lon), gt_lat, gt_lon)) if math.isfinite(pnp.est_lat) else None
            CAP["pass1_events"].append({
                "nu_seq": len(CAP["nu_events"]) - 1,
                "homog_inliers": int(res["inliers"]),
                "homog_err_m": round(err_hom, 1) if err_hom is not None else None,
                "used_pnp": bool(pnp.used_pnp),
                "reason": str(pnp.reason),
                "p1_inliers": int(pnp.n_pnp_inliers),
                "p1_reproj_px": round(float(pnp.reproj_med_px), 3),
                "p1_agl_m": round(float(pnp.cam_agl_m), 1),
                "p1_tilt_deg": round(float(getattr(pnp, "tilt_diff_deg", pnp.rot_diff_deg)), 2),
                "p1_yaw_deg": round(float(getattr(pnp, "yaw_diff_deg", 0.0)), 2),
                "p1_err_m": round(err_p1, 1) if err_p1 is not None else None,
                "p1_lat": float(pnp.est_lat),
                "p1_lon": float(pnp.est_lon),
            })
        return pnp, R_init, z_asl

    def hooked_solve_pnp(*a, **kw):
        out = orig_solve_pnp(*a, **kw)
        if CAP.get("active") and CAP.get("in_pass2"):
            if kw.get("return_inliers_uv"):
                p_res, uv_in = out
            else:
                p_res, uv_in = out, np.zeros((0, 2))
            CAP["pass2_pnp_fits"].append({
                "det_two_step": bool(kw.get("det_two_step", False)),
                "res": p_res,
                "uv_in": np.asarray(uv_in).copy(),
                "n_input": int(len(a[1])),
            })
        return out

    def hooked_pass2(*a, **kw):
        want_caller_bundle = bool(kw.get("return_render_bundle", False))
        kw_call = dict(kw)
        kw_call["return_render_bundle"] = True
        if CAP.get("active"):
            CAP["in_pass2"] = True
            CAP["pass2_cur_matches"] = []
            CAP["pass2_pnp_fits"] = []
        out = orig_pass2(*a, **kw_call)
        p_unstrat, p_strat, occ, agl_exp, bnd = out
        if CAP.get("active"):
            CAP["in_pass2"] = False
            gt_lat, gt_lon = CAP["gt_lat"], CAP["gt_lon"]
            init_lat, init_lon = float(a[10]), float(a[11])
            q_views = a[3]
            q_val = a[4]
            h_s, w_s = q_val.shape
            up_used = float(kw.get("up_override") or a[14].rc_up)
            vkeys = kw.get("view_keys")
            init_err = float(geo.haversine_m(init_lat, init_lon, gt_lat, gt_lon))
            # Pick best uv_in (stratified if available, else unstratified)
            uv_strat = np.zeros((0, 2))
            uv_unstrat = np.zeros((0, 2))
            for fit in CAP["pass2_pnp_fits"]:
                if fit["det_two_step"]:
                    uv_strat = fit["uv_in"]
                else:
                    uv_unstrat = fit["uv_in"]
            uv_best = uv_unstrat if len(uv_unstrat) > 0 else uv_strat
            spread_un = _spread_stats(uv_unstrat, w_s, h_s)
            spread_st = _spread_stats(uv_strat, w_s, h_s)
            def _p_summary(p_obj):
                if p_obj is None:
                    return None
                em = float(geo.haversine_m(float(p_obj.est_lat), float(p_obj.est_lon), gt_lat, gt_lon)) if math.isfinite(p_obj.est_lat) else None
                return {
                    "used_pnp": bool(p_obj.used_pnp),
                    "reason": str(p_obj.reason),
                    "n_inliers": int(p_obj.n_pnp_inliers),
                    "reproj_med_px": round(float(p_obj.reproj_med_px), 3),
                    "reproj_mean_px": round(float(p_obj.reproj_mean_px), 3),
                    "cam_agl_m": round(float(p_obj.cam_agl_m), 1),
                    "agl_exp_m": round(float(agl_exp), 1),
                    "tilt_diff_deg": round(float(getattr(p_obj, "tilt_diff_deg", p_obj.rot_diff_deg)), 2),
                    "yaw_diff_deg": round(float(getattr(p_obj, "yaw_diff_deg", 0.0)), 2),
                    "rot_diff_deg": round(float(p_obj.rot_diff_deg), 2),
                    "shift_vs_init_m": round(float(p_obj.shift_vs_homog_m), 1),
                    "est_lat": float(p_obj.est_lat),
                    "est_lon": float(p_obj.est_lon),
                    "err_m": round(em, 1) if em is not None else None,
                }
            # Compute per-view match counts and gather all matched (q_px, sat_px) in render coords
            match_views = []
            for mr in CAP["pass2_cur_matches"]:
                match_views.append({
                    "n_q_kp": mr["n_q_kp"],
                    "n_s_kp": mr["n_s_kp"],
                    "n_matches": int(len(mr["p0"])),
                    "p0": mr["p0"],
                    "p1": mr["p1"],
                    "scores": mr["scores"],
                    "q_id": mr["q_id"],
                    "s_id": mr["s_id"],
                })
            CAP["pass2_events"].append({
                "idx": len(CAP["pass2_events"]),
                "up": round(up_used, 2),
                "view_keys": list(vkeys) if vkeys is not None else [],
                "filter_threshold": float(kw.get("filter_threshold", 0.10)),
                "return_both": bool(kw.get("return_both_unstrat_and_strat", False)),
                "init_lat": init_lat,
                "init_lon": init_lon,
                "init_err_m": round(init_err, 1),
                "inlier_occ": round(float(occ), 4),
                "unstrat": _p_summary(p_unstrat),
                "strat": _p_summary(p_strat),
                "spread_unstrat": spread_un,
                "spread_strat": spread_st,
                "uv_unstrat": uv_unstrat,
                "uv_strat": uv_strat,
                "match_views": match_views,
                "I_r": bnd["I_r"].copy() if bnd is not None else None,
                "sx": float(bnd["sx"]) if bnd is not None else 1.0,
                "sy": float(bnd["sy"]) if bnd is not None else 1.0,
                "q_view0": np.asarray(q_views[0]).copy() if len(q_views) > 0 else None,
                "q_view1": np.asarray(q_views[1]).copy() if len(q_views) > 1 else None,
                "w_s": w_s,
                "h_s": h_s,
            })
        if want_caller_bundle:
            return out
        return (p_unstrat, p_strat, occ, agl_exp)

    ttiers.extract_disk_features = hooked_extract
    ttiers.match_preextracted_disk = hooked_match
    ttiers._eval_match_result = hooked_eval_match
    ttiers.solve_pass1_from_northup = hooked_pass1
    ttiers.run_pass2_dual_render_compare = hooked_pass2
    ttiers.solve_dem_map_pnp = hooked_solve_pnp
    loc.matcher2.extract_bigpatch_corners = hooked_bigpatch
    loc.matcher2.match_feats_batch = hooked_match_batch

    # Also capture trace list passed to run_on_list!
    orig_run_on_list = ttiers.run_on_list
    def hooked_run_on_list(*a, **kw):
        tr = []
        kw["trace"] = tr
        out = orig_run_on_list(*a, **kw)
        if CAP.get("active"):
            CAP["cascade_trace"] = tr
            CAP["cascade_out"] = {k: v for k, v in out.items() if k not in ("_p_use", "_bundle")}
        return out
    ttiers.run_on_list = hooked_run_on_list

    # Run all requested frames!
    traced_rows: List[Dict[str, Any]] = []
    json_traces: Dict[str, Any] = {}

    for spec in specs:
        fid = spec["frame_id"]
        meta = meta_by_id[fid]
        img_path = str(img_dir / fid)
        q_dbg = sd_query.prepare(meta, img_path)
        gt_lat, gt_lon = float(meta["lat_gtruth"]), float(meta["lon_gtruth"])
        ce, cn = q_dbg["centre_offset_m"]
        fp_lat, fp_lon = geo.local_to_latlon(ce, cn, gt_lat, gt_lon)

        CAP.clear()
        CAP.update(
            active=True,
            gt_lat=gt_lat,
            gt_lon=gt_lon,
            fp_lat=fp_lat,
            fp_lon=fp_lon,
            feat_meta={},
            last_mm=None,
            batch_mm_queue=[],
            nu_events=[],
            pass1_events=[],
            pass2_events=[],
            cascade_trace=[],
            cascade_out={},
            in_pass2=False,
        )
        status, est_lat, est_lon, conf, info = loc.localise(img_path, meta)
        CAP["active"] = False

        final_err_m = float(geo.haversine_m(est_lat, est_lon, gt_lat, gt_lon)) if status == "match" else None
        t_info = info.get("t", {})
        stage_win = t_info.get("stage", "no_match")
        cand_idx_win = t_info.get("cand_idx", -1)
        reproj_win = t_info.get("reproj_px", float("nan"))
        inl_win = t_info.get("inliers", 0)

        # Pair cascade_trace ("match", crop_tag, mode_k, up, la, lo, fail, inl) with nu_events
        match_tags = [t for t in CAP["cascade_trace"] if t[0] == "match"]
        for i, ev in enumerate(CAP["nu_events"]):
            if i < len(match_tags):
                ev["crop_tag"] = match_tags[i][1]
                ev["mode_k"] = match_tags[i][2]
                ev["up"] = float(match_tags[i][3])
            else:
                ev["crop_tag"] = "unknown"
                ev["mode_k"] = "unknown"
                ev["up"] = 1.0

        # Summarize each stage's best attempt
        stage_rollup: Dict[str, Dict[str, Any]] = {}
        for ev in CAP["nu_events"]:
            tg = ev["crop_tag"]
            cur = stage_rollup.setdefault(tg, {
                "calls": 0, "max_raw_matches": 0, "max_inliers": 0,
                "best_fail": "", "min_cand_dist_fp_m": 1e9,
                "n_q_kp": ev["n_q_kp"],
            })
            cur["calls"] += 1
            if ev["n_raw_matches"] > cur["max_raw_matches"]:
                cur["max_raw_matches"] = ev["n_raw_matches"]
            if ev["n_inliers"] >= cur["max_inliers"]:
                cur["max_inliers"] = ev["n_inliers"]
                cur["best_fail"] = ev["fail_str"]
            if ev["cand_dist_fp_m"] < cur["min_cand_dist_fp_m"]:
                cur["min_cand_dist_fp_m"] = ev["cand_dist_fp_m"]

        # Pick key events for visual columns:
        # Col 1: Stage-1 query DISK keypoints (from first s1 nu_event)
        s1_evs = [e for e in CAP["nu_events"] if e["crop_tag"] == "s1"]
        # Best S1 event on closest-to-GT candidate (or highest inliers if tied)
        s1_gt_ev = min(s1_evs, key=lambda e: e["cand_dist_fp_m"]) if s1_evs else None
        # Also best S1 event by inliers
        s1_best_ev = max(s1_evs, key=lambda e: (e["n_inliers"], e["n_raw_matches"])) if s1_evs else None
        # Col 3: Winning trigger nu_event (for Stage 1/2a/2b/2c/2d) or Pass-2 first event for Stage 2e
        win_p1 = CAP["pass1_events"][-1] if CAP["pass1_events"] else None
        win_nu_ev = CAP["nu_events"][win_p1["nu_seq"]] if (win_p1 is not None and 0 <= win_p1["nu_seq"] < len(CAP["nu_events"])) else None
        # Col 4 & 5: Final accepted Pass-2 event (last event whose strat or unstrat was used, or last verify/polish)
        p2_evs = CAP["pass2_events"]
        # Find verify event (first pass2 event that succeeded in the winning sequence) and final polish event
        p2_verify = None
        p2_final = None
        for pe in p2_evs:
            if pe["return_both"] and pe["unstrat"] and pe["unstrat"]["used_pnp"]:
                p2_verify = pe
            if (pe["strat"] and pe["strat"]["used_pnp"]) or (pe["unstrat"] and pe["unstrat"]["used_pnp"]):
                p2_final = pe
        if p2_final is None and p2_evs:
            p2_final = p2_evs[-1]

        # Build JSON summary (compact, no raw images)
        p2_steps_json = []
        for pe in p2_evs:
            p2_steps_json.append({
                "idx": pe["idx"],
                "up": pe["up"],
                "view_keys": pe["view_keys"],
                "ft": pe["filter_threshold"],
                "return_both": pe["return_both"],
                "init_err_m": pe["init_err_m"],
                "inlier_occ": pe["inlier_occ"],
                "view_matches": [
                    {"n_q_kp": mv["n_q_kp"], "n_s_kp": mv["n_s_kp"], "n_matches": mv["n_matches"]}
                    for mv in pe["match_views"]
                ],
                "unstrat": pe["unstrat"],
                "strat": pe["strat"],
                "spread_unstrat": {k: v for k, v in pe["spread_unstrat"].items() if k != "hull_xy"},
                "spread_strat": {k: v for k, v in pe["spread_strat"].items() if k != "hull_xy"},
            })

        raw_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        # Compute query raw DISK kp spread on s1
        s1_q_meta = CAP["feat_meta"].get(s1_evs[0]["q_id"]) if s1_evs else None
        s1_q_kp_spread = _spread_stats(s1_q_meta["kp"], s1_q_meta["shape"][1], s1_q_meta["shape"][0]) if s1_q_meta else {}

        trace_json_entry = {
            "frame_id": fid,
            "group": spec["group"],
            "alt_m": round(float(meta["alt"]), 1),
            "pitch_deg": round(float(meta.get("pitch", 0.0)), 2),
            "roll_deg": round(float(meta.get("roll", 0.0)), 2),
            "yaw_deg": round(float(meta.get("yaw", 0.0)), 2),
            "status": status,
            "stage": stage_win,
            "cand_idx": cand_idx_win,
            "inliers": int(inl_win),
            "reproj_px": round(float(reproj_win), 3) if math.isfinite(reproj_win) else None,
            "final_err_m": round(final_err_m, 2) if final_err_m is not None else None,
            "s1_q_kp_spread": {k: v for k, v in s1_q_kp_spread.items() if k != "hull_xy"},
            "stage_rollup": stage_rollup,
            "s1_gt_cand": {
                k: v for k, v in (s1_gt_ev or {}).items()
                if k not in ("raw_p0", "raw_p1", "inl_p0", "inl_p1")
            },
            "pass1_events": CAP["pass1_events"],
            "pass2_steps": p2_steps_json,
            "cascade_trace_brief": [
                list(t) for t in CAP["cascade_trace"]
                if t[0] in ("verify", "rc_verify", "veto", "polish")
            ],
        }
        json_traces[fid] = trace_json_entry
        print(
            f"[trace] {fid[:10]} ({spec['group']}): stage={stage_win} err={final_err_m:.1f}m "
            f"inl={inl_win} rep={reproj_win:.2f} nu_calls={len(CAP['nu_events'])} p2_calls={len(p2_evs)}",
            flush=True,
        )

        # Save lightweight visual payload for plotting
        traced_rows.append({
            "spec": spec,
            "meta": meta,
            "raw_img": raw_img,
            "summary": trace_json_entry,
            "s1_q_meta": s1_q_meta,
            "s1_gt_ev": s1_gt_ev,
            "s1_gt_q_meta": CAP["feat_meta"].get(s1_gt_ev["q_id"]) if s1_gt_ev else None,
            "s1_gt_s_meta": CAP["feat_meta"].get(s1_gt_ev["s_id"]) if s1_gt_ev else None,
            "win_nu_ev": win_nu_ev,
            "win_nu_q_meta": CAP["feat_meta"].get(win_nu_ev["q_id"]) if win_nu_ev else None,
            "win_nu_s_meta": CAP["feat_meta"].get(win_nu_ev["s_id"]) if win_nu_ev else None,
            "p2_verify": p2_verify,
            "p2_final": p2_final,
            "p2_evs": p2_evs,
            "gt_lat": gt_lat,
            "gt_lon": gt_lon,
            "fp_lat": fp_lat,
            "fp_lon": fp_lon,
            "est_lat": est_lat,
            "est_lon": est_lon,
        })

    # Helper to draw side-by-side match panel on one axis
    def _draw_matches_ax(ax, img0, img1, raw_p0, raw_p1, inl_p0, inl_p1, title, xlabel, max_raw=140, max_inl=180):
        im0 = _clahe_u8(img0)
        im1 = _clahe_u8(img1)
        h0, w0 = im0.shape[:2]
        h1, w1 = im1.shape[:2]
        # Scale both to common height H_vis=320 for clean side-by-side display
        H_vis = 320
        sc0 = H_vis / max(1.0, float(h0))
        sc1 = H_vis / max(1.0, float(h1))
        W0 = max(16, int(round(w0 * sc0)))
        W1 = max(16, int(round(w1 * sc1)))
        im0_r = cv2.resize(im0, (W0, H_vis), interpolation=cv2.INTER_AREA if sc0 < 1 else cv2.INTER_LINEAR)
        im1_r = cv2.resize(im1, (W1, H_vis), interpolation=cv2.INTER_AREA if sc1 < 1 else cv2.INTER_LINEAR)
        gap = 8
        canvas = np.full((H_vis, W0 + gap + W1), 20, dtype=np.uint8)
        canvas[:, :W0] = im0_r
        canvas[:, W0 + gap:] = im1_r
        ax.imshow(canvas, cmap="gray")
        xoff = W0 + gap
        # Draw raw matches (subsampled) in translucent red/orange
        if raw_p0 is not None and len(raw_p0) > 0:
            step = max(1, len(raw_p0) // max_raw)
            rp0 = raw_p0[::step]
            rp1 = raw_p1[::step]
            for (x0, y0), (x1, y1) in zip(rp0, rp1):
                ax.plot([x0 * sc0, x1 * sc1 + xoff], [y0 * sc0, y1 * sc1], color="#ff4444", alpha=0.28, linewidth=0.6)
        # Draw inliers in bright lime
        if inl_p0 is not None and len(inl_p0) > 0:
            step = max(1, len(inl_p0) // max_inl)
            ip0 = inl_p0[::step]
            ip1 = inl_p1[::step]
            for (x0, y0), (x1, y1) in zip(ip0, ip1):
                ax.plot([x0 * sc0, x1 * sc1 + xoff], [y0 * sc0, y1 * sc1], color="#00ff66", alpha=0.55, linewidth=0.75)
            ax.scatter(inl_p0[:, 0] * sc0, inl_p0[:, 1] * sc0, s=4, c="#00ff66", alpha=0.8, linewidths=0)
            ax.scatter(inl_p1[:, 0] * sc1 + xoff, inl_p1[:, 1] * sc1, s=4, c="#00ff66", alpha=0.8, linewidths=0)
        ax.axvline(W0 + gap / 2.0, color="yellow", linewidth=1.0, alpha=0.7)
        ax.set_title(title, fontsize=9.0, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=8.0)
        ax.set_xticks([]); ax.set_yticks([])

    def _render_group_figure(rows_sub: List[Dict[str, Any]], suptitle: str, out_name: str) -> None:
        nrows = len(rows_sub)
        fig, axes = plt.subplots(nrows, 5, figsize=(27, 4.6 * nrows), dpi=135)
        if nrows == 1:
            axes = np.expand_dims(axes, axis=0)
        fig.suptitle(suptitle, fontsize=14.5, fontweight="bold", y=0.995)

        for ri, r in enumerate(rows_sub):
            s = r["summary"]
            fid = s["frame_id"]
            ax0, ax1, ax2, ax3, ax4 = axes[ri]

            # ---- COL 1: Step 1 — DISK Keypoints Detected on Query (1.0x raw) ----
            qm = r["s1_q_meta"]
            if qm is not None:
                q_vis = _clahe_u8(qm["img"])
                hq, wq = q_vis.shape
                ax0.imshow(q_vis, cmap="gray")
                kp = qm["kp"]
                sc = qm["sc"]
                if len(kp) > 0:
                    ax0.scatter(kp[:, 0], kp[:, 1], c=sc, cmap="autumn", s=5, alpha=0.75, linewidths=0)
                for g_i in (1, 2, 3):
                    ax0.axvline(wq * g_i / 4.0, color="cyan", alpha=0.35, linewidth=0.7, linestyle="--")
                    ax0.axhline(hq * g_i / 4.0, color="cyan", alpha=0.35, linewidth=0.7, linestyle="--")
                sp_q = s["s1_q_kp_spread"]
                ax0.set_title(
                    f"1. DISK Keypoints (1.0x Query)\nn={len(kp)} | occ={sp_q.get('occ_4x4', 0)*100:.0f}% | hull={sp_q.get('hull_area_pct', 0):.0f}%",
                    fontsize=8.8, fontweight="bold",
                )
            else:
                ax0.imshow(_clahe_u8(r["raw_img"]), cmap="gray")
                ax0.set_title("1. Query (no S1 DISK)", fontsize=8.8, fontweight="bold")
            ax0.set_ylabel(
                f"{s['group']}\n{fid[:10]}\nalt={s['alt_m']:.0f}m\np={s['pitch_deg']:.1f}° r={s['roll_deg']:.1f}°\nstage={s['stage']}\nerr={s['final_err_m']}m",
                fontsize=8.5,
                fontweight="bold",
                color=("darkred" if (s["final_err_m"] or 0) > 100 else "darkgreen"),
            )
            ax0.set_xlabel(f"Final: inl={s['inliers']} | rep={s['reproj_px']}px | cand={s['cand_idx']}", fontsize=8.0)
            ax0.set_xticks([]); ax0.set_yticks([])

            # ---- COL 2: Step 2 — Stage 1 North-Up Matching on Closest-to-GT Candidate ----
            ev1 = r["s1_gt_ev"]
            if ev1 is not None and r["s1_gt_q_meta"] is not None and r["s1_gt_s_meta"] is not None:
                _draw_matches_ax(
                    ax1,
                    r["s1_gt_q_meta"]["img"], r["s1_gt_s_meta"]["img"],
                    ev1["raw_p0"], ev1["raw_p1"], ev1["inl_p0"], ev1["inl_p1"],
                    title=f"2. Stage-1 Match on GT Cand (dist={ev1['cand_dist_fp_m']:.0f}m)\nLG={ev1['n_raw_matches']} -> Homog Inl={ev1['n_inliers']} ({ev1['fail_str']})",
                    xlabel=f"q_kp={ev1['n_q_kp']} s_kp={ev1['n_s_kp']} | hom_err={ev1['err_m']}m",
                )
            else:
                ax1.text(0.5, 0.5, "No Stage-1 GT event", ha="center", va="center")
                ax1.set_xticks([]); ax1.set_yticks([])

            # ---- COL 3: Step 3 — Fallback Cascade Sequence & Trigger ----
            rollup_lines = []
            for tg, rv in s["stage_rollup"].items():
                rollup_lines.append(
                    f"{tg}: {rv['calls']}x, maxLG={rv['max_raw_matches']}, maxInl={rv['max_inliers']} ({rv['best_fail']})"
                )
            rollup_str = "\n".join(rollup_lines[:5])
            if s["stage"] == "stage2e_orient_rc":
                # Stage 2e bypassed north-up homography -> show gradient-orient Pass-2 init vs GT!
                p2_first_e = r["p2_verify"] or r["p2_final"]
                if p2_first_e is not None and p2_first_e["q_view0"] is not None and p2_first_e["I_r"] is not None:
                    _draw_matches_ax(
                        ax2,
                        p2_first_e["q_view0"], p2_first_e["I_r"],
                        None, None, None, None,
                        title=f"3. Fallback Waterfall -> Stage 2e (Orient Align)\nInit err={p2_first_e['init_err_m']}m (no north-up homography)",
                        xlabel="All S1/S2a/S2b/S2c/S2d failed -> B6 phase-corr init",
                    )
                else:
                    ax2.set_title("3. Stage 2e Orient Align", fontsize=8.8, fontweight="bold")
                ax2.text(
                    0.02, 0.97, rollup_str, transform=ax2.transAxes, va="top", ha="left",
                    fontsize=7.2, color="white",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.75),
                )
            elif r["win_nu_ev"] is not None and r["win_nu_q_meta"] is not None and r["win_nu_s_meta"] is not None:
                wev = r["win_nu_ev"]
                p1_last = s["pass1_events"][-1] if s["pass1_events"] else {}
                _draw_matches_ax(
                    ax2,
                    r["win_nu_q_meta"]["img"], r["win_nu_s_meta"]["img"],
                    wev["raw_p0"], wev["raw_p1"], wev["inl_p0"], wev["inl_p1"],
                    title=f"3. Winning Trigger: {wev['crop_tag']} ({wev['mode_k']} {wev['up']}x)\nLG={wev['n_raw_matches']} -> Homog Inl={wev['n_inliers']} ({wev['fail_str']})",
                    xlabel=f"hom_err={wev['err_m']}m -> Pass1-PnP err={p1_last.get('p1_err_m')}m (agl={p1_last.get('p1_agl_m')}m)",
                )
                ax2.text(
                    0.02, 0.97, rollup_str, transform=ax2.transAxes, va="top", ha="left",
                    fontsize=7.0, color="white",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.72),
                )
            else:
                ax2.text(0.5, 0.5, rollup_str or "Stage 1 direct", ha="center", va="center", fontsize=8)
                ax2.set_xticks([]); ax2.set_yticks([])

            # ---- COL 4: Step 4 — Pass-2 DEM Render-Compare Keypoint Matching (Query <-> DEM-Projected I_r) ----
            pf = r["p2_final"] or r["p2_verify"]
            if pf is not None and pf["I_r"] is not None and pf["q_view0"] is not None:
                # Aggregate raw matches from both views of the final Pass-2 step (in render pixel coords)
                all_p0 = np.vstack([mv["p0"] for mv in pf["match_views"] if len(mv["p0"]) > 0]) if pf["match_views"] else np.zeros((0, 2))
                all_p1 = np.vstack([mv["p1"] for mv in pf["match_views"] if len(mv["p1"]) > 0]) if pf["match_views"] else np.zeros((0, 2))
                # Identify which raw matches correspond to PnP inliers (uv_strat or uv_unstrat)
                uv_in_use = pf["uv_strat"] if len(pf["uv_strat"]) > 0 else pf["uv_unstrat"]
                inl_p0_r, inl_p1_r = np.zeros((0, 2)), np.zeros((0, 2))
                if len(all_p0) > 0 and len(uv_in_use) > 0:
                    # Convert all_p0 back to undistorted query uv to match against uv_in_use
                    sx, sy = pf["sx"], pf["sy"]
                    uv_all = np.column_stack([(all_p0[:, 0] + 0.5) / sx - 0.5, (all_p0[:, 1] + 0.5) / sy - 0.5])
                    # Fast nearest-neighbor match (< 0.15 px)
                    from scipy.spatial import cKDTree
                    tree = cKDTree(uv_in_use)
                    dists, _ = tree.query(uv_all, k=1)
                    mask_in = dists < 0.2
                    inl_p0_r = all_p0[mask_in]
                    inl_p1_r = all_p1[mask_in]
                q_up_vis = cv2.resize(pf["q_view0"], (pf["I_r"].shape[1], pf["I_r"].shape[0]))
                p_best = pf["strat"] or pf["unstrat"] or {}
                _draw_matches_ax(
                    ax3,
                    q_up_vis, pf["I_r"],
                    all_p0, all_p1, inl_p0_r, inl_p1_r,
                    title=f"4. Final Pass-2 DEM Match (up={pf['up']}x, views={'+'.join(pf['view_keys'])})\nLG={len(all_p0)} -> PnP Inl={p_best.get('n_inliers')} | rep={p_best.get('reproj_med_px')}px",
                    xlabel=f"agl={p_best.get('cam_agl_m')}m (exp {p_best.get('agl_exp_m')}m) | tilt={p_best.get('tilt_diff_deg')}° yaw={p_best.get('yaw_diff_deg')}°",
                )
            else:
                ax3.text(0.5, 0.5, "No Pass-2 render", ha="center", va="center")
                ax3.set_xticks([]); ax3.set_yticks([])

            # ---- COL 5: Step 5 — Final PnP Inlier Spatial Spread (4x4 Grid + Hull) & Pose Trajectory ----
            pv_use = r["p2_verify"] or r["p2_final"]
            if pv_use is not None and pv_use["q_view0"] is not None:
                ax4.imshow(_clahe_u8(pv_use["q_view0"]), cmap="gray")
                ws, hs = pv_use["w_s"], pv_use["h_s"]
                # Draw 4x4 grid + cell counts
                for g_i in (1, 2, 3):
                    ax4.axvline(ws * g_i / 4.0, color="cyan", alpha=0.45, linewidth=0.8, linestyle="--")
                    ax4.axhline(hs * g_i / 4.0, color="cyan", alpha=0.45, linewidth=0.8, linestyle="--")
                uv_ver = pv_use["uv_unstrat"] if len(pv_use["uv_unstrat"]) > 0 else pv_use["uv_strat"]
                sp_v = pv_use["spread_unstrat"] if len(pv_use["uv_unstrat"]) > 0 else pv_use["spread_strat"]
                if len(uv_ver) > 0:
                    ax4.scatter(uv_ver[:, 0], uv_ver[:, 1], s=7, c="#00ff88", alpha=0.75, linewidths=0, label="PnP inliers")
                    if sp_v.get("hull_xy"):
                        poly = MplPolygon(sp_v["hull_xy"], closed=True, facecolor="#00ff88", edgecolor="yellow", alpha=0.18, linewidth=1.6)
                        ax4.add_patch(poly)
                    ax4.plot(ws / 2.0, hs / 2.0, "+", color="white", markersize=11, markeredgewidth=2.0)
                    ax4.plot(ws / 2.0 + sp_v["centroid_dx_px"], hs / 2.0 + sp_v["centroid_dy_px"], "x", color="red", markersize=10, markeredgewidth=2.0)
                # Label cell counts
                cc = sp_v.get("cell_counts", [0] * 16)
                for ci_g in range(16):
                    rr_g, cc_g = divmod(ci_g, 4)
                    ax4.text(
                        (cc_g + 0.1) * ws / 4.0, (rr_g + 0.25) * hs / 4.0, str(cc[ci_g]),
                        color=("yellow" if cc[ci_g] > 0 else "#ff6666"), fontsize=7.5, fontweight="bold",
                        bbox=dict(boxstyle="square,pad=0.1", facecolor="black", alpha=0.55, edgecolor="none"),
                    )
                # Build step-by-step error trajectory string
                traj_parts = []
                if s["pass1_events"]:
                    p1l = s["pass1_events"][-1]
                    traj_parts.append(f"H:{p1l['homog_err_m']}m->P1:{p1l['p1_err_m']}m")
                for pe_i in r["p2_evs"]:
                    tag_p = f"V{pe_i['up']}" if pe_i["return_both"] else f"Pol{pe_i['up']}"
                    pr_e = (pe_i["strat"] or pe_i["unstrat"] or {})
                    ok_ch = "ok" if pr_e.get("used_pnp") else "X"
                    traj_parts.append(f"{tag_p}:{pr_e.get('err_m')}m({ok_ch})")
                traj_str = " -> ".join(traj_parts[-4:])
                ax4.set_title(
                    f"5. PnP Inlier Spread (Verify n={sp_v.get('n', 0)})\n4x4 occ={sp_v.get('occ_4x4', 0)*100:.0f}% | hull={sp_v.get('hull_area_pct', 0):.1f}% | c_shift={sp_v.get('centroid_shift_pct', 0):.1f}%",
                    fontsize=8.6, fontweight="bold",
                )
                ax4.set_xlabel(traj_str, fontsize=7.5, color=("darkred" if (s["final_err_m"] or 0) > 100 else "darkgreen"))
                ax4.set_xlim(0, ws); ax4.set_ylim(hs, 0)
            ax4.set_xticks([]); ax4.set_yticks([])

        plt.tight_layout(rect=[0, 0, 1, 0.968])
        dst = out_dir / out_name
        fig.savefig(dst, dpi=135)
        plt.close(fig)

    wrong_rows = [r for r in traced_rows if r["spec"]["panel"] == "wrong"]
    ref_rows = [r for r in traced_rows if r["spec"]["panel"] == "ref"]

    _render_group_figure(
        wrong_rows,
        "Pokhran 500 (Satara LightGlue v2): Full Step-by-Step Pipeline Trace on ALL 3 Wrong Answers (>100 m)",
        "pokhran_v2_wrong_step_by_step.png",
    )
    _render_group_figure(
        ref_rows,
        "Pokhran 500 (Satara LightGlue v2): Full Step-by-Step Pipeline Trace on 4 Reference Correct Frames (2009m S2c, 1973m S1, 1509m S1, 770m S1)",
        "pokhran_v2_refs_step_by_step.png",
    )
    (out_dir / "pokhran_v2_pipeline_trace.json").write_text(json.dumps(json_traces, indent=2), encoding="utf-8")
    vol.commit()
    return {"ok": True, "traces": json_traces}


@app.function(
    image=image,
    gpu="L4:1",
    cpu=4,
    memory=16384,
    timeout=900,
    volumes={"/vol": vol},
)
def verify_gcs_submission_modal(
    gcs_settings_py: str,
    gcs_query_mean_json: str,
    n_pokhran_sim: int = 30,
    n_dahisar_sim: int = 30,
) -> Dict[str, Any]:
    """End-to-end GPU verification of the EXACT frozen GCS submission (`gs://iit-4389/submission/frozen/solution.tar`):
      - Exact GCS code (`MINIMA`/`XoFTR` stripped, exact GCS `settings.py` + `caevl_query_mean.json`)
      - Exact GCS models layout (`caevl/caevl.pt`, `disklg/disk_satara.pt`, `disklg/lg_disk_satara_v2.pt`, `dem/Copernicus_DSM_COG_10_N17_00_E074_00_DEM.tif`)
      - ZERO `SD_OVERRIDES` (pure out-of-the-box defaults)
      - Check A: Localiser startup, SHA-256 verification, DEM bounds, T13/b7 defaults
      - Check B: Live `run serve` supervisor subprocess (`READY` -> stdin CSV row -> stdout `RESULT`)
      - Check C: Stratified Satara simulated drone eval (Pokhran-profile + Dahisar-profile) on clean 7-tile store.
    """
    import csv
    import hashlib
    import math
    import cv2
    import numpy as np
    import torch

    os.environ["HF_HOME"] = "/tmp/hf_cache"
    try:
        vol.reload()
    except RuntimeError:
        pass

    def _sha256(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    # 1. Stage EXACT GCS code copy (strip MINIMA/XoFTR, write exact GCS settings.py & caevl_query_mean.json)
    gcs_code = Path("/tmp/gcs_verify_code")
    if gcs_code.exists():
        shutil.rmtree(gcs_code)
    shutil.copytree(
        f"{_APP_ROOT}/submission/code",
        gcs_code,
        ignore=shutil.ignore_patterns("MINIMA", "XoFTR", "__pycache__", "*.pyc"),
    )
    (gcs_code / "sd" / "settings.py").write_text(gcs_settings_py, encoding="utf-8")
    (gcs_code / "sd" / "caevl_query_mean.json").write_text(gcs_query_mean_json, encoding="utf-8")
    os.chmod(gcs_code / "run", 0o755)
    os.chmod(gcs_code / "preprocess", 0o755)

    # 2. Stage EXACT GCS models/ directory layout
    models_dir = Path("/tmp/gcs_verify_models")
    if models_dir.exists():
        shutil.rmtree(models_dir)
    (models_dir / "caevl").mkdir(parents=True)
    (models_dir / "disklg").mkdir(parents=True)
    (models_dir / "dem").mkdir(parents=True)
    shutil.copy2("/vol/models/satara_ft/caevl.pt", models_dir / "caevl" / "caevl.pt")
    shutil.copy2("/vol/models/satara_ft/disk.pt", models_dir / "disklg" / "disk_satara.pt")
    shutil.copy2("/vol/runs/satara_lg_v2/lightglue/exports/lg_disk.pt", models_dir / "disklg" / "lg_disk_satara_v2.pt")
    shutil.copy2("/vol/dem/Copernicus_DSM_COG_10_N17_00_E074_00_DEM.tif", models_dir / "dem" / "Copernicus_DSM_COG_10_N17_00_E074_00_DEM.tif")

    model_hashes = {
        "caevl.pt": _sha256(models_dir / "caevl" / "caevl.pt"),
        "disk_satara.pt": _sha256(models_dir / "disklg" / "disk_satara.pt"),
        "lg_disk_satara_v2.pt": _sha256(models_dir / "disklg" / "lg_disk_satara_v2.pt"),
        "Copernicus_DSM_COG_10_N17_00_E074_00_DEM.tif": _sha256(models_dir / "dem" / "Copernicus_DSM_COG_10_N17_00_E074_00_DEM.tif"),
    }

    # 3. Stage clean 7-tile Satara maps (flat symlinks matching satara_store_7tile_ft index.json)
    store_dir = Path("/vol/work/satara_store_7tile_ft")
    idx_data = json.loads((store_dir / "index.json").read_text(encoding="utf-8"))
    maps_root = Path("/vol/maps_7tile")
    # Build map dir matching whatever relative paths index.json expects
    map_dir = Path("/tmp/gcs_verify_maps")
    if map_dir.exists():
        shutil.rmtree(map_dir)
    map_dir.mkdir(parents=True)
    all_tifs = {p.parent.name: p for p in sorted(maps_root.rglob("*.tif*")) if p.suffix.lower() in (".tif", ".tiff") and p.is_file()}
    for me in idx_data.get("maps", []):
        rel = me["file"]
        dst = map_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        matched = None
        for k_dir, p_tif in all_tifs.items():
            if k_dir in rel:
                matched = p_tif
                break
        assert matched is not None, f"Could not match {rel} in {list(all_tifs)}"
        dst.symlink_to(matched)

    # 4. Import EXACT GCS code with ZERO SD_OVERRIDES!
    os.environ.pop("SD_OVERRIDES", None)
    os.environ["SD_MODELS"] = str(models_dir)
    os.environ["SD_MAP"] = str(map_dir)
    os.environ["SD_PREPROCESS"] = str(store_dir)
    for mod_name in list(sys.modules):
        if mod_name == "sd" or mod_name.startswith("sd."):
            del sys.modules[mod_name]
    sys.path = [p for p in sys.path if "submission/code" not in p]
    sys.path.insert(0, str(gcs_code))

    from sd import geo, localise, settings, centring

    t13_cfg = settings.resolve_tier_config(settings.FINE_SCHEDULE)
    check_a = {
        "fine_schedule": settings.FINE_SCHEDULE,
        "b7_dem_patch_polish": bool(t13_cfg.get("b7_dem_patch_polish")),
        "b4_flyable_dem_agl": bool(t13_cfg.get("b4_flyable_dem_agl")),
        "b6_stage2e_orient_rc": bool(t13_cfg.get("b6_stage2e_orient_rc")),
        "disk_weights_cfg": settings.DISK_LG_WEIGHTS,
        "lg_ckpt_cfg": settings.T_TIER_CKPT[settings.FINE_SCHEDULE],
        "pnp_dem_cfg": settings.PNP_DEM,
        "caevl_query_mean_cfg": settings.CAEVL_QUERY_MEAN,
        "model_hashes": model_hashes,
        "sd_overrides_env": os.environ.get("SD_OVERRIDES"),
    }
    print("[gcs_verify] Check A settings:", json.dumps(check_a, indent=2), flush=True)

    # Instantiate Localiser directly using GCS code & ZERO overrides
    t_load0 = time.time()
    loc = localise.Localiser(str(store_dir), map_dir=str(map_dir), device="cuda")
    load_s = round(time.time() - t_load0, 2)
    dem_probe, dem_active, dem_reason = loc._t_dem_for(17.65, 74.45)
    lg_raw_meta = torch.load(models_dir / "disklg" / "lg_disk_satara_v2.pt", map_location="cpu", weights_only=False).get("meta", {})
    check_a.update({
        "localiser_load_s": load_s,
        "n_tiles": int(sum(len(v[0]) for v in loc.by_level.values())),
        "dem_active_at_satara": bool(dem_active),
        "dem_reason": dem_reason,
        "dem_sample_17_65_74_45_m": round(float(dem_probe.sample(17.65, 74.45)), 1),
        "thermal_mean_norm": round(float(np.linalg.norm(loc.thermal_mean)), 4),
        "lg_ckpt_step": int(lg_raw_meta.get("step", -1)),
        "lg_disk_weights_sha256": str(loc.matcher2.ckpt_meta.get("disk_weights_sha256", "")),
    })
    print("[gcs_verify] Check A values:", json.dumps({k: v for k, v in check_a.items() if k != "model_hashes"}), flush=True)
    assert check_a["fine_schedule"] == "t13", check_a
    assert check_a["b7_dem_patch_polish"] is False, check_a
    assert check_a["dem_active_at_satara"] is True, check_a
    assert check_a["lg_ckpt_step"] == 7000, check_a
    assert check_a["lg_disk_weights_sha256"] == model_hashes["disk_satara.pt"], check_a

    # 5. Check C: Stratified Satara Sim benchmark (Pokhran-profile + Dahisar-profile) using EXACT GCS Localiser!
    if _APP_ROOT not in sys.path:
        sys.path.insert(0, _APP_ROOT)
    from parameter_gen.scripts.eval_satara_sim_500 import generate_satara_sim_dataset

    def _score_err(err_m: float) -> float:
        if err_m <= 15.0:
            return 10.0
        if err_m <= 100.0:
            return 10.0 * (100.0 - err_m) / 85.0
        return -10.0

    sim_results: Dict[str, Any] = {}
    serve_test_frame = None
    for profile, prof_name, n_frames in (
        ("pokhran", "satara_sim_pokhran500", int(n_pokhran_sim)),
        ("dahisar", "satara_sim_dahisar500", int(n_dahisar_sim)),
    ):
        # Reuse existing cached 500 sim frames on /vol if present, else generate cleanly in /tmp
        vol_sim = Path(f"/vol/work/{prof_name}")
        sim_dir = vol_sim if (vol_sim / "metadata.csv").is_file() else Path(f"/tmp/gcs_verify_{prof_name}")
        img_d, _, csv_p = generate_satara_sim_dataset(
            profile_name=prof_name,
            store_dir=store_dir,
            map_dir=map_dir,
            submission_dir=Path(f"{_APP_ROOT}/submission"),
            repo_root=Path(_APP_ROOT),
            sim_dir=sim_dir,
            seed=202601 if profile == "pokhran" else 202602,
        )
        with csv_p.open("r", encoding="utf-8") as f:
            all_rows = list(csv.DictReader(f))
        step = max(1, len(all_rows) // max(1, n_frames))
        rows = all_rows[::step][:n_frames]
        csv_cols_hdr = list(all_rows[0].keys()) if all_rows else []
        pts_list, errs_ok = [], []
        n_match = n_wrong = n_nm = n_dem_ok = n_b7 = 0
        wall_times = []
        for r in rows:
            img_p = str(img_d / r["filename"])
            if serve_test_frame is None and float(r["alt"]) >= 300.0:
                serve_test_frame = (img_d, csv_cols_hdr, r)
            t0 = time.perf_counter()
            st, la, lo, conf, info = loc.localise(img_p, r)
            wall_times.append(time.perf_counter() - t0)
            t_inf = info.get("t", {})
            if t_inf.get("dem_active"):
                n_dem_ok += 1
            if (t_inf.get("b7") or {}).get("b7_applied"):
                n_b7 += 1
            if st == "match":
                err_m = float(geo.haversine_m(la, lo, float(r["lat_gtruth"]), float(r["lon_gtruth"])))
                pts = _score_err(err_m)
                pts_list.append(pts)
                if err_m > 100.0:
                    n_wrong += 1
                else:
                    n_match += 1
                    errs_ok.append(err_m)
            else:
                pts_list.append(0.0)
                n_nm += 1
        sim_results[profile] = {
            "n": len(rows),
            "score_10": round(float(np.mean(pts_list)), 3) if pts_list else 0.0,
            "acc_pct": round(100.0 * n_match / max(1, len(rows)), 2),
            "wrong": n_wrong,
            "no_match": n_nm,
            "med_err_m": round(float(np.median(errs_ok)), 2) if errs_ok else None,
            "dem_active_count": n_dem_ok,
            "b7_applied_count": n_b7,
            "mean_wall_s": round(float(np.mean(wall_times)), 3) if wall_times else 0.0,
            "p95_wall_s": round(float(np.percentile(wall_times, 95)), 3) if wall_times else 0.0,
        }
        print(f"[gcs_verify] Check C ({profile} n={len(rows)}):", json.dumps(sim_results[profile]), flush=True)

    # Free GPU memory before launching `run serve` subprocess
    del loc
    torch.cuda.empty_cache()

    # 6. Check B: Live `gcs_code/run serve` supervisor subprocess test (exact kit harness protocol!)
    assert serve_test_frame is not None
    s_dir, csv_cols, s_row = serve_test_frame
    env_sub = dict(os.environ)
    env_sub.pop("SD_OVERRIDES", None)
    env_sub["SD_MODELS"] = str(models_dir)
    env_sub["SD_MAP"] = str(map_dir)
    env_sub["SD_PREPROCESS"] = str(store_dir)
    env_sub["SD_IMAGES"] = str(s_dir)
    env_sub["PYTHONPATH"] = str(gcs_code)
    proc = subprocess.Popen(
        [sys.executable, str(gcs_code / "run"), "serve"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env_sub,
    )
    ready_line = proc.stdout.readline().strip()
    # Strip ground truth columns just like live evaluation harness
    serve_cols = [c for c in csv_cols if c not in ("lat_gtruth", "lon_gtruth")]
    header_line = ",".join(serve_cols)
    row_line = ",".join(str(s_row.get(c, "")) for c in serve_cols)
    proc.stdin.write(header_line + "\n")
    proc.stdin.write(row_line + "\n")
    proc.stdin.flush()
    res_line = proc.stdout.readline().strip()
    proc.stdin.close()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
    stderr_tail = proc.stderr.read()[-1500:]
    # Compute error of RESULT line vs GT
    serve_err_m = None
    parts = res_line.split(",")
    if len(parts) >= 5 and parts[0] == "RESULT" and parts[2] == "match":
        try:
            serve_err_m = round(float(geo.haversine_m(float(parts[3]), float(parts[4]), float(s_row["lat_gtruth"]), float(s_row["lon_gtruth"]))), 2)
        except Exception:
            pass
    check_b = {
        "ready_line": ready_line,
        "query_filename": s_row["filename"],
        "query_alt_m": s_row["alt"],
        "result_line": res_line,
        "serve_err_m": serve_err_m,
        "returncode": proc.returncode,
        "stderr_tail": stderr_tail,
    }
    print("[gcs_verify] Check B (`run serve`):", json.dumps({k: v for k, v in check_b.items() if k != "stderr_tail"}), flush=True)

    return {
        "ok": True,
        "check_a": check_a,
        "check_b_run_serve": check_b,
        "check_c_satara_sim": sim_results,
    }


@app.function(
    image=image,
    gpu="L40S:1",
    cpu=8,
    memory=24576,
    timeout=3600,
    volumes={"/vol": vol},
)
def compare_gcs_vs_ours_500_modal(
    profile_name: str,
    gcs_settings_py: str,
    gcs_query_mean_json: str,
    our_query_mean_json: str,
) -> Dict[str, Any]:
    """Apples-to-apples 500-frame A/B on the exact same L40S GPU and exact same 500 Satara simulated frames:
      - Arm 1 (`gcs_frozen`): exact GCS `solution.tar` code (`MINIMA`/`XoFTR` stripped, GCS `settings.py` + `caevl_query_mean.json`),
        exact GCS `models/` layout, ZERO `SD_OVERRIDES`.
      - Arm 2 (`our_setup`): local `submission/code/`, our staged Satara v2 models + `satara_query_mean_syn.json` + `qmean_syn_t13`.
    Returns full 500-frame metrics + exact frame-by-frame parity diff."""
    import csv
    import math
    import numpy as np
    import torch

    os.environ["HF_HOME"] = "/tmp/hf_cache"
    try:
        vol.reload()
    except RuntimeError:
        pass

    store_dir = Path("/vol/work/satara_store_7tile_ft")
    idx_data = json.loads((store_dir / "index.json").read_text(encoding="utf-8"))
    maps_root = Path("/vol/maps_7tile")
    map_dir = Path(f"/tmp/gcs_ab_maps_{profile_name}")
    if map_dir.exists():
        shutil.rmtree(map_dir)
    map_dir.mkdir(parents=True)
    all_tifs = {p.parent.name: p for p in sorted(maps_root.rglob("*.tif*")) if p.suffix.lower() in (".tif", ".tiff") and p.is_file()}
    for me in idx_data.get("maps", []):
        rel = me["file"]
        dst = map_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        matched = next((p_tif for k_dir, p_tif in all_tifs.items() if k_dir in rel), None)
        assert matched is not None, f"Could not match {rel}"
        dst.symlink_to(matched)

    # 1. Generate or reuse the EXACT 500 simulated frames (cached on /vol/work/<profile_name>)
    if _APP_ROOT not in sys.path:
        sys.path.insert(0, _APP_ROOT)
    from parameter_gen.scripts.eval_satara_sim_500 import generate_satara_sim_dataset

    sim_dir = Path(f"/tmp/gcs_ab_sim_{profile_name}")
    seed = 42
    img_dir, _, csv_path = generate_satara_sim_dataset(
        profile_name=profile_name,
        store_dir=store_dir,
        map_dir=map_dir,
        submission_dir=Path(f"{_APP_ROOT}/submission"),
        repo_root=Path(_APP_ROOT),
        sim_dir=sim_dir,
        seed=seed,
    )
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 500, f"Expected 500 rows, got {len(rows)}"

    def _score_err(err_m: float) -> float:
        if err_m <= 15.0:
            return 10.0
        if err_m <= 100.0:
            return 10.0 * (100.0 - err_m) / 85.0
        return -10.0

    def _band_of(alt_m: float) -> str:
        if alt_m < 200.0:
            return "<200m"
        if alt_m < 500.0:
            return "200-500m"
        if alt_m < 1000.0:
            return "500-1000m"
        return ">=1000m"

    def _run_arm(arm_name: str, code_dir: Path, models_dir: Path, sd_overrides_dict: Optional[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        if sd_overrides_dict is None:
            os.environ.pop("SD_OVERRIDES", None)
        else:
            ovr_p = Path(f"/tmp/ovr_{profile_name}_{arm_name}.json")
            ovr_p.write_text(json.dumps(sd_overrides_dict), encoding="utf-8")
            os.environ["SD_OVERRIDES"] = str(ovr_p)
        os.environ["SD_MODELS"] = str(models_dir)
        os.environ["SD_MAP"] = str(map_dir)
        os.environ["SD_PREPROCESS"] = str(store_dir)

        for mod_name in list(sys.modules):
            if mod_name == "sd" or mod_name.startswith("sd."):
                del sys.modules[mod_name]
        sys.path = [p for p in sys.path if "submission/code" not in p and "gcs_ab_code" not in p]
        sys.path.insert(0, str(code_dir))

        from sd import geo, localise, settings
        loc = localise.Localiser(str(store_dir), map_dir=str(map_dir), device="cuda")

        recs: List[Dict[str, Any]] = []
        t_start = time.time()
        for fi, r in enumerate(rows):
            img_p = str(img_dir / r["filename"])
            t0 = time.perf_counter()
            st, la, lo, conf, info = loc.localise(img_p, r)
            dt = time.perf_counter() - t0
            alt_m = float(r["alt"])
            t_inf = info.get("t", {})
            err_m = None
            pts = 0.0
            if st == "match":
                err_m = float(geo.haversine_m(la, lo, float(r["lat_gtruth"]), float(r["lon_gtruth"])))
                pts = _score_err(err_m)
            recs.append({
                "idx": fi,
                "frame_id": r["filename"],
                "alt_m": round(alt_m, 1),
                "band": _band_of(alt_m),
                "status": st,
                "stage": t_inf.get("stage", ""),
                "inliers": int(t_inf.get("inliers") or 0),
                "reproj_px": round(float(t_inf["reproj_px"]), 3) if (t_inf.get("reproj_px") is not None and math.isfinite(float(t_inf["reproj_px"]))) else None,
                "est_lat": round(float(la), 7) if st == "match" else None,
                "est_lon": round(float(lo), 7) if st == "match" else None,
                "err_m": round(err_m, 3) if err_m is not None else None,
                "points": round(pts, 4),
                "dem_active": bool(t_inf.get("dem_active", False)),
                "b7_applied": bool((t_inf.get("b7") or {}).get("b7_applied", False)),
                "wall_s": round(dt, 3),
            })
            if (fi + 1) % 100 == 0 or fi + 1 == len(rows):
                sc_so_far = float(np.mean([x["points"] for x in recs]))
                w_so_far = sum(1 for x in recs if x["err_m"] is not None and x["err_m"] > 100.0)
                nm_so_far = sum(1 for x in recs if x["status"] != "match")
                print(
                    f"[{profile_name}:{arm_name}] {fi+1}/500 | score={sc_so_far:.3f}/10 | W={w_so_far} | NM={nm_so_far} | elapsed={time.time()-t_start:.1f}s",
                    flush=True,
                )

        del loc
        torch.cuda.empty_cache()

        pts_all = [x["points"] for x in recs]
        ok_errs = [x["err_m"] for x in recs if x["err_m"] is not None and x["err_m"] <= 100.0]
        n_w = sum(1 for x in recs if x["err_m"] is not None and x["err_m"] > 100.0)
        n_nm = sum(1 for x in recs if x["status"] != "match")
        n_ok = len(recs) - n_w - n_nm
        bands = {}
        for bname in ("<200m", "200-500m", "500-1000m", ">=1000m"):
            sub = [x for x in recs if x["band"] == bname]
            if not sub:
                continue
            be = [x["err_m"] for x in sub if x["err_m"] is not None and x["err_m"] <= 100.0]
            bands[bname] = {
                "n": len(sub),
                "score_10": round(float(np.mean([x["points"] for x in sub])), 3),
                "acc_pct": round(100.0 * sum(1 for x in sub if x["err_m"] is not None and x["err_m"] <= 100.0) / len(sub), 2),
                "wrong": sum(1 for x in sub if x["err_m"] is not None and x["err_m"] > 100.0),
                "no_match": sum(1 for x in sub if x["status"] != "match"),
                "med_err_m": round(float(np.median(be)), 2) if be else None,
            }
        summary = {
            "arm": arm_name,
            "profile": profile_name,
            "n": len(recs),
            "score_10": round(float(np.mean(pts_all)), 3),
            "acc_pct": round(100.0 * n_ok / len(recs), 2),
            "wrong": n_w,
            "no_match": n_nm,
            "le15m": sum(1 for x in recs if x["err_m"] is not None and x["err_m"] <= 15.0),
            "med_err_m": round(float(np.median(ok_errs)), 2) if ok_errs else None,
            "dem_active_count": sum(1 for x in recs if x["dem_active"]),
            "b7_applied_count": sum(1 for x in recs if x["b7_applied"]),
            "mean_wall_s": round(float(np.mean([x["wall_s"] for x in recs])), 3),
            "total_wall_s": round(time.time() - t_start, 1),
            "bands": bands,
        }
        return summary, recs

    # 2. Stage Arm 1: EXACT GCS frozen submission code + models + ZERO SD_OVERRIDES
    gcs_code = Path(f"/tmp/gcs_ab_code_gcs_{profile_name}")
    if gcs_code.exists():
        shutil.rmtree(gcs_code)
    shutil.copytree(
        f"{_APP_ROOT}/submission/code",
        gcs_code,
        ignore=shutil.ignore_patterns("MINIMA", "XoFTR", "__pycache__", "*.pyc"),
    )
    (gcs_code / "sd" / "settings.py").write_text(gcs_settings_py, encoding="utf-8")
    (gcs_code / "sd" / "caevl_query_mean.json").write_text(gcs_query_mean_json, encoding="utf-8")

    gcs_models = Path(f"/tmp/gcs_ab_models_gcs_{profile_name}")
    if gcs_models.exists():
        shutil.rmtree(gcs_models)
    (gcs_models / "caevl").mkdir(parents=True)
    (gcs_models / "disklg").mkdir(parents=True)
    (gcs_models / "dem").mkdir(parents=True)
    shutil.copy2("/vol/models/satara_ft/caevl.pt", gcs_models / "caevl" / "caevl.pt")
    shutil.copy2("/vol/models/satara_ft/disk.pt", gcs_models / "disklg" / "disk_satara.pt")
    shutil.copy2("/vol/runs/satara_lg_v2/lightglue/exports/lg_disk.pt", gcs_models / "disklg" / "lg_disk_satara_v2.pt")
    shutil.copy2("/vol/dem/Copernicus_DSM_COG_10_N17_00_E074_00_DEM.tif", gcs_models / "dem" / "Copernicus_DSM_COG_10_N17_00_E074_00_DEM.tif")

    # 3. Stage Arm 2: OUR local setup (untouched submission/code + staged models + qmean_syn_t13)
    our_code = Path(f"/tmp/gcs_ab_code_ours_{profile_name}")
    if our_code.exists():
        shutil.rmtree(our_code)
    shutil.copytree(
        f"{_APP_ROOT}/submission/code",
        our_code,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (our_code / "sd" / "caevl_query_mean.json").write_text(our_query_mean_json, encoding="utf-8")

    our_models = Path(f"/tmp/gcs_ab_models_ours_{profile_name}")
    if our_models.exists():
        shutil.rmtree(our_models)
    (our_models / "caevl").mkdir(parents=True)
    (our_models / "disklg").mkdir(parents=True)
    (our_models / "dem").mkdir(parents=True)
    shutil.copy2("/vol/models/satara_ft/caevl.pt", our_models / "caevl" / "caevl.pt")
    shutil.copy2("/vol/models/satara_ft/disk.pt", our_models / "disklg" / "epipolar-save.pth")
    shutil.copy2("/vol/runs/satara_lg_v2/lightglue/exports/lg_disk.pt", our_models / "disklg" / "lg_disk_epipolar_v1_p100.pt")
    shutil.copy2("/vol/dem/Copernicus_DSM_COG_10_N17_00_E074_00_DEM.tif", our_models / "dem" / "Copernicus_DSM_COG_10_N17_00_E074_00_DEM.tif")

    sum_gcs, recs_gcs = _run_arm("gcs_frozen", gcs_code, gcs_models, None)
    sum_our, recs_our = _run_arm("our_setup", our_code, our_models, {"FINE_SCHEDULE": "t13"})

    # 4. Exact frame-by-frame diff
    from sd import geo
    diffs = []
    n_status_diff = n_stage_diff = n_err_diff_gt_0p05 = 0
    max_pos_diff_m = 0.0
    for rg, ro in zip(recs_gcs, recs_our):
        st_d = rg["status"] != ro["status"]
        sg_d = rg["stage"] != ro["stage"]
        pos_d = 0.0
        if rg["est_lat"] is not None and ro["est_lat"] is not None:
            pos_d = float(geo.haversine_m(rg["est_lat"], rg["est_lon"], ro["est_lat"], ro["est_lon"]))
            max_pos_diff_m = max(max_pos_diff_m, pos_d)
        err_d = abs((rg["err_m"] or 0.0) - (ro["err_m"] or 0.0)) if (rg["err_m"] is not None and ro["err_m"] is not None) else (999.0 if st_d else 0.0)
        if st_d:
            n_status_diff += 1
        if sg_d:
            n_stage_diff += 1
        if err_d > 0.05:
            n_err_diff_gt_0p05 += 1
        if st_d or sg_d or pos_d > 0.1:
            diffs.append({
                "idx": rg["idx"], "frame_id": rg["frame_id"], "alt_m": rg["alt_m"],
                "gcs": {"status": rg["status"], "stage": rg["stage"], "err_m": rg["err_m"], "inl": rg["inliers"]},
                "ours": {"status": ro["status"], "stage": ro["stage"], "err_m": ro["err_m"], "inl": ro["inliers"]},
                "pos_diff_m": round(pos_d, 3),
            })

    parity = {
        "n_frames": len(rows),
        "n_status_diff": n_status_diff,
        "n_stage_diff": n_stage_diff,
        "n_err_diff_gt_0p05m": n_err_diff_gt_0p05,
        "max_pos_diff_m": round(max_pos_diff_m, 4),
        "score_delta_gcs_minus_ours": round(sum_gcs["score_10"] - sum_our["score_10"], 4),
        "sample_diffs": diffs[:20],
    }

    out_dir = Path("/vol/runs/satara_lg_v2/eval/gcs_ab_500")
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {"profile": profile_name, "gcs_frozen": sum_gcs, "our_setup": sum_our, "parity": parity}
    (out_dir / f"ab_{profile_name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (out_dir / f"frames_{profile_name}_gcs_frozen.jsonl").open("w", encoding="utf-8") as f:
        for x in recs_gcs:
            f.write(json.dumps(x) + "\n")
    with (out_dir / f"frames_{profile_name}_our_setup.jsonl").open("w", encoding="utf-8") as f:
        for x in recs_our:
            f.write(json.dumps(x) + "\n")
    vol.commit()
    print(f"[{profile_name}] PARITY:", json.dumps(parity), flush=True)
    return result


@app.function(
    image=image,
    gpu="L40S:1",
    cpu=8,
    memory=24576,
    timeout=3600,
    volumes={"/vol": vol},
)
def diagnose_pokhran_gcs_diff_modal(
    tag: str,
    gcs_settings_py: str,
    query_mean_json: str,
    disable_pokhran_dem: bool = False,
) -> Dict[str, Any]:
    """Run Pokhran 500 with EXACT GCS frozen code + weights on L40S to isolate:
      - Arm A (`pokhran_qmean`): GPU FP16 diff (L40S vs A6000 9.086/10 W=3)
      - Arm B (`satara_qmean`): Running GCS frozen Satara caevl_query_mean.json directly on Pokhran 500
      - Arm C (`satara_qmean_nodem`): Also missing Pokhran DEM (FlatDem fallback).
    """
    import csv
    import math
    import numpy as np

    os.environ["HF_HOME"] = "/tmp/hf_cache"
    try:
        vol.reload()
    except RuntimeError:
        pass

    site_root = Path("/vol/real_drone_eval/pokhran")
    maps_dir = site_root / "maps"
    frames_root = site_root / "frames_raw"
    store_src = site_root / "store_satara_caevl"

    meta_p = sorted(frames_root.rglob("metadata.csv"))[0]
    img_dir = meta_p.parent
    with meta_p.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    flat_maps = Path(f"/tmp/pok_diag_maps_{tag}")
    if flat_maps.exists():
        shutil.rmtree(flat_maps)
    flat_maps.mkdir(parents=True)
    for tif in sorted(maps_dir.rglob("*.tif*")):
        if tif.suffix.lower() in (".tif", ".tiff") and tif.is_file():
            (flat_maps / f"{tif.parent.name}_{tif.name}").symlink_to(tif)

    # Mirror store_dir into /tmp so we control query_mean & DEM cleanly without mutating /vol
    store_dir = Path(f"/tmp/pok_diag_store_{tag}")
    if store_dir.exists():
        shutil.rmtree(store_dir)
    store_dir.mkdir(parents=True)
    for item in store_src.iterdir():
        if item.name in ("query_mean.json", "index.json", "models", "dem"):
            continue
        (store_dir / item.name).symlink_to(item)
    idx_obj = json.loads((store_src / "index.json").read_text(encoding="utf-8"))
    if disable_pokhran_dem:
        idx_obj["dem"] = []
    else:
        if (store_src / "dem").exists():
            (store_dir / "dem").symlink_to(store_src / "dem")
    (store_dir / "index.json").write_text(json.dumps(idx_obj, indent=1), encoding="utf-8")

    # Stage EXACT GCS code & models
    gcs_code = Path(f"/tmp/pok_diag_code_{tag}")
    if gcs_code.exists():
        shutil.rmtree(gcs_code)
    shutil.copytree(
        f"{_APP_ROOT}/submission/code",
        gcs_code,
        ignore=shutil.ignore_patterns("MINIMA", "XoFTR", "__pycache__", "*.pyc"),
    )
    (gcs_code / "sd" / "settings.py").write_text(gcs_settings_py, encoding="utf-8")
    (gcs_code / "sd" / "caevl_query_mean.json").write_text(query_mean_json, encoding="utf-8")

    gcs_models = Path(f"/tmp/pok_diag_models_{tag}")
    if gcs_models.exists():
        shutil.rmtree(gcs_models)
    (gcs_models / "caevl").mkdir(parents=True)
    (gcs_models / "disklg").mkdir(parents=True)
    (gcs_models / "dem").mkdir(parents=True)
    shutil.copy2("/vol/models/satara_ft/caevl.pt", gcs_models / "caevl" / "caevl.pt")
    shutil.copy2("/vol/models/satara_ft/disk.pt", gcs_models / "disklg" / "disk_satara.pt")
    shutil.copy2("/vol/runs/satara_lg_v2/lightglue/exports/lg_disk.pt", gcs_models / "disklg" / "lg_disk_satara_v2.pt")
    shutil.copy2("/vol/dem/Copernicus_DSM_COG_10_N17_00_E074_00_DEM.tif", gcs_models / "dem" / "Copernicus_DSM_COG_10_N17_00_E074_00_DEM.tif")

    os.environ.pop("SD_OVERRIDES", None)
    os.environ["SD_MODELS"] = str(gcs_models)
    os.environ["SD_MAP"] = str(flat_maps)
    os.environ["SD_PREPROCESS"] = str(store_dir)
    for mod_name in list(sys.modules):
        if mod_name == "sd" or mod_name.startswith("sd."):
            del sys.modules[mod_name]
    sys.path = [p for p in sys.path if "submission/code" not in p]
    sys.path.insert(0, str(gcs_code))

    from sd import geo, localise
    loc = localise.Localiser(str(store_dir), map_dir=str(flat_maps), device="cuda")

    def _score(e: float) -> float:
        if e <= 15.0:
            return 10.0
        if e <= 100.0:
            return 10.0 * (100.0 - e) / 85.0
        return -10.0

    recs = []
    t_s = time.time()
    for fi, r in enumerate(rows):
        st, la, lo, conf, info = loc.localise(str(img_dir / r["filename"]), r)
        t_inf = info.get("t", {})
        em = float(geo.haversine_m(la, lo, float(r["lat_gtruth"]), float(r["lon_gtruth"]))) if st == "match" else None
        pts = _score(em) if em is not None else 0.0
        recs.append({
            "frame_id": r["filename"],
            "alt_m": round(float(r["alt"]), 1),
            "status": st,
            "stage": t_inf.get("stage", ""),
            "inliers": int(t_inf.get("inliers") or 0),
            "reproj_px": round(float(t_inf["reproj_px"]), 3) if (t_inf.get("reproj_px") is not None and math.isfinite(float(t_inf["reproj_px"]))) else None,
            "err_m": round(em, 2) if em is not None else None,
            "points": round(pts, 4),
            "dem_active": bool(t_inf.get("dem_active", False)),
        })
        if (fi + 1) % 100 == 0 or fi + 1 == len(rows):
            sc = float(np.mean([x["points"] for x in recs]))
            nw = sum(1 for x in recs if x["err_m"] is not None and x["err_m"] > 100.0)
            nnm = sum(1 for x in recs if x["status"] != "match")
            print(f"[pok_diag:{tag}] {fi+1}/{len(rows)} | score={sc:.3f}/10 | W={nw} | NM={nnm} | elapsed={time.time()-t_s:.1f}s", flush=True)

    wrongs = [x for x in recs if x["err_m"] is not None and x["err_m"] > 100.0]
    ok_errs = [x["err_m"] for x in recs if x["err_m"] is not None and x["err_m"] <= 100.0]
    nnm = sum(1 for x in recs if x["status"] != "match")
    out = {
        "tag": tag,
        "n": len(recs),
        "score_10": round(float(np.mean([x["points"] for x in recs])), 3),
        "acc_pct": round(100.0 * (len(recs) - len(wrongs) - nnm) / len(recs), 2),
        "wrong": len(wrongs),
        "no_match": nnm,
        "med_err_m": round(float(np.median(ok_errs)), 2) if ok_errs else None,
        "dem_active_count": sum(1 for x in recs if x["dem_active"]),
        "wrong_frames": wrongs,
        "elapsed_s": round(time.time() - t_s, 1),
    }
    out_dir = Path("/vol/runs/satara_lg_v2/eval/pokhran_gcs_diag")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"diag_{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    with (out_dir / f"frames_{tag}.jsonl").open("w", encoding="utf-8") as f:
        for x in recs:
            f.write(json.dumps(x) + "\n")
    vol.commit()
    print(f"[pok_diag:{tag}] FINAL:", json.dumps({k: v for k, v in out.items() if k != "wrong_frames"}), flush=True)
    return out


@app.local_entrypoint()
def main(target: str = "smoke", args: str = "") -> None:
    parsed_args = shlex.split(args)
    if target == "smoke":
        smoke_check.remote()
        return

    if target == "verify10k":
        res = verify_10k_scale.remote()
        print(json.dumps(res, indent=2))
        if not res.get("overall_ok"):
            raise SystemExit(1)
        return

    if target == "download":
        if not parsed_args:
            raise SystemExit("Pass --args '<gdrive_folder_id>' for download target.")
        res = download_gdrive_folder.remote(parsed_args[0])
        print(json.dumps(res, indent=2))
        return

    if target in _STAGE_FNS:
        clean_args, cfg_text = extract_local_config(strip_flag(parsed_args, "--modal"))
        rc = int(_STAGE_FNS[target].remote(clean_args, config_text=cfg_text))
        if rc != 0:
            raise SystemExit(rc)
        return

    if target in ("pipeline", "unified"):
        from fine_tuning.run_finetune import build_argparser

        ns = build_argparser().parse_args(strip_flag(parsed_args, "--modal"))
        if not ns.work_dir or not ns.run_dir:
            raise SystemExit("--work-dir and --run-dir are required for pipeline target.")
        rc = run_pipeline_on_modal(
            models=ns.models,
            map_dir=ns.map_dir,
            dem_dir=ns.dem_dir,
            work_dir=ns.work_dir,
            run_dir=ns.run_dir,
            config_path=ns.config,
            preset=ns.preset,
            disk_weights=ns.disk_weights,
            parallel=bool(ns.parallel),
            skip_prepare=bool(ns.skip_prepare),
            force_prepare=bool(ns.force_prepare),
            resume=bool(ns.resume),
            takeover_stale=bool(ns.takeover_stale),
            drive_remote=ns.drive_remote,
            no_drive=bool(ns.no_drive) or (ns.drive_remote is None),
            node_id=ns.node_id,
            in_modal_context=True,
        )
        if rc != 0:
            raise SystemExit(rc)
        return

    raise SystemExit(
        f"Unknown target {target!r}; expected one of: smoke, verify10k, download, pipeline, coarse, disk, lightglue, dinov3"
    )


if __name__ == "__main__":
    assert strip_flag(["--modal", "--epochs", "2"], "--modal") == ["--epochs", "2"]
    assert _rewrite_config_arg(["--config", "a.toml", "--x", "1"], "/tmp/c.toml") == [
        "--config", "/tmp/c.toml", "--x", "1"
    ]
    assert _rewrite_config_arg(["--config=a.toml"], "/tmp/c.toml") == ["--config=/tmp/c.toml"]
    lg_argv = _build_model_argv(
        "lightglue",
        work_dir="/vol/work",
        run_dir="/vol/runs/v1",
        all_selected_models=("disk", "lightglue"),
        config_path=None,
        preset="auto",
        disk_weights=None,
        resume=False,
        takeover_stale=False,
        drive_remote=None,
        no_drive=True,
        node_id="m1",
    )
    assert "--disk-weights" in lg_argv and "/vol/runs/v1/disk/exports/disk.pt" in lg_argv, lg_argv
    assert "--no-drive" in lg_argv, lg_argv
    print("modal_app self-check OK")
