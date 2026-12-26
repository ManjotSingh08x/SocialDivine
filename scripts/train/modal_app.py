"""Optional Modal cloud runner for Thermal-GeoLoc data preparation and GPU training.

Persistent Modal volume (`MODAL_VOLUME`, default `thermal-geoloc-train`) is mounted at `/vol`:
  - `/vol/maps`   : satellite reference GeoTIFFs
  - `/vol/dem`    : Copernicus GLO-30 DEM GeoTIFFs
  - `/vol/models` : pretrained starting weights (`disklg/epipolar-save.pth`, etc.)
  - `/vol/work`   : prepared pyramids, DEM mmaps, anchors, and shard caches
  - `/vol/runs`   : training checkpoints, logs, and exported weights

Examples:
    # Verify GPU container, imports, and mounted volume
    modal run scripts/train/modal_app.py --target smoke

    # Prepare data and train CAEVL + DISK + LightGlue on Modal
    modal run scripts/train/modal_app.py --target pipeline --args "\
        --map-dir /vol/maps --dem-dir /vol/dem --work-dir /vol/work/v1 \
        --run-dir /vol/runs/v1 --models all --config scripts/train/config.example.toml"

    # Run a single trainer directly via --modal
    python3 scripts/train/train_lightglue.py --modal \
        --work-dir /vol/work/v1 --run-dir /vol/runs/v1/lightglue
"""
from __future__ import annotations

import concurrent.futures
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import modal

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_APP_ROOT = "/app"

APP_NAME = os.environ.get("MODAL_APP_NAME", "thermal-geoloc-train")
GPU = os.environ.get("MODAL_GPU", "A100-80GB:1")
TRAIN_CPU = float(os.environ.get("MODAL_TRAIN_CPU", "16"))
TRAIN_MEM_MB: Tuple[int, int] = (
    int(os.environ.get("MODAL_TRAIN_MEM_MB", "32768")),
    int(os.environ.get("MODAL_TRAIN_MEM_BURST_MB", "65536")),
)
PREP_CPU = float(os.environ.get("MODAL_PREP_CPU", "16"))
PREP_MEM_MB = int(os.environ.get("MODAL_PREP_MEM_MB", "65536"))
TIMEOUT_S = int(os.environ.get("MODAL_TIMEOUT", str(24 * 3600)))
VOLUME_NAME = os.environ.get("MODAL_VOLUME", "thermal-geoloc-train")
COMMIT_INTERVAL_S = int(os.environ.get("MODAL_COMMIT_INTERVAL_S", "30"))
DETACH = os.environ.get("MODAL_DETACH", "0") == "1"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libglib2.0-0", "libexpat1")
    .pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "transformers>=4.50,<5",
        "huggingface-hub>=0.30,<1.0",
        "numpy>=1.26,<3",
        "scipy>=1.13",
        "opencv-python-headless>=4.10,<5",
        "pillow>=10,<13",
        "pyyaml>=6,<7",
        "rasterio>=1.3",
        "pyproj>=3.6",
        "kornia>=0.4",
        "einops>=0.8",
        "safetensors>=0.5",
    )
    .env(
        {
            "HF_HOME": "/vol/hf_cache",
            "TORCH_HOME": "/vol/torch_cache",
            "GEOLOC_MODELS": "/vol/models",
            "PYTHONPATH": f"{_APP_ROOT}:{_APP_ROOT}/src",
        }
    )
    .add_local_dir(
        _REPO_ROOT / "src",
        f"{_APP_ROOT}/src",
        ignore=["__pycache__", "*.pyc", "*.so"],
    )
    .add_local_dir(
        _REPO_ROOT / "scripts" / "train",
        f"{_APP_ROOT}/scripts/train",
        ignore=["__pycache__", "*.pyc", ".pytest_cache"],
    )
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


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
    """Read local `--config` file content so callers do not need to upload configs to `/vol` first."""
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


def _run_trainer_script(
    script_path: str,
    argv: Sequence[str],
    *,
    cwd: str = _APP_ROOT,
    config_text: Optional[str] = None,
    config_dest: str = "/tmp/modal_config.toml",
    multi_gpu: bool = True,
) -> int:
    import torch

    vol.reload()
    args = list(argv)
    if config_text is not None:
        Path(config_dest).write_text(config_text, encoding="utf-8")
        args = _rewrite_config_arg(args, config_dest)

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
        return int(proc.wait())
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
        for _, did in ex.map(_one, shard_files):
            if did:
                unpacked += 1
            else:
                skipped += 1
    res = {
        "work_dir": work_dir,
        "total_shards": len(shard_files),
        "unpacked": unpacked,
        "skipped": skipped,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    print(f"[modal:mmap] {res}", flush=True)
    return res


# ---- Modal Functions -----------------------------------------------------------------------------

@app.function(
    image=image,
    gpu=os.environ.get("MODAL_SMOKE_GPU", "L4"),
    timeout=600,
    volumes={"/vol": vol},
    secrets=_resolve_secrets(),
)
def smoke_check() -> Dict[str, Any]:
    import cv2
    import pyproj
    import rasterio
    import scipy
    import torch
    import transformers
    import scripts.train as train_pkg
    import thermal_geoloc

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
        "vol_entries": sorted(p.name for p in Path("/vol").iterdir()) if Path("/vol").is_dir() else [],
        "train_pkg": train_pkg.__file__,
        "thermal_geoloc": thermal_geoloc.__file__,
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
    from scripts.train.geo_config import build_frozen_manifest, load_toml_config
    from scripts.train.prepare_data import prepare_region_data, set_single_thread_env
    from scripts.train.settings import atomic_write_json

    vol.reload()
    eff_config = config_path
    if config_text is not None:
        eff_config = "/tmp/modal_prep_config.toml"
        Path(eff_config).write_text(config_text, encoding="utf-8")

    overrides: Dict[str, Any] = {
        "map_dir": map_dir,
        "work_dir": work_dir,
        "data_prep.copy_maps": False,
    }
    if dem_dir:
        overrides["dem_dir"] = dem_dir
    if preset:
        overrides["preset"] = preset

    cfg, geo_cfg = load_toml_config(eff_config, cli_overrides=overrides)
    set_single_thread_env(cfg.data_prep.gdal_cache_mb)

    stop_ev = threading.Event()
    _start_periodic_commit(stop_ev, interval_s=20)
    try:
        if run_dir:
            run_p = Path(run_dir)
            run_p.mkdir(parents=True, exist_ok=True)
            manifest = build_frozen_manifest(cfg, geo_cfg, toml_path=eff_config)
            atomic_write_json(run_p / "run_manifest.json", manifest)
            vol.commit()

        summary = prepare_region_data(
            map_dir=map_dir,
            work_dir=work_dir,
            cfg=cfg,
            geo_cfg=geo_cfg,
            dem_dir=dem_dir,
            force=force,
            log=lambda msg: print(f"[modal:prepare] {msg}", flush=True),
        )
        _unpack_shard_mmaps(work_dir, workers=min(16, max(4, int(PREP_CPU))))
        return dict(summary)
    finally:
        stop_ev.set()
        vol.commit()


@app.function(
    image=image,
    cpu=16,
    memory=16384,
    timeout=1800,
    volumes={"/vol": vol},
)
def build_shard_mmaps(work_dir: str = "/vol/work/v1") -> Dict[str, Any]:
    """Convert .npz shards into zero-CRC32 memory-mapped .npy directories on /vol."""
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
        f"{_APP_ROOT}/scripts/train/train_coarse.py",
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
        f"{_APP_ROOT}/scripts/train/train_disk.py",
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
        f"{_APP_ROOT}/scripts/train/train_lightglue.py",
        argv,
        config_text=config_text,
    )


_STAGE_FNS = {
    "coarse": train_coarse,
    "disk": train_disk,
    "lightglue": train_lightglue,
}


def dispatch_remote(stage: str, argv: Sequence[str]) -> int:
    """Invoke a single Modal training function from a training script's `--modal` flag."""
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
    in_modal_context: bool = False,
) -> int:
    """Run the unified training DAG across Modal CPU (prepare) and GPU (train) containers."""
    from scripts.train.run_finetune import parse_models_spec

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


@app.local_entrypoint()
def main(target: str = "smoke", args: str = "") -> None:
    parsed_args = shlex.split(args)
    if target == "smoke":
        smoke_check.remote()
        return

    if target == "mmap":
        work_dir = parsed_args[0] if parsed_args else "/vol/work/v1"
        build_shard_mmaps.remote(work_dir)
        return

    if target in _STAGE_FNS:
        clean_args, cfg_text = extract_local_config(strip_flag(parsed_args, "--modal"))
        rc = int(_STAGE_FNS[target].remote(clean_args, config_text=cfg_text))
        if rc != 0:
            raise SystemExit(rc)
        return

    if target in ("pipeline", "unified"):
        from scripts.train.run_finetune import build_argparser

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
            in_modal_context=True,
        )
        if rc != 0:
            raise SystemExit(rc)
        return

    raise SystemExit(
        f"Unknown target {target!r}; expected one of: smoke, mmap, pipeline, coarse, disk, lightglue"
    )
