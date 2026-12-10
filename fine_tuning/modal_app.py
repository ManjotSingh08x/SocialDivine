"""Modal functions & DAG runner for SocialDivine fine-tuning scripts.

Per-stage Modal functions (shared persistent volume `socialdivine-finetune` -> `/vol`):
  - `prepare_data`    : CPU-only container running `fine_tuning.prepare_data.prepare_region_data`
  - `train_coarse`    : GPU container running `fine_tuning/train_coarse.py` (CAEVL / MixVPR)
  - `train_disk`      : GPU container running `fine_tuning/train_disk.py`
  - `train_lightglue` : GPU container running `fine_tuning/train_lightglue.py`
  - `train_dinov3`    : GPU container running `fine_tuning/fine_tuning_script/dinov3_thermal_rgb/train.py`
  - `smoke_check`     : GPU container verifying CUDA, imports, and `/vol`

Usage via existing fine-tuning scripts (`--modal`):
    .venv/bin/python fine_tuning/run_finetune.py --modal --parallel \\
        --models caevl,disk,lightglue --map-dir /vol/maps --work-dir /vol/work --run-dir /vol/runs/v1
    .venv/bin/python fine_tuning/train_disk.py --modal --work-dir /vol/work --run-dir /vol/runs/v1/disk
    .venv/bin/python fine_tuning/train_lightglue.py --modal --work-dir /vol/work --run-dir /vol/runs/v1/lightglue
    .venv/bin/python fine_tuning/train_coarse.py --modal --arch cnn --work-dir /vol/work --run-dir /vol/runs/v1/caevl
    HF_TOKEN=hf_... .venv/bin/python fine_tuning/fine_tuning_script/dinov3_thermal_rgb/train.py \\
        --modal --data-root /vol/aerial_filtered --epochs 40

Or directly via Modal CLI (override GPU via `MODAL_GPU=A100|H100|L40S|A100-80GB:2`):
    .venv/bin/modal run fine_tuning/modal_app.py --target smoke
    .venv/bin/modal run fine_tuning/modal_app.py --target pipeline \\
        --args "--parallel --models caevl,disk,lightglue --map-dir /vol/maps --work-dir /vol/work --run-dir /vol/runs/v1"
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import modal

_REPO_ROOT = Path(__file__).resolve().parent.parent
_APP_ROOT = "/app"
_DINOV3_DIR = f"{_APP_ROOT}/fine_tuning/fine_tuning_script/dinov3_thermal_rgb"

GPU = os.environ.get("MODAL_GPU", "L40S")
PREP_CPU = float(os.environ.get("MODAL_PREP_CPU", "8"))
PREP_MEM_MB = int(os.environ.get("MODAL_PREP_MEM_MB", "32768"))
TIMEOUT_S = int(os.environ.get("MODAL_TIMEOUT", str(12 * 3600)))
VOLUME_NAME = os.environ.get("MODAL_VOLUME", "socialdivine-finetune")
COMMIT_INTERVAL_S = int(os.environ.get("MODAL_COMMIT_INTERVAL_S", "300"))
DETACH = os.environ.get("MODAL_DETACH", "0") == "1"

# ponytail: single shared image for unified + DINOv3; split into two images if dependency pins ever diverge.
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
)

app = modal.App("socialdivine-finetune")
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

def _start_periodic_commit(stop_event: threading.Event) -> Optional[threading.Thread]:
    if COMMIT_INTERVAL_S <= 0:
        return None

    def _loop() -> None:
        while not stop_event.wait(COMMIT_INTERVAL_S):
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
    ensure_no_drive: bool = True,
    multi_gpu: bool = True,
) -> int:
    import torch

    vol.reload()
    args = list(argv)
    if config_text is not None:
        Path(config_dest).write_text(config_text, encoding="utf-8")
        args = _rewrite_config_arg(args, config_dest)
    if ensure_no_drive and "--no-drive" not in args and "--drive-remote" not in args:
        args.append("--no-drive")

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
        proc = subprocess.run(cmd, cwd=cwd)
        return int(proc.returncode)
    finally:
        stop_ev.set()
        vol.commit()


# ---- Per-stage Modal functions -------------------------------------------------------------------

@app.function(
    image=image,
    gpu=GPU,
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
        "checkpoint.drive_enabled": False,
        "monitor.sync_heartbeat_to_drive": False,
    }
    if dem_dir:
        overrides["dem_dir"] = dem_dir
    if preset:
        overrides["preset"] = preset

    cfg, geo_cfg = load_toml_config(eff_config, cli_overrides=overrides)
    set_single_thread_env(cfg.data_prep.gdal_cache_mb)

    stop_ev = threading.Event()
    _start_periodic_commit(stop_ev)
    try:
        if run_dir:
            run_p = Path(run_dir)
            run_p.mkdir(parents=True, exist_ok=True)
            manifest = build_frozen_manifest(cfg, geo_cfg, toml_path=eff_config)
            atomic_write_json(run_p / "run_manifest.json", manifest)

        summary = prepare_region_data(
            map_dir=map_dir,
            work_dir=work_dir,
            cfg=cfg,
            geo_cfg=geo_cfg,
            dem_dir=dem_dir,
            force=force,
            log=lambda m: print(f"[modal:prepare] {m}", flush=True),
        )
        return dict(summary)
    finally:
        stop_ev.set()
        vol.commit()


@app.function(
    image=image,
    gpu=GPU,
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


@app.local_entrypoint()
def main(target: str = "smoke", args: str = "") -> None:
    parsed_args = shlex.split(args)
    if target == "smoke":
        smoke_check.remote()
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
        f"Unknown target {target!r}; expected one of: smoke, pipeline, coarse, disk, lightglue, dinov3"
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
