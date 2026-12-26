#!/usr/bin/env python3
"""Unified CLI orchestrator for multi-stage UAV thermal-to-satellite training.

Coordinates data preparation (satellite + DEM pyramids, DEM mosaics, spatial anchors,
and shard caches), frozen SHA-256 run manifests, strict DAG execution (`DISK -> LightGlue`),
single-GPU or multi-GPU sequential/parallel track execution via `torchrun`, optional Modal
cloud dispatch, and final production export verification.

Tracks & Models:
  - Coarse track : `caevl` (CAEVL CNN), `mixvpr` (MixVPR ResNet-50 + FeatureMixer)
  - Fine track   : `disk` -> `lightglue` (strict DAG dependency; LightGlue consumes
                   the newly exported `disk.pt` unless standalone `--disk-weights` is set)
"""
from __future__ import annotations

import argparse
import datetime as _dt
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

_TRAIN_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TRAIN_DIR.parent.parent
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.train.geo_config import GeoRegionConfig, build_frozen_manifest, load_toml_config
from scripts.train.prepare_data import prepare_region_data, set_single_thread_env
from scripts.train.settings import (
    HARDWARE_PRESETS,
    RunConfig,
    atomic_write_json,
    probe_local_gpus,
    sha256_file,
)

# ---- Model & Track Definitions -------------------------------------------------------------------

COARSE_MODELS: Tuple[str, ...] = ("caevl", "mixvpr")
FINE_MODELS: Tuple[str, ...] = ("disk", "lightglue")
ALL_LEAF_MODELS: Tuple[str, ...] = COARSE_MODELS + FINE_MODELS

MODEL_ALIASES: Dict[str, Tuple[str, ...]] = {
    "coarse": ("caevl",),
    "fine": ("disk", "lightglue"),
    "all": ("caevl", "disk", "lightglue"),
    "all4": ("caevl", "mixvpr", "disk", "lightglue"),
}

DEFAULT_MODELS_CSV = "caevl,disk,lightglue"

EXPECTED_EXPORTS: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "caevl": (
        ("caevl.pt", "exports/caevl.pt"),
        ("caevl_query_mean.json", "exports/caevl_query_mean.json"),
    ),
    "mixvpr": (
        ("mixvpr.pt", "exports/mixvpr.pt"),
        ("mixvpr_query_mean.json", "exports/mixvpr_query_mean.json"),
    ),
    "disk": (
        ("disk.pt", "exports/disk.pt"),
    ),
    "lightglue": (
        ("lg_disk.pt", "exports/lg_disk.pt"),
    ),
}

_PRINT_LOCK = threading.Lock()


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _log(prefix: str, msg: str, *, stream: Any = None) -> None:
    out = sys.stdout if stream is None else stream
    with _PRINT_LOCK:
        print(f"[{prefix}] {msg}", file=out, flush=True)


def _sanitize_name(raw: str) -> str:
    cleaned = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(raw or "run"))
    return cleaned.strip("._") or "run"


# ---- Parsing & GPU Partitioning Helpers ----------------------------------------------------------

def parse_models_spec(spec: str) -> Tuple[List[str], List[str], List[str], bool]:
    """Parse `--models` CSV/aliases into canonical `(ordered_all, coarse_list, fine_list, reordered)`."""
    tokens = [t.strip().lower() for t in str(spec or "").split(",") if t.strip()]
    if not tokens:
        raise ValueError("Empty --models specification; expected subset of caevl,mixvpr,disk,lightglue or aliases.")

    raw_expanded: List[str] = []
    seen: Set[str] = set()
    for tok in tokens:
        if tok in MODEL_ALIASES:
            expanded = MODEL_ALIASES[tok]
        elif tok in ALL_LEAF_MODELS:
            expanded = (tok,)
        else:
            valid = ", ".join(list(ALL_LEAF_MODELS) + sorted(MODEL_ALIASES))
            raise ValueError(f"Unknown model or alias {tok!r}; expected one of: {valid}")
        for m in expanded:
            if m not in seen:
                seen.add(m)
                raw_expanded.append(m)

    coarse_list = [m for m in COARSE_MODELS if m in seen]
    fine_list = [m for m in FINE_MODELS if m in seen]
    ordered_all = coarse_list + fine_list

    reordered = False
    if "disk" in seen and "lightglue" in seen:
        if raw_expanded.index("lightglue") < raw_expanded.index("disk"):
            reordered = True

    return ordered_all, coarse_list, fine_list, reordered


def discover_visible_gpus(gpus_arg: Optional[str] = None) -> Tuple[List[str], str]:
    """Resolve visible GPU IDs from `--gpus`, `CUDA_VISIBLE_DEVICES`, or local GPU probe."""
    if gpus_arg is not None:
        raw = str(gpus_arg).strip()
        if raw == "" or raw == "-1" or raw.lower() == "cpu":
            return [], "cli(--gpus)"
        out: List[str] = []
        for tok in raw.split(","):
            t = tok.strip()
            if t and t not in out:
                out.append(t)
        return out, "cli(--gpus)"

    env_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env_vis is not None:
        s = env_vis.strip()
        if s == "" or s == "-1":
            return [], "env(CUDA_VISIBLE_DEVICES)"
        out = []
        for tok in s.split(","):
            t = tok.strip()
            if t and t not in out:
                out.append(t)
        return out, "env(CUDA_VISIBLE_DEVICES)"

    probed = probe_local_gpus()
    return [str(g["index"]) for g in probed], "local_probe"


def parse_gpu_map(spec: str) -> Dict[str, List[str]]:
    """Parse `--gpu-map` string such as `'coarse=0,1;fine=2,3'` into track -> GPU list."""
    mapping: Dict[str, List[str]] = {}
    parts = [p.strip() for p in str(spec or "").split(";") if p.strip()]
    if not parts:
        raise ValueError("Empty --gpu-map specification; expected format like 'coarse=0,1;fine=2,3'.")

    for part in parts:
        if "=" not in part:
            raise ValueError(f"Invalid --gpu-map segment {part!r}; expected 'track=gpu0,gpu1'.")
        track_raw, gpus_raw = part.split("=", 1)
        track = track_raw.strip().lower()
        if track not in ("coarse", "fine"):
            raise ValueError(f"Unknown track {track!r} in --gpu-map; expected 'coarse' or 'fine'.")
        g_list: List[str] = []
        if gpus_raw.strip() and gpus_raw.strip().lower() not in ("cpu", "none", "-1"):
            for tok in gpus_raw.split(","):
                t = tok.strip()
                if t and t not in g_list:
                    g_list.append(t)
        mapping[track] = g_list

    if "coarse" in mapping and "fine" in mapping:
        overlap = set(mapping["coarse"]).intersection(mapping["fine"])
        if overlap:
            raise ValueError(
                f"Overlapping GPU IDs {sorted(overlap)} assigned to both coarse and fine in --gpu-map."
            )
    return mapping


def resolve_track_gpus(
    requested_mode: str,
    coarse_models: Sequence[str],
    fine_models: Sequence[str],
    visible_gpus: Sequence[str],
    gpu_map_spec: Optional[str],
    *,
    preset: str,
) -> Tuple[str, Dict[str, List[str]], List[str]]:
    """Resolve effective execution mode (`sequential` | `parallel`) and per-track GPU lists."""
    notes: List[str] = []
    has_coarse = len(coarse_models) > 0
    has_fine = len(fine_models) > 0
    vis = list(visible_gpus)

    if preset == "smoke_cpu" and gpu_map_spec is None:
        vis = []

    parsed_map: Optional[Dict[str, List[str]]] = parse_gpu_map(gpu_map_spec) if gpu_map_spec else None

    if requested_mode == "sequential":
        track_gpus: Dict[str, List[str]] = {}
        if has_coarse:
            track_gpus["coarse"] = list(parsed_map["coarse"]) if (parsed_map and "coarse" in parsed_map) else list(vis)
        if has_fine:
            track_gpus["fine"] = list(parsed_map["fine"]) if (parsed_map and "fine" in parsed_map) else list(vis)
        return "sequential", track_gpus, notes

    if not (has_coarse and has_fine):
        only_track = "coarse" if has_coarse else "fine"
        gpus_only = list(parsed_map[only_track]) if (parsed_map and only_track in parsed_map) else list(vis)
        notes.append(
            f"Only the {only_track!r} track is selected; running single track on GPUs={gpus_only or ['cpu']}."
        )
        return "sequential", {only_track: gpus_only}, notes

    if parsed_map is not None:
        c_gpus = list(parsed_map["coarse"]) if "coarse" in parsed_map else [g for g in vis if g not in parsed_map.get("fine", [])]
        f_gpus = list(parsed_map["fine"]) if "fine" in parsed_map else [g for g in vis if g not in c_gpus]
        distinct = set(c_gpus) | set(f_gpus)
        if not c_gpus or not f_gpus or len(distinct) < 2:
            notes.append(
                f"WARNING: --parallel requested with --gpu-map={gpu_map_spec!r}, but fewer than 2 disjoint GPUs "
                f"are assigned (coarse={c_gpus}, fine={f_gpus}); falling back to --sequential."
            )
            fallback = sorted(distinct) if distinct else list(vis)
            return "sequential", {"coarse": fallback, "fine": fallback}, notes
        return "parallel", {"coarse": c_gpus, "fine": f_gpus}, notes

    if len(vis) <= 1:
        notes.append(
            f"WARNING: --parallel requested with only {len(vis)} visible GPU(s) ({vis or 'cpu'}); "
            f"falling back to --sequential."
        )
        return "sequential", {"coarse": list(vis), "fine": list(vis)}, notes

    mid = len(vis) // 2
    return "parallel", {"coarse": vis[:mid], "fine": vis[mid:]}, notes


def allocate_ephemeral_port(reserved: Optional[Set[int]] = None) -> int:
    """Bind an ephemeral localhost TCP port to obtain a free `torchrun --master_port`."""
    used = reserved if reserved is not None else set()
    for _ in range(32):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        if port not in used:
            used.add(port)
            return port
    raise RuntimeError("Failed to allocate a free ephemeral TCP port for torchrun.")


def resolve_torchrun_prefix() -> List[str]:
    """Locate the matching `torchrun` launcher in the active Python environment."""
    venv_bin = Path(sys.executable).parent / "torchrun"
    if venv_bin.is_file() and os.access(venv_bin, os.X_OK):
        return [str(venv_bin)]
    found = shutil.which("torchrun")
    if found:
        return [found]
    return [sys.executable, "-m", "torch.distributed.run"]


def build_track_env(track_gpus: Sequence[str], gdal_cache_mb: int) -> Dict[str, str]:
    """Create isolated subprocess environment with track-local CUDA_VISIBLE_DEVICES and 1-thread CPU caps."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in track_gpus) if track_gpus else ""
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["GDAL_CACHEMAX"] = str(max(16, int(gdal_cache_mb)))
    env["PYTHONUNBUFFERED"] = "1"

    prev_pp = env.get("PYTHONPATH", "")
    parts = [p for p in prev_pp.split(os.pathsep) if p]
    for path_entry in (str(_SRC_DIR), str(_REPO_ROOT)):
        if path_entry not in parts:
            parts.insert(0, path_entry)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


# ---- Task Plan Construction ----------------------------------------------------------------------

def build_task_plan(
    *,
    models_in_track: Sequence[str],
    track_name: str,
    track_gpus: Sequence[str],
    all_selected_models: Sequence[str],
    work_dir: Path,
    run_dir: Path,
    cfg: RunConfig,
    config_path: Optional[str],
    disk_weights_arg: Optional[str],
    resume: bool,
    reserved_ports: Set[int],
) -> List[Dict[str, Any]]:
    """Build exact subprocess launch specs for every model in a track (`coarse` or `fine`)."""
    tasks: List[Dict[str, Any]] = []
    torchrun_prefix = resolve_torchrun_prefix()
    n_gpus = len(track_gpus)
    abs_config = str(Path(config_path).expanduser().resolve()) if config_path else None

    for model in models_in_track:
        model_run_dir = run_dir / model
        script_args: List[str] = []

        if model in COARSE_MODELS:
            script_path = _TRAIN_DIR / "train_coarse.py"
            arch = "cnn" if model == "caevl" else "mixvpr"
            script_args.extend(["--arch", arch])
        elif model == "disk":
            script_path = _TRAIN_DIR / "train_disk.py"
        elif model == "lightglue":
            script_path = _TRAIN_DIR / "train_lightglue.py"
        else:
            raise ValueError(f"Unsupported model {model!r}")

        script_args.extend(["--work-dir", str(work_dir), "--run-dir", str(model_run_dir)])

        disk_weights_resolved: Optional[str] = None
        if model == "lightglue":
            if "disk" in all_selected_models:
                disk_weights_resolved = str(run_dir / "disk" / "exports" / "disk.pt")
            elif disk_weights_arg:
                p_cand = Path(disk_weights_arg).expanduser()
                disk_weights_resolved = str(p_cand.resolve()) if p_cand.exists() else str(disk_weights_arg)
            else:
                disk_weights_resolved = str(cfg.lightglue.disk_weights)
            script_args.extend(["--disk-weights", disk_weights_resolved])

        if abs_config is not None:
            script_args.extend(["--config", abs_config])
        script_args.extend(["--preset", str(cfg.preset)])
        if resume:
            script_args.append("--resume")

        master_port: Optional[int] = None
        if n_gpus > 1:
            master_port = allocate_ephemeral_port(reserved_ports)
            cmd = [
                *torchrun_prefix,
                "--standalone",
                f"--nproc_per_node={n_gpus}",
                f"--master_port={master_port}",
                str(script_path),
                *script_args,
            ]
            launcher = "torchrun"
        else:
            cmd = [sys.executable, str(script_path), *script_args]
            launcher = "python"

        tasks.append(
            {
                "track": track_name,
                "model": model,
                "script": str(script_path),
                "launcher": launcher,
                "nproc": max(1, n_gpus),
                "gpus": list(track_gpus),
                "master_port": master_port,
                "run_dir": str(model_run_dir),
                "disk_weights": disk_weights_resolved,
                "depends_on": ["disk"] if (model == "lightglue" and "disk" in all_selected_models) else [],
                "cmd": cmd,
            }
        )
    return tasks


def _format_dag_diagram(
    *,
    skip_prepare: bool,
    effective_mode: str,
    coarse_tasks: Sequence[Dict[str, Any]],
    fine_tasks: Sequence[Dict[str, Any]],
) -> str:
    prep_lbl = "[prepare: SKIPPED]" if skip_prepare else "[prepare_region_data]"
    c_chain = " -> ".join(t["model"] for t in coarse_tasks)
    f_chain = " -> ".join(t["model"] for t in fine_tasks)

    if effective_mode == "parallel" and coarse_tasks and fine_tasks:
        c_gpu = ",".join(coarse_tasks[0]["gpus"]) or "cpu"
        f_gpu = ",".join(fine_tasks[0]["gpus"]) or "cpu"
        return "\n".join(
            [
                f"  {prep_lbl}",
                f"       |--[coarse | GPUs={c_gpu}]--> {c_chain} --\\",
                f"       \\--[fine   | GPUs={f_gpu}]--> {f_chain} ---+--> [final_exports_manifest.json]",
            ]
        )

    seq_parts: List[str] = [prep_lbl]
    for t in list(coarse_tasks) + list(fine_tasks):
        g_lbl = ",".join(t["gpus"]) or "cpu"
        seq_parts.append(f"[{t['model']} | GPUs={g_lbl}]")
    seq_parts.append("[final_exports_manifest.json]")
    return "  " + " -> ".join(seq_parts)


def _print_dry_run_report(
    *,
    frozen_manifest: Mapping[str, Any],
    cfg: RunConfig,
    geo_cfg: GeoRegionConfig,
    map_dir_display: str,
    dem_dir_display: Optional[str],
    work_dir: Path,
    run_dir: Path,
    requested_mode: str,
    effective_mode: str,
    visible_gpus: Sequence[str],
    gpu_source: str,
    track_gpus: Mapping[str, List[str]],
    coarse_tasks: Sequence[Dict[str, Any]],
    fine_tasks: Sequence[Dict[str, Any]],
    skip_prepare: bool,
    force_prepare: bool,
    notes: Sequence[str],
) -> None:
    sep = "=" * 86
    print(sep)
    print("THERMAL-GEOLOC TRAINING ORCHESTRATOR — DRY-RUN EXECUTION PLAN")
    print(sep)
    print(f"manifest_sha256 : {frozen_manifest['manifest_sha256']}")
    print(f"config_sha256   : {frozen_manifest['config_sha256']}")
    print(f"geo_sha256      : {frozen_manifest['geo_sha256']}")
    print(f"preset          : {cfg.preset} (seed={cfg.seed}, storage_mode={cfg.data_prep.storage_mode})")
    print(f"map_dir         : {map_dir_display}")
    print(f"dem_dir         : {dem_dir_display or '(auto-discover inside map_dir)'}")
    print(f"work_dir        : {work_dir}")
    print(f"run_dir         : {run_dir}")
    print(
        f"geo_filters     : include_bboxes={len(geo_cfg.include_bboxes)}, "
        f"exclude_bboxes={len(geo_cfg.exclude_bboxes)}, "
        f"exclude_frames_csv={len(geo_cfg.exclude_frames_csv)}, "
        f"val_block_km={geo_cfg.val_block_km}, val_fraction={geo_cfg.val_fraction}"
    )
    print("-" * 86)
    print(f"execution_mode  : requested={requested_mode} -> effective={effective_mode}")
    print(f"visible_gpus    : {list(visible_gpus) or ['cpu']} (source={gpu_source})")
    print(f"gpu_assignment  : {dict(track_gpus)}")
    print(
        f"data_prepare    : "
        f"{'SKIP (--skip-prepare)' if skip_prepare else ('FORCE (--force-prepare)' if force_prepare else 'IDEMPOTENT (reuse cached artifacts)')}"
    )
    for note in notes:
        print(f"  * {note}")
    print("-" * 86)
    print("EXECUTION DAG:")
    print(
        _format_dag_diagram(
            skip_prepare=skip_prepare,
            effective_mode=effective_mode,
            coarse_tasks=coarse_tasks,
            fine_tasks=fine_tasks,
        )
    )
    print("-" * 86)
    print("RESOLVED LAUNCH COMMANDS:")
    all_tasks = list(coarse_tasks) + list(fine_tasks)
    for idx, t in enumerate(all_tasks, 1):
        c_vis = ",".join(t["gpus"]) if t["gpus"] else ""
        dep_s = f" depends_on={t['depends_on']}" if t["depends_on"] else ""
        print(
            f"  {idx}. [{t['track']}:{t['model']}] launcher={t['launcher']} nproc={t['nproc']} "
            f"CUDA_VISIBLE_DEVICES={c_vis!r}{dep_s}"
        )
        print(f"     {shlex.join(t['cmd'])}")
    print("-" * 86)
    print("EXPECTED FINAL PRODUCTION EXPORTS:")
    for t in all_tasks:
        for name, rel in EXPECTED_EXPORTS.get(t["model"], ()):
            print(f"  - {name:24s} -> {Path(t['run_dir']) / rel}")
    print(f"  - {'final_exports_manifest':24s} -> {run_dir / 'final_exports_manifest.json'}")
    print(sep)


# ---- Subprocess Execution, Signal Forwarding & Export Verification -------------------------------

class _OrchestratorRunner:
    """Manages track subprocesses, prefixed log streaming, and graceful SIGTERM/SIGINT forwarding."""

    def __init__(self, gdal_cache_mb: int) -> None:
        self.gdal_cache_mb = int(gdal_cache_mb)
        self._lock = threading.Lock()
        self._active: Dict[str, subprocess.Popen] = {}
        self._stop_event = threading.Event()
        self._signal_count = 0

    def install_signals(self) -> None:
        def _handler(signum: int, _frame: Any) -> None:
            try:
                sig_name = signal.Signals(signum).name
            except ValueError:
                sig_name = str(signum)
            with self._lock:
                self._signal_count += 1
                cnt = self._signal_count
                procs = list(self._active.items())
            self._stop_event.set()
            if cnt == 1:
                _log(
                    "orchestrator",
                    f"Received {sig_name}; forwarding SIGTERM to {len(procs)} active subprocess(es) "
                    "for emergency checkpointing...",
                    stream=sys.stderr,
                )
                for tag, proc in procs:
                    self._signal_proc(proc, signal.SIGTERM, tag)
            else:
                _log(
                    "orchestrator",
                    f"Received second signal ({sig_name}); escalating SIGKILL to remaining subprocess(es).",
                    stream=sys.stderr,
                )
                for tag, proc in procs:
                    self._signal_proc(proc, signal.SIGKILL, tag)

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, _handler)
            except (ValueError, OSError):
                pass

    @staticmethod
    def _signal_proc(proc: subprocess.Popen, sig: int, tag: str) -> None:
        if proc.poll() is not None:
            return
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, sig)
        except Exception:
            try:
                if sig == signal.SIGKILL:
                    proc.kill()
                else:
                    proc.terminate()
            except Exception:
                _log("orchestrator", f"Could not deliver signal {sig} to {tag} (pid={proc.pid}).", stream=sys.stderr)

    def run_task(self, task: Dict[str, Any], *, run_dir: Path) -> Dict[str, Any]:
        """Run one model task subprocess with live prefixed stdout/stderr streaming."""
        track = str(task["track"])
        model = str(task["model"])
        prefix = track
        t0 = time.monotonic()

        if self._stop_event.is_set():
            return {
                "track": track,
                "model": model,
                "returncode": 130,
                "elapsed_s": 0.0,
                "status": "skipped_interrupted",
            }

        script_p = Path(task["script"])
        if not script_p.is_file():
            _log(prefix, f"ERROR: trainer script not found: {script_p}", stream=sys.stderr)
            return {
                "track": track,
                "model": model,
                "returncode": 127,
                "elapsed_s": 0.0,
                "status": "missing_script",
            }

        cmd = list(task["cmd"])
        if model == "lightglue" and "disk" in (task.get("depends_on") or []):
            expected_disk_pt = run_dir / "disk" / "exports" / "disk.pt"
            fallback_disk_pt = run_dir / "disk" / "disk.pt"
            if expected_disk_pt.is_file():
                resolved_pt = expected_disk_pt
            elif fallback_disk_pt.is_file():
                resolved_pt = fallback_disk_pt
                if "--disk-weights" in cmd:
                    idx_dw = cmd.index("--disk-weights")
                    if idx_dw + 1 < len(cmd):
                        cmd[idx_dw + 1] = str(resolved_pt)
            else:
                _log(
                    prefix,
                    f"ERROR: DISK -> LightGlue DAG violation: expected trained DISK weights at "
                    f"{expected_disk_pt} (or {fallback_disk_pt}), but file does not exist.",
                    stream=sys.stderr,
                )
                return {
                    "track": track,
                    "model": model,
                    "returncode": 2,
                    "elapsed_s": 0.0,
                    "status": "missing_disk_weights",
                }
            _log(prefix, f"Verified DISK -> LightGlue handoff weights: {resolved_pt}")

        Path(task["run_dir"]).mkdir(parents=True, exist_ok=True)
        env = build_track_env(task["gpus"], self.gdal_cache_mb)

        _log(
            prefix,
            f"Launching model={model} launcher={task['launcher']} nproc={task['nproc']} "
            f"CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']!r}",
        )
        _log(prefix, f"CMD: {shlex.join(cmd)}")

        proc = subprocess.Popen(
            cmd,
            cwd=str(_REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        key = f"{track}:{model}"
        with self._lock:
            self._active[key] = proc

        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                _log(prefix, line.rstrip("\r\n"))
            rc = int(proc.wait())
        finally:
            with self._lock:
                self._active.pop(key, None)

        elapsed = round(time.monotonic() - t0, 2)
        status = "ok" if rc == 0 else ("interrupted" if self._stop_event.is_set() else "failed")
        _log(prefix, f"Finished model={model} rc={rc} status={status} elapsed={elapsed:.1f}s")
        return {
            "track": track,
            "model": model,
            "returncode": rc,
            "elapsed_s": elapsed,
            "status": status,
            "run_dir": task["run_dir"],
        }

    def run_track_sequence(
        self,
        tasks: Sequence[Dict[str, Any]],
        *,
        run_dir: Path,
        out_results: List[Dict[str, Any]],
    ) -> int:
        last_rc = 0
        for task in tasks:
            res = self.run_task(task, run_dir=run_dir)
            out_results.append(res)
            if res["returncode"] != 0:
                last_rc = int(res["returncode"])
                _log(
                    task["track"],
                    f"Halting remaining tasks in track {task['track']!r} after {task['model']!r} exited rc={last_rc}.",
                    stream=sys.stderr,
                )
                break
        return last_rc


def _collect_final_exports(
    run_dir: Path,
    selected_models: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    exports: Dict[str, Dict[str, Any]] = {}
    for model in selected_models:
        m_dir = run_dir / model
        for export_key, rel_primary in EXPECTED_EXPORTS.get(model, ()):
            p_primary = m_dir / rel_primary
            p_fallback = m_dir / Path(rel_primary).name
            chosen = p_primary if p_primary.is_file() else (p_fallback if p_fallback.is_file() else p_primary)
            if chosen.is_file():
                exports[export_key] = {
                    "model": model,
                    "path": str(chosen.resolve()),
                    "exists": True,
                    "size_bytes": int(chosen.stat().st_size),
                    "sha256": sha256_file(chosen),
                }
            else:
                exports[export_key] = {
                    "model": model,
                    "path": str(chosen.resolve()),
                    "exists": False,
                    "size_bytes": 0,
                    "sha256": None,
                }
    return exports


# ---- CLI Parser & Entrypoint ---------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="run_finetune.py",
        description=(
            "Unified UAV thermal-to-satellite training orchestrator "
            "(data prep, CAEVL/MixVPR/DISK/LightGlue DAG, multi-GPU torchrun, optional Modal dispatch)."
        ),
    )

    g_data = ap.add_argument_group("Data, Paths & Configuration")
    g_data.add_argument("--map-dir", default=None, help="Satellite (+ optional DEM) raster directory")
    g_data.add_argument("--dem-dir", default=None, help="Optional separate DEM raster directory")
    g_data.add_argument("--work-dir", default=None, help="Prepared pyramids, DEM mmap, anchors, and shard cache dir")
    g_data.add_argument("--run-dir", default=None, help="Run outputs, checkpoints, and production exports dir")
    g_data.add_argument("--config", default=None, help="Optional config.toml with [geo] include/exclude bboxes & overrides")
    g_data.add_argument(
        "--preset",
        choices=tuple(HARDWARE_PRESETS.keys()),
        default=None,
        help="Hardware preset override (default: config.toml preset or 'auto')",
    )
    g_data.add_argument(
        "--models",
        default=DEFAULT_MODELS_CSV,
        help=(
            "Comma-separated models or aliases: subset of {caevl,mixvpr,disk,lightglue} "
            "or aliases {coarse=caevl, fine=disk,lightglue, all=caevl,disk,lightglue, all4=all four} "
            f"(default: {DEFAULT_MODELS_CSV})"
        ),
    )
    g_data.add_argument(
        "--disk-weights",
        default=None,
        help="Explicit DISK checkpoint path/identifier for standalone `--models lightglue` runs",
    )

    g_exec = ap.add_argument_group("Execution Mode & GPU Partitioning")
    mode_grp = g_exec.add_mutually_exclusive_group()
    mode_grp.add_argument("--sequential", action="store_true", help="Run tracks sequentially on all assigned GPUs (default)")
    mode_grp.add_argument("--parallel", action="store_true", help="Run coarse and fine tracks concurrently on disjoint GPUs")
    g_exec.add_argument("--gpu-map", default=None, help="Explicit per-track GPU assignment, e.g. 'coarse=0,1;fine=2,3'")
    g_exec.add_argument("--gpus", default=None, help="Comma-separated visible CUDA GPU IDs (e.g. '0,1,2,3')")
    prep_grp = g_exec.add_mutually_exclusive_group()
    prep_grp.add_argument("--skip-prepare", action="store_true", help="Skip data preparation (require existing work-dir)")
    prep_grp.add_argument("--force-prepare", action="store_true", help="Force full rebuild of prepared data artifacts")
    g_exec.add_argument("--resume", action="store_true", help="Resume models from latest local checkpoint")
    g_exec.add_argument("--dry-run", action="store_true", help="Print resolved execution plan without running training")
    g_exec.add_argument("--modal", action="store_true", help="Dispatch data prep and GPU training stages to Modal")

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_argparser()
    args = ap.parse_args(argv)

    try:
        selected_models, coarse_models, fine_models, was_reordered = parse_models_spec(args.models)
    except ValueError as exc:
        _log("orchestrator", f"ERROR: {exc}", stream=sys.stderr)
        return 2

    cli_overrides: Dict[str, Any] = {}
    if args.preset is not None:
        cli_overrides["preset"] = args.preset
    if args.map_dir is not None:
        cli_overrides["map_dir"] = os.path.abspath(os.path.expanduser(args.map_dir))
    if args.dem_dir is not None:
        cli_overrides["dem_dir"] = os.path.abspath(os.path.expanduser(args.dem_dir))
    if args.work_dir is not None:
        cli_overrides["work_dir"] = os.path.abspath(os.path.expanduser(args.work_dir))
    if args.disk_weights is not None:
        cli_overrides["lightglue.disk_weights"] = str(args.disk_weights)

    if args.modal and not args.dry_run:
        from scripts.train.modal_app import run_pipeline_on_modal

        remote_cfg = bool(args.config and str(args.config).startswith("/vol/"))
        cfg_local = None
        if not remote_cfg:
            try:
                cfg_local, _ = load_toml_config(args.config, cli_overrides=cli_overrides)
            except Exception as exc:
                _log("orchestrator", f"ERROR loading config: {exc}", stream=sys.stderr)
                return 2
        eff_work = args.work_dir or (cfg_local.work_dir if cfg_local else "")
        eff_run = args.run_dir or ""
        eff_map = args.map_dir or (cfg_local.map_dir if cfg_local else "")
        eff_dem = args.dem_dir or (cfg_local.dem_dir if cfg_local else None)
        if not eff_run or not eff_work:
            _log("orchestrator", "ERROR: --run-dir and --work-dir are required for --modal runs.", stream=sys.stderr)
            return 2
        if not args.skip_prepare and not eff_map:
            _log("orchestrator", "ERROR: --map-dir is required unless --skip-prepare is set.", stream=sys.stderr)
            return 2
        return run_pipeline_on_modal(
            models=args.models,
            map_dir=eff_map or None,
            dem_dir=eff_dem,
            work_dir=eff_work,
            run_dir=eff_run,
            config_path=args.config,
            preset=args.preset,
            disk_weights=args.disk_weights,
            parallel=bool(args.parallel),
            skip_prepare=bool(args.skip_prepare),
            force_prepare=bool(args.force_prepare),
            resume=bool(args.resume),
        )

    try:
        cfg, geo_cfg = load_toml_config(args.config, cli_overrides=cli_overrides)
    except Exception as exc:
        _log("orchestrator", f"ERROR loading config: {exc}", stream=sys.stderr)
        return 2

    if args.run_dir:
        run_dir = Path(args.run_dir).expanduser().resolve()
    elif args.dry_run:
        run_dir = (Path.cwd() / "runs" / _sanitize_name(cfg.run_name)).resolve()
    else:
        _log("orchestrator", "ERROR: --run-dir is required for live execution.", stream=sys.stderr)
        return 2

    if cfg.work_dir:
        work_dir = Path(cfg.work_dir).expanduser().resolve()
    elif args.dry_run:
        work_dir = (run_dir / "work").resolve()
    else:
        _log("orchestrator", "ERROR: --work-dir (or [run].work_dir in config.toml) is required.", stream=sys.stderr)
        return 2

    eff_map_dir = str(Path(cfg.map_dir).expanduser().resolve()) if cfg.map_dir else ""
    eff_dem_dir = str(Path(cfg.dem_dir).expanduser().resolve()) if cfg.dem_dir else None

    if not args.skip_prepare and not eff_map_dir and not args.dry_run:
        _log(
            "orchestrator",
            "ERROR: --map-dir (or [run].map_dir in config.toml) is required unless --skip-prepare is set.",
            stream=sys.stderr,
        )
        return 2

    requested_mode = "parallel" if args.parallel else "sequential"
    visible_gpus, gpu_source = discover_visible_gpus(args.gpus)
    try:
        effective_mode, track_gpus, notes = resolve_track_gpus(
            requested_mode=requested_mode,
            coarse_models=coarse_models,
            fine_models=fine_models,
            visible_gpus=visible_gpus,
            gpu_map_spec=args.gpu_map,
            preset=cfg.preset,
        )
    except ValueError as exc:
        _log("orchestrator", f"ERROR: {exc}", stream=sys.stderr)
        return 2

    if was_reordered:
        notes.insert(0, "Normalized fine-track order to enforce strict DAG dependency: disk -> lightglue.")
    if not args.skip_prepare and not eff_map_dir and args.dry_run:
        notes.append("NOTE: --map-dir is unset (required at live runtime unless --skip-prepare is passed).")

    reserved_ports: Set[int] = set()
    coarse_tasks = build_task_plan(
        models_in_track=coarse_models,
        track_name="coarse",
        track_gpus=track_gpus.get("coarse", []),
        all_selected_models=selected_models,
        work_dir=work_dir,
        run_dir=run_dir,
        cfg=cfg,
        config_path=args.config,
        disk_weights_arg=args.disk_weights,
        resume=bool(args.resume),
        reserved_ports=reserved_ports,
    )
    fine_tasks = build_task_plan(
        models_in_track=fine_models,
        track_name="fine",
        track_gpus=track_gpus.get("fine", []),
        all_selected_models=selected_models,
        work_dir=work_dir,
        run_dir=run_dir,
        cfg=cfg,
        config_path=args.config,
        disk_weights_arg=args.disk_weights,
        resume=bool(args.resume),
        reserved_ports=reserved_ports,
    )

    frozen_manifest = build_frozen_manifest(cfg, geo_cfg, toml_path=args.config)
    frozen_manifest["orchestrator_plan"] = {
        "created_utc": _utc_now_iso(),
        "models": selected_models,
        "requested_mode": requested_mode,
        "effective_mode": effective_mode,
        "visible_gpus": visible_gpus,
        "track_gpus": track_gpus,
        "skip_prepare": bool(args.skip_prepare),
        "force_prepare": bool(args.force_prepare),
        "work_dir": str(work_dir),
        "run_dir": str(run_dir),
        "tasks": coarse_tasks + fine_tasks,
    }

    if args.dry_run:
        _print_dry_run_report(
            frozen_manifest=frozen_manifest,
            cfg=cfg,
            geo_cfg=geo_cfg,
            map_dir_display=eff_map_dir or "(unset)",
            dem_dir_display=eff_dem_dir,
            work_dir=work_dir,
            run_dir=run_dir,
            requested_mode=requested_mode,
            effective_mode=effective_mode,
            visible_gpus=visible_gpus,
            gpu_source=gpu_source,
            track_gpus=track_gpus,
            coarse_tasks=coarse_tasks,
            fine_tasks=fine_tasks,
            skip_prepare=bool(args.skip_prepare),
            force_prepare=bool(args.force_prepare),
            notes=notes,
        )
        return 0

    for note in notes:
        _log("orchestrator", note)

    run_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    set_single_thread_env(cfg.data_prep.gdal_cache_mb)

    manifest_path = run_dir / "run_manifest.json"
    atomic_write_json(manifest_path, frozen_manifest)
    _log(
        "orchestrator",
        f"Frozen run_manifest.json written (manifest_sha256={frozen_manifest['manifest_sha256'][:16]}...)",
    )

    if not args.skip_prepare:
        if not os.path.isdir(eff_map_dir):
            _log("orchestrator", f"ERROR: --map-dir does not exist: {eff_map_dir}", stream=sys.stderr)
            return 2
        _log("prepare", f"Running prepare_region_data(map_dir={eff_map_dir}, work_dir={work_dir})")
        prepare_region_data(
            map_dir=eff_map_dir,
            work_dir=str(work_dir),
            cfg=cfg,
            geo_cfg=geo_cfg,
            dem_dir=eff_dem_dir,
            force=bool(args.force_prepare),
            log=lambda m: _log("prepare", m),
        )
    else:
        prep_manifest_p = work_dir / "prepared_manifest.json"
        if not prep_manifest_p.is_file():
            _log(
                "orchestrator",
                f"ERROR: --skip-prepare set, but prepared_manifest.json not found at {prep_manifest_p}",
                stream=sys.stderr,
            )
            return 2
        _log("orchestrator", f"Skipping data preparation; reusing {prep_manifest_p}")

    _log(
        "orchestrator",
        f"Starting training DAG (mode={effective_mode}, models={selected_models}, track_gpus={track_gpus})",
    )
    runner = _OrchestratorRunner(gdal_cache_mb=int(cfg.data_prep.gdal_cache_mb))
    runner.install_signals()

    coarse_results: List[Dict[str, Any]] = []
    fine_results: List[Dict[str, Any]] = []
    track_rcs: Dict[str, int] = {}

    if effective_mode == "parallel" and coarse_tasks and fine_tasks:
        def _worker(name: str, tasks: Sequence[Dict[str, Any]], bucket: List[Dict[str, Any]]) -> None:
            track_rcs[name] = runner.run_track_sequence(tasks, run_dir=run_dir, out_results=bucket)

        t_coarse = threading.Thread(
            target=_worker, args=("coarse", coarse_tasks, coarse_results), name="track-coarse"
        )
        t_fine = threading.Thread(
            target=_worker, args=("fine", fine_tasks, fine_results), name="track-fine"
        )
        t_coarse.start()
        t_fine.start()
        t_coarse.join()
        t_fine.join()
    else:
        if coarse_tasks:
            track_rcs["coarse"] = runner.run_track_sequence(
                coarse_tasks, run_dir=run_dir, out_results=coarse_results
            )
        if fine_tasks and (not coarse_tasks or track_rcs.get("coarse", 0) == 0):
            track_rcs["fine"] = runner.run_track_sequence(
                fine_tasks, run_dir=run_dir, out_results=fine_results
            )

    all_results = coarse_results + fine_results
    overall_rc = 0
    for rc in track_rcs.values():
        if rc != 0:
            overall_rc = rc
            break

    exports_map = _collect_final_exports(run_dir, selected_models)
    final_manifest = {
        "completed_utc": _utc_now_iso(),
        "manifest_sha256": frozen_manifest["manifest_sha256"],
        "config_sha256": frozen_manifest["config_sha256"],
        "geo_sha256": frozen_manifest["geo_sha256"],
        "preset": cfg.preset,
        "execution_mode": effective_mode,
        "models_requested": selected_models,
        "all_succeeded": overall_rc == 0,
        "overall_returncode": overall_rc,
        "task_results": all_results,
        "exports": exports_map,
    }
    final_manifest_path = run_dir / "final_exports_manifest.json"
    atomic_write_json(final_manifest_path, final_manifest)
    _log("orchestrator", f"Wrote {final_manifest_path}")

    for exp_name, info in exports_map.items():
        if info["exists"]:
            _log(
                "orchestrator",
                f"  export {exp_name:24s}: OK ({info['size_bytes']} B, sha256={info['sha256'][:16]}...)",
            )
        else:
            _log("orchestrator", f"  export {exp_name:24s}: MISSING ({info['path']})")

    return overall_rc


if __name__ == "__main__":
    raise SystemExit(main())
