"""Unified CLI orchestrator for multi-stage UAV thermal-to-satellite fine-tuning.

Coordinates data preparation (up to 10,000 km^2 satellite + DEM regions), frozen
SHA-256 run manifests, strict DAG execution (`DISK -> LightGlue`), single-GPU or
multi-GPU sequential/parallel track execution via `torchrun`, Kubernetes-style
cluster status/drain/cordon management, and final production export verification.

Tracks & Models:
  - Coarse track : `caevl` (CAEVL CNN), `mixvpr` (MixVPR ResNet-50 + FeatureMixer)
  - Fine track   : `disk` -> `lightglue` (strict DAG dependency; LightGlue consumes
                   the newly exported `disk.pt` unless standalone `--disk-weights` is set)
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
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

_FINE_TUNING_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _FINE_TUNING_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fine_tuning.checkpoint_drive import (
    DriveCheckpointManager,
    PRIORITY_META,
    atomic_write_json,
    remote_join,
    sha256_file,
)
from fine_tuning.cluster_monitor import (
    NodeHeartbeatAgent,
    clear_cordon,
    clear_drain,
    default_node_id,
    fetch_cluster_state,
    format_cluster_table,
    probe_local_gpus,
    request_cordon,
    request_drain,
    sanitize_id,
    watch_cluster,
)
from fine_tuning.geo_config import GeoRegionConfig, build_frozen_manifest, load_toml_config
from fine_tuning.prepare_data import prepare_region_data, set_single_thread_env
from fine_tuning.settings import HARDWARE_PRESETS, RunConfig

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

# Production export artifacts expected per model under <run_dir>/<model>/exports/ (with flat fallback)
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


# ---- Parsing & GPU Partitioning Helpers ----------------------------------------------------------

def parse_models_spec(spec: str) -> Tuple[List[str], List[str], List[str], bool]:
    """Parse `--models` CSV/aliases into canonical `(ordered_all, coarse_list, fine_list, reordered)`.

    Enforces strict fine-track DAG order (`disk` always runs before `lightglue`).
    """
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

    # Detect if user passed lightglue before disk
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
    """Resolve effective execution mode (`sequential` | `parallel`) and per-track GPU lists.

    Returns `(effective_mode, track_gpus, warnings_list)`.
    """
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

    # Parallel mode requested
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
                f"are assigned (coarse={c_gpus}, fine={f_gpus}); cleanly falling back to --sequential."
            )
            fallback = sorted(distinct) if distinct else list(vis)
            return "sequential", {"coarse": fallback, "fine": fallback}, notes
        if vis and not set(distinct).issubset(set(vis)):
            missing = sorted(set(distinct) - set(vis))
            notes.append(
                f"NOTE: --gpu-map references GPU ID(s) {missing} not currently reported by local visible set {vis}."
            )
        return "parallel", {"coarse": c_gpus, "fine": f_gpus}, notes

    # Auto-split visible GPUs evenly between coarse and fine tracks
    if len(vis) <= 1:
        notes.append(
            f"WARNING: --parallel requested with only {len(vis)} visible GPU(s) ({vis or 'cpu'}); "
            f"cleanly falling back to --sequential."
        )
        return "sequential", {"coarse": list(vis), "fine": list(vis)}, notes

    mid = len(vis) // 2
    c_gpus = vis[:mid]
    f_gpus = vis[mid:]
    return "parallel", {"coarse": c_gpus, "fine": f_gpus}, notes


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
    # Do NOT call .resolve() on sys.executable: venv python is a symlink to system python,
    # whereas `torchrun` sits alongside the symlink inside `<venv>/bin/`.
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
    repo_str = str(_REPO_ROOT)
    parts = [p for p in prev_pp.split(os.pathsep) if p]
    if repo_str not in parts:
        parts.insert(0, repo_str)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


# ---- Cluster Control Plane Helpers (Root + Per-Model Subdirs) ------------------------------------

def _infer_cluster_drive_remote(
    run_dir: Optional[str],
    drive_remote_arg: Optional[str],
    no_drive: bool,
    config_path: Optional[str],
) -> Optional[str]:
    """Resolve Drive remote safely for cluster control commands without contacting live Drive unasked."""
    if no_drive:
        return None
    if drive_remote_arg is not None and str(drive_remote_arg).strip():
        return str(drive_remote_arg).strip()
    if config_path:
        cfg, _ = load_toml_config(config_path)
        if cfg.checkpoint.drive_enabled and cfg.checkpoint.drive_remote:
            return str(cfg.checkpoint.drive_remote).strip()
        return None
    if run_dir:
        man_path = Path(run_dir) / "run_manifest.json"
        if man_path.is_file():
            try:
                man = json.loads(man_path.read_text(encoding="utf-8"))
                ckpt_cfg = (man.get("run_config") or {}).get("checkpoint") or {}
                if ckpt_cfg.get("drive_enabled") and ckpt_cfg.get("drive_remote"):
                    return str(ckpt_cfg["drive_remote"]).strip()
            except Exception:
                pass
    return None


def _discover_control_targets(
    run_dir: Optional[str],
    drive_remote: Optional[str],
) -> List[Tuple[Optional[Path], Optional[str], str]]:
    """List root control plane plus any per-model trainer sub-directories under run_dir."""
    targets: List[Tuple[Optional[Path], Optional[str], str]] = []
    root_p = Path(run_dir).expanduser().resolve() if run_dir else None
    targets.append((root_p, drive_remote, "root"))

    if root_p is not None and root_p.is_dir():
        for m in ALL_LEAF_MODELS:
            sub = root_p / m
            if (sub / "control").is_dir() or sub.is_dir():
                sub_remote = remote_join(drive_remote, m) if drive_remote else None
                targets.append((sub, sub_remote, m))
    elif drive_remote:
        # Remote-only status/drain: also cover standard model sub-paths on Drive
        for m in ALL_LEAF_MODELS:
            targets.append((None, remote_join(drive_remote, m), m))
    return targets


def _fetch_unified_cluster_state(
    run_dir: Optional[str],
    drive_remote: Optional[str],
    *,
    heartbeat_interval_s: float = 30.0,
    lease_ttl_s: float = 180.0,
) -> Dict[str, Any]:
    """Fetch and merge cluster state across root orchestrator and per-model sub-runs."""
    targets = _discover_control_targets(run_dir, drive_remote)
    merged_nodes: Dict[str, Dict[str, Any]] = {}
    merged_leases: Dict[str, Dict[str, Any]] = {}
    merged_signals: Dict[str, Dict[str, Any]] = {}
    fetched_utc = _utc_now_iso()

    for idx, (local_p, remote_p, scope) in enumerate(targets):
        if idx > 0 and local_p is not None and not (local_p / "control").is_dir() and remote_p is None:
            continue
        st = fetch_cluster_state(
            run_dir=local_p,
            drive_remote=remote_p,
            heartbeat_interval_s=heartbeat_interval_s,
            lease_ttl_s=lease_ttl_s,
        )
        if idx == 0:
            fetched_utc = st.get("fetched_utc", fetched_utc)
        for n in st.get("nodes") or []:
            nid = str(n.get("node_id") or "")
            key = f"{scope}:{nid}" if (nid in merged_nodes and merged_nodes[nid].get("track") != n.get("track")) else nid
            prev = merged_nodes.get(key)
            if prev is None or str(n.get("heartbeat_utc") or "") >= str(prev.get("heartbeat_utc") or ""):
                merged_nodes[key] = n
        for le in st.get("leases") or []:
            trk = str(le.get("track") or scope)
            prev = merged_leases.get(trk)
            if prev is None or str(le.get("renewed_utc") or "") >= str(prev.get("renewed_utc") or ""):
                merged_leases[trk] = le
        for sig in st.get("signals") or []:
            sig_key = f"{sig.get('file')}:{sig.get('node_id')}"
            if sig_key not in merged_signals:
                merged_signals[sig_key] = sig

    return {
        "fetched_utc": fetched_utc,
        "run_dir": str(Path(run_dir).expanduser().resolve()) if run_dir else None,
        "drive_remote": drive_remote,
        "nodes": [merged_nodes[k] for k in sorted(merged_nodes)],
        "leases": [merged_leases[k] for k in sorted(merged_leases)],
        "signals": [merged_signals[k] for k in sorted(merged_signals)],
    }


def _handle_cluster_command(args: argparse.Namespace) -> Optional[int]:
    """Execute Kubernetes-style cluster control commands and return exit code, or None if not requested."""
    has_cmd = any(
        [
            args.status,
            args.watch,
            args.drain is not None,
            args.clear_drain is not None,
            args.cordon is not None,
            args.uncordon is not None,
        ]
    )
    if not has_cmd:
        return None

    eff_remote = _infer_cluster_drive_remote(
        args.run_dir, args.drive_remote, bool(args.no_drive), args.config
    )
    if not args.run_dir and not eff_remote:
        _log(
            "cluster",
            "ERROR: Specify --run-dir and/or --drive-remote (or --config) for cluster management commands.",
            stream=sys.stderr,
        )
        return 2

    hb_int = 30.0
    lease_ttl = 180.0
    if args.config:
        try:
            cfg_m, _ = load_toml_config(args.config)
            hb_int = float(cfg_m.monitor.heartbeat_interval_s)
            lease_ttl = float(cfg_m.monitor.lease_ttl_s)
        except Exception:
            pass

    if args.status:
        state = _fetch_unified_cluster_state(
            args.run_dir, eff_remote, heartbeat_interval_s=hb_int, lease_ttl_s=lease_ttl
        )
        print(json.dumps(state, indent=2) if args.status_json else format_cluster_table(state))
        return 0

    if args.watch:
        # Delegate single-root watch cleanly when no model sub-control dirs exist; else unified watch loop
        targets = _discover_control_targets(args.run_dir, eff_remote)
        has_sub_ctrl = any(p is not None and (p / "control").is_dir() for p, _, sc in targets if sc != "root")
        if not has_sub_ctrl and eff_remote is None:
            watch_cluster(
                run_dir=args.run_dir,
                drive_remote=None,
                interval_s=float(args.watch_interval),
                clear_screen=not bool(args.no_clear),
                heartbeat_interval_s=hb_int,
                lease_ttl_s=lease_ttl,
            )
            return 0
        try:
            while True:
                state = _fetch_unified_cluster_state(
                    args.run_dir, eff_remote, heartbeat_interval_s=hb_int, lease_ttl_s=lease_ttl
                )
                if not args.no_clear and sys.stdout.isatty():
                    sys.stdout.write("\033[2J\033[H")
                print(format_cluster_table(state), flush=True)
                time.sleep(max(0.2, float(args.watch_interval)))
        except KeyboardInterrupt:
            return 0

    targets = _discover_control_targets(args.run_dir, eff_remote)

    if args.drain is not None:
        results = []
        for local_p, remote_p, scope in targets:
            res = request_drain(
                local_p, node_id=args.drain, drive_remote=remote_p, reason=args.drain_reason
            )
            results.append({"scope": scope, **res})
        print(json.dumps({"action": "drain", "target": args.drain, "results": results}, indent=2))
        return 0

    if args.clear_drain is not None:
        results = []
        for local_p, remote_p, scope in targets:
            ok = clear_drain(local_p, node_id=args.clear_drain, drive_remote=remote_p)
            results.append({"scope": scope, "cleared": ok})
        print(json.dumps({"action": "clear-drain", "target": args.clear_drain, "results": results}, indent=2))
        return 0

    if args.cordon is not None:
        results = []
        for local_p, remote_p, scope in targets:
            res = request_cordon(
                local_p, node_id=args.cordon, drive_remote=remote_p, reason=args.cordon_reason
            )
            results.append({"scope": scope, **res})
        print(json.dumps({"action": "cordon", "target": args.cordon, "results": results}, indent=2))
        return 0

    if args.uncordon is not None:
        results = []
        for local_p, remote_p, scope in targets:
            ok = clear_cordon(local_p, node_id=args.uncordon, drive_remote=remote_p)
            results.append({"scope": scope, "cleared": ok})
        print(json.dumps({"action": "uncordon", "target": args.uncordon, "results": results}, indent=2))
        return 0

    return None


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
    takeover_stale: bool,
    drive_enabled: bool,
    drive_remote: Optional[str],
    node_id: str,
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
            script_path = _FINE_TUNING_DIR / "train_coarse.py"
            arch = "cnn" if model == "caevl" else "mixvpr"
            script_args.extend(["--arch", arch])
        elif model == "disk":
            script_path = _FINE_TUNING_DIR / "train_disk.py"
        elif model == "lightglue":
            script_path = _FINE_TUNING_DIR / "train_lightglue.py"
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
        if takeover_stale:
            script_args.append("--takeover-stale")
        if drive_enabled and drive_remote:
            script_args.extend(["--drive-remote", remote_join(drive_remote, model)])
        else:
            script_args.append("--no-drive")
        script_args.extend(["--node-id", sanitize_id(f"{node_id}-{model}")])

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
    """Render a crisp ASCII DAG diagram of data prep and coarse/fine track execution."""
    prep_lbl = "[prepare: SKIPPED]" if skip_prepare else "[prepare_region_data (lease=prepare)]"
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
    drive_enabled: bool,
    drive_remote: Optional[str],
    node_id: str,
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
    print("UNIFIED FINE-TUNING ORCHESTRATOR — DRY-RUN EXECUTION PLAN")
    print(sep)
    print(f"manifest_sha256 : {frozen_manifest['manifest_sha256']}")
    print(f"config_sha256   : {frozen_manifest['config_sha256']}")
    print(f"geo_sha256      : {frozen_manifest['geo_sha256']}")
    print(f"preset          : {cfg.preset} (seed={cfg.seed}, storage_mode={cfg.data_prep.storage_mode})")
    print(f"node_id         : {node_id}")
    print(f"map_dir         : {map_dir_display}")
    print(f"dem_dir         : {dem_dir_display or '(auto-discover inside map_dir)'}")
    print(f"work_dir        : {work_dir}")
    print(f"run_dir         : {run_dir}")
    print(f"drive_sync      : {drive_remote if (drive_enabled and drive_remote) else 'DISABLED'}")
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
    print(f"data_prepare    : {'SKIP (--skip-prepare)' if skip_prepare else ('FORCE (--force-prepare)' if force_prepare else 'IDEMPOTENT (fast-resume if cached)')}")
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

    def __init__(self, gdal_cache_mb: int, drain_timeout_s: float) -> None:
        self.gdal_cache_mb = int(gdal_cache_mb)
        self.drain_timeout_s = float(drain_timeout_s)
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
                    f"for emergency checkpointing & Drive drain...",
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

        # Enforce strict DISK -> LightGlue artifact handoff at runtime
        cmd = list(task["cmd"])
        if model == "lightglue" and "disk" in (task.get("depends_on") or []):
            expected_disk_pt = run_dir / "disk" / "exports" / "disk.pt"
            fallback_disk_pt = run_dir / "disk" / "disk.pt"
            if expected_disk_pt.is_file():
                resolved_pt = expected_disk_pt
            elif fallback_disk_pt.is_file():
                resolved_pt = fallback_disk_pt
                # Update --disk-weights argument in cmd to the resolved fallback path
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
        """Execute a track's ordered task list sequentially; halt remaining tasks on error."""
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
    """Locate production exports for all selected models and compute SHA-256 digests."""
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


def _upload_meta_file_once(
    run_dir: Path,
    local_file: Path,
    rel_remote: str,
    drive_remote: str,
    timeout_s: float = 45.0,
) -> bool:
    """Upload a single small orchestrator manifest JSON to Drive immediately via DriveCheckpointManager."""
    mgr = DriveCheckpointManager(
        run_dir=run_dir,
        drive_remote=drive_remote,
        drive_enabled=True,
        drain_timeout_s=timeout_s,
        max_retries=3,
        auto_atexit=False,
    )
    try:
        mgr.upload_file_now(local_file, rel_remote, priority=PRIORITY_META, coalesce=False)
        mgr.flush_and_close(timeout_s=timeout_s)
        return mgr.stats()["failed"] == 0
    except Exception as exc:
        _log("orchestrator", f"WARNING: failed to upload {rel_remote} to Drive: {exc}", stream=sys.stderr)
        return False


# ---- CLI Parser & Entrypoint ---------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="run_finetune.py",
        description=(
            "Unified UAV thermal-to-satellite fine-tuning orchestrator "
            "(10,000 km^2 data prep, CAEVL/MixVPR/DISK/LightGlue DAG, multi-GPU torchrun, cluster control)."
        ),
    )

    # Data & configuration arguments
    g_data = ap.add_argument_group("Data, Paths & Configuration")
    g_data.add_argument("--map-dir", default=None, help="Satellite + DEM raster directory (up to 10,000 km^2)")
    g_data.add_argument("--dem-dir", default=None, help="Optional separate DEM raster directory")
    g_data.add_argument("--work-dir", default=None, help="Prepared pyramids, DEM mmap, anchors, and shard cache dir")
    g_data.add_argument("--run-dir", default=None, help="Run outputs, checkpoints, exports, and control plane dir")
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

    # Execution & GPU partitioning arguments
    g_exec = ap.add_argument_group("Execution Mode & GPU Partitioning")
    mode_grp = g_exec.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--sequential",
        action="store_true",
        help="Run all selected tracks sequentially on all assigned GPUs (default)",
    )
    mode_grp.add_argument(
        "--parallel",
        action="store_true",
        help="Run coarse and fine tracks concurrently on disjoint GPU partitions",
    )
    g_exec.add_argument(
        "--gpu-map",
        default=None,
        help="Explicit per-track GPU assignment, e.g. 'coarse=0,1;fine=2,3'",
    )
    g_exec.add_argument(
        "--gpus",
        default=None,
        help="Comma-separated visible CUDA GPU IDs to use (e.g. '0,1,2,3'; default: all visible GPUs)",
    )
    prep_grp = g_exec.add_mutually_exclusive_group()
    prep_grp.add_argument("--skip-prepare", action="store_true", help="Skip data preparation (require existing work-dir)")
    prep_grp.add_argument("--force-prepare", action="store_true", help="Force full rebuild of prepared data artifacts")
    g_exec.add_argument("--resume", action="store_true", help="Resume models from latest local/Drive checkpoint")
    g_exec.add_argument("--takeover-stale", action="store_true", help="Allow taking over expired track/prepare leases")
    g_exec.add_argument("--drive-remote", default=None, help="Override rclone Drive remote root")
    g_exec.add_argument("--no-drive", action="store_true", help="Disable all Google Drive sync & remote heartbeats")
    g_exec.add_argument("--node-id", default=None, help="Explicit node ID for cluster heartbeats & leases")
    g_exec.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved execution plan, GPU assignment, DAG, and SHA-256 manifest without running training",
    )
    g_exec.add_argument(
        "--modal",
        action="store_true",
        help="Dispatch CPU data preparation and GPU training stages to Modal functions",
    )

    # Kubernetes-style cluster control flags
    g_k8s = ap.add_argument_group("Cluster Control Plane (Kubernetes-Style)")
    g_k8s.add_argument("--status", action="store_true", help="Print live kubectl-style cluster node & lease table")
    g_k8s.add_argument("--status-json", action="store_true", help="Output raw JSON with --status")
    g_k8s.add_argument("--watch", action="store_true", help="Continuously refresh live cluster status")
    g_k8s.add_argument("--watch-interval", type=float, default=10.0, help="Refresh period in seconds for --watch")
    g_k8s.add_argument("--no-clear", action="store_true", help="Disable ANSI screen clear during --watch")
    g_k8s.add_argument("--drain", metavar="NODE_ID|all", default=None, help="Emit graceful drain signal locally + Drive")
    g_k8s.add_argument("--drain-reason", default="manual_gpu_switch", help="Reason recorded in drain signal JSON")
    g_k8s.add_argument("--clear-drain", metavar="NODE_ID|all", default=None, help="Remove drain signal locally + Drive")
    g_k8s.add_argument("--cordon", metavar="NODE_ID", default=None, help="Cordon a node from starting new work")
    g_k8s.add_argument("--cordon-reason", default="manual_cordon", help="Reason recorded in cordon signal JSON")
    g_k8s.add_argument("--uncordon", metavar="NODE_ID", default=None, help="Remove cordon marker for a node")

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_argparser()
    args = ap.parse_args(argv)

    # 1. Handle Kubernetes-style cluster management flags first
    cluster_rc = _handle_cluster_command(args)
    if cluster_rc is not None:
        return cluster_rc

    # 2. Parse models and merge RunConfig + GeoRegionConfig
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
    if args.no_drive:
        cli_overrides["checkpoint.drive_enabled"] = False
        cli_overrides["monitor.sync_heartbeat_to_drive"] = False
    elif args.drive_remote is not None:
        cli_overrides["checkpoint.drive_remote"] = str(args.drive_remote).strip()
        cli_overrides["checkpoint.drive_enabled"] = True

    if args.modal and not args.dry_run:
        from fine_tuning.modal_app import run_pipeline_on_modal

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
            takeover_stale=bool(args.takeover_stale),
            drive_remote=args.drive_remote,
            no_drive=bool(args.no_drive) or (args.drive_remote is None),
            node_id=args.node_id,
        )

    try:
        cfg, geo_cfg = load_toml_config(args.config, cli_overrides=cli_overrides)
    except Exception as exc:
        _log("orchestrator", f"ERROR loading config: {exc}", stream=sys.stderr)
        return 2

    drive_enabled = bool(cfg.checkpoint.drive_enabled) and not bool(args.no_drive)
    drive_remote = str(cfg.checkpoint.drive_remote).strip() if (drive_enabled and cfg.checkpoint.drive_remote) else None
    if not drive_remote:
        drive_enabled = False

    node_id = sanitize_id(args.node_id or default_node_id())

    # Resolve run_dir, work_dir, map_dir, dem_dir
    if args.run_dir:
        run_dir = Path(args.run_dir).expanduser().resolve()
    elif args.dry_run:
        run_dir = (Path.cwd() / "runs" / sanitize_id(cfg.run_name)).resolve()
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

    # 3. Resolve GPU partitioning & execution mode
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

    # 4. Build exact task commands & frozen SHA-256 manifest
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
        takeover_stale=bool(args.takeover_stale),
        drive_enabled=drive_enabled,
        drive_remote=drive_remote,
        node_id=node_id,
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
        takeover_stale=bool(args.takeover_stale),
        drive_enabled=drive_enabled,
        drive_remote=drive_remote,
        node_id=node_id,
        reserved_ports=reserved_ports,
    )

    frozen_manifest = build_frozen_manifest(cfg, geo_cfg, toml_path=args.config)
    frozen_manifest["orchestrator_plan"] = {
        "created_utc": _utc_now_iso(),
        "node_id": node_id,
        "models": selected_models,
        "requested_mode": requested_mode,
        "effective_mode": effective_mode,
        "visible_gpus": visible_gpus,
        "track_gpus": track_gpus,
        "skip_prepare": bool(args.skip_prepare),
        "force_prepare": bool(args.force_prepare),
        "work_dir": str(work_dir),
        "run_dir": str(run_dir),
        "drive_enabled": drive_enabled,
        "drive_remote": drive_remote,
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
            drive_enabled=drive_enabled,
            drive_remote=drive_remote,
            node_id=node_id,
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

    # ---- Live Execution --------------------------------------------------------------------------
    for note in notes:
        _log("orchestrator", note)

    run_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    set_single_thread_env(cfg.data_prep.gdal_cache_mb)

    # Step 1: Freeze run_manifest.json into run_dir (and push immediately to Drive if enabled)
    manifest_path = run_dir / "run_manifest.json"
    atomic_write_json(manifest_path, frozen_manifest)
    _log(
        "orchestrator",
        f"Frozen run_manifest.json written (manifest_sha256={frozen_manifest['manifest_sha256'][:16]}...)",
    )
    if drive_enabled and drive_remote:
        _upload_meta_file_once(run_dir, manifest_path, "run_manifest.json", drive_remote)

    # Step 2: Data readiness (acquire 'prepare' lease via NodeHeartbeatAgent)
    if not args.skip_prepare:
        if not os.path.isdir(eff_map_dir):
            _log("orchestrator", f"ERROR: --map-dir does not exist: {eff_map_dir}", stream=sys.stderr)
            return 2

        sync_hb = bool(cfg.monitor.sync_heartbeat_to_drive) and drive_enabled
        prep_agent = NodeHeartbeatAgent(
            run_dir=run_dir,
            node_id=f"{node_id}-prep",
            drive_remote=drive_remote,
            drive_enabled=sync_hb,
            track="prepare",
            stage="prepare_region_data",
            heartbeat_interval_s=float(cfg.monitor.heartbeat_interval_s),
            lease_ttl_s=float(cfg.monitor.lease_ttl_s),
            install_signals=False,
        )
        cordon_reason = prep_agent.is_cordoned(check_remote=sync_hb)
        if cordon_reason is not None:
            _log(
                "orchestrator",
                f"ERROR: Node {prep_agent.node_id!r} is cordoned ({cordon_reason}); aborting.",
                stream=sys.stderr,
            )
            return 3

        if not prep_agent.acquire_lease("prepare", takeover_stale=bool(args.takeover_stale)):
            _log(
                "orchestrator",
                "ERROR: 'prepare' lease is actively held by another live node. "
                "Inspect with `--status` or pass `--takeover-stale` once expired.",
                stream=sys.stderr,
            )
            return 4

        prep_agent.start_background_heartbeat()
        prep_agent.update_metrics(stage="prepare_region_data", status="RUNNING")
        try:
            _log("prepare", f"Running prepare_region_data(map_dir={eff_map_dir}, work_dir={work_dir})")
            prep_summary = prepare_region_data(
                map_dir=eff_map_dir,
                work_dir=str(work_dir),
                cfg=cfg,
                geo_cfg=geo_cfg,
                dem_dir=eff_dem_dir,
                force=bool(args.force_prepare),
                log=lambda m: _log("prepare", m),
            )
            prep_agent.update_metrics(
                stage="done",
                step=int(prep_summary.get("n_anchors_total", 0)),
                status="COMPLETED",
            )
            prep_agent.release_lease(final_status="COMPLETED")
        except KeyboardInterrupt:
            prep_agent.release_lease(final_status="PREEMPTED", error="KeyboardInterrupt")
            return 130
        except Exception as exc:
            prep_agent.release_lease(final_status="FAILED", error=str(exc))
            _log("prepare", f"ERROR: prepare_region_data failed: {exc}", stream=sys.stderr)
            return 1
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

    # Step 3-5: Launch Coarse & Fine tracks sequentially or in parallel
    _log(
        "orchestrator",
        f"Starting training DAG (mode={effective_mode}, models={selected_models}, track_gpus={track_gpus})",
    )
    runner = _OrchestratorRunner(
        gdal_cache_mb=int(cfg.data_prep.gdal_cache_mb),
        drain_timeout_s=float(cfg.checkpoint.drain_timeout_s),
    )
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

    # Step 6: Write <run_dir>/final_exports_manifest.json with SHA-256 digests of production exports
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

    if drive_enabled and drive_remote:
        _upload_meta_file_once(run_dir, final_manifest_path, "final_exports_manifest.json", drive_remote)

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
