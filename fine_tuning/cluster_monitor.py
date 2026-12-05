"""Kubernetes-style cluster monitoring, lease ownership, and graceful GPU switching.

Zero-daemon-dependency control plane stored under `<run_dir>/control/` and
optionally mirrored to `<drive_remote>/control/` via rclone:
  - nodes/<node_id>.json      Live node + GPU health heartbeat
  - leases/<track>.json       Single-writer track ownership lease with TTL
  - signals/drain_<id>.json   Graceful drain signals (or drain_all.json)
  - signals/cordon_<id>.json  Scheduling cordon markers

Works both locally and across remote GPU servers / notebooks via rclone.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

try:
    from .checkpoint_drive import atomic_write_json, install_signal_handlers, remote_join
except ImportError:
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from checkpoint_drive import atomic_write_json, install_signal_handlers, remote_join  # type: ignore

VALID_STATUSES = (
    "STARTING",
    "RUNNING",
    "READY",
    "DRAINING",
    "PREEMPTED",
    "COMPLETED",
    "FAILED",
)
_TERMINAL_STATUSES = frozenset({"PREEMPTED", "COMPLETED", "FAILED"})
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _utc_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def _format_utc(dt: _dt.datetime) -> str:
    return dt.astimezone(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_utc(value: Optional[str]) -> Optional[_dt.datetime]:
    if not value or not isinstance(value, str):
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = _dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo= _dt.timezone.utc)
    return dt.astimezone(_dt.timezone.utc)


def sanitize_id(raw: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", str(raw).strip()).strip("._-")
    return cleaned or "node"


def default_node_id() -> str:
    host = socket.gethostname().split(".")[0]
    return sanitize_id(f"{host}-{os.getpid()}")


def _parse_optional_number(raw: str, cast: Any) -> Optional[Any]:
    s = raw.strip()
    if not s or s.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]", "NONE"):
        return None
    try:
        return cast(float(s))
    except ValueError:
        return None


def _probe_via_nvidia_smi() -> Optional[List[Dict[str, Any]]]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,uuid",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3.0, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    rows: List[Tuple[str, Dict[str, Any]]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        idx = _parse_optional_number(parts[0], int)
        if idx is None:
            continue
        uuid = parts[6] if len(parts) >= 7 else ""
        rows.append(
            (
                uuid,
                {
                    "index": int(idx),
                    "name": parts[1],
                    "util_pct": _parse_optional_number(parts[2], float),
                    "vram_used_mb": _parse_optional_number(parts[3], int),
                    "vram_total_mb": _parse_optional_number(parts[4], int),
                    "temp_c": _parse_optional_number(parts[5], int),
                },
            )
        )
    if not rows:
        return None

    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None:
        vis_s = vis.strip()
        if vis_s == "" or vis_s == "-1":
            return []
        tokens = [t.strip() for t in vis_s.split(",") if t.strip()]
        by_idx = {str(item["index"]): item for _, item in rows}
        by_uuid = {u: item for u, item in rows if u}
        filtered: List[Dict[str, Any]] = []
        for tok in tokens:
            if tok in by_idx:
                filtered.append(by_idx[tok])
            elif tok in by_uuid:
                filtered.append(by_uuid[tok])
        if filtered:
            return filtered
    return [item for _, item in rows]


def _probe_via_torch_cuda() -> List[Dict[str, Any]]:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None and vis.strip() in ("", "-1"):
        return []
    try:
        import torch
    except Exception:
        return []
    try:
        if not torch.cuda.is_available():
            return []
        count = int(torch.cuda.device_count())
    except Exception:
        return []

    gpus: List[Dict[str, Any]] = []
    for i in range(count):
        name = f"cuda:{i}"
        vram_used_mb: Optional[int] = None
        vram_total_mb: Optional[int] = None
        try:
            name = str(torch.cuda.get_device_name(i))
        except Exception:
            pass
        try:
            free_b, total_b = torch.cuda.mem_get_info(i)
            vram_total_mb = int(total_b // (1024 * 1024))
            vram_used_mb = int((total_b - free_b) // (1024 * 1024))
        except Exception:
            try:
                props = torch.cuda.get_device_properties(i)
                vram_total_mb = int(props.total_memory // (1024 * 1024))
                vram_used_mb = int(torch.cuda.memory_allocated(i) // (1024 * 1024))
            except Exception:
                pass
        gpus.append(
            {
                "index": i,
                "name": name,
                "util_pct": None,
                "vram_used_mb": vram_used_mb,
                "vram_total_mb": vram_total_mb,
                "temp_c": None,
            }
        )
    return gpus


def probe_local_gpus() -> List[Dict[str, Any]]:
    """Safely probe local GPU telemetry via nvidia-smi with torch.cuda fallback.

    Never raises, even when NVML has a driver/library mismatch or no GPUs exist.
    """
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None and vis.strip() in ("", "-1"):
        return []
    smi = _probe_via_nvidia_smi()
    if smi is not None:
        return smi
    return _probe_via_torch_cuda()


# ---- rclone control-plane helpers -------------------------------------------


def _run_rclone(rclone_bin: str, args: Sequence[str], *, timeout_s: float = 25.0) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            [rclone_bin, *args],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(args=[rclone_bin, *args], returncode=1, stdout="", stderr=str(exc))


def _rclone_put_json(
    rclone_bin: str,
    drive_remote: str,
    rel_path: str,
    payload: Dict[str, Any],
    *,
    timeout_s: float = 25.0,
) -> bool:
    """Atomically write a small JSON file to remote via .part -> moveto."""
    remote_final = remote_join(drive_remote, rel_path)
    remote_part = f"{remote_final}.{os.getpid()}.{threading.get_ident()}.part"
    fd, tmp_name = tempfile.mkstemp(prefix="sd_ctrl_", suffix=".json")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        atomic_write_json(tmp_path, payload)
        p1 = _run_rclone(
            rclone_bin,
            ["copyto", str(tmp_path), remote_part, "--retries", "2", "--low-level-retries", "5"],
            timeout_s=timeout_s,
        )
        if p1.returncode != 0:
            return False
        p2 = _run_rclone(rclone_bin, ["moveto", remote_part, remote_final], timeout_s=timeout_s)
        return p2.returncode == 0
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _rclone_cat_json(
    rclone_bin: str,
    drive_remote: str,
    rel_path: str,
    *,
    timeout_s: float = 20.0,
) -> Optional[Dict[str, Any]]:
    remote_path = remote_join(drive_remote, rel_path)
    proc = _run_rclone(rclone_bin, ["cat", remote_path], timeout_s=timeout_s)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        data = json.loads(proc.stdout)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def _rclone_delete_file(
    rclone_bin: str,
    drive_remote: str,
    rel_path: str,
    *,
    timeout_s: float = 20.0,
) -> bool:
    remote_path = remote_join(drive_remote, rel_path)
    proc = _run_rclone(rclone_bin, ["deletefile", remote_path], timeout_s=timeout_s)
    return proc.returncode == 0


def _read_local_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _newer_record(
    a: Optional[Dict[str, Any]],
    b: Optional[Dict[str, Any]],
    ts_keys: Sequence[str],
) -> Optional[Dict[str, Any]]:
    if a is None:
        return b
    if b is None:
        return a

    def _ts(rec: Dict[str, Any]) -> float:
        for k in ts_keys:
            dt = _parse_utc(rec.get(k))
            if dt is not None:
                return dt.timestamp()
        return -1.0

    return b if _ts(b) > _ts(a) else a


# ---- Node Heartbeat & Lease Agent -------------------------------------------


class NodeHeartbeatAgent:
    """Kubernetes-inspired per-node heartbeat, lease manager, and drain listener."""

    def __init__(
        self,
        run_dir: Union[str, Path],
        node_id: Optional[str] = None,
        *,
        drive_remote: Optional[str] = None,
        drive_enabled: bool = True,
        track: str = "default",
        stage: str = "init",
        heartbeat_interval_s: float = 30.0,
        lease_ttl_s: float = 120.0,
        rclone_bin: str = "rclone",
        install_signals: bool = False,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.control_dir = self.run_dir / "control"
        self.nodes_dir = self.control_dir / "nodes"
        self.leases_dir = self.control_dir / "leases"
        self.signals_dir = self.control_dir / "signals"
        for d in (self.nodes_dir, self.leases_dir, self.signals_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.node_id = sanitize_id(node_id or default_node_id())
        self.hostname = socket.gethostname()
        self.pid = os.getpid()
        self.drive_remote: Optional[str] = (
            str(drive_remote).strip() if drive_remote and str(drive_remote).strip() else None
        )
        self.drive_enabled = bool(drive_enabled and self.drive_remote is not None)
        self.heartbeat_interval_s = max(0.05, float(heartbeat_interval_s))
        self.lease_ttl_s = max(self.heartbeat_interval_s * 1.5, float(lease_ttl_s))
        self.rclone_bin = str(rclone_bin)

        self._lock = threading.Lock()
        self._remote_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._started_utc = _format_utc(_utc_now())
        self._track = sanitize_id(track)
        self._lease_held = False
        self._lease_track: Optional[str] = None
        self._lease_acquired_utc: Optional[str] = None
        self._lease_expires_utc: Optional[str] = None
        self._lease_previous_owner: Optional[str] = None

        self._signal_drain_reason: Optional[str] = None
        self._cached_remote_drain: Optional[str] = None
        self._last_remote_signal_poll = 0.0

        self._metrics: Dict[str, Any] = {
            "track": self._track,
            "stage": str(stage),
            "step": 0,
            "seen": 0,
            "total_steps": None,
            "eta_s": None,
            "samples_per_s": None,
            "loss": None,
            "val_score": None,
            "last_ckpt": None,
            "status": "STARTING",
        }
        self._first_step_ts: Optional[Tuple[float, int]] = None

        if install_signals:
            self.install_signal_handlers()

    def __enter__(self) -> "NodeHeartbeatAgent":
        return self

    def __exit__(self, exc_type: Any, exc: Any, _tb: Any) -> None:
        if exc_type is not None:
            self.release_lease(final_status="FAILED", error=str(exc))
        elif self._lease_held or (self._thread is not None and self._thread.is_alive()):
            self.release_lease(final_status="COMPLETED")

    def install_signal_handlers(
        self,
        *,
        signals_to_handle: Sequence[int] = (signal.SIGTERM, signal.SIGINT),
    ) -> Dict[int, Any]:
        """Install SIGTERM/SIGINT handlers that trigger should_drain() cleanly."""

        def _on_sig(signum: int) -> None:
            try:
                sig_name = signal.Signals(signum).name
            except ValueError:
                sig_name = str(signum)
            self._signal_drain_reason = f"signal:{sig_name}"

        return install_signal_handlers(_on_sig, signals_to_handle=signals_to_handle)

    def _lease_rel(self, track: str) -> str:
        return f"control/leases/{sanitize_id(track)}.json"

    def _node_rel(self) -> str:
        return f"control/nodes/{self.node_id}.json"

    def _sync_json_remote(self, rel_path: str, payload: Dict[str, Any]) -> bool:
        if not self.drive_enabled or not self.drive_remote:
            return False
        with self._remote_lock:
            return _rclone_put_json(self.rclone_bin, self.drive_remote, rel_path, payload)

    def _read_effective_lease(self, track: str) -> Optional[Dict[str, Any]]:
        rel = self._lease_rel(track)
        local_rec = _read_local_json(self.run_dir / rel)
        remote_rec = None
        if self.drive_enabled and self.drive_remote:
            with self._remote_lock:
                remote_rec = _rclone_cat_json(self.rclone_bin, self.drive_remote, rel)
        return _newer_record(local_rec, remote_rec, ("renewed_utc", "acquired_utc", "released_utc"))

    def acquire_lease(
        self,
        track: Optional[str] = None,
        takeover_stale: bool = True,
        *,
        force: bool = False,
    ) -> bool:
        """Acquire exclusive track lease across local + Drive; refuse if another live node holds it."""
        t_name = sanitize_id(track or self._track)
        now = _utc_now()
        existing = self._read_effective_lease(t_name)
        previous_owner: Optional[str] = None

        if existing is not None and not force:
            owner = str(existing.get("owner_node_id") or "")
            state = str(existing.get("state") or "").upper()
            previous_owner = owner or None
            if owner and owner != self.node_id and state == "ACTIVE":
                exp_dt = _parse_utc(existing.get("lease_expires_utc"))
                is_expired = exp_dt is not None and now >= exp_dt
                if not is_expired:
                    return False
                if not takeover_stale:
                    return False

        gpus = probe_local_gpus()
        now_iso = _format_utc(now)
        exp_iso = _format_utc(now + _dt.timedelta(seconds=self.lease_ttl_s))
        lease_doc: Dict[str, Any] = {
            "track": t_name,
            "owner_node_id": self.node_id,
            "hostname": self.hostname,
            "pid": self.pid,
            "gpus": gpus,
            "acquired_utc": now_iso,
            "renewed_utc": now_iso,
            "lease_expires_utc": exp_iso,
            "state": "ACTIVE",
        }
        if previous_owner and previous_owner != self.node_id:
            lease_doc["previous_owner"] = previous_owner

        rel = self._lease_rel(t_name)
        atomic_write_json(self.run_dir / rel, lease_doc)
        if self.drive_enabled and self.drive_remote:
            synced = self._sync_json_remote(rel, lease_doc)
            if synced:
                # Re-read remote to guard against simultaneous split-brain acquisition
                with self._remote_lock:
                    verify = _rclone_cat_json(self.rclone_bin, self.drive_remote, rel)
                if verify is not None and verify.get("owner_node_id") != self.node_id:
                    return False

        with self._lock:
            self._track = t_name
            self._metrics["track"] = t_name
            self._lease_held = True
            self._lease_track = t_name
            self._lease_acquired_utc = now_iso
            self._lease_expires_utc = exp_iso
            self._lease_previous_owner = previous_owner if (previous_owner and previous_owner != self.node_id) else None

        # Emit initial node registration immediately
        self.beat_once(gpus=gpus)
        return True

    def update_metrics(
        self,
        *,
        track: Optional[str] = None,
        stage: Optional[str] = None,
        step: Optional[int] = None,
        seen: Optional[int] = None,
        total_steps: Optional[int] = None,
        eta_s: Optional[float] = None,
        samples_per_s: Optional[float] = None,
        loss: Optional[float] = None,
        val_score: Optional[float] = None,
        last_ckpt: Optional[str] = None,
        status: Optional[str] = None,
    ) -> None:
        """Non-blocking metric update consumed on the next heartbeat tick."""
        now_mono = time.monotonic()
        with self._lock:
            if track is not None:
                self._track = sanitize_id(track)
                self._metrics["track"] = self._track
            if stage is not None:
                self._metrics["stage"] = str(stage)
            if step is not None:
                step_i = int(step)
                self._metrics["step"] = step_i
                if self._first_step_ts is None:
                    self._first_step_ts = (now_mono, step_i)
                if status is None and self._metrics.get("status") == "STARTING":
                    self._metrics["status"] = "RUNNING"
            if seen is not None:
                self._metrics["seen"] = int(seen)
            if total_steps is not None:
                self._metrics["total_steps"] = int(total_steps)
            if samples_per_s is not None:
                self._metrics["samples_per_s"] = float(samples_per_s)
            if loss is not None:
                self._metrics["loss"] = float(loss)
            if val_score is not None:
                self._metrics["val_score"] = float(val_score)
            if last_ckpt is not None:
                self._metrics["last_ckpt"] = str(last_ckpt)
            if status is not None:
                self._metrics["status"] = str(status)

            if eta_s is not None:
                self._metrics["eta_s"] = float(eta_s)
            else:
                cur_step = self._metrics.get("step")
                tot = self._metrics.get("total_steps")
                if (
                    cur_step is not None
                    and tot is not None
                    and tot > cur_step
                    and self._first_step_ts is not None
                ):
                    dt = now_mono - self._first_step_ts[0]
                    ds = cur_step - self._first_step_ts[1]
                    if dt > 0.5 and ds > 0:
                        self._metrics["eta_s"] = round((tot - cur_step) * (dt / ds), 1)

    def _poll_remote_drain(self) -> Optional[str]:
        if not self.drive_enabled or not self.drive_remote:
            return None
        for rel in (f"control/signals/drain_{self.node_id}.json", "control/signals/drain_all.json"):
            with self._remote_lock:
                rec = _rclone_cat_json(self.rclone_bin, self.drive_remote, rel)
            if rec is not None:
                reason = str(rec.get("reason") or "remote_drain")
                self._cached_remote_drain = reason
                return reason
        self._cached_remote_drain = None
        return None

    def beat_once(self, *, gpus: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Write node heartbeat JSON, renew active lease, sync to Drive, and poll drain signals."""
        gpu_info = probe_local_gpus() if gpus is None else gpus
        now = _utc_now()
        now_iso = _format_utc(now)
        exp_iso = _format_utc(now + _dt.timedelta(seconds=self.lease_ttl_s))

        with self._lock:
            snap = dict(self._metrics)
            lease_held = self._lease_held
            lease_track = self._lease_track
            lease_acq = self._lease_acquired_utc
            lease_prev = self._lease_previous_owner
            status = str(snap.get("status") or "RUNNING")
            if lease_held and status not in _TERMINAL_STATUSES:
                self._lease_expires_utc = exp_iso
            cur_exp = self._lease_expires_utc

        node_doc: Dict[str, Any] = {
            "node_id": self.node_id,
            "hostname": self.hostname,
            "pid": self.pid,
            "gpus": gpu_info,
            "track": snap.get("track"),
            "stage": snap.get("stage"),
            "step": snap.get("step"),
            "seen": snap.get("seen"),
            "total_steps": snap.get("total_steps"),
            "eta_s": snap.get("eta_s"),
            "samples_per_s": snap.get("samples_per_s"),
            "loss": snap.get("loss"),
            "val_score": snap.get("val_score"),
            "last_ckpt": snap.get("last_ckpt"),
            "status": status,
            "lease_expires_utc": cur_exp,
            "heartbeat_utc": now_iso,
            "started_utc": self._started_utc,
        }

        node_rel = self._node_rel()
        atomic_write_json(self.run_dir / node_rel, node_doc)

        lease_doc: Optional[Dict[str, Any]] = None
        lease_rel: Optional[str] = None
        if lease_held and lease_track and status not in _TERMINAL_STATUSES:
            lease_rel = self._lease_rel(lease_track)
            lease_doc = {
                "track": lease_track,
                "owner_node_id": self.node_id,
                "hostname": self.hostname,
                "pid": self.pid,
                "gpus": gpu_info,
                "acquired_utc": lease_acq or now_iso,
                "renewed_utc": now_iso,
                "lease_expires_utc": exp_iso,
                "state": "ACTIVE",
            }
            if lease_prev:
                lease_doc["previous_owner"] = lease_prev
            atomic_write_json(self.run_dir / lease_rel, lease_doc)

        if self.drive_enabled and self.drive_remote:
            self._sync_json_remote(node_rel, node_doc)
            if lease_rel is not None and lease_doc is not None:
                self._sync_json_remote(lease_rel, lease_doc)
            self._poll_remote_drain()
            self._last_remote_signal_poll = time.monotonic()

        return node_doc

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.beat_once()
            except Exception:
                pass
            if self._stop_event.wait(self.heartbeat_interval_s):
                break

    def start_background_heartbeat(self) -> None:
        """Start daemon background thread emitting heartbeats and renewing leases every interval_s."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._heartbeat_loop,
                name=f"node-heartbeat-{self.node_id}",
                daemon=True,
            )
            self._thread.start()

    def stop_background_heartbeat(self, timeout_s: float = 10.0) -> None:
        self._stop_event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout_s)

    def should_drain(self, *, check_remote: bool = False) -> Optional[str]:
        """Check POSIX stop signals, local drain files, and Drive drain signals; returns reason or None."""
        reason: Optional[str] = None
        if self._signal_drain_reason is not None:
            reason = self._signal_drain_reason

        if reason is None:
            for name in (f"drain_{self.node_id}.json", "drain_all.json"):
                rec = _read_local_json(self.signals_dir / name)
                if rec is not None:
                    reason = str(rec.get("reason") or name)
                    break

        if reason is None and self._cached_remote_drain is not None:
            reason = self._cached_remote_drain

        if reason is None and self.drive_enabled and self.drive_remote:
            bg_alive = self._thread is not None and self._thread.is_alive()
            now_mono = time.monotonic()
            need_poll = check_remote or (not bg_alive) or (
                now_mono - self._last_remote_signal_poll >= self.heartbeat_interval_s
            )
            if need_poll:
                reason = self._poll_remote_drain()
                self._last_remote_signal_poll = now_mono

        if reason is not None:
            with self._lock:
                if self._metrics.get("status") in ("STARTING", "RUNNING", "READY"):
                    self._metrics["status"] = "DRAINING"
        return reason

    def is_cordoned(self, *, check_remote: bool = False) -> Optional[str]:
        """Return cordon reason if signals/cordon_<node_id>.json is present locally or on Drive."""
        rel = f"control/signals/cordon_{self.node_id}.json"
        rec = _read_local_json(self.run_dir / rel)
        if rec is None and check_remote and self.drive_enabled and self.drive_remote:
            with self._remote_lock:
                rec = _rclone_cat_json(self.rclone_bin, self.drive_remote, rel)
        if rec is not None:
            return str(rec.get("reason") or "cordoned")
        return None

    def release_lease(self, final_status: str = "COMPLETED", *, error: Optional[str] = None) -> None:
        """Stop heartbeats, mark node terminal status, release lease locally and on Drive."""
        self.stop_background_heartbeat()
        now = _utc_now()
        now_iso = _format_utc(now)
        gpu_info = probe_local_gpus()

        with self._lock:
            self._metrics["status"] = str(final_status)
            snap = dict(self._metrics)
            lease_held = self._lease_held
            lease_track = self._lease_track
            lease_acq = self._lease_acquired_utc
            self._lease_held = False
            self._lease_expires_utc = now_iso

        node_doc: Dict[str, Any] = {
            "node_id": self.node_id,
            "hostname": self.hostname,
            "pid": self.pid,
            "gpus": gpu_info,
            "track": snap.get("track"),
            "stage": snap.get("stage"),
            "step": snap.get("step"),
            "seen": snap.get("seen"),
            "total_steps": snap.get("total_steps"),
            "eta_s": 0.0 if final_status == "COMPLETED" else snap.get("eta_s"),
            "samples_per_s": snap.get("samples_per_s"),
            "loss": snap.get("loss"),
            "val_score": snap.get("val_score"),
            "last_ckpt": snap.get("last_ckpt"),
            "status": str(final_status),
            "lease_expires_utc": now_iso,
            "heartbeat_utc": now_iso,
            "started_utc": self._started_utc,
        }
        if error:
            node_doc["error"] = str(error)[:500]

        node_rel = self._node_rel()
        atomic_write_json(self.run_dir / node_rel, node_doc)
        if self.drive_enabled and self.drive_remote:
            self._sync_json_remote(node_rel, node_doc)

        if lease_held and lease_track:
            lease_rel = self._lease_rel(lease_track)
            lease_doc: Dict[str, Any] = {
                "track": lease_track,
                "owner_node_id": self.node_id,
                "hostname": self.hostname,
                "pid": self.pid,
                "gpus": gpu_info,
                "acquired_utc": lease_acq or now_iso,
                "renewed_utc": now_iso,
                "released_utc": now_iso,
                "lease_expires_utc": now_iso,
                "state": "RELEASED",
                "final_status": str(final_status),
            }
            atomic_write_json(self.run_dir / lease_rel, lease_doc)
            if self.drive_enabled and self.drive_remote:
                self._sync_json_remote(lease_rel, lease_doc)


# ---- CLI Control & Status Functions -----------------------------------------


def request_drain(
    run_dir: Optional[Union[str, Path]],
    node_id: str = "all",
    drive_remote: Optional[str] = None,
    reason: str = "manual_gpu_switch",
    *,
    rclone_bin: str = "rclone",
) -> Dict[str, Any]:
    """Emit a graceful drain signal locally and push to Drive immediately."""
    target = sanitize_id(node_id)
    rel = f"control/signals/drain_{target}.json"
    doc: Dict[str, Any] = {
        "action": "drain",
        "node_id": target,
        "reason": str(reason),
        "requested_by": socket.gethostname(),
        "created_utc": _format_utc(_utc_now()),
    }
    if run_dir is not None:
        atomic_write_json(Path(run_dir) / rel, doc)
    remote_ok = False
    if drive_remote and str(drive_remote).strip():
        remote_ok = _rclone_put_json(rclone_bin, str(drive_remote).strip(), rel, doc)
    return {**doc, "rel_path": rel, "remote_synced": remote_ok}


def clear_drain(
    run_dir: Optional[Union[str, Path]],
    node_id: str = "all",
    drive_remote: Optional[str] = None,
    *,
    rclone_bin: str = "rclone",
) -> bool:
    """Remove a drain signal locally and from Drive."""
    target = sanitize_id(node_id)
    rel = f"control/signals/drain_{target}.json"
    removed = False
    if run_dir is not None:
        p = Path(run_dir) / rel
        if p.exists():
            try:
                p.unlink()
                removed = True
            except OSError:
                pass
    if drive_remote and str(drive_remote).strip():
        if _rclone_delete_file(rclone_bin, str(drive_remote).strip(), rel):
            removed = True
    return removed


def request_cordon(
    run_dir: Optional[Union[str, Path]],
    node_id: str,
    drive_remote: Optional[str] = None,
    reason: str = "manual_cordon",
    *,
    rclone_bin: str = "rclone",
) -> Dict[str, Any]:
    """Emit a cordon signal for a specific node locally and on Drive."""
    target = sanitize_id(node_id)
    rel = f"control/signals/cordon_{target}.json"
    doc: Dict[str, Any] = {
        "action": "cordon",
        "node_id": target,
        "reason": str(reason),
        "requested_by": socket.gethostname(),
        "created_utc": _format_utc(_utc_now()),
    }
    if run_dir is not None:
        atomic_write_json(Path(run_dir) / rel, doc)
    remote_ok = False
    if drive_remote and str(drive_remote).strip():
        remote_ok = _rclone_put_json(rclone_bin, str(drive_remote).strip(), rel, doc)
    return {**doc, "rel_path": rel, "remote_synced": remote_ok}


def clear_cordon(
    run_dir: Optional[Union[str, Path]],
    node_id: str,
    drive_remote: Optional[str] = None,
    *,
    rclone_bin: str = "rclone",
) -> bool:
    """Remove a cordon signal locally and from Drive."""
    target = sanitize_id(node_id)
    rel = f"control/signals/cordon_{target}.json"
    removed = False
    if run_dir is not None:
        p = Path(run_dir) / rel
        if p.exists():
            try:
                p.unlink()
                removed = True
            except OSError:
                pass
    if drive_remote and str(drive_remote).strip():
        if _rclone_delete_file(rclone_bin, str(drive_remote).strip(), rel):
            removed = True
    return removed


def _collect_control_tree(control_root: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    nodes: Dict[str, Dict[str, Any]] = {}
    leases: Dict[str, Dict[str, Any]] = {}
    signals: Dict[str, Dict[str, Any]] = {}
    for sub, target in (("nodes", nodes), ("leases", leases), ("signals", signals)):
        d = control_root / sub
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.json")):
            rec = _read_local_json(p)
            if rec is not None:
                target[p.name] = rec
    return nodes, leases, signals


def fetch_cluster_state(
    run_dir: Optional[Union[str, Path]] = None,
    drive_remote: Optional[str] = None,
    *,
    heartbeat_interval_s: float = 30.0,
    lease_ttl_s: float = 120.0,
    rclone_bin: str = "rclone",
) -> Dict[str, Any]:
    """Collect and merge nodes, leases, and signals from local run_dir and/or Drive remote."""
    now = _utc_now()
    nodes_map: Dict[str, Dict[str, Any]] = {}
    leases_map: Dict[str, Dict[str, Any]] = {}
    signals_map: Dict[str, Dict[str, Any]] = {}

    if run_dir is not None:
        l_nodes, l_leases, l_signals = _collect_control_tree(Path(run_dir) / "control")
        nodes_map.update(l_nodes)
        leases_map.update(l_leases)
        signals_map.update(l_signals)

    if drive_remote and str(drive_remote).strip():
        remote_ctrl = remote_join(str(drive_remote).strip(), "control")
        with tempfile.TemporaryDirectory(prefix="sd_ctrl_fetch_") as tmp_dir:
            proc = _run_rclone(
                rclone_bin,
                ["copy", remote_ctrl, tmp_dir, "--include", "*.json", "--retries", "2", "--low-level-retries", "5"],
                timeout_s=30.0,
            )
            if proc.returncode == 0:
                r_nodes, r_leases, r_signals = _collect_control_tree(Path(tmp_dir))
                for k, v in r_nodes.items():
                    merged = _newer_record(nodes_map.get(k), v, ("heartbeat_utc", "started_utc"))
                    if merged is not None:
                        nodes_map[k] = merged
                for k, v in r_leases.items():
                    merged = _newer_record(leases_map.get(k), v, ("renewed_utc", "released_utc", "acquired_utc"))
                    if merged is not None:
                        leases_map[k] = merged
                for k, v in r_signals.items():
                    merged = _newer_record(signals_map.get(k), v, ("created_utc",))
                    if merged is not None:
                        signals_map[k] = merged

    drain_all = "drain_all.json" in signals_map
    enriched_nodes: List[Dict[str, Any]] = []
    for fname in sorted(nodes_map):
        rec = dict(nodes_map[fname])
        nid = str(rec.get("node_id") or fname[:-5])
        status = str(rec.get("status") or "UNKNOWN").upper()
        hb_dt = _parse_utc(rec.get("heartbeat_utc"))
        exp_dt = _parse_utc(rec.get("lease_expires_utc"))
        age_s = max(0.0, (now - hb_dt).total_seconds()) if hb_dt is not None else float("inf")

        eff_ttl = float(lease_ttl_s)
        if hb_dt is not None and exp_dt is not None and status not in _TERMINAL_STATUSES:
            derived = (exp_dt - hb_dt).total_seconds()
            if derived > 0:
                eff_ttl = derived

        if status in _TERMINAL_STATUSES:
            liveness = "DONE"
        elif age_s > eff_ttl:
            liveness = "DEAD"
        elif age_s > 2.0 * float(heartbeat_interval_s):
            liveness = "STALE"
        else:
            liveness = "UP"

        rec["node_id"] = nid
        rec["status"] = status
        rec["heartbeat_age_s"] = round(age_s, 1) if age_s != float("inf") else None
        rec["liveness"] = liveness
        rec["drain_pending"] = bool(drain_all or f"drain_{nid}.json" in signals_map)
        rec["cordoned"] = bool(f"cordon_{nid}.json" in signals_map)
        enriched_nodes.append(rec)

    enriched_leases: List[Dict[str, Any]] = []
    for fname in sorted(leases_map):
        rec = dict(leases_map[fname])
        exp_dt = _parse_utc(rec.get("lease_expires_utc"))
        ren_dt = _parse_utc(rec.get("renewed_utc")) or _parse_utc(rec.get("acquired_utc"))
        state = str(rec.get("state") or "UNKNOWN").upper()
        rem_s = (exp_dt - now).total_seconds() if exp_dt is not None else 0.0
        ren_age_s = max(0.0, (now - ren_dt).total_seconds()) if ren_dt is not None else None
        rec["state"] = state
        rec["expired"] = bool(state == "ACTIVE" and exp_dt is not None and now >= exp_dt)
        rec["remaining_s"] = round(max(0.0, rem_s), 1) if state == "ACTIVE" else 0.0
        rec["renewed_age_s"] = round(ren_age_s, 1) if ren_age_s is not None else None
        enriched_leases.append(rec)

    enriched_signals: List[Dict[str, Any]] = []
    for fname in sorted(signals_map):
        rec = dict(signals_map[fname])
        cr_dt = _parse_utc(rec.get("created_utc"))
        rec["file"] = fname
        rec["age_s"] = round(max(0.0, (now - cr_dt).total_seconds()), 1) if cr_dt is not None else None
        enriched_signals.append(rec)

    return {
        "fetched_utc": _format_utc(now),
        "run_dir": str(run_dir) if run_dir is not None else None,
        "drive_remote": str(drive_remote).strip() if drive_remote and str(drive_remote).strip() else None,
        "nodes": enriched_nodes,
        "leases": enriched_leases,
        "signals": enriched_signals,
    }


def _fmt_duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "-"
    s = max(0, int(round(float(seconds))))
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


def _fmt_gpus(gpus: Any) -> str:
    if not isinstance(gpus, list) or not gpus:
        return "cpu"
    parts: List[str] = []
    for g in gpus:
        if not isinstance(g, dict):
            continue
        idx = g.get("index", 0)
        used = g.get("vram_used_mb")
        tot = g.get("vram_total_mb")
        temp = g.get("temp_c")
        util = g.get("util_pct")
        vram_s = f"{used / 1024.0:.1f}/{tot / 1024.0:.1f}G" if (used is not None and tot is not None) else "?G"
        extra: List[str] = []
        if util is not None:
            extra.append(f"{int(round(float(util)))}%")
        if temp is not None:
            extra.append(f"{int(round(float(temp)))}C")
        tail = (" " + " ".join(extra)) if extra else ""
        parts.append(f"g{idx}:{vram_s}{tail}")
    return ", ".join(parts) if parts else "cpu"


def _render_ascii_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    sep = "-+-".join("-" * w for w in widths)
    lines = [fmt.format(*headers), sep]
    for r in rows:
        lines.append(fmt.format(*r))
    return "\n".join(lines)


def format_cluster_table(state: Dict[str, Any]) -> str:
    """Format cluster state as kubectl-style ASCII tables (nodes, leases, signals)."""
    out: List[str] = []
    src_bits: List[str] = []
    if state.get("run_dir"):
        src_bits.append(f"local={state['run_dir']}")
    if state.get("drive_remote"):
        src_bits.append(f"remote={state['drive_remote']}")
    src_str = "  ".join(src_bits) if src_bits else "none"
    out.append(f"CLUSTER STATUS  utc={state.get('fetched_utc', '-')}  ({src_str})")
    out.append("")

    node_headers = [
        "NODE_ID",
        "STATUS",
        "LIVENESS",
        "GPUs (VRAM/TEMP)",
        "TRACK/STAGE",
        "STEP/ETA",
        "RATE",
        "LAST_CKPT",
        "HEARTBEAT_AGE",
    ]
    node_rows: List[List[str]] = []
    for n in state.get("nodes") or []:
        nid = str(n.get("node_id") or "-")
        if n.get("cordoned"):
            nid = f"{nid}[C]"
        status = str(n.get("status") or "-")
        if n.get("drain_pending") and status not in ("DRAINING", "PREEMPTED", "COMPLETED"):
            status = f"{status}(drain)"
        liveness = str(n.get("liveness") or "-")
        gpu_s = _fmt_gpus(n.get("gpus"))
        track_stage = f"{n.get('track') or '-'}/{n.get('stage') or '-'}"
        step = n.get("step")
        tot = n.get("total_steps")
        eta = _fmt_duration(n.get("eta_s"))
        step_s = f"{step}/{tot}" if (step is not None and tot is not None) else (str(step) if step is not None else "-")
        step_eta = f"{step_s} ({eta})" if eta != "-" else step_s
        rate = n.get("samples_per_s")
        rate_s = f"{float(rate):.1f}/s" if rate is not None else "-"
        ckpt = str(n.get("last_ckpt") or "-")
        age = _fmt_duration(n.get("heartbeat_age_s"))
        node_rows.append([nid, status, liveness, gpu_s, track_stage, step_eta, rate_s, ckpt, age])

    if node_rows:
        out.append(_render_ascii_table(node_headers, node_rows))
    else:
        out.append("(no nodes registered)")

    out.append("")
    out.append("ACTIVE LEASES")
    lease_headers = ["TRACK", "STATE", "OWNER", "HOST/PID", "EXPIRES_IN", "RENEWED_AGO"]
    lease_rows: List[List[str]] = []
    for le in state.get("leases") or []:
        st = str(le.get("state") or "-")
        if le.get("expired"):
            st = "EXPIRED"
        host_pid = f"{le.get('hostname') or '-'}:{le.get('pid') or '-'}"
        exp_in = _fmt_duration(le.get("remaining_s")) if st == "ACTIVE" else "-"
        ren_ago = _fmt_duration(le.get("renewed_age_s"))
        lease_rows.append(
            [
                str(le.get("track") or "-"),
                st,
                str(le.get("owner_node_id") or "-"),
                host_pid,
                exp_in,
                ren_ago,
            ]
        )

    if lease_rows:
        out.append(_render_ascii_table(lease_headers, lease_rows))
    else:
        out.append("(no leases)")

    sigs = state.get("signals") or []
    if sigs:
        out.append("")
        out.append("CONTROL SIGNALS")
        sig_headers = ["FILE", "ACTION", "TARGET", "REASON", "AGE"]
        sig_rows = [
            [
                str(s.get("file") or "-"),
                str(s.get("action") or "-"),
                str(s.get("node_id") or "-"),
                str(s.get("reason") or "-"),
                _fmt_duration(s.get("age_s")),
            ]
            for s in sigs
        ]
        out.append(_render_ascii_table(sig_headers, sig_rows))

    return "\n".join(out)


def watch_cluster(
    run_dir: Optional[Union[str, Path]] = None,
    drive_remote: Optional[str] = None,
    interval_s: float = 10.0,
    *,
    clear_screen: bool = True,
    max_iterations: Optional[int] = None,
    heartbeat_interval_s: float = 30.0,
    lease_ttl_s: float = 120.0,
    rclone_bin: str = "rclone",
) -> None:
    """Continuously poll and render cluster status until KeyboardInterrupt or max_iterations."""
    count = 0
    try:
        while True:
            state = fetch_cluster_state(
                run_dir=run_dir,
                drive_remote=drive_remote,
                heartbeat_interval_s=heartbeat_interval_s,
                lease_ttl_s=lease_ttl_s,
                rclone_bin=rclone_bin,
            )
            if clear_screen and sys.stdout.isatty():
                sys.stdout.write("\033[2J\033[H")
            print(format_cluster_table(state), flush=True)
            count += 1
            if max_iterations is not None and count >= max_iterations:
                break
            time.sleep(max(0.1, float(interval_s)))
    except KeyboardInterrupt:
        pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Fine-tuning cluster monitor, lease control, and GPU switching CLI.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status", help="Print kubectl-style cluster status table")
    p_st.add_argument("--run-dir", default=None)
    p_st.add_argument("--drive-remote", default=None)
    p_st.add_argument("--heartbeat-interval", type=float, default=30.0)
    p_st.add_argument("--lease-ttl", type=float, default=120.0)
    p_st.add_argument("--json", action="store_true", dest="as_json")
    p_st.add_argument("--rclone-bin", default="rclone")

    p_w = sub.add_parser("watch", help="Watch cluster status continuously")
    p_w.add_argument("--run-dir", default=None)
    p_w.add_argument("--drive-remote", default=None)
    p_w.add_argument("--interval", type=float, default=10.0)
    p_w.add_argument("--heartbeat-interval", type=float, default=30.0)
    p_w.add_argument("--lease-ttl", type=float, default=120.0)
    p_w.add_argument("--no-clear", action="store_true")
    p_w.add_argument("--rclone-bin", default="rclone")

    p_dr = sub.add_parser("drain", help="Request graceful checkpoint+flush+exit on a node (or 'all')")
    p_dr.add_argument("--run-dir", default=None)
    p_dr.add_argument("--drive-remote", default=None)
    p_dr.add_argument("--node", default="all")
    p_dr.add_argument("--reason", default="manual_gpu_switch")
    p_dr.add_argument("--rclone-bin", default="rclone")

    p_cd = sub.add_parser("clear-drain", help="Clear a drain signal")
    p_cd.add_argument("--run-dir", default=None)
    p_cd.add_argument("--drive-remote", default=None)
    p_cd.add_argument("--node", default="all")
    p_cd.add_argument("--rclone-bin", default="rclone")

    p_co = sub.add_parser("cordon", help="Cordon a specific node")
    p_co.add_argument("--run-dir", default=None)
    p_co.add_argument("--drive-remote", default=None)
    p_co.add_argument("--node", required=True)
    p_co.add_argument("--reason", default="manual_cordon")
    p_co.add_argument("--rclone-bin", default="rclone")

    p_uc = sub.add_parser("uncordon", help="Clear a node cordon")
    p_uc.add_argument("--run-dir", default=None)
    p_uc.add_argument("--drive-remote", default=None)
    p_uc.add_argument("--node", required=True)
    p_uc.add_argument("--rclone-bin", default="rclone")

    sub.add_parser("gpus", help="Print local GPU probe output as JSON")

    args = ap.parse_args(argv)
    if args.cmd == "gpus":
        print(json.dumps(probe_local_gpus(), indent=2))
        return 0
    if args.cmd == "status":
        state = fetch_cluster_state(
            run_dir=args.run_dir,
            drive_remote=args.drive_remote,
            heartbeat_interval_s=args.heartbeat_interval,
            lease_ttl_s=args.lease_ttl,
            rclone_bin=args.rclone_bin,
        )
        print(json.dumps(state, indent=2) if args.as_json else format_cluster_table(state))
        return 0
    if args.cmd == "watch":
        watch_cluster(
            run_dir=args.run_dir,
            drive_remote=args.drive_remote,
            interval_s=args.interval,
            clear_screen=not args.no_clear,
            heartbeat_interval_s=args.heartbeat_interval,
            lease_ttl_s=args.lease_ttl,
            rclone_bin=args.rclone_bin,
        )
        return 0
    if args.cmd == "drain":
        res = request_drain(
            args.run_dir, node_id=args.node, drive_remote=args.drive_remote, reason=args.reason, rclone_bin=args.rclone_bin
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "clear-drain":
        ok = clear_drain(args.run_dir, node_id=args.node, drive_remote=args.drive_remote, rclone_bin=args.rclone_bin)
        print(json.dumps({"cleared": ok, "node_id": args.node}))
        return 0
    if args.cmd == "cordon":
        res = request_cordon(
            args.run_dir, node_id=args.node, drive_remote=args.drive_remote, reason=args.reason, rclone_bin=args.rclone_bin
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "uncordon":
        ok = clear_cordon(args.run_dir, node_id=args.node, drive_remote=args.drive_remote, rclone_bin=args.rclone_bin)
        print(json.dumps({"cleared": ok, "node_id": args.node}))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
