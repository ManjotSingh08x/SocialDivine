"""Atomic local checkpointing and serialized Google Drive synchronization.

Provides crash-safe checkpoint writes (temp file -> fsync -> os.replace + SHA-256
sidecars), immutable hardlink staging snapshots, a single serialized background
rclone worker thread (eliminating concurrent duplicate-file races on Google Drive),
remote atomic staging (.part -> moveto -> lsjson --hash -> .sha256 -> latest.json),
receipt-gated local pruning, and bidirectional resume resolution.
"""
from __future__ import annotations

import atexit
import dataclasses
import datetime as _dt
import hashlib
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

PRIORITY_BEST = 1
PRIORITY_MILESTONE = 2
PRIORITY_LATEST = 3
PRIORITY_META = 4
_PRIORITY_SHUTDOWN = 999

_CKPT_STEP_RE = re.compile(r"^ckpt_step(\d+)\.pt$")
_ACTIVE_MANAGERS: "weakref.WeakSet[DriveCheckpointManager]" = weakref.WeakSet()
_ATEXIT_REGISTERED = False


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except Exception:
            pass
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _fsync_dir(dir_path: Path) -> None:
    """Best-effort directory fsync for rename durability on POSIX filesystems."""
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def sha256_file(path: Union[str, Path]) -> str:
    """Streaming SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hashes_file(path: Union[str, Path]) -> Tuple[str, str, int]:
    """Single-pass streaming (sha256_hex, md5_hex, size_bytes) for a file."""
    h256 = hashlib.sha256()
    hmd5 = hashlib.md5()
    size = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h256.update(chunk)
            hmd5.update(chunk)
            size += len(chunk)
    return h256.hexdigest(), hmd5.hexdigest(), size


def read_sha256_sidecar(path: Union[str, Path]) -> Optional[str]:
    """Read a '<hex>  <filename>' or '<hex>' .sha256 sidecar file."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        text = p.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not text:
        return None
    token = text.split()[0].strip().lower()
    if len(token) == 64 and all(c in "0123456789abcdef" for c in token):
        return token
    return None


def atomic_write_text(path: Union[str, Path], text: str) -> None:
    """Atomically write UTF-8 text via .{name}.{pid}.{tid}.tmp -> fsync -> os.replace."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
        _fsync_dir(dst.parent)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def atomic_write_json(path: Union[str, Path], data: Dict[str, Any], *, indent: int = 2) -> None:
    """Atomically write a JSON dictionary via .{pid}.tmp -> fsync -> os.replace."""
    text = json.dumps(data, indent=indent, sort_keys=False, default=_json_default) + "\n"
    atomic_write_text(path, text)


def atomic_torch_save(payload: Any, path: Union[str, Path]) -> str:
    """Atomically save a PyTorch payload via .{pid}.tmp -> fsync -> os.replace, write .sha256, return hex digest."""
    import torch

    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
        _fsync_dir(dst.parent)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise
    digest = sha256_file(dst)
    atomic_write_text(Path(f"{dst}.sha256"), f"{digest}  {dst.name}\n")
    return digest


def _atomic_link_or_copy(src: Path, dst: Path) -> None:
    """Atomically replace dst with a hardlink to src (falling back to copy across devices/FS)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        if tmp.exists():
            tmp.unlink()
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copy2(src, tmp)
            with open(tmp, "rb") as f:
                os.fsync(f.fileno())
        os.replace(tmp, dst)
        _fsync_dir(dst.parent)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def remote_join(remote_root: str, rel_path: str) -> str:
    """Join an rclone remote root ('gdrive:dir', 'gdrive:', or '/local/dir') with a relative path."""
    root = str(remote_root).strip()
    rel = str(rel_path).replace("\\", "/").lstrip("/")
    if not rel:
        return root
    if root.endswith(":"):
        return f"{root}{rel}"
    return f"{root.rstrip('/')}/{rel}"


def install_signal_handlers(
    on_stop_cb: Optional[Callable[[int], None]] = None,
    *,
    signals_to_handle: Sequence[int] = (signal.SIGTERM, signal.SIGINT),
) -> Dict[int, Any]:
    """Install lightweight POSIX signal handlers that notify on_stop_cb(signum).

    Returns a mapping of signum -> previous handler (empty if not in main thread).
    """
    prev: Dict[int, Any] = {}

    def _handler(signum: int, _frame: Any) -> None:
        if on_stop_cb is not None:
            on_stop_cb(signum)

    for sig in signals_to_handle:
        try:
            prev[int(sig)] = signal.getsignal(sig)
            signal.signal(sig, _handler)
        except (ValueError, OSError):
            # signal.signal raises ValueError outside main thread
            break
    return prev


def _atexit_flush_all() -> None:
    for mgr in list(_ACTIVE_MANAGERS):
        try:
            mgr.flush_and_close()
        except Exception:
            pass


@dataclasses.dataclass
class _UploadItem:
    snapshot_path: Path
    rel_remote: str
    sha256: str
    md5: str
    size_bytes: int
    upload_sha_sidecar: bool = False
    receipt_path: Optional[Path] = None
    cleanup_snapshot: bool = True


@dataclasses.dataclass
class _UploadJob:
    job_id: str
    priority: int
    seq: int
    kind: str  # "checkpoint" | "file"
    items: List[_UploadItem]
    coalesce_key: Optional[str] = None
    commit_latest_snap: Optional[Path] = None
    commit_latest_sha256: Optional[str] = None
    commit_latest_md5: Optional[str] = None
    commit_latest_size: int = 0
    step: Optional[int] = None
    seen: Optional[int] = None


class DriveCheckpointManager:
    """Atomic local checkpointing with serialized, verified background rclone uploads."""

    PRIORITY_BEST = PRIORITY_BEST
    PRIORITY_MILESTONE = PRIORITY_MILESTONE
    PRIORITY_LATEST = PRIORITY_LATEST
    PRIORITY_META = PRIORITY_META

    def __init__(
        self,
        run_dir: Union[str, Path],
        drive_remote: Optional[str] = None,
        drive_enabled: bool = True,
        keep_last_n: int = 3,
        drain_timeout_s: float = 180.0,
        max_retries: int = 5,
        rclone_bin: str = "rclone",
        *,
        retry_backoff_s: Sequence[float] = (10.0, 30.0, 90.0, 270.0),
        verify_remote: bool = True,
        rclone_timeout_s: float = 600.0,
        auto_atexit: bool = True,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.stage_dir = self.run_dir / "_upload_stage"
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        self.upload_log_path = self.run_dir / "upload.jsonl"

        self.drive_remote: Optional[str] = (
            str(drive_remote).strip() if drive_remote and str(drive_remote).strip() else None
        )
        self.drive_enabled: bool = bool(drive_enabled and self.drive_remote is not None)
        self.keep_last_n = int(keep_last_n)
        self.drain_timeout_s = float(drain_timeout_s)
        self.max_retries = max(1, int(max_retries))
        self.rclone_bin = str(rclone_bin)
        self.retry_backoff_s = tuple(float(x) for x in retry_backoff_s) if retry_backoff_s else (1.0,)
        self.verify_remote = bool(verify_remote)
        self.rclone_timeout_s = float(rclone_timeout_s)

        self._lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._seq = 0
        self._latest_seq_by_key: Dict[str, int] = {}
        self._queue: "queue.PriorityQueue[Tuple[int, int, Optional[_UploadJob]]]" = queue.PriorityQueue()
        self._closed = False
        self._abort_retry_event = threading.Event()
        self._drain_deadline: Optional[float] = None
        self._stop_requested = threading.Event()

        # Metadata carried across saves and restarts
        self._last_ckpt_name: Optional[str] = None
        self._best_file: Optional[str] = None
        self._best_sha256: Optional[str] = None
        self._best_step: Optional[int] = None
        self._best_source_ckpt: Optional[str] = None
        self._best_export_file: Optional[str] = None
        self._best_export_sha256: Optional[str] = None
        self._milestones: set[str] = set()
        self._remote_committed_key: Tuple[int, int] = (-1, -1)

        # Runtime accounting
        self._in_flight = False
        self._completed_jobs = 0
        self._failed_jobs = 0
        self._skipped_superseded = 0
        self._last_uploaded_step: Optional[int] = None
        self._last_error: Optional[str] = None

        self._load_existing_state()

        self._worker: Optional[threading.Thread] = None
        if self.drive_enabled:
            self._worker = threading.Thread(
                target=self._worker_loop,
                name=f"drive-ckpt-worker-{self.run_dir.name}",
                daemon=True,
            )
            self._worker.start()

        if auto_atexit:
            global _ATEXIT_REGISTERED
            _ACTIVE_MANAGERS.add(self)
            if not _ATEXIT_REGISTERED:
                atexit.register(_atexit_flush_all)
                _ATEXIT_REGISTERED = True

    def __enter__(self) -> "DriveCheckpointManager":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.flush_and_close()

    def _load_existing_state(self) -> None:
        """Restore best/milestone metadata from an existing local latest.json if present."""
        latest_path = self.run_dir / "latest.json"
        if not latest_path.is_file():
            return
        try:
            data = json.loads(latest_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(data, dict):
            return
        self._last_ckpt_name = data.get("file")
        self._best_file = data.get("best_file")
        self._best_sha256 = data.get("best_sha256")
        self._best_step = data.get("best_step")
        self._best_source_ckpt = data.get("best_source_ckpt")
        self._best_export_file = data.get("best_export_file")
        self._best_export_sha256 = data.get("best_export_sha256")
        ms = data.get("milestones")
        if isinstance(ms, list):
            self._milestones.update(str(m) for m in ms if m)

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _stage_snapshot(self, src: Path, tag: str) -> Path:
        """Create an immutable hardlink snapshot (or copy fallback) in _upload_stage/."""
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        safe_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", tag)
        with self._lock:
            seq = self._next_seq()
        dst = self.stage_dir / f"{seq:06d}_{os.getpid()}_{safe_tag}_{src.name}"
        try:
            os.link(src, dst)
        except OSError:
            tmp = self.stage_dir / f".{dst.name}.tmp"
            try:
                shutil.copy2(src, tmp)
                os.replace(tmp, dst)
            except BaseException:
                try:
                    if tmp.exists():
                        tmp.unlink()
                except OSError:
                    pass
                raise
        return dst

    def _log_event(self, record: Dict[str, Any]) -> None:
        record = {"utc": _utc_now_iso(), **record}
        line = json.dumps(record, default=_json_default) + "\n"
        with self._log_lock:
            try:
                with open(self.upload_log_path, "a", encoding="utf-8") as f:
                    f.write(line)
                    f.flush()
            except OSError:
                pass

    def _enqueue(self, job: _UploadJob) -> bool:
        if not self.drive_enabled:
            self._cleanup_job_snapshots(job)
            return False
        with self._lock:
            if self._closed:
                self._cleanup_job_snapshots(job)
                return False
            if job.coalesce_key is not None:
                self._latest_seq_by_key[job.coalesce_key] = job.seq
            self._queue.put((job.priority, job.seq, job))
        return True

    def save_checkpoint(
        self,
        payload: Any,
        step: int,
        seen: int,
        *,
        is_best: bool = False,
        is_milestone: bool = False,
        export_payload: Any = None,
        export_name: Optional[str] = None,
        metrics: Optional[Dict[str, Any]] = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Atomically save checkpoint locally and enqueue non-blocking Drive sync."""
        step_i = int(step)
        seen_i = int(seen)
        ckpt_name = f"ckpt_step{step_i:06d}.pt"
        ckpt_path = self.run_dir / ckpt_name

        # 1. Atomic write of step-named full resume checkpoint + .sha256
        ckpt_sha = atomic_torch_save(payload, ckpt_path)
        _, ckpt_md5, ckpt_size = hashes_file(ckpt_path)

        if is_milestone:
            atomic_write_text(Path(f"{ckpt_path}.milestone"), f"step={step_i}\nseen={seen_i}\n")

        # 2. Immutable hardlink snapshot of step checkpoint before touching last.pt/best.pt
        ckpt_snap = self._stage_snapshot(ckpt_path, f"step{step_i:06d}")

        # 3. Atomically update last.pt + last.pt.sha256
        last_path = self.run_dir / "last.pt"
        _atomic_link_or_copy(ckpt_path, last_path)
        atomic_write_text(Path(f"{last_path}.sha256"), f"{ckpt_sha}  last.pt\n")

        # 4. Handle best.pt & optional production export (e.g. caevl.pt / disk.pt / lg_disk.pt)
        best_path: Optional[Path] = None
        best_snap: Optional[Path] = None
        export_path: Optional[Path] = None
        export_sha: Optional[str] = None
        export_md5: Optional[str] = None
        export_size = 0
        export_rel: Optional[str] = None
        export_snap: Optional[Path] = None

        if is_best:
            best_path = self.run_dir / "best.pt"
            _atomic_link_or_copy(ckpt_path, best_path)
            atomic_write_text(Path(f"{best_path}.sha256"), f"{ckpt_sha}  best.pt\n")
            best_snap = self._stage_snapshot(best_path, f"best_step{step_i:06d}")

            if export_payload is not None:
                export_rel = str(export_name or "export.pt").replace("\\", "/").lstrip("/")
                export_path = self.run_dir / export_rel
                export_sha = atomic_torch_save(export_payload, export_path)
                _, export_md5, export_size = hashes_file(export_path)
                export_snap = self._stage_snapshot(export_path, f"export_step{step_i:06d}")

        now_utc = _utc_now_iso()
        with self._lock:
            self._last_ckpt_name = ckpt_name
            if is_milestone:
                self._milestones.add(ckpt_name)
            if is_best:
                self._best_file = "best.pt"
                self._best_sha256 = ckpt_sha
                self._best_step = step_i
                self._best_source_ckpt = ckpt_name
                if export_rel is not None and export_sha is not None:
                    self._best_export_file = export_rel
                    self._best_export_sha256 = export_sha

            latest_data: Dict[str, Any] = {
                "step": step_i,
                "seen": seen_i,
                "file": ckpt_name,
                "sha256": ckpt_sha,
                "last_file": "last.pt",
                "best_file": self._best_file,
                "best_sha256": self._best_sha256,
                "best_step": self._best_step,
                "best_source_ckpt": self._best_source_ckpt,
                "best_export_file": self._best_export_file,
                "best_export_sha256": self._best_export_sha256,
                "milestones": sorted(self._milestones),
                "metrics": dict(metrics) if metrics else {},
                "utc": now_utc,
            }
            if extra_meta:
                latest_data["extra_meta"] = dict(extra_meta)

        # 5. Atomically update local latest.json & snapshot it for remote commit
        latest_json_path = self.run_dir / "latest.json"
        atomic_write_json(latest_json_path, latest_data)

        queued = False
        if self.drive_enabled:
            latest_snap = self._stage_snapshot(latest_json_path, f"latest_step{step_i:06d}")
            latest_sha, latest_md5, latest_size = hashes_file(latest_snap)

            items: List[_UploadItem] = [
                _UploadItem(
                    snapshot_path=ckpt_snap,
                    rel_remote=ckpt_name,
                    sha256=ckpt_sha,
                    md5=ckpt_md5,
                    size_bytes=ckpt_size,
                    upload_sha_sidecar=True,
                    receipt_path=Path(f"{ckpt_path}.uploaded"),
                )
            ]
            if is_best and best_snap is not None:
                items.append(
                    _UploadItem(
                        snapshot_path=best_snap,
                        rel_remote="best.pt",
                        sha256=ckpt_sha,
                        md5=ckpt_md5,
                        size_bytes=ckpt_size,
                        upload_sha_sidecar=True,
                        receipt_path=Path(f"{best_path}.uploaded") if best_path else None,
                    )
                )
            if is_best and export_snap is not None and export_rel is not None and export_sha is not None:
                items.append(
                    _UploadItem(
                        snapshot_path=export_snap,
                        rel_remote=export_rel,
                        sha256=export_sha,
                        md5=export_md5 or "",
                        size_bytes=export_size,
                        upload_sha_sidecar=True,
                        receipt_path=Path(f"{export_path}.uploaded") if export_path else None,
                    )
                )

            if is_best:
                prio = PRIORITY_BEST
                coalesce_key = None  # NEVER drop BEST
            elif is_milestone:
                prio = PRIORITY_MILESTONE
                coalesce_key = None  # NEVER drop MILESTONE
            else:
                prio = PRIORITY_LATEST
                coalesce_key = "latest_ckpt"

            with self._lock:
                seq = self._next_seq()
            job = _UploadJob(
                job_id=f"ckpt_s{step_i}_seq{seq}",
                priority=prio,
                seq=seq,
                kind="checkpoint",
                items=items,
                coalesce_key=coalesce_key,
                commit_latest_snap=latest_snap,
                commit_latest_sha256=latest_sha,
                commit_latest_md5=latest_md5,
                commit_latest_size=latest_size,
                step=step_i,
                seen=seen_i,
            )
            queued = self._enqueue(job)
        else:
            # Local-only mode: remove staging snapshot and prune immediately
            for p in (ckpt_snap, best_snap, export_snap):
                if p is not None:
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
            self._prune_old_checkpoints()

        return {
            "step": step_i,
            "seen": seen_i,
            "ckpt_file": ckpt_name,
            "ckpt_path": str(ckpt_path),
            "sha256": ckpt_sha,
            "last_path": str(last_path),
            "best_file": self._best_file,
            "best_path": str(best_path) if best_path else None,
            "best_sha256": self._best_sha256,
            "export_file": export_rel,
            "export_path": str(export_path) if export_path else None,
            "export_sha256": export_sha,
            "latest_json_path": str(latest_json_path),
            "is_best": bool(is_best),
            "is_milestone": bool(is_milestone),
            "queued": queued,
            "utc": now_utc,
        }

    def upload_file_now(
        self,
        local_path: Union[str, Path],
        rel_remote_path: str,
        priority: int = PRIORITY_META,
        *,
        upload_sha_sidecar: bool = False,
        coalesce: bool = True,
    ) -> bool:
        """Queue any extra artefact (manifest, query_mean.json, metrics.jsonl, plots) for immediate upload."""
        if not self.drive_enabled:
            return False
        src = Path(local_path)
        if not src.is_file():
            raise FileNotFoundError(f"upload_file_now: file not found: {src}")
        rel = str(rel_remote_path).replace("\\", "/").lstrip("/")
        snap = self._stage_snapshot(src, f"file_{Path(rel).name}")
        sha, md5, size = hashes_file(snap)
        with self._lock:
            seq = self._next_seq()
        # Never coalesce BEST or MILESTONE uploads
        c_key = f"file:{rel}" if (coalesce and int(priority) >= PRIORITY_LATEST) else None
        job = _UploadJob(
            job_id=f"file_{Path(rel).name}_seq{seq}",
            priority=int(priority),
            seq=seq,
            kind="file",
            items=[
                _UploadItem(
                    snapshot_path=snap,
                    rel_remote=rel,
                    sha256=sha,
                    md5=md5,
                    size_bytes=size,
                    upload_sha_sidecar=bool(upload_sha_sidecar),
                )
            ],
            coalesce_key=c_key,
        )
        return self._enqueue(job)

    def _run_rclone(self, args: Sequence[str], *, timeout_s: Optional[float] = None) -> subprocess.CompletedProcess:
        cmd = [self.rclone_bin, *args]
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s if timeout_s is not None else self.rclone_timeout_s,
            check=False,
        )

    def _verify_remote_file(
        self,
        remote_path: str,
        expected_size: int,
        expected_sha256: str,
        expected_md5: str = "",
    ) -> None:
        proc = self._run_rclone(["lsjson", "--hash", remote_path], timeout_s=min(self.rclone_timeout_s, 60.0))
        if proc.returncode != 0:
            raise RuntimeError(f"rclone lsjson failed (rc={proc.returncode}): {proc.stderr.strip()}")
        try:
            entries = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"rclone lsjson invalid JSON: {exc}") from exc
        if not isinstance(entries, list) or not entries:
            raise RuntimeError(f"rclone lsjson returned empty list for {remote_path}")

        target_name = remote_path.rsplit("/", 1)[-1].rsplit(":", 1)[-1]
        entry = entries[0]
        if len(entries) > 1:
            for e in entries:
                if e.get("Name") == target_name:
                    entry = e
                    break

        remote_size = entry.get("Size")
        if remote_size is not None and int(remote_size) != int(expected_size):
            raise RuntimeError(
                f"remote size mismatch for {remote_path}: expected {expected_size}, got {remote_size}"
            )
        hashes = entry.get("Hashes") or {}
        if isinstance(hashes, dict):
            r_sha = (hashes.get("sha256") or hashes.get("SHA-256") or "").strip().lower()
            r_md5 = (hashes.get("md5") or hashes.get("MD5") or "").strip().lower()
            if r_sha and expected_sha256:
                if r_sha != expected_sha256.lower():
                    raise RuntimeError(
                        f"remote sha256 mismatch for {remote_path}: expected {expected_sha256[:12]}, got {r_sha[:12]}"
                    )
            elif r_md5 and expected_md5:
                if r_md5 != expected_md5.lower():
                    raise RuntimeError(
                        f"remote md5 mismatch for {remote_path}: expected {expected_md5[:12]}, got {r_md5[:12]}"
                    )

    def _atomic_remote_upload(
        self,
        local_snap: Path,
        rel_remote: str,
        expected_size: int,
        expected_sha256: str,
        expected_md5: str = "",
        *,
        verify: bool = True,
    ) -> str:
        assert self.drive_remote is not None
        remote_final = remote_join(self.drive_remote, rel_remote)
        remote_part = f"{remote_final}.part"

        # 1. Stage to .part
        p1 = self._run_rclone(
            ["copyto", str(local_snap), remote_part, "--retries", "3", "--low-level-retries", "10"]
        )
        if p1.returncode != 0:
            raise RuntimeError(f"rclone copyto failed (rc={p1.returncode}): {p1.stderr.strip()}")

        # 2. Atomic promotion (.part -> final)
        p2 = self._run_rclone(["moveto", remote_part, remote_final])
        if p2.returncode != 0:
            raise RuntimeError(f"rclone moveto failed (rc={p2.returncode}): {p2.stderr.strip()}")

        # 3. Optional remote verification (size + hash)
        if verify and self.verify_remote:
            self._verify_remote_file(remote_final, expected_size, expected_sha256, expected_md5)

        return remote_final

    def _upload_sha_sidecar(self, rel_remote: str, sha256_hex: str) -> None:
        base_name = Path(rel_remote).name
        content = f"{sha256_hex}  {base_name}\n"
        tmp_sha = self.stage_dir / f".sha_{os.getpid()}_{threading.get_ident()}_{base_name}.sha256"
        try:
            atomic_write_text(tmp_sha, content)
            sha_s, md5_s, size_s = hashes_file(tmp_sha)
            self._atomic_remote_upload(
                tmp_sha,
                f"{rel_remote}.sha256",
                size_s,
                sha_s,
                md5_s,
                verify=False,
            )
        finally:
            try:
                tmp_sha.unlink(missing_ok=True)
            except OSError:
                pass

    def _execute_job_once(self, job: _UploadJob) -> None:
        uploaded_remotes: List[Tuple[_UploadItem, str]] = []
        for item in job.items:
            remote_final = self._atomic_remote_upload(
                item.snapshot_path,
                item.rel_remote,
                item.size_bytes,
                item.sha256,
                item.md5,
                verify=True,
            )
            if item.upload_sha_sidecar:
                self._upload_sha_sidecar(item.rel_remote, item.sha256)
            uploaded_remotes.append((item, remote_final))

        # Commit marker: upload latest.json LAST, never regressing (step, seen)
        if job.commit_latest_snap is not None:
            cand_key = (int(job.step or 0), int(job.seen or 0))
            if cand_key >= self._remote_committed_key:
                self._atomic_remote_upload(
                    job.commit_latest_snap,
                    "latest.json",
                    job.commit_latest_size,
                    job.commit_latest_sha256 or "",
                    job.commit_latest_md5 or "",
                    verify=True,
                )
                self._remote_committed_key = cand_key

        # Write local .uploaded receipts ONLY after remote commit succeeded
        now_utc = _utc_now_iso()
        for item, remote_final in uploaded_remotes:
            if item.receipt_path is not None:
                atomic_write_json(
                    item.receipt_path,
                    {
                        "utc": now_utc,
                        "rel_remote": item.rel_remote,
                        "remote": remote_final,
                        "sha256": item.sha256,
                        "size_bytes": item.size_bytes,
                        "step": job.step,
                        "seen": job.seen,
                    },
                )

    def _cleanup_job_snapshots(self, job: _UploadJob) -> None:
        for item in job.items:
            if item.cleanup_snapshot:
                try:
                    item.snapshot_path.unlink(missing_ok=True)
                except OSError:
                    pass
        if job.commit_latest_snap is not None:
            try:
                job.commit_latest_snap.unlink(missing_ok=True)
            except OSError:
                pass

    def _prune_old_checkpoints(self) -> List[str]:
        """Prune old ckpt_step*.pt beyond keep_last_n if safe (receipt exists or local-only; never best/milestone)."""
        if self.keep_last_n <= 0:
            return []
        candidates: List[Tuple[int, Path]] = []
        for p in self.run_dir.iterdir():
            if not p.is_file():
                continue
            m = _CKPT_STEP_RE.match(p.name)
            if m:
                candidates.append((int(m.group(1)), p))
        if len(candidates) <= self.keep_last_n:
            return []
        candidates.sort(key=lambda pair: pair[0])
        to_consider = candidates[: len(candidates) - self.keep_last_n]

        with self._lock:
            protected = set(self._milestones)
            if self._last_ckpt_name:
                protected.add(self._last_ckpt_name)
            if self._best_source_ckpt:
                protected.add(self._best_source_ckpt)

        removed: List[str] = []
        for _step, ckpt_path in to_consider:
            if ckpt_path.name in protected:
                continue
            if Path(f"{ckpt_path}.milestone").exists():
                continue
            if self.drive_enabled and not Path(f"{ckpt_path}.uploaded").exists():
                # Never prune local checkpoint until verified Drive upload receipt exists
                continue
            try:
                ckpt_path.unlink(missing_ok=True)
                Path(f"{ckpt_path}.sha256").unlink(missing_ok=True)
                Path(f"{ckpt_path}.uploaded").unlink(missing_ok=True)
                removed.append(ckpt_path.name)
            except OSError:
                pass
        return removed

    def _worker_loop(self) -> None:
        while True:
            prio, _seq, job = self._queue.get()
            try:
                if prio == _PRIORITY_SHUTDOWN or job is None:
                    return

                # Coalesce superseded LATEST / META jobs without ever dropping BEST / MILESTONE
                if job.coalesce_key is not None:
                    with self._lock:
                        newest_seq = self._latest_seq_by_key.get(job.coalesce_key, -1)
                    if job.seq < newest_seq:
                        self._cleanup_job_snapshots(job)
                        with self._lock:
                            self._skipped_superseded += 1
                        self._log_event(
                            {
                                "event": "upload",
                                "job_id": job.job_id,
                                "priority": job.priority,
                                "rel_remote": job.items[0].rel_remote if job.items else "",
                                "step": job.step,
                                "status": "skipped_superseded",
                            }
                        )
                        continue

                with self._lock:
                    self._in_flight = True

                total_bytes = sum(it.size_bytes for it in job.items)
                rel_label = ",".join(it.rel_remote for it in job.items)
                primary_sha = job.items[0].sha256 if job.items else ""
                succeeded = False

                for attempt in range(1, self.max_retries + 1):
                    t0 = time.monotonic()
                    try:
                        self._execute_job_once(job)
                        elapsed = round(time.monotonic() - t0, 3)
                        succeeded = True
                        with self._lock:
                            self._completed_jobs += 1
                            if job.step is not None:
                                self._last_uploaded_step = max(
                                    job.step, self._last_uploaded_step if self._last_uploaded_step is not None else -1
                                )
                        self._log_event(
                            {
                                "event": "upload",
                                "job_id": job.job_id,
                                "priority": job.priority,
                                "rel_remote": rel_label,
                                "step": job.step,
                                "attempt": attempt,
                                "status": "ok",
                                "bytes": total_bytes,
                                "elapsed_s": elapsed,
                                "sha256": primary_sha,
                            }
                        )
                        break
                    except Exception as exc:
                        elapsed = round(time.monotonic() - t0, 3)
                        err_msg = str(exc)
                        is_last = attempt >= self.max_retries
                        with self._lock:
                            self._last_error = err_msg
                        self._log_event(
                            {
                                "event": "upload",
                                "job_id": job.job_id,
                                "priority": job.priority,
                                "rel_remote": rel_label,
                                "step": job.step,
                                "attempt": attempt,
                                "status": "failed" if is_last else "retry",
                                "bytes": total_bytes,
                                "elapsed_s": elapsed,
                                "sha256": primary_sha,
                                "error": err_msg[:500],
                            }
                        )
                        if is_last:
                            break
                        delay = self.retry_backoff_s[min(attempt - 1, len(self.retry_backoff_s) - 1)]
                        if self._drain_deadline is not None:
                            rem = self._drain_deadline - time.monotonic()
                            if rem <= 0:
                                break
                            delay = min(delay, rem)
                        if self._abort_retry_event.wait(delay):
                            if self._drain_deadline is not None and time.monotonic() >= self._drain_deadline:
                                break

                if not succeeded:
                    with self._lock:
                        self._failed_jobs += 1

                self._cleanup_job_snapshots(job)
                if succeeded and job.kind == "checkpoint":
                    self._prune_old_checkpoints()
            finally:
                with self._lock:
                    self._in_flight = False
                self._queue.task_done()

    def _read_local_candidate(self) -> Optional[Tuple[int, int, Path, Dict[str, Any]]]:
        latest_path = self.run_dir / "latest.json"
        if latest_path.is_file():
            try:
                meta = json.loads(latest_path.read_text(encoding="utf-8"))
                if isinstance(meta, dict) and meta.get("file"):
                    step = int(meta.get("step", 0))
                    seen = int(meta.get("seen", 0))
                    expected_sha = (meta.get("sha256") or "").strip().lower()
                    for cand_name in (meta["file"], "last.pt"):
                        cand_path = self.run_dir / cand_name
                        if not cand_path.is_file():
                            continue
                        sha = expected_sha or (read_sha256_sidecar(Path(f"{cand_path}.sha256")) or "")
                        if not sha or sha256_file(cand_path).lower() == sha:
                            return step, seen, cand_path, meta
            except Exception:
                pass

        # Fallback: scan valid ckpt_step*.pt in descending step order
        step_files: List[Tuple[int, Path]] = []
        for p in self.run_dir.iterdir():
            if p.is_file():
                m = _CKPT_STEP_RE.match(p.name)
                if m:
                    step_files.append((int(m.group(1)), p))
        step_files.sort(key=lambda pair: pair[0], reverse=True)
        for step, p in step_files:
            expected_sha = read_sha256_sidecar(Path(f"{p}.sha256"))
            if expected_sha is None or sha256_file(p).lower() == expected_sha:
                return step, 0, p, {"step": step, "seen": 0, "file": p.name, "sha256": expected_sha or ""}
        return None

    def _read_remote_latest_meta(self) -> Optional[Dict[str, Any]]:
        if not self.drive_enabled or not self.drive_remote:
            return None
        remote_latest = remote_join(self.drive_remote, "latest.json")
        proc = self._run_rclone(["cat", remote_latest], timeout_s=min(self.rclone_timeout_s, 60.0))
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        try:
            meta = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return None
        if not isinstance(meta, dict) or not meta.get("file"):
            return None
        return meta

    def _pull_remote_checkpoint(self, remote_meta: Dict[str, Any]) -> Optional[Path]:
        assert self.drive_remote is not None
        rel_file = str(remote_meta["file"]).replace("\\", "/").lstrip("/")
        expected_sha = (remote_meta.get("sha256") or "").strip().lower()
        if not expected_sha:
            p_sha = self._run_rclone(
                ["cat", remote_join(self.drive_remote, f"{rel_file}.sha256")],
                timeout_s=min(self.rclone_timeout_s, 60.0),
            )
            if p_sha.returncode == 0 and p_sha.stdout.strip():
                token = p_sha.stdout.strip().split()[0].lower()
                if len(token) == 64:
                    expected_sha = token

        target = self.run_dir / rel_file
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.parent / f".{target.name}.{os.getpid()}.{threading.get_ident()}.part"
        remote_file = remote_join(self.drive_remote, rel_file)

        try:
            proc = self._run_rclone(
                ["copyto", remote_file, str(part), "--retries", "3", "--low-level-retries", "10"]
            )
            if proc.returncode != 0 or not part.is_file():
                self._log_event(
                    {
                        "event": "pull",
                        "rel_remote": rel_file,
                        "status": "failed",
                        "error": proc.stderr.strip()[:500],
                    }
                )
                return None

            actual_sha = sha256_file(part).lower()
            if expected_sha and actual_sha != expected_sha:
                self._log_event(
                    {
                        "event": "pull",
                        "rel_remote": rel_file,
                        "status": "sha_mismatch",
                        "expected_sha256": expected_sha,
                        "actual_sha256": actual_sha,
                    }
                )
                return None

            with open(part, "rb") as f:
                os.fsync(f.fileno())
            os.replace(part, target)
            _fsync_dir(target.parent)
            atomic_write_text(Path(f"{target}.sha256"), f"{actual_sha}  {target.name}\n")
            atomic_write_json(
                Path(f"{target}.uploaded"),
                {
                    "utc": _utc_now_iso(),
                    "rel_remote": rel_file,
                    "remote": remote_file,
                    "sha256": actual_sha,
                    "source": "pulled_from_drive",
                    "step": remote_meta.get("step"),
                    "seen": remote_meta.get("seen"),
                },
            )
            _atomic_link_or_copy(target, self.run_dir / "last.pt")
            atomic_write_text(Path(f"{self.run_dir / 'last.pt'}.sha256"), f"{actual_sha}  last.pt\n")
            atomic_write_json(self.run_dir / "latest.json", remote_meta)
            self._load_existing_state()
            self._remote_committed_key = (int(remote_meta.get("step", 0)), int(remote_meta.get("seen", 0)))
            self._log_event(
                {
                    "event": "pull",
                    "rel_remote": rel_file,
                    "status": "ok",
                    "sha256": actual_sha,
                    "step": remote_meta.get("step"),
                }
            )
            return target
        finally:
            try:
                if part.exists():
                    part.unlink()
            except OSError:
                pass

    def resolve_latest_checkpoint(self, prefer_drive: bool = True) -> Optional[Path]:
        """Inspect local and Drive latest.json, verify SHA-256, pull newer Drive checkpoint atomically."""
        local_cand = self._read_local_candidate()
        remote_meta = None
        if self.drive_enabled and (prefer_drive or local_cand is None):
            remote_meta = self._read_remote_latest_meta()

        if remote_meta is not None:
            r_key = (int(remote_meta.get("step", 0)), int(remote_meta.get("seen", 0)))
            l_key = (local_cand[0], local_cand[1]) if local_cand is not None else (-1, -1)
            if local_cand is None or r_key > l_key:
                pulled = self._pull_remote_checkpoint(remote_meta)
                if pulled is not None:
                    return pulled

        if local_cand is not None:
            self._load_existing_state()
            return local_cand[2]
        return None

    def install_signal_handlers(
        self,
        on_stop_cb: Optional[Callable[[int], None]] = None,
        *,
        signals_to_handle: Sequence[int] = (signal.SIGTERM, signal.SIGINT),
    ) -> Dict[int, Any]:
        """Install POSIX stop-signal handlers that flag stop_requested and invoke optional on_stop_cb."""

        def _cb(signum: int) -> None:
            self._stop_requested.set()
            if on_stop_cb is not None:
                on_stop_cb(signum)

        return install_signal_handlers(_cb, signals_to_handle=signals_to_handle)

    @property
    def stop_requested(self) -> bool:
        return self._stop_requested.is_set()

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "drive_enabled": self.drive_enabled,
                "drive_remote": self.drive_remote,
                "queued": self._queue.qsize(),
                "in_flight": self._in_flight,
                "completed": self._completed_jobs,
                "failed": self._failed_jobs,
                "skipped_superseded": self._skipped_superseded,
                "last_uploaded_step": self._last_uploaded_step,
                "last_error": self._last_error,
                "closed": self._closed,
            }

    def flush_and_close(self, timeout_s: Optional[float] = None) -> bool:
        """Drain queued uploads gracefully and stop the background worker thread."""
        budget = float(self.drain_timeout_s if timeout_s is None else timeout_s)
        deadline = time.monotonic() + max(0.0, budget)

        with self._lock:
            if self._closed:
                worker = self._worker
            else:
                self._closed = True
                self._drain_deadline = deadline
                worker = self._worker
                if worker is not None and worker.is_alive():
                    seq = self._next_seq()
                    self._queue.put((_PRIORITY_SHUTDOWN, seq, None))

        if worker is None:
            return True

        while worker.is_alive():
            rem = deadline - time.monotonic()
            if rem <= 0:
                self._abort_retry_event.set()
                worker.join(timeout=0.5)
                break
            worker.join(timeout=min(rem, 0.5))

        return not worker.is_alive()
