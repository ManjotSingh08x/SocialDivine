"""Lightweight per-frame timing and CUDA memory diagnostics (logging only)."""
import threading
import time

from . import settings

_lock = threading.Lock()
_frame = {"t0": None, "nread": 0, "read_s": 0.0, "slow": []}


class Read:
    """Context manager timing one map read on the calling thread."""

    __slots__ = ("name", "detail", "t")

    def __init__(self, name, detail=None):
        self.name, self.detail = name, detail

    def __enter__(self):
        if settings.DIAG:
            self.t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if not settings.DIAG:
            return False
        dt = time.perf_counter() - self.t
        with _lock:
            _frame["nread"] += 1
            _frame["read_s"] += dt
            if dt >= settings.DIAG_SLOW_READ_S:
                _frame["slow"].append((self.name, round(dt, 3), self.detail))
        return False


def frame_start():
    if not settings.DIAG:
        return
    with _lock:
        _frame.update(t0=time.perf_counter(), nread=0, read_s=0.0, slow=[])
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def progress(stage=None): pass
def frame_idle(): pass
def tee_stderr(): pass


def frame_end(info, loc=None):
    """Populate info['diag'] with timing, slow reads, and basic CUDA memory stats."""
    if not settings.DIAG:
        return
    with _lock:
        t0 = _frame["t0"]
        d = {"frame_s": round(time.perf_counter() - t0, 3) if t0 is not None else 0.0,
             "reads": _frame["nread"], "read_s": round(_frame["read_s"], 3), "slow_reads": list(_frame["slow"])}
    try:
        import torch
        if torch.cuda.is_available():
            d.update(alloc_mb=round(torch.cuda.memory_allocated() / 2 ** 20, 1),
                     reserved_mb=round(torch.cuda.memory_reserved() / 2 ** 20, 1),
                     peak_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
                     peak_res_mb=round(torch.cuda.max_memory_reserved() / 2 ** 20, 1))
    except Exception:
        pass
    info["diag"] = d
