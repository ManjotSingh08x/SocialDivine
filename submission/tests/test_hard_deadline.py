"""sd/serve.py (the serve worker loop): every row is answered by HARD_DEADLINE_S, the late row's work is cancelled,
two rows never overlap, and a cancelled row that keeps running does not hold the next answer.

    python -m pytest -q tests/test_hard_deadline.py
"""
import io
import os
import sys
import threading
import time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

from sd import serve, settings  # noqa: E402


class FakeLocaliser:
    """'slow' rows work until cancelled (or 10 s); 'stuck' rows ignore the cancel for 1.3 s; others answer at once."""

    def __init__(self):
        self.cancel = threading.Event()
        self.running = 0
        self.overlap = False
        self.cancelled = []

    def localise(self, path, meta, t0):
        self.running += 1
        self.overlap |= self.running > 1
        try:
            if "stuck" in meta["filename"]:
                time.sleep(1.3)
                self.cancelled.append(meta["filename"])
                return "no_match", 1.0, 2.0, 0.0, {}
            if "slow" in meta["filename"]:
                end = time.time() + 10
                while time.time() < end:
                    if self.cancel.is_set():
                        time.sleep(0.2)          # the step in progress finishes after the answer went out
                        self.cancelled.append(meta["filename"])
                        return "no_match", 1.0, 2.0, 0.0, {}
                    time.sleep(0.02)
            return "match", 27.1, 71.5, 0.9, {}
        finally:
            self.running -= 1


class Out(io.StringIO):
    def __init__(self):
        super().__init__()
        self.stamps = []

    def write(self, s):
        if s.startswith("RESULT"):
            self.stamps.append((time.time(), s.strip()))
        return super().write(s)


def run(rows, monkeypatch, hard=0.5, exits=None):
    monkeypatch.setattr(settings, "HARD_DEADLINE_S", hard)
    fake, out = FakeLocaliser(), Out()
    t = time.time()
    serve.serve(fake, io.StringIO(rows), out, lambda *a: None,
                exit_fn=(exits.append if exits is not None else lambda code: pytest.fail(f"exit {code}")))
    return fake, out.stamps, t


def test_hard_deadline(monkeypatch):
    rows = "filename,lat_sc,lon_sc\nslow1.png,27,71\nfast1.png,27,71\nslow2.png,27,71\nfast2.png,27,71\n"
    fake, stamps, t = run(rows, monkeypatch)
    res = [s for _, s in stamps]
    assert res[0] == "RESULT,slow1.png,no_match,,," and res[2] == "RESULT,slow2.png,no_match,,,"
    assert res[1].startswith("RESULT,fast1.png,match,") and res[3].startswith("RESULT,fast2.png,match,")
    assert stamps[0][0] - t < 0.8                        # answered at ~0.5 s, not after 10 s
    assert fake.cancelled == ["slow1.png", "slow2.png"]  # their work was told to stop
    assert not fake.overlap                              # the next row waited for the cancelled one


def test_next_row_not_blocked_past_its_deadline(monkeypatch):
    """A row blocked by a job that ignored its cancel is answered at its own deadline, then the worker exits with
    RESTART_EXIT (the supervisor restarts it and resends the next row) instead of losing every later row."""
    rows = "filename,lat_sc,lon_sc\nstuck1.png,27,71\nfast1.png,27,71\nfast2.png,27,71\n"
    exits = []
    fake, stamps, t = run(rows, monkeypatch, exits=exits)
    res = [s for _, s in stamps]
    assert res == ["RESULT,stuck1.png,no_match,,,", "RESULT,fast1.png,no_match,,,"]   # fast2 never read
    assert exits == [serve.RESTART_EXIT]
    assert stamps[1][0] - stamps[0][0] < 0.8             # fast1 answered at its own deadline, not after stuck1
    assert not fake.overlap


def test_elapsed_prefix_counts_against_the_deadline(monkeypatch):
    """A row relayed with '@0.4,' (the supervisor waited 0.4 s for a worker) has 0.1 s of a 0.5 s deadline left."""
    rows = "filename,lat_sc,lon_sc\n@0.4,slow1.png,27,71\n"
    fake, stamps, t = run(rows, monkeypatch)
    assert stamps[0][1] == "RESULT,slow1.png,no_match,,,"
    assert stamps[0][0] - t < 0.35


def test_fatal_cuda_classification():
    class OutOfMemoryError(RuntimeError):
        pass
    assert serve.fatal_cuda(RuntimeError("CUDA error: an illegal memory access was encountered"))
    assert serve.fatal_cuda(RuntimeError("NVML_SUCCESS == r INTERNAL ASSERT FAILED at CUDACachingAllocator.cpp"))
    assert not serve.fatal_cuda(OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert not serve.fatal_cuda(ValueError("unusable altitude 0"))
    assert serve.split_elapsed("@3.25,a.png,1,2") == (3.25, "a.png,1,2")
    assert serve.split_elapsed("a.png,1,2") == (0.0, "a.png,1,2")
