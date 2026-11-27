"""code/run answers every image by HARD_DEADLINE_S, cancels the late one's work and never overlaps two images.

    python -m pytest -q tests/test_hard_deadline.py
"""
import importlib.machinery
import importlib.util
import io
import os
import sys
import threading
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "code")
sys.path.insert(0, CODE)

from sd import settings  # noqa: E402


class FakeLocaliser:
    """'slow' images work until cancelled (or 10 s); others answer at once. Records overlap and cancellation."""

    def __init__(self):
        self.cancel = threading.Event()
        self.running = 0
        self.overlap = False
        self.cancelled = []

    def localise(self, path, meta, t0):
        self.running += 1
        self.overlap |= self.running > 1
        try:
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


def test_hard_deadline(monkeypatch):
    fake = FakeLocaliser()
    mod = types.ModuleType("sd.localise")
    mod.Localiser = lambda: fake
    mod.log = lambda *a: None
    monkeypatch.setitem(sys.modules, "sd.localise", mod)
    monkeypatch.setattr(settings, "HARD_DEADLINE_S", 0.5)
    loader = importlib.machinery.SourceFileLoader("sd_run", os.path.join(CODE, "run"))
    run = importlib.util.module_from_spec(importlib.util.spec_from_loader("sd_run", loader))
    loader.exec_module(run)

    rows = "filename,lat_sc,lon_sc\nslow1.png,27,71\nfast1.png,27,71\nslow2.png,27,71\nfast2.png,27,71\n"
    stamps = []

    class Out(io.StringIO):
        def write(self, s):
            if s.startswith("RESULT"):
                stamps.append((time.time(), s.strip()))
            return super().write(s)

    monkeypatch.setattr(sys, "argv", ["run", "serve"])
    monkeypatch.setattr(sys, "stdin", io.StringIO(rows))
    monkeypatch.setattr(sys, "stdout", Out())
    t = time.time()
    run.main()
    res = [s for _, s in stamps]
    assert res[0] == "RESULT,slow1.png,no_match,,," and res[2] == "RESULT,slow2.png,no_match,,,"
    assert res[1].startswith("RESULT,fast1.png,match,") and res[3].startswith("RESULT,fast2.png,match,")
    assert stamps[0][0] - t < 0.8                        # answered at ~0.5 s, not after 10 s
    assert fake.cancelled == ["slow1.png", "slow2.png"]  # their work was told to stop
    assert not fake.overlap                              # the next image waited for the cancelled one
