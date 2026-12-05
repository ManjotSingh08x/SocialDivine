"""`code/run serve`: a small supervisor between the harness and the serve worker (sd/serve.py, a subprocess).

Why: SPEC section 3 counts a crash, or no answer within 60 s, as a failure: the image is no_match, the container
restarts (a new start-up), and three failures in sequence turn every remaining image into no_match. A crash of the
solution process (the kernel's OOM killer on the shared 16 GB, a segfault in a native library, a CUDA context that no
longer works) would otherwise cost a container restart each time. Here the supervisor survives it:

  - The worker dies (any reason, including exiting after a CUDA error): the current row gets no_match at once and a
    fresh worker starts immediately, in the background.
  - The worker does not answer by BACKSTOP_S (it has its own HARD_DEADLINE_S, so it is stuck): no_match, and the
    worker is killed and restarted.
  - While a worker starts (~20 s on the Orin), a row waits for it, but only while at least MIN_LEFT_S of its
    HARD_DEADLINE_S remains; then it is sent with the time already spent (`@<seconds>,` prefix), so the worker's
    deadlines still count from when the harness sent the row. Otherwise the row gets no_match.

The harness therefore always gets one RESULT line per row within 30 s and never sees a crash. This process only
imports the standard library and sd.settings (no torch, no data): a few MB of memory.
"""
import csv
import os
import queue
import signal
import subprocess
import sys
import threading
import time

from . import settings
from .serve import RESTART_EXIT

BACKSTOP_S = 29.8      # the supervisor's own answer time for a row the worker has not answered (SPEC limit 30 s)
MIN_LEFT_S = 2.0       # send a row to a worker that just became ready only if this much of HARD_DEADLINE_S remains
# A worker that exits by itself with RESTART_EXIT does so right after answering a row, before reading the next one: a
# row sent to it in that moment is resent once, to the replacement. A crash on the row itself is not resent.
MAX_EARLY_DEATHS = 5    # a worker that dies before READY this many times in a row cannot start (e.g. a missing file):
                        # stop restarting; every row is then answered no_match at once, so the output stays complete
STARTUP_S = 900.0       # longest wait for the first READY
BACKOFF_S = 2.0         # pause before restarting a worker that died before READY (times the number of such deaths)
RUN = os.path.join(settings.CODE_DIR, "run")


def log(msg):
    print(f"[supervisor] {msg}", file=sys.stderr, flush=True)


class Worker:
    """One `run serve-worker` process: its stdout lines go to a queue (None = it exited)."""

    def __init__(self, cmd, on_exit):
        self.cmd = cmd
        self.lines = queue.Queue()
        self.ready = threading.Event()
        self.exited = threading.Event()
        self.retired = threading.Event()      # killed or found dying: never send it another row
        self.code = None
        self.header_sent = False
        self.t_start = time.time()
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, text=True,
                                     bufsize=1, start_new_session=True)
        self._on_exit = on_exit
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            line = line.rstrip("\n")
            if line == "READY" and not self.ready.is_set():
                log(f"worker {self.proc.pid} ready after {time.time() - self.t_start:.1f} s")
                self.ready.set()
            elif line.startswith("RESULT,"):
                self.lines.put(line)
            elif line:
                print(line, file=sys.stderr, flush=True)   # a library printing to stdout: keep it, as a log line
        code = self.proc.wait()
        self.code = code
        self.exited.set()
        self.lines.put(None)
        self._on_exit(self, code)

    def send(self, text):
        try:
            self.proc.stdin.write(text if text.endswith("\n") else text + "\n")
            self.proc.stdin.flush()
            return True
        except (BrokenPipeError, OSError, ValueError):
            return False

    def kill(self):
        self.retired.set()
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            try:
                self.proc.send_signal(signal.SIGKILL)
            except ProcessLookupError:
                pass


class Supervisor:
    def __init__(self, cmd=None):
        self.cmd = cmd or [sys.executable, RUN, "serve-worker"]
        self.lock = threading.Lock()
        self.stopping = False
        self.restarts = 0
        self.early_deaths = 0
        self.broken = False
        self.w = None
        self._start()

    def _start(self):
        with self.lock:
            self.w = Worker(self.cmd, self._exited)

    def _exited(self, w, code):
        """Reader thread of a worker that ended: start the next one at once (unless shutting down)."""
        with self.lock:
            if self.stopping or w is not self.w:
                return
            self.restarts += 1
            died_before_ready = not w.ready.is_set()
            self.early_deaths = self.early_deaths + 1 if died_before_ready else 0
        if self.early_deaths >= MAX_EARLY_DEATHS:
            self.broken = True
            log(f"worker {w.proc.pid} exited with {code} before READY, {self.early_deaths} times in a row: "
                f"not restarting; every remaining row is answered no_match")
            return
        log(f"worker {w.proc.pid} exited with {code}{' before READY' if died_before_ready else ''}; "
            f"restart #{self.restarts}")
        if self.early_deaths:                      # a worker that cannot start: do not spin
            time.sleep(min(30.0, BACKOFF_S * self.early_deaths))
        if not self.stopping:
            self._start()

    def wait_ready(self, until):
        """The current worker once it is ready and alive (a dead one keeps its READY flag until it is replaced)."""
        while time.time() < until and not self.broken:
            w = self.w
            if w.exited.is_set() or w.retired.is_set():
                time.sleep(0.01)                   # its reader thread is installing the replacement
                continue
            if w.ready.wait(timeout=min(0.05, max(0.0, until - time.time()))) and not w.exited.is_set():
                return w
        return None

    def answer(self, name, line, t0):
        """One row -> the RESULT line to print. A row that reached a worker already on its way out (it exited by itself
        with RESTART_EXIT, which it does right after answering the previous row) is sent once more, to the replacement."""
        nomatch = f"RESULT,{name},no_match,,,"
        for attempt in range(2):
            w = self.wait_ready(t0 + settings.HARD_DEADLINE_S - MIN_LEFT_S)
            if w is None:
                log(f"{name}: no_match, no worker ready within the deadline")
                return nomatch
            if not w.header_sent:
                w.header_sent = w.send(self.header)
            t_sent = time.time()
            if not w.send(f"@{t_sent - t0:.3f},{line}"):
                w.retired.set()
                if attempt == 0:
                    continue
                log(f"{name}: no_match, the worker's stdin is closed")
                return nomatch
            while True:
                try:
                    got = w.lines.get(timeout=max(0.0, t0 + BACKSTOP_S - time.time()))
                except queue.Empty:
                    log(f"{name}: no_match, worker {w.proc.pid} gave no answer by {BACKSTOP_S} s: killing it")
                    w.kill()                            # its reader thread starts the replacement
                    return nomatch
                if got is None:
                    w.retired.set()
                    if attempt == 0 and w.code == RESTART_EXIT:   # it exits right after answering the
                                                                    # previous row, so it never read this one
                        log(f"{name}: worker {w.proc.pid} exited right after receiving it: resending")
                        break
                    log(f"{name}: no_match, worker {w.proc.pid} exited during this row")
                    return nomatch
                if got.startswith(f"RESULT,{name},"):
                    return got
                # a RESULT for an earlier row that came after its deadline: ignore
        return nomatch

    def run(self, stdin, stdout):
        t_start = time.time()
        while not self.broken and time.time() - t_start < STARTUP_S:
            if self.wait_ready(time.time() + 600) is not None:
                break
        if self.broken or self.w.ready.is_set() is False:
            log("no worker became ready: answering every row no_match")
        print("READY", file=stdout, flush=True)
        self.header = stdin.readline().lstrip("\ufeff")
        header_cols = [c.strip() for c in next(csv.reader([self.header]))] if self.header.strip() else []
        fn_idx = header_cols.index("filename") if "filename" in header_cols else 0
        for line in iter(stdin.readline, ""):
            t0 = time.time()
            if not line.strip():
                continue
            row = next(csv.reader([line]))
            name = row[fn_idx] if fn_idx < len(row) else row[0]
            print(self.answer(name, line, t0), file=stdout, flush=True)
        with self.lock:
            self.stopping = True
        try:
            self.w.proc.stdin.close()
            self.w.proc.wait(timeout=10)
        except Exception:
            self.w.kill()


def main():
    Supervisor().run(sys.stdin, sys.stdout)
