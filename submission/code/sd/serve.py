"""The serve worker: the loop that answers one metadata row at a time (interface/SPEC.md section 3).

code/run serve starts this in a subprocess (`run serve-worker`) under sd/supervisor.py, which talks to the harness.
The protocol between the two is the SPEC protocol plus one internal detail: a row may start with `@<seconds>,`, the
time already spent on it by the supervisor (it waited for this worker to start), so the deadlines stay counted from
when the harness sent the row.

Per row, localise runs in a worker thread so the answer goes out at HARD_DEADLINE_S whatever it is doing (no_match if
nothing was accepted); a cancel event stops the coarse and fine loops at their next check, and the next row waits for
a cancelled one only until its own HARD_DEADLINE_S, so two rows never share the GPU.

After an error that leaves CUDA unusable (an illegal access, a failed NvMap / driver allocation, an assert inside the
caching allocator), or when a cancelled row's job is still running a whole row later, the worker answers no_match and
exits with RESTART_EXIT, so the supervisor starts a fresh process for the next row instead of failing every row after
it. The worker exits right after writing that answer, without reading another line.
"""
import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

RESTART_EXIT = 75          # "start me again": the supervisor restarts the worker without counting it as a crash
_FATAL = ("cuda error", "cudnn_status", "cublas_status", "illegal memory access", "nvml_success", "nvmap",
          "device-side assert", "unspecified launch failure", "cuda driver")


def fatal_cuda(e):
    """True for errors after which this process's CUDA context cannot be trusted (an OOM is not one of them)."""
    if type(e).__name__ == "OutOfMemoryError":
        return False
    s = f"{type(e).__name__}: {e}".lower()
    return any(k in s for k in _FATAL)


def split_elapsed(line):
    """'@3.25,<csv row>' -> (3.25, '<csv row>'); a plain row -> (0.0, row)."""
    if line.startswith("@"):
        head, _, rest = line.partition(",")
        try:
            return float(head[1:]), rest
        except ValueError:
            pass
    return 0.0, line


def serve(loc, stdin, stdout, log, exit_fn=None):
    from . import diag, settings
    exit_fn = exit_fn or os._exit             # tests pass a stand-in
    worker = ThreadPoolExecutor(1)
    prev = None
    header = next(csv.reader([stdin.readline()]))
    for line in iter(stdin.readline, ""):
        t_in = time.time()
        if not line.strip():
            continue
        elapsed, line = split_elapsed(line)
        t0 = t_in - elapsed
        meta = dict(zip(header, next(csv.reader([line]))))
        name = meta["filename"]
        left = lambda: max(0.0, settings.HARD_DEADLINE_S - (time.time() - t0))  # noqa: E731
        if prev is not None and not prev.done():   # a cancelled row still finishing its current step: never overlap,
            try:                                   # but never wait past this row's own deadline either
                prev.result(timeout=left())
            except FutureTimeout:                  # the previous row's job ignored its cancel for a whole row: it
                stdout.write(f"RESULT,{name},no_match,,,\n")   # may never end (a CUDA hang), so answer this row
                stdout.flush()                                  # and exit for a fresh worker (supervisor restarts it)
                log(f"{name}: no_match {time.time() - t0:.2f}s {{'hard_deadline': True, 'blocked_by_previous': True}}")
                log(f"{name}: the previous row's job is still running: exiting for a fresh worker")
                return exit_fn(RESTART_EXIT)
            except Exception:
                pass
        loc.cancel.clear()
        fatal = []

        def job(path=os.path.join(settings.IMAGES_DIR, name), meta=meta, t0=t0, name=name):
            try:
                return loc.localise(path, meta, t0)
            except Exception as e:  # one bad image must not end the run
                log(f"{name}: {e!r}")
                if fatal_cuda(e):
                    fatal.append(e)
                return "no_match", None, None, None, {}

        diag.frame_start()
        prev = worker.submit(job)
        try:
            status, lat, lon, conf, info = prev.result(timeout=left())
        except FutureTimeout:
            loc.cancel.set()                         # rerank / fine loops stop at their next check
            status, lat, lon, conf, info = "no_match", None, None, None, {"hard_deadline": True}
            info["answered_at_s"] = round(time.time() - t0, 3)   # how close to HARD_DEADLINE_S the answer left
            tl = getattr(loc, "_tl", None)           # the stages that ended before the deadline (logging only)
            if tl is not None:
                info["tl"] = list(tl)
        try:
            diag.frame_end(info, loc)
        except Exception as e:                       # diagnostics must never cost an answer
            info["diag_err"] = repr(e)[:100]
        if lat is None:
            stdout.write(f"RESULT,{name},no_match,,,\n")
        else:
            stdout.write(f"RESULT,{name},{status},{lat:.8f},{lon:.8f},{conf:.3f}\n")
        stdout.flush()
        log(f"{name}: {status} {time.time() - t0:.2f}s {info}")
        diag.frame_idle()
        if prev.done():                            # after the answer (the next row is not waiting on this), and
            from .hostmem import after_frame       # never while a cancelled job still runs
            done = after_frame(loc)
            if done:
                log(f"[hostmem] after {name} {done}")
        if fatal:
            log(f"{name}: CUDA state is not trustworthy after {fatal[0]!r}: exiting for a fresh worker")
            stdout.flush()
            return exit_fn(RESTART_EXIT)


def worker_main():
    """`run serve-worker`: load everything, print READY, serve rows from stdin."""
    from . import diag, settings
    from .localise import Localiser, log
    if settings.DIAG and settings.DIAG_STDERR_TEE:
        diag.tee_stderr()
    loc = Localiser()
    print("READY", flush=True)
    serve(loc, sys.stdin, sys.stdout, log)
