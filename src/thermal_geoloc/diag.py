"""Run-time diagnostics for the Orin (logging only: nothing here changes an answer).

Three things, all switched by settings.DIAG_* and cheap enough to stay on:

  - Per-call timing of map reads (MapSet.render): wall time, the calling thread's CPU time and its major page faults.
    A read slower than DIAG_SLOW_READ_S is recorded with those numbers, so a stall shows whether the thread was
    computing (CPU ~ wall), waiting on I/O (major faults) or blocked (neither: a lock, the GIL, direct reclaim).
  - A watchdog thread. When one map read runs longer than DIAG_WATCH_READ_S, or a frame makes no progress (no stage
    ended) for DIAG_WATCH_FRAME_S, it logs one `[diag] stall` line: the Python stack of every thread, every task's
    state / wait channel / fault counters, the kernel's reclaim and compaction counters (/proc/vmstat), memory, CPU and
    GPU clocks and temperatures. A second snapshot follows DIAG_WATCH_AGAIN_S later if the call is still running.
  - Per-frame memory: torch.cuda allocated / reserved / peak, the caching allocator's retries (a failed cudaMalloc,
    which on the Orin prints `NvMapMemAllocInternalTagged ... error 12`) and OOMs, the cuFFT plan cache, process RSS,
    the GDAL block cache, and the sizes of the pipeline's own caches.

Optional (DIAG_STDERR_TEE): fd 2 goes through a pipe whose reader thread copies every line to the real stderr and
keeps the lines that native libraries write (the NvMap messages) with their time, so a frame's log says in which
stage they appeared.
"""
import os
import sys
import threading
import time
import traceback

from . import settings

_lock = threading.Lock()
_ops = {}                 # (thread id, op name) -> [name, t_start, detail, dumped_count]
_frame = {"t0": None, "progress": None, "dumped": 0, "reads": [], "nread": 0, "read_s": 0.0, "slow": [],
          "events": [], "stalls": []}
_vm0 = {}
_started = False
_TEE_EVENTS = []          # (time, line) written to fd 2 by native code


# ---------------------------------------------------------------- small /proc readers
def _read(path, default=""):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return default


def thread_faults():
    """(minflt, majflt) of the calling thread."""
    s = _read("/proc/thread-self/stat")
    if not s:
        return 0, 0
    f = s.rsplit(")", 1)[1].split()
    return int(f[7]), int(f[9])          # fields 10 and 12 of stat (after pid, comm)


def vmstat(keys=("allocstall_normal", "allocstall_movable", "pgscan_direct", "pgsteal_direct", "compact_stall",
                 "compact_fail", "compact_success", "pgmajfault", "pswpin", "pswpout", "pgpgin", "thp_fault_alloc",
                 "thp_fault_fallback", "kswapd_low_wmark_hit_quickly", "workingset_refault_file")):
    out = {}
    for line in _read("/proc/vmstat").splitlines():
        k, _, v = line.partition(" ")
        if k in keys:
            out[k] = int(v)
    return out


def meminfo(keys=("MemFree", "MemAvailable", "Cached", "AnonPages", "AnonHugePages", "SwapFree", "Dirty", "CmaFree",
                  "Mapped", "Shmem", "KReclaimable")):
    out = {}
    for line in _read("/proc/meminfo").splitlines():
        k, _, v = line.partition(":")
        if k in keys:
            out[k] = int(v.split()[0]) // 1024
    return out


def proc_status():
    out = {}
    for line in _read("/proc/self/status").splitlines():
        k, _, v = line.partition(":")
        if k in ("VmRSS", "RssAnon", "RssFile", "RssShmem", "VmSwap", "Threads"):
            out[k] = int(v.split()[0]) // (1 if k == "Threads" else 1024)
    return out


def clocks():
    """CPU MHz per online core, GPU MHz, temperatures (C), GPU throttle flag when the kernel exposes one."""
    cpu = []
    for i in range(16):
        v = _read(f"/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_cur_freq").strip()
        if v:
            cpu.append(int(v) // 1000)
    out = {"cpu_mhz": cpu}
    for p in ("/sys/devices/platform/gpu.0/devfreq/17000000.gpu/cur_freq", "/sys/class/devfreq/17000000.gpu/cur_freq"):
        v = _read(p).strip()
        if v:
            out["gpu_mhz"] = int(v) // 1000000
            break
    temps = {}
    for i in range(12):
        t = _read(f"/sys/class/thermal/thermal_zone{i}/temp").strip()
        if t:
            temps[_read(f"/sys/class/thermal/thermal_zone{i}/type").strip() or str(i)] = round(int(t) / 1000, 1)
    out["temp_c"] = temps
    return out


def tasks():
    """[(tid, comm, state, wchan, utime_cs, stime_cs, majflt)] of this process's threads."""
    out = []
    try:
        tids = os.listdir("/proc/self/task")
    except OSError:
        return out
    for tid in tids:
        s = _read(f"/proc/self/task/{tid}/stat")
        if not s:
            continue
        head, _, rest = s.rpartition(")")
        comm = head.split("(", 1)[1]
        f = rest.split()
        out.append((int(tid), comm, f[0], _read(f"/proc/self/task/{tid}/wchan").strip() or "-", int(f[11]),
                    int(f[12]), int(f[9])))
    return out


def gdal_cache_mb():
    try:
        import ctypes
        import rasterio
        libdir = os.path.join(os.path.dirname(rasterio.__file__), "..", "rasterio.libs")
        cands = [os.path.join(libdir, f) for f in os.listdir(libdir) if f.startswith("libgdal")] if os.path.isdir(libdir) else []
        lib = None
        for c in cands + ["libgdal.so"]:
            try:
                lib = ctypes.CDLL(c, mode=ctypes.RTLD_NOLOAD | ctypes.RTLD_GLOBAL) if c != "libgdal.so" else ctypes.CDLL(c)
                break
            except OSError:
                continue
        if lib is None:
            return None
        lib.GDALGetCacheUsed64.restype = ctypes.c_int64
        lib.GDALGetCacheMax64.restype = ctypes.c_int64
        return round(lib.GDALGetCacheUsed64() / 2 ** 20, 1), round(lib.GDALGetCacheMax64() / 2 ** 20, 1)
    except Exception:
        return None


_gdal_fn = None


def _gdal():
    global _gdal_fn
    if _gdal_fn is None:
        _gdal_fn = gdal_cache_mb() is not None and gdal_cache_mb or (lambda: None)
    return _gdal_fn()


# ---------------------------------------------------------------- per-read timing
class Read:
    """with diag.Read("render", detail): times one map read on the calling thread."""
    __slots__ = ("name", "detail", "t", "c", "f", "tid")

    def __init__(self, name, detail=None):
        self.name, self.detail = name, detail

    def __enter__(self):
        if not settings.DIAG:
            return self
        self.tid = (threading.get_ident(), self.name)
        self.t, self.c, self.f = time.time(), time.thread_time(), thread_faults()[1]
        with _lock:
            _ops[self.tid] = [self.name, self.t, self.detail, 0]
        return self

    def __exit__(self, *exc):
        if not settings.DIAG:
            return False
        dt = time.time() - self.t
        cpu = time.thread_time() - self.c
        maj = thread_faults()[1] - self.f
        with _lock:
            _ops.pop(self.tid, None)
            _frame["nread"] += 1
            _frame["read_s"] += dt
            if dt >= settings.DIAG_SLOW_READ_S:
                _frame["slow"].append((self.name, round(dt, 3), round(cpu, 3), maj,
                                       threading.current_thread().name[:12], self.detail))
        return False


# ---------------------------------------------------------------- frame hooks (called by serve.py and Localiser)
def frame_start():
    global _vm0
    if not settings.DIAG:
        return
    _ensure_started()
    with _lock:
        _frame.update(t0=time.time(), progress=time.time(), dumped=0, nread=0, read_s=0.0, slow=[], stalls=[],
                      seg_at=[])
        _frame.pop("last", None)
    _vm0 = vmstat()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            _frame["cuda0"] = _cuda_counters(torch)
    except Exception:
        pass


def progress(stage=None):
    """A stage ended (Localiser._mark): the frame is not stuck. Also notes the stages during which the CUDA caching
    allocator had to retry a failed cudaMalloc (the Orin's NvMap ENOMEM messages) or a new segment was cudaMalloc'ed."""
    now = time.time()
    _frame["progress"] = now
    if not settings.DIAG or stage is None or _frame.get("cuda0") is None:
        return
    try:
        import torch
        s = torch.cuda.memory_stats()
        r, m = s.get("num_alloc_retries", 0), s.get("segment.all.allocated", 0)
        last = _frame.setdefault("last", (_frame["cuda0"]["retries"], _frame["cuda0"]["cudamalloc"]))
        if (r, m) != last:
            _frame.setdefault("seg_at", []).append((stage, round(now - _frame["t0"], 2), m - last[1], r - last[0]))
            _frame["last"] = (r, m)
    except Exception:
        pass


def _cuda_counters(torch):
    s = torch.cuda.memory_stats()
    return {"retries": s.get("num_alloc_retries", 0), "ooms": s.get("num_ooms", 0),
            "segs": s.get("segment.all.current", 0), "cudamalloc": s.get("segment.all.allocated", 0),
            "cudafree": s.get("segment.all.freed", 0)}


def frame_end(info, loc=None):
    """Adds info["diag"]: memory, allocator, reads, stalls, kernel counter deltas over the frame."""
    if not settings.DIAG:
        return
    d = {}
    try:
        import torch
        if torch.cuda.is_available():
            c = _cuda_counters(torch)
            c0 = _frame.get("cuda0") or c
            d.update(alloc_mb=round(torch.cuda.memory_allocated() / 2 ** 20, 1),
                     reserved_mb=round(torch.cuda.memory_reserved() / 2 ** 20, 1),
                     peak_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
                     peak_res_mb=round(torch.cuda.max_memory_reserved() / 2 ** 20, 1),
                     alloc_retries=c["retries"] - c0["retries"], ooms=c["ooms"] - c0["ooms"],
                     segs=c["segs"], cudamalloc=c["cudamalloc"] - c0["cudamalloc"],
                     cudafree=c["cudafree"] - c0["cudafree"])
            try:
                d["fft_plans"] = torch.backends.cuda.cufft_plan_cache.size
            except Exception:
                pass
    except Exception as e:
        d["cuda_err"] = repr(e)[:80]
    d.update({k.lower(): v for k, v in proc_status().items()})
    g = _gdal()
    if g:
        d["gdal_mb"] = g[0]
    vm = vmstat()
    d["vm"] = {k: vm[k] - _vm0.get(k, 0) for k in vm if vm[k] - _vm0.get(k, 0)}
    mi = meminfo(("MemFree", "MemAvailable", "Cached"))
    d["host_mb"] = mi
    with _lock:
        d.update(reads=_frame["nread"], read_s=round(_frame["read_s"], 3), slow_reads=list(_frame["slow"]))
        if _frame["stalls"]:
            d["stalls"] = list(_frame["stalls"])
        if _frame.get("seg_at"):
            d["seg_at"] = list(_frame["seg_at"])[:30]   # (stage, t, new cudaMalloc segments, alloc retries)
    t0 = _frame.get("t0") or time.time()
    ev = [e for e in list(_TEE_EVENTS) if e[0] >= t0]
    if ev:
        d["stderr"] = [(round(t - t0, 3), line[:100]) for t, line in ev[:20]]
    if loc is not None:
        d["caches"] = cache_sizes(loc)
    info["diag"] = d


def cache_sizes(loc):
    out = {}
    try:
        from . import rerank
        out["filt"] = len(rerank._FILT)
    except Exception:
        pass
    try:
        from . import query
        out["undist"] = query._undistort_maps.cache_info().currsize
    except Exception:
        pass
    m2 = getattr(loc, "matcher2", None)
    g = getattr(m2, "_graph", None)
    if g is not None:
        out["graph_captures"] = g.captures
    return out


# ---------------------------------------------------------------- watchdog
def _ensure_started():
    global _started
    if _started:
        return
    _started = True
    threading.Thread(target=_watch, name="geoloc-diag-watch", daemon=True).start()


def snapshot(reason):
    """One line of everything: stacks of all threads, tasks, kernel counters since the frame began, clocks."""
    frames = sys._current_frames()
    names = {t.ident: t.name for t in threading.enumerate()}
    stacks = {}
    for tid, fr in frames.items():
        if names.get(tid, "").startswith("geoloc-diag"):
            continue
        st = traceback.extract_stack(fr)[-6:]
        stacks[names.get(tid, str(tid))[:20]] = [f"{os.path.basename(s.filename)}:{s.lineno}:{s.name}" for s in st]
    vm = vmstat()
    return {"reason": reason, "t_frame": round(time.time() - (_frame.get("t0") or time.time()), 2),
            "stacks": stacks, "tasks": tasks(),
            "vm": {k: vm[k] - _vm0.get(k, 0) for k in vm if vm[k] - _vm0.get(k, 0)}, "mem": meminfo(),
            "proc": proc_status(), "clocks": clocks(), "load": _read("/proc/loadavg").split()[:3]}


def _emit(snap):
    try:
        os.write(_ORIG_ERR_FD if _ORIG_ERR_FD is not None else 2, f"[diag] stall {snap!r}\n".encode())
    except OSError:
        pass
    with _lock:
        _frame["stalls"].append((snap["reason"], snap["t_frame"]))


def _watch():
    while True:
        time.sleep(0.25)
        if not settings.DIAG:
            continue
        now = time.time()
        todo = []
        with _lock:
            for tid, op in _ops.items():
                name, t, detail, n = op
                lim = settings.DIAG_WATCH_READ_S + n * settings.DIAG_WATCH_AGAIN_S
                if n < 2 and now - t > lim:
                    op[3] += 1
                    todo.append(f"{name} running {now - t:.1f} s {detail}")
            p, t0 = _frame.get("progress"), _frame.get("t0")
            if p and t0 and _frame["dumped"] < 2 and now - p > settings.DIAG_WATCH_FRAME_S * (1 + _frame["dumped"]):
                _frame["dumped"] += 1
                todo.append(f"no stage ended for {now - p:.1f} s")
        for r in todo:
            _emit(snapshot(r))


def frame_idle():
    """Between frames: the frame watchdog must not fire while the worker waits for the next row."""
    _frame["progress"] = None


# ---------------------------------------------------------------- stderr tee (native library messages)
_ORIG_ERR_FD = None


def tee_stderr():
    """fd 2 -> pipe -> this reader thread -> the real stderr; lines are also kept with their time."""
    global _ORIG_ERR_FD
    if _ORIG_ERR_FD is not None:
        return
    sys.stderr.flush()
    _ORIG_ERR_FD = os.dup(2)
    r, w = os.pipe()
    os.dup2(w, 2)
    os.close(w)

    def pump():
        buf = b""
        while True:
            try:
                chunk = os.read(r, 65536)
            except OSError:
                return
            if not chunk:
                return
            try:
                os.write(_ORIG_ERR_FD, chunk)
            except OSError:
                pass
            buf += chunk
            *lines, buf = buf.split(b"\n")
            now = time.time()
            for ln in lines:
                s = ln.decode("utf-8", "replace")
                if s and not s.startswith(("[", " ")) and ".png:" not in s:   # our own log lines are not events
                    _TEE_EVENTS.append((now, s))
                    del _TEE_EVENTS[:-500]

    threading.Thread(target=pump, name="geoloc-diag-tee", daemon=True).start()
