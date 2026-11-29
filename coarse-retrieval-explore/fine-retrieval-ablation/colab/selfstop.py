"""In-VM auto-stop: a daemon thread inside the Colab kernel that ends its own runtime (google.colab.runtime.unassign)
when the work is finished or has stopped, so no session keeps billing, even with the laptop switched off.

Installed by colab/selfstop_install.sh (laptop):  colab exec -s <session> -f <this file with SELFSTOP_* filled in>.
Tested on throwaway CLI sessions: unassign() from the kernel, also from a background thread after the starting cell
returned, terminates the session.

Stops when (checked every POLL_S):
  1. the done marker exists on Drive (fre/runs/CPU_DONE or GPU_DONE), or
  2. no pipeline process has run for IDLE_MIN consecutive minutes (finished, crashed, or this machine's part is done), or
  3. MAX_HOURS since installation (safety cap).
Before ending: GRACE_S wait, then Drive is flushed: rclone mounts are unmounted and rclone is given up to 15 min to
finish its pending uploads (it exits when done); the Colab Drive mount is flushed with drive.flush_and_unmount().
Log: MyDrive/socialdivine/logs/selfstop_<hostname>.log (written before the flush, so it survives).
"""
import os
import socket
import subprocess
import threading
import time

MARKER = "SELFSTOP_MARKER"            # replaced by selfstop_install.sh
IDLE_MIN = float("SELFSTOP_IDLE_MIN")
MAX_HOURS = float("SELFSTOP_MAX_HOURS")
POLL_S = 60
GRACE_S = 180
DRIVE = "/content/drive/MyDrive/socialdivine"
PATTERNS = ("run_colab.sh", "train.py", "exp.py", "sweep.py", "refine.py", "fallback.py", "bootstrap.sh",
            "resume.sh", "after_boot.sh", "run_cpu.sh", "run_gpu.sh", "gates.py")


def _log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} selfstop[{socket.gethostname()}]: {msg}"
    try:
        os.makedirs(f"{DRIVE}/logs", exist_ok=True)
        with open(f"{DRIVE}/logs/selfstop_{socket.gethostname()}.log", "a") as f:
            f.write(line + "\n")
    except OSError:
        pass
    print(line, flush=True)


def _pipeline_procs():
    me = os.getpid()
    n = 0
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="ignore")
        except OSError:
            continue
        if any(p in cmd for p in PATTERNS):
            n += 1
    return n


def _flush_drive():
    mounts = open("/proc/mounts").read()
    if "rclone" in mounts or "fuse.rclone" in mounts:
        subprocess.run(["sync"], timeout=300)
        subprocess.run(["fusermount", "-u", "/content/drive/MyDrive"], timeout=120)
        for _ in range(90):                       # rclone exits once its write-back uploads are done
            if subprocess.run(["pgrep", "-f", "rclone mount"], capture_output=True).returncode != 0:
                return "rclone flushed"
            time.sleep(10)
        return "rclone still uploading after 15 min (stopping anyway)"
    try:
        from google.colab import drive
        drive.flush_and_unmount()
        return "colab drive flushed"
    except Exception as e:  # noqa: BLE001
        return f"drive flush skipped: {e!r}"


def _watch():
    t0, idle_since = time.time(), None
    _log(f"armed: marker {MARKER}, idle {IDLE_MIN} min, cap {MAX_HOURS} h")
    while True:
        reason = None
        if os.path.exists(f"{DRIVE}/fre/runs/{MARKER}"):
            reason = f"done marker {MARKER}"
        elif MAX_HOURS > 0 and time.time() - t0 > MAX_HOURS * 3600:
            reason = f"safety cap {MAX_HOURS} h"
        else:
            n = _pipeline_procs()
            if n:
                idle_since = None
            else:
                idle_since = idle_since or time.time()
                if time.time() - idle_since >= IDLE_MIN * 60:
                    reason = f"no pipeline process for {IDLE_MIN} min"
        if reason:
            _log(f"stopping: {reason}; grace {GRACE_S} s, then Drive flush")
            time.sleep(GRACE_S)
            _log(f"flush: {_flush_drive()}; unassigning runtime")
            from google.colab import runtime
            runtime.unassign()
            return
        time.sleep(POLL_S)


if not any(t.name == "selfstop" for t in threading.enumerate()):
    threading.Thread(target=_watch, daemon=True, name="selfstop").start()
    print("selfstop thread started", flush=True)
else:
    print("selfstop thread already running", flush=True)
