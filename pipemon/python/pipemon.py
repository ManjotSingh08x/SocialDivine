"""Python shim for pipemon: report pipeline component events to the pipemon daemon.

Stdlib only (Python 3.8+). Every call takes a CLOCK_MONOTONIC timestamp here and sends one
non-blocking Unix datagram; if the daemon is not running, events are dropped silently and
counted, so instrumented code never blocks or fails because of monitoring.

    import pipemon as pm
    pm.register("encoder", paths=["/opt/models/dinov3", "/weights/enc.pth"])  # disk footprint
    pm.loading("encoder")
    model = load()
    pm.ready("encoder")                       # startup = process start -> ready
    with pm.span("encoder", item=query_id):   # latency + peak memory for this item
        vecs = model(x).cpu()                 # end the span after the result is on the CPU
    pm.mark("query_sent", item=query_id)      # free-form marks, e.g. for end-to-end latency

The daemon learns the sender's pid from the kernel, so this works inside a container (mount
the socket directory, e.g. -v /run/pipemon:/run/pipemon) and across fork()/multiprocessing.

Environment: PIPEMON_SOCK (default /run/pipemon/pipemon.sock), PIPEMON_DISABLE=1 (no-op).
"""
import os
import socket
import time
from contextlib import contextmanager

SOCK_PATH = os.environ.get("PIPEMON_SOCK", "/run/pipemon/pipemon.sock")
DISABLED = os.environ.get("PIPEMON_DISABLE") == "1"
MSG_MAX = 512

_sock = None
_sent = 0
_dropped = 0


def _token(value):
    """One protocol token: no whitespace or commas, '-' for empty."""
    text = str(value) if value is not None else ""
    text = "_".join(text.split()).replace(",", "_")
    return text or "-"


def _send(kind, component="-", item="-", extra=()):
    global _sock, _sent, _dropped
    if DISABLED:
        return
    t = time.monotonic_ns()
    msg = f"v1 {t} {kind} {_token(component)} {_token(item)}"
    for key, value in extra:
        part = f" {_token(key)}={_token(value)}"
        if len(msg) + len(part) > MSG_MAX:
            break
        msg += part
    try:
        if _sock is None:
            _sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            _sock.setblocking(False)
        _sock.sendto(msg.encode(), SOCK_PATH)
        _sent += 1
    except OSError:  # no daemon, stale socket, or receive buffer full: never disturb the pipeline
        _dropped += 1


def register(component, paths=()):
    """Announce a component and the files/directories whose disk size should be recorded."""
    _send("register", component, "-", [("path", p) for p in paths])


def loading(component):
    """The component starts loading (weights, CUDA context, indexes)."""
    _send("load_start", component)


def ready(component):
    """The component is fully loaded and can serve its first request."""
    _send("ready", component)


def span_start(component, item="-"):
    _send("span_start", component, item)


def span_end(component, item="-", ok=True):
    _send("span_end", component, item, () if ok else [("ok", 0)])


@contextmanager
def span(component, item="-"):
    """Time one unit of work (data in -> result out) for `item`; marks failures with ok=0."""
    span_start(component, item)
    ok = False
    try:
        yield
        ok = True
    finally:
        span_end(component, item, ok)


def mark(name, item="-", **values):
    """A free-form point event, e.g. mark("query_sent", item=qid)."""
    _send("mark", name, item, sorted(values.items()))


def stats():
    """Messages sent and dropped by this process (dropped = daemon not reachable)."""
    return {"sent": _sent, "dropped": _dropped, "socket": SOCK_PATH, "disabled": DISABLED}
