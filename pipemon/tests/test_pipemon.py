"""End-to-end tests for pipemon on a Linux laptop (no root, no Jetson sources needed).

Run: pytest pipemon/tests      (needs gcc and make; the analysis test also needs pandas)
The daemon runs as the AddressSanitizer/UBSan build, and each test checks its log for errors.
"""
import csv
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEBUG_BIN = ROOT / "bin" / "pipemon-debug"
BIN = ROOT / "bin" / "pipemon"
FAKE = ROOT / "examples" / "fake_pipeline.py"
COMPONENTS = ("encoder", "retrieval", "matcher")


@pytest.fixture(scope="session", autouse=True)
def build():
    subprocess.run(["make", "-s", "-C", str(ROOT), "strict"], check=True)
    subprocess.run(["make", "-s", "-C", str(ROOT), "debug"], check=True)


@pytest.fixture
def sock_path():
    # Unix socket paths are limited to 108 bytes, so keep the socket in a short directory.
    d = tempfile.mkdtemp(prefix="pm", dir=os.environ.get("XDG_RUNTIME_DIR") or "/tmp")
    yield os.path.join(d, "s.sock")
    shutil.rmtree(d, ignore_errors=True)


class Daemon:
    def __init__(self, out, sock):
        self.out, self.sock = out, sock
        self.log = open(out.parent / "daemon.stderr", "w")
        self.proc = subprocess.Popen([str(DEBUG_BIN), "daemon", "--out", str(out), "--sock", sock,
                                      "--interval-ms", "10", "--nvmap-interval-ms", "50"],
                                     stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(100):
            if os.path.exists(sock):
                return
            time.sleep(0.05)
        raise RuntimeError("daemon did not create its socket")

    def env(self):
        return {**os.environ, "PIPEMON_SOCK": self.sock}

    def stop(self):
        time.sleep(1.1)  # let one flush/exit-check tick pass
        subprocess.run([str(BIN), "mark", "--sock", self.sock, "shutdown"], check=True)
        assert self.proc.wait(timeout=10) == 0
        self.log.close()
        text = (self.out.parent / "daemon.stderr").read_text()
        assert "AddressSanitizer" not in text and "runtime error" not in text, text

    def events(self):
        with open(self.out / "events.csv") as f:
            return list(csv.DictReader(f))

    def meta(self):
        return dict(line.split("=", 1) for line in (self.out / "meta.txt").read_text().splitlines() if "=" in line)


@pytest.fixture
def daemon(tmp_path, sock_path):
    d = Daemon(tmp_path / "run", sock_path)
    yield d
    if d.proc.poll() is None:
        d.proc.kill()


def run_fake(daemon, mode, queries=3):
    subprocess.run([sys.executable, str(FAKE), "--mode", mode, "--queries", str(queries), "--scale", "0.1"],
                   env=daemon.env(), check=True, capture_output=True)


def by_kind(events, kind, component=None):
    return [e for e in events if e["kind"] == kind and (component is None or e["component"] == component)]


def test_single_process(daemon):
    run_fake(daemon, "single")
    daemon.stop()
    ev = daemon.events()
    pids = {e["pid"] for e in ev if e["kind"] in ("ready", "span_start", "span_end")}
    assert len(pids) == 1, "single mode: all components in one process"
    pid = pids.pop()
    start_ns = int(next(e for e in by_kind(ev, "proc_seen") if e["pid"] == pid)["extra"].split("=")[1])
    for comp, load_mb in zip(COMPONENTS, (300, 100, 150)):
        assert len(by_kind(ev, "register", comp)) == 1
        load_start, ready = by_kind(ev, "load_start", comp)[0], by_kind(ev, "ready", comp)[0]
        assert 0 < start_ns < int(ready["t_ns"])
        grown_kb = int(ready["rss_kb"]) - int(load_start["rss_kb"])
        assert grown_kb > 0.8 * load_mb * 0.1 * 1024, (comp, grown_kb)
        ends = by_kind(ev, "span_end", comp)
        assert len(by_kind(ev, "span_start", comp)) == 3 and len(ends) == 3
        for e in ends:
            assert int(e["span_ns"]) > 0 and int(e["peak_rss_kb"]) >= int(e["rss_kb"]) * 0.5
            assert "unmatched" not in e["extra"]
        disk = by_kind(ev, "disk", comp)[0]
        assert "disk_kb=" in disk["extra"] and "error" not in disk["extra"]
    assert len(by_kind(ev, "mark", "query_sent")) == 3 and len(by_kind(ev, "mark", "result_received")) == 3
    with open(daemon.out / "samples_proc.csv") as f:
        assert any(r["pid"] == pid for r in csv.DictReader(f))
    meta = daemon.meta()
    assert meta["msgs_malformed"] == "0" and float(meta["daemon_cpu_user_s"]) >= 0
    assert by_kind(ev, "proc_exit") and by_kind(ev, "proc_exit")[0]["pid"] == pid


def test_separate_processes(daemon):
    run_fake(daemon, "multi")
    daemon.stop()
    ev = daemon.events()
    comp_pid = {e["component"]: e["pid"] for e in by_kind(ev, "ready")}
    assert set(comp_pid) == set(COMPONENTS)
    assert len(set(comp_pid.values())) == 3, "multi mode: one process per component"
    eval_pids = {e["pid"] for e in by_kind(ev, "mark", "query_sent")}
    assert len(eval_pids) == 1 and not eval_pids & set(comp_pid.values())
    for comp, pid in comp_pid.items():
        assert all(e["pid"] == pid for e in by_kind(ev, "span_end", comp))


def test_malformed_messages_are_counted(daemon):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    for msg in (b"garbage", b"v1 notanumber ready x -", b"v1 123 bogus_kind a b", b"x" * 2000):
        s.sendto(msg, daemon.sock)
    subprocess.run([str(BIN), "mark", "--sock", daemon.sock, "mark", "still_alive", "1"], check=True)
    daemon.stop()
    assert daemon.meta()["msgs_malformed"] == "4"
    assert by_kind(daemon.events(), "mark", "still_alive")


def test_shim_without_daemon_never_blocks(tmp_path):
    code = (
        "import time, pipemon as pm\n"
        "t = time.perf_counter()\n"
        "for i in range(1000):\n"
        "    with pm.span('x', i):\n"
        "        pass\n"
        "s = pm.stats()\n"
        "assert s['dropped'] == 2000 and s['sent'] == 0, s\n"
        "print(time.perf_counter() - t)\n"
    )
    env = {**os.environ, "PIPEMON_SOCK": str(tmp_path / "missing.sock"), "PYTHONPATH": str(ROOT / "python")}
    out = subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True)
    assert float(out.stdout) < 2.0


def test_shim_disabled(tmp_path):
    env = {**os.environ, "PIPEMON_DISABLE": "1", "PYTHONPATH": str(ROOT / "python")}
    out = subprocess.run([sys.executable, "-c", "import pipemon as pm; pm.ready('x'); print(pm.stats())"],
                         env=env, check=True, capture_output=True, text=True)
    assert "'sent': 0, 'dropped': 0" in out.stdout


def test_mark_client_reports_missing_daemon(tmp_path):
    r = subprocess.run([str(BIN), "mark", "--sock", str(tmp_path / "none.sock"), "mark", "x"], capture_output=True)
    assert r.returncode == 1 and b"is the daemon running" in r.stderr


def test_runner_and_analysis(tmp_path, sock_path):
    pd = pytest.importorskip("pandas")
    results = tmp_path / "results"
    env = {**os.environ, "PIPEMON_SOCK": sock_path, "PIPEMON_RESULTS": str(results), "COOLDOWN_S": "0"}
    subprocess.run(["bash", str(ROOT / "run_eval.sh"), "-n", "2", "--no-checks", "--foreground", "--label", "t",
                    "--", sys.executable, str(FAKE), "--queries", "3", "--scale", "0.1"],
                   env=env, check=True, capture_output=True, timeout=120)
    run = (results / "latest").resolve()
    assert (run / "exit_code").read_text().strip() == "0"
    for name in ("events.csv", "samples_sys.csv", "samples_proc.csv", "meta.txt", "run_meta.json", "cmd.sh"):
        assert (run / name).exists(), name
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(ROOT / "analysis" / "analyze.py"), str(results), str(out)],
                   check=True, capture_output=True)
    summary = pd.read_csv(out / "summary.csv")
    comps = set(summary["component"])
    assert set(COMPONENTS) <= comps and "end_to_end:query_sent->result_received" in comps
    enc = summary[summary["component"] == "encoder"].iloc[0]
    assert enc["latency_ms_n"] == 6 and enc["latency_ms_median"] > 5  # 2 repeats x 3 queries, ~12 ms each
    assert enc["startup_s_n"] == 2 and enc["load_sum_mb_median"] > 20
    per_repeat = pd.read_csv(out / "per_repeat.csv")
    assert sorted(per_repeat[per_repeat["component"] == "encoder"]["repeat"].astype(str)) == ["1", "2"]
    plots = {p.name for p in (out / "plots").glob("*.png")}
    assert {"latency_t.png", "load_memory_t.png", "startup_t.png"} <= plots
    assert any(p.startswith("timeline_") for p in plots)


def test_encoder_sweep_charts(daemon, tmp_path):
    pytest.importorskip("matplotlib")
    pd = pytest.importorskip("pandas")
    # Stand-in for encoder_pipeline.py: one process per configuration, named <model>.<precision>.<hw>.
    code = (
        "import sys, time, pipemon as pm\n"
        "name, ms = sys.argv[1], float(sys.argv[2])\n"
        "pm.loading(name); buf = bytearray(8 << 20); buf[::4096] = b'1' * 2048; pm.ready(name)\n"
        "for q in range(4):\n"
        "    with pm.span(name, item=q):\n"
        "        time.sleep(ms / 1000)\n"
    )
    env = {**daemon.env(), "PYTHONPATH": str(ROOT / "python")}
    for name, ms in [("modela.fp32.224", 20), ("modela.fp16.224", 10), ("modelb.fp32.224", 30),
                     ("modela.fp16.336", 15)]:
        subprocess.run([sys.executable, "-c", code, name, str(ms)], env=env, check=True)
    daemon.stop()
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(ROOT / "analysis" / "analyze.py"), str(daemon.out), str(out)],
                   check=True, capture_output=True)
    enc = pd.read_csv(out / "plots" / "encoder_summary.csv")
    assert set(enc["model"]) == {"modela", "modelb"} and set(enc["hw"]) == {224, 336}
    plots = {p.name for p in (out / "plots").glob("*.png")}
    assert {"encoder_latency.png", "encoder_memory.png", "encoder_startup.png", "encoder_latency_vs_memory.png"} <= plots
