"""sd/supervisor.py: a crashing, hanging or self-restarting worker never costs more than its own row, every row gets
one RESULT within the deadline, and the next rows are served by a fresh worker.

The real worker is replaced by fake_worker() below (same stdin/stdout protocol, started as a subprocess).

    python -m pytest -q tests/test_supervisor.py
"""
import io
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

from sd import settings, supervisor  # noqa: E402

FAKE = r'''
import csv, os, sys, time
if os.environ.get("FAKE_START_FAIL"):
    sys.exit(1)                                   # cannot start (missing file, import error): dies before READY
time.sleep(0.3)                                   # start-up
print("READY", flush=True)
print("some library chatter on stdout", flush=True)
header = sys.stdin.readline()
for line in iter(sys.stdin.readline, ""):
    if line.startswith("@"):
        line = line.split(",", 1)[1]
    name = next(csv.reader([line]))[0]
    if name.startswith("crash"):
        os._exit(139)                             # dies without answering (segfault, OOM kill)
    if name.startswith("hang"):
        time.sleep(60)                            # stuck: no answer at all
    print(f"RESULT,{name},match,27.10000000,71.50000000,0.900", flush=True)
    if name.startswith("fatal"):
        os._exit(75)                              # answered, then exits for a fresh CUDA context
    if name.startswith("slowexit"):
        time.sleep(0.8)                           # answered, exiting, but the teardown (freeing GPU memory) is slow:
        os._exit(75)                              # the next row reaches this worker and is never read
'''


def run(rows, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "HARD_DEADLINE_S", 2.0)
    monkeypatch.setattr(supervisor, "BACKSTOP_S", 2.3)
    monkeypatch.setattr(supervisor, "MIN_LEFT_S", 0.5)
    fake = tmp_path / "fake_worker.py"
    fake.write_text(FAKE)
    stamps = []

    class Out(io.StringIO):
        def write(self, s):
            for ln in s.splitlines():
                if ln:
                    stamps.append((time.time(), ln))
            return super().write(s)

    sup = supervisor.Supervisor([sys.executable, str(fake)])
    out = Out()

    class In(io.StringIO):           # the harness: the next row only after the previous answer
        def readline(self):
            line = super().readline()
            In.sent = time.time()
            return line

    sup.run(In(rows), out)
    return sup, stamps


def results(stamps):
    return [s for _, s in stamps if s.startswith("RESULT")]


def test_crash_costs_one_row(monkeypatch, tmp_path):
    rows = "filename,a\nok1.png,1\ncrash1.png,1\nok2.png,1\nok3.png,1\n"
    sup, stamps = run(rows, monkeypatch, tmp_path)
    assert stamps[0][1] == "READY"
    assert results(stamps) == ["RESULT,ok1.png,match,27.10000000,71.50000000,0.900",
                               "RESULT,crash1.png,no_match,,,",
                               "RESULT,ok2.png,match,27.10000000,71.50000000,0.900",   # fresh worker, same row budget
                               "RESULT,ok3.png,match,27.10000000,71.50000000,0.900"]
    assert sup.restarts == 1


def test_hang_is_answered_and_worker_replaced(monkeypatch, tmp_path):
    rows = "filename,a\nhang1.png,1\nok1.png,1\n"
    t = time.time()
    sup, stamps = run(rows, monkeypatch, tmp_path)
    res = results(stamps)
    assert res[0] == "RESULT,hang1.png,no_match,,,"
    assert res[1].startswith("RESULT,ok1.png,match,")
    hang_at = [ts for ts, s in stamps if s.startswith("RESULT,hang1")][0]
    assert hang_at - t < 0.3 + 2.3 + 0.5                 # start-up + backstop, not 60 s
    assert sup.restarts == 1


def test_fatal_exit_restarts_after_answering(monkeypatch, tmp_path):
    rows = "filename,a\nfatal1.png,1\nok1.png,1\nfatal2.png,1\nok2.png,1\n"
    sup, stamps = run(rows, monkeypatch, tmp_path)
    assert [s.split(",")[2] for s in results(stamps)] == ["match"] * 4
    assert sup.restarts == 2


def test_every_row_answered_once_and_in_time(monkeypatch, tmp_path):
    rows = "filename,a\n" + "".join(f"{n}{i}.png,1\n" for i, n in enumerate(["ok", "crash", "crash", "hang", "ok",
                                                                                "fatal", "ok"]))
    sup, stamps = run(rows, monkeypatch, tmp_path)
    res = results(stamps)
    assert [r.split(",")[1] for r in res] == [f"{n}{i}.png" for i, n in enumerate(["ok", "crash", "crash", "hang",
                                                                                     "ok", "fatal", "ok"])]
    assert "RESULT,ok6.png,match,27.10000000,71.50000000,0.900" in res


def test_slow_teardown_after_restart_exit_resends_next_row(monkeypatch, tmp_path):
    """The row sent while a RESTART_EXIT worker is still tearing down (> 0.5 s) is resent, not lost."""
    rows = "filename,a\nslowexit1.png,1\nok1.png,1\nok2.png,1\n"
    sup, stamps = run(rows, monkeypatch, tmp_path)
    assert [s.split(",")[2] for s in results(stamps)] == ["match"] * 3
    assert sup.restarts == 1


def test_worker_that_cannot_start_still_answers_every_row(monkeypatch, tmp_path):
    """Dies before READY every time: after MAX_EARLY_DEATHS the supervisor stops restarting, prints READY and answers
    every row no_match at once (a complete output instead of a hang)."""
    monkeypatch.setenv("FAKE_START_FAIL", "1")
    monkeypatch.setattr(supervisor, "BACKOFF_S", 0.01)
    monkeypatch.setattr(supervisor, "MAX_EARLY_DEATHS", 3)
    t = time.time()
    sup, stamps = run("filename,a\nok1.png,1\nok2.png,1\n", monkeypatch, tmp_path)
    assert stamps[0][1] == "READY"
    assert results(stamps) == ["RESULT,ok1.png,no_match,,,", "RESULT,ok2.png,no_match,,,"]
    assert sup.broken and time.time() - t < 10
