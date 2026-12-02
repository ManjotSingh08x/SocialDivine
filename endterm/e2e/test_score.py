"""endterm/e2e/score.py: format checks, latency gate and points.   python -m pytest -q endterm/e2e"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score  # noqa: E402

META = ("filename,lat_sc,lon_sc,lat_gtruth,lon_gtruth,alt,cam_fx\n"
        "a.png,27.1,71.5,27.10000,71.50000,500,200\n"     # sigma = hypot(8, 7.5) = 10.97 m
        "b.png,27.1,71.5,27.10000,71.50000,500,200\n"
        "c.png,27.1,71.5,27.10000,71.50000,500,200\n")
GOOD = ("filename,status,lat,lon,confidence\n"
        "a.png,match,27.10005,71.50000,0.9\n"              # 5.6 m: within 1 sigma -> 10
        "b.png,no_match,,,\n"
        "c.png,match,27.11000,71.50000,0.5\n")             # 1.1 km: beyond 8 sigma -> -20, wrong
LOG = ("[supervisor] worker 1 ready after 30.0 s\n"
       "[endterm] row 1 a.png match 4.20 s\n[endterm] row 2 b.png no_match 29.60 s\n[endterm] row 3 c.png match 2.00 s\n")


def files(tmp_path, results=GOOD, log=LOG):
    for n, t in (("m.csv", META), ("r.csv", results), ("run.log", log)):
        (tmp_path / n).write_text(t)
    return str(tmp_path / "m.csv"), str(tmp_path / "r.csv"), str(tmp_path / "run.log")


def test_good_run(tmp_path):
    s = score.summarise(*files(tmp_path))
    assert s["ok"], s["errors"]
    assert (s["points"], s["wrong"], s["match"], s["rows"]) == (-10, 1, 2, 3)
    assert (s["lat_max_s"], s["over_deadline"], s["timed_rows"]) == (29.6, 0, 3)


def test_order_status_and_values_are_checked(tmp_path):
    bad = ("filename,status,lat,lon,confidence\nb.png,no_match,,,\na.png,match,,71.5,0.9\nc.png,maybe,,,\n")
    errs = score.summarise(*files(tmp_path, results=bad))["errors"]
    assert any("listed order" in e for e in errs)
    assert any("match with lat/lon" in e for e in errs)
    assert any("status 'maybe'" in e for e in errs)


def test_missing_row_and_header(tmp_path):
    s = score.summarise(*files(tmp_path, results=GOOD.rsplit("c.png", 1)[0]))
    assert not s["ok"] and "2 rows for 3 listed images" in s["errors"][0]
    assert not score.summarise(*files(tmp_path, results="name,status\n"))["ok"]


def test_latency_gate(tmp_path):
    s = score.summarise(*files(tmp_path, log=LOG.replace("29.60", "30.40")))
    assert not s["ok"] and s["over_deadline"] == 1
    s = score.summarise(*files(tmp_path, log=LOG.splitlines(True)[0]))
    assert not s["ok"] and any("no latency line" in e for e in s["errors"])


def test_points_bins():
    sig = score.sigma_m(500, 200)
    assert [score.points(k * sig, sig) for k in (0.5, 1.5, 3, 7, 9)] == [10, 6, 3, 0, -20]
    assert abs(score.sigma_m(50, 200) - score.sigma_m(100, 200)) < 1e-12      # altitude floored at 100 m


def test_solution_that_never_started_fails(tmp_path):
    log = "[supervisor] no worker became ready: answering every row no_match\n" + "".join(
        f"[supervisor] {n}: no_match, no worker ready within the deadline\n[endterm] row {i} {n} no_match 0.00 s\n"
        for i, n in enumerate(("a.png", "b.png", "c.png"), 1))
    res = "filename,status,lat,lon,confidence\n" + "".join(f"{n},no_match,,,\n" for n in ("a.png", "b.png", "c.png"))
    s = score.summarise(*files(tmp_path, results=res, log=log))
    assert not s["ok"] and s["supervisor_no_match"] == 3 and "never started" in s["errors"][0]
