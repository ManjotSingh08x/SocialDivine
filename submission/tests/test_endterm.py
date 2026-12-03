"""sd/endterm.py (`run <preprocessed_ref> <input_dir> <output_path>`): one CSV row per listed image, in order, in the
end-term format; crashes and hangs cost one row; ground-truth columns never reach the solution.

The real worker is replaced by a fake one with the same stdin/stdout protocol (as in test_supervisor.py).

    python -m pytest -q tests/test_endterm.py
"""
import csv
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

from sd import endterm, settings, supervisor  # noqa: E402

FAKE = r'''
import csv, os, sys, time
print("READY", flush=True)
header = next(csv.reader([sys.stdin.readline()]))
assert not any("gtruth" in h for h in header), header      # ground truth must never reach the solution
assert header[0] == "filename", header
assert os.environ["SD_IMAGES"].endswith(sys.argv[1]), os.environ["SD_IMAGES"]
for line in iter(sys.stdin.readline, ""):
    if line.startswith("@"):
        line = line.split(",", 1)[1]
    meta = dict(zip(header, next(csv.reader([line]))))
    name = meta["filename"]
    if name.startswith("crash"):
        os._exit(139)
    if name.startswith("hang"):
        time.sleep(60)
    if name.startswith("nomatch"):
        print(f"RESULT,{name},no_match,,,", flush=True)
        continue
    print(f"RESULT,{name},match,{float(meta['lat_sc']):.8f},71.50000000,0.900", flush=True)
'''


@pytest.fixture
def env(monkeypatch, tmp_path):
    for k in ("SD_PREPROCESS", "SD_MAP", "SD_IMAGES"):
        monkeypatch.setenv(k, "unset")
    monkeypatch.setattr(settings, "HARD_DEADLINE_S", 2.0)
    monkeypatch.setattr(supervisor, "BACKSTOP_S", 2.3)
    monkeypatch.setattr(supervisor, "MIN_LEFT_S", 0.5)
    ref = tmp_path / "ref"
    (ref / "map").mkdir(parents=True)
    (ref / "index.json").write_text("{}")
    fake = tmp_path / "fake_worker.py"
    fake.write_text(FAKE)
    return ref, fake, tmp_path


def run(env, monkeypatch, csv_text, images_sub="images", columns_first=None):
    ref, fake, tmp = env
    inp = tmp / "input"
    inp.mkdir()
    if images_sub:
        (inp / images_sub).mkdir()
    (inp / "metadata.csv").write_text(csv_text)
    expect = "images" if images_sub else "input"

    class FakeSup(supervisor.Supervisor):
        def __init__(self):
            super().__init__([sys.executable, str(fake), expect])

    monkeypatch.setattr(supervisor, "Supervisor", FakeSup)
    out = tmp / "out" / "results.csv"
    endterm.main([str(ref), str(inp), str(out)])
    with open(out, newline="") as f:
        return list(csv.reader(f))


def test_rows_in_order_and_format(env, monkeypatch, capsys):
    rows = run(env, monkeypatch, "filename,lat_sc,lon_sc,alt,lat_gtruth,lon_gtruth\n"
                                 "b.png,27.1,71.5,500,1,1\nnomatch.png,27.2,71.5,500,1,1\na.png,27.3,71.5,500,1,1\n")
    assert rows[0] == ["filename", "status", "lat", "lon", "confidence"]
    assert rows[1] == ["b.png", "match", "27.10000000", "71.50000000", "0.900"]
    assert rows[2] == ["nomatch.png", "no_match", "", "", ""]
    assert rows[3][:2] == ["a.png", "match"]                 # listed order, not sorted
    assert len(rows) == 4
    ref = env[0]
    assert os.environ["SD_PREPROCESS"] == str(ref) and os.environ["SD_MAP"] == str(ref / "map")
    timed = [ln.split() for ln in capsys.readouterr().err.splitlines() if ln.startswith("[endterm] row ")]
    assert [t[3:5] for t in timed] == [["b.png", "match"], ["nomatch.png", "no_match"], ["a.png", "match"]]
    assert all(0 <= float(t[5]) < 2.3 and t[6] == "s" for t in timed)   # one latency per row, under the backstop


def test_crash_and_hang_cost_one_row_each(env, monkeypatch):
    rows = run(env, monkeypatch, "filename,lat_sc,lon_sc\nok1.png,27.1,71.5\ncrash1.png,27,71\nhang1.png,27,71\n"
                                 "ok2.png,27.4,71.5\n")
    assert [r[:2] for r in rows[1:]] == [["ok1.png", "match"], ["crash1.png", "no_match"], ["hang1.png", "no_match"],
                                         ["ok2.png", "match"]]


def test_other_name_column_and_flat_input_folder(env, monkeypatch):
    rows = run(env, monkeypatch, "lat_sc,name,lon_sc\n27.1,x.png,71.5\n", images_sub=None)
    assert rows[1][:2] == ["x.png", "match"]


def test_bad_paths_are_refused(tmp_path):
    with pytest.raises(SystemExit):
        endterm.main([str(tmp_path / "nope"), str(tmp_path), str(tmp_path / "o.csv")])
    (tmp_path / "ref").mkdir()
    (tmp_path / "ref" / "index.json").write_text("{}")
    with pytest.raises(SystemExit):
        endterm.main([str(tmp_path / "ref"), str(tmp_path / "missing"), str(tmp_path / "o.csv")])
