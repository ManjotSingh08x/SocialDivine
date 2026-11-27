"""Pools from a synthetic DSMAC cache, materialised split, match.py resume / atomic cache / CSV columns (stub backend)."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from fusion_sweep import match as M  # noqa: E402
from fusion_sweep import pools as P  # noqa: E402

_spec = importlib.util.spec_from_file_location("make_devset", os.path.join(ROOT, "scripts", "make_devset.py"))
md = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(md)

TILE_M = 100.0


def _cache(path, true=(40.0, -20.0), n_cand=200, n_peak=200):
    k = np.arange(n_cand)
    ce, cn = k * 60.0 - 2000.0, np.zeros(n_cand)
    pe, pn = np.arange(n_peak) * 60.0 - 2000.0 + 7.0, np.full(n_peak, 500.0)  # distinct row from the candidates
    pe[3], pn[3] = ce[5] + 0.3, cn[5]                                           # dup of candidate 5 (within 1 m)
    np.savez(path, cand_e=ce, cand_n=cn, cand_score=-k.astype(float), peak_e=pe, peak_n=pn, peak_s=-k.astype(float),
             true_e=true[0], true_n=true[1], tile_m=TILE_M)


@pytest.fixture
def caches(tmp_path):
    dirs = {}
    for c in P.CONFIGS:
        d = tmp_path / c
        d.mkdir()
        _cache(str(d / "f1.npz"), true=(pe := 2 * 60.0 - 2000.0 + 10.0, 5.0))  # true near candidate 2
        dirs[c] = str(d)
    return dirs


VARS = {"c2_all": "il_8", "c2_heldout": "il_8", "c0_all": "il_16", "c0_heldout": "il_8"}


def test_pool_orders_hits_cut(caches):
    pools = P.build_pools(caches, VARS, "f1")
    assert set(pools) == set(P.POOLS)
    base = pools["c2_all:base"]
    assert len(base["e"]) == 128 and base["pool_rank"][0] == 1 and base["pool_rank"][-1] == 128
    assert np.allclose(base["e"], np.arange(128) * 60.0 - 2000.0)
    assert base["hit"][2] and base["hit"].sum() == 1          # only candidate 2 is within 50 m of the truth
    il = pools["c2_all:dsmac"]
    c = np.load(os.path.join(caches["c2_all"], "f1.npz"))
    e, n = P.rank_variant(c, "il_8")
    assert np.allclose(il["e"], e[:128]) and il["hit"].shape == il["e"].shape
    assert np.allclose(pools["c0_all:dsmac"]["e"], P.rank_variant(c, "il_16")[0][:128])
    # interleave order: candidate 0, peak 0, candidate 1, peak 1 ...
    assert np.allclose(il["e"][:4], [c["cand_e"][0], c["peak_e"][0], c["cand_e"][1], c["peak_e"][1]])


def test_unique_positions_dedupe(caches):
    pools = P.build_pools(caches, VARS, "f1")
    pos, idx = P.unique_positions(pools)
    total = sum(len(p["e"]) for p in pools.values())
    assert len(pos) < total
    for name, p in pools.items():
        assert len(idx[name]) == len(p["e"])
        assert np.allclose(pos[idx[name]], np.c_[p["e"], p["n"]], atol=1.0)
    # identical configs share all positions of the base pool
    assert np.array_equal(idx["c2_all:base"], idx["c2_heldout:base"])


# ---------------------------------------------------------------- materialise
def _md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def _devset(tmp_path, n_tune=3, n_test=4, symlink=True):
    drone = tmp_path / "drone"
    (drone / "frames").mkdir(parents=True)
    proc = tmp_path / "proc"
    dev = proc / "devset"
    names = {"tune": [f"t{i}.png" for i in range(n_tune)], "test": [f"s{i}.png" for i in range(n_test)]}
    for s, fns in names.items():
        sub = dev / f"{s}{len(fns)}"
        (sub / "images").mkdir(parents=True)
        with open(sub / "metadata.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["filename"])
            for fn in fns:
                wr.writerow([fn])
                (drone / "frames" / fn).write_bytes(os.urandom(64) + fn.encode())
                os.symlink(drone / "frames" / fn, sub / "images" / fn)
    (dev / "manifest.json").write_text(json.dumps({"n_tune": n_tune, "n_test": n_test}))
    return str(proc), str(drone), names


def test_materialise(tmp_path):
    proc, drone, names = _devset(tmp_path)
    out = md.materialise(proc, drone, log=lambda *_: None)
    assert out == {"tune": 3, "test": 4}
    for s, sub in (("tune", "tune3"), ("test", "test4")):
        for fn in names[s]:
            dst = os.path.join(proc, "devset", sub, "images", fn)
            assert os.path.isfile(dst) and not os.path.islink(dst)
            assert _md5(dst) == _md5(os.path.join(drone, "frames", fn))
    assert not set(os.listdir(os.path.join(proc, "devset", "tune3", "images"))) & \
        set(os.listdir(os.path.join(proc, "devset", "test4", "images")))
    before = {fn: os.stat(os.path.join(proc, "devset", "tune3", "images", fn)).st_ino for fn in names["tune"]}
    md.materialise(proc, drone, log=lambda *_: None)  # idempotent: nothing recopied
    assert before == {fn: os.stat(os.path.join(proc, "devset", "tune3", "images", fn)).st_ino for fn in names["tune"]}


def test_materialise_rejects_overlap_and_extras(tmp_path):
    proc, drone, names = _devset(tmp_path)
    open(os.path.join(proc, "devset", "tune3", "images", "stray.png"), "wb").close()
    with pytest.raises(AssertionError):
        md.materialise(proc, drone, log=lambda *_: None)
    proc2, drone2, _ = _devset(tmp_path / "b")
    with open(os.path.join(proc2, "devset", "test4", "metadata.csv"), "a") as f:
        f.write("t0.png\n")
    with pytest.raises(AssertionError):
        md.materialise(proc2, drone2, log=lambda *_: None)


# ---------------------------------------------------------------- match.py with a stub backend
class StubBackend:
    calls = 0

    def __init__(self, pool):
        pass

    def start(self, fid, qg, qv, tg, tv):
        StubBackend.calls += 1
        N = len(tg)
        res = {k: np.arange(N, dtype=float) for k in ("cfog_peak", "cfog_z", "rift_inliers", "rift_matches",
                                                      "t_cfog_ms", "t_rift_ms")}
        res["cfog_dx"] = res["rift_dx"] = np.zeros(N)
        res["cfog_dy"] = res["rift_dy"] = np.zeros(N)
        res["rift_inliers"][0] = np.nan
        res["t_query_ms"] = 1.0
        return M.Pending(lambda: res)


def _stub_render(job):
    lat, lon, gsd, e, n = job
    k = len(e)
    return np.zeros((k, 256, 256), np.float32), np.ones((k, 256, 256), bool), np.full(k, 2.0)


def _full_setup(tmp_path, frames=("a1", "a2", "a3")):
    proc = tmp_path / "proc"
    dev = proc / "devset"
    rows = []
    for split, ids in (("tune", frames), ("test", ("z1",))):
        sub = dev / f"{split}{len(ids)}"
        (sub / "images").mkdir(parents=True)
        for fid in ids:
            (sub / "images" / (fid + ".png")).write_bytes(b"x")
            rows.append(dict(frame_id=fid, filename=fid + ".png", split=split, band="lt150", alt=100.0, lat_sc=27.0,
                             lon_sc=71.0, lat_gt=27.001, lon_gt=71.001, prior_offset_m=1.0, centre_off_e=0, centre_off_n=0,
                             debug=0))
        with open(sub / "metadata.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["filename"])
            for fid in ids:
                wr.writerow([fid + ".png"])
    with open(dev / "frames.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    (dev / "manifest.json").write_text(json.dumps({"n_tune": len(frames), "n_test": 1}))
    qd = proc / "queries" / "native@cover"
    qd.mkdir(parents=True)
    rep = tmp_path / "reports"
    for fid in list(frames) + ["z1"]:
        np.savez(qd / (fid + ".npz"), preview=np.full((64, 80), 100, np.uint8), preview_valid=np.ones((64, 80), bool),
                 level=TILE_M / 256)
        for split in ("tune", "test"):
            for c in P.CONFIGS:
                d = rep / split / (c + "+dsmac") / "cache"
                d.mkdir(parents=True, exist_ok=True)
                _cache(str(d / (fid + ".npz")), true=(70.0, 0.0))
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    for c, v in VARS.items():
        (frozen / f"{c}+dsmac.json").write_text(json.dumps({"variant": v}))
    return str(proc), str(rep), str(frozen)


def _args(tmp_path, proc, rep, frozen, **kw):
    a = M.parse(["--split", "tune", "--processed-dir", proc, "--reports-dir", rep, "--frozen-dir", frozen,
                 "--out", str(tmp_path / "out"), "--workers", "0", "--gpu-period", "0.1"])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_list_split_frames_only_folder(tmp_path):
    proc, rep, frozen = _full_setup(tmp_path)
    os.remove(os.path.join(proc, "devset", "tune3", "images", "a2.png"))
    ids = [f.frame_id for f in M.list_split_frames(proc, "tune")]
    assert ids == ["a1", "a3"]
    assert [f.frame_id for f in M.list_split_frames(proc, "test")] == ["z1"]


def test_run_resume_atomic_csv(tmp_path):
    proc, rep, frozen = _full_setup(tmp_path)
    StubBackend.calls = 0
    M.run(_args(tmp_path, proc, rep, frozen), backend_factory=StubBackend, render_fn=_stub_render)
    out = tmp_path / "out" / "tune"
    assert StubBackend.calls == 3
    assert sorted(os.listdir(out / "match")) == ["a1.npz", "a2.npz", "a3.npz"]  # no .tmp leftovers
    assert (out / "logs" / "match.done").exists() and (out / "logs" / "match.log").exists()
    assert not (tmp_path / "out" / "test").exists()  # the test split is never touched
    rows = list(csv.reader(open(out / "candidates.csv")))
    assert rows[0] == M.CAND_COLS == ["frame_id", "split", "band", "alt", "pool", "pool_rank", "e", "n", "hit",
                                      "cfog_peak", "cfog_z", "cfog_dx", "cfog_dy", "cfog_err_m", "rift_inliers",
                                      "rift_matches", "rift_dx", "rift_dy", "rift_err_m", "t_render_ms",
                                      "t_cfog_ms", "t_rift_ms"]
    assert len(rows) - 1 == 3 * 6 * 128
    meta = list(csv.reader(open(out / "frames_meta.csv")))
    assert meta[0][:7] == ["frame_id", "split", "band", "alt", "prior_offset_m", "tile_m", "n_unique"]
    assert meta[0][7:13] == [f"true_in_pool_{p}" for p in P.POOLS] and meta[0][-2:] == ["t_query_ms", "t_frame_s"]
    assert not any("lat" in c or "lon" in c or "true_e" in c for c in rows[0] + meta[0])
    r = dict(zip(rows[0], rows[1]))
    assert r["pool"] == "c2_all:base" and r["pool_rank"] == "1" and r["hit"] == "0" and r["t_render_ms"] == "2.0"
    # resume: nothing recomputed; one deleted frame is redone alone
    StubBackend.calls = 0
    M.run(_args(tmp_path, proc, rep, frozen), backend_factory=StubBackend, render_fn=_stub_render)
    assert StubBackend.calls == 0
    os.remove(out / "match" / "a2.npz")
    M.run(_args(tmp_path, proc, rep, frozen), backend_factory=StubBackend, render_fn=_stub_render)
    assert StubBackend.calls == 1


def test_limit_has_no_done_marker(tmp_path):
    proc, rep, frozen = _full_setup(tmp_path)
    M.run(_args(tmp_path, proc, rep, frozen, limit=1), backend_factory=StubBackend, render_fn=_stub_render)
    out = tmp_path / "out" / "tune"
    assert os.listdir(out / "match") == ["a1.npz"] and not (out / "logs" / "match.done").exists()


def test_shift_err_matches_goku_formula():
    # query 100x80 centred in a 256 tile at shift (0,0)+... : identical centres -> de = dn = 0 shift of (256-w)/2
    e = M.shift_err_m(np.array([(256 - 80) / 2]), np.array([(256 - 64) / 2]), np.array([3.0]), np.array([4.0]), 2.0, 64, 80)
    assert np.allclose(e, 5.0)
    assert np.isnan(M.shift_err_m(np.array([np.nan]), np.array([0.0]), 0.0, 0.0, 1.0, 64, 80)).all()


def test_worker_modules_do_not_import_torch():
    import subprocess
    code = ("import sys; import fusion_sweep.match as m, fusion_sweep.pools; "
            "from fusion_sweep.rift_cpu import rift_from_pc; "
            "assert callable(m.render_task) and callable(m.rift_task_timed) and callable(m.cpu_task); "
            "assert 'torch' not in sys.modules, 'torch imported'")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_query_level_mismatch_fails(tmp_path):
    proc, rep, frozen = _full_setup(tmp_path)
    M.query_arrays(proc, "a1", TILE_M)
    with pytest.raises(AssertionError):
        M.query_arrays(proc, "a1", 2 * TILE_M)
