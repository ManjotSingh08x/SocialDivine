import csv
import importlib.util as _ilu
import json
import os

import numpy as np
import pytest

_spec = _ilu.spec_from_file_location("fine_sweep_harden", os.path.join(os.path.dirname(__file__), "..", "harden.py"))
H = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(H)

LAT0, LON0 = 27.0, 72.0
M = 111000.0


def cand(dx=0.0, dy=0.0, inl=50, fail=0, cluster=None, scale=1.0):
    return dict(dx=dx, dy=dy, inl=inl, fail=fail, cluster=cluster, scale=scale)


def write_frame(root, split, matcher, fid, cands, use_cluster=False, pos=None):
    n = len(cands)
    ld = os.path.join(root, "results", split, "lists")
    cd = os.path.join(root, "results", split, "cache", matcher)
    os.makedirs(ld, exist_ok=True)
    os.makedirs(cd, exist_ok=True)
    idx = np.arange(n)
    np.savez(os.path.join(ld, fid + ".npz"), pos=np.array([[i * 1000.0, 0.0] for i in range(n)]) if pos is None else np.asarray(pos, float), hit=np.array([c["dx"] == 0 and c["dy"] == 0 for c in cands]),
             band=np.array("300-500"), frame_id=np.array(fid), coarse=np.array(["H_heldout", "I_heldout", "oracle"]),
             idx_H_heldout=idx, idx_I_heldout=idx, idx_oracle=idx, alt=np.array(500.0), cam_fx=np.array(1000.0),
             lat_gt=np.array(LAT0), lon_gt=np.array(LON0), true_e=np.array(0.0), true_n=np.array(0.0),
             tile_m=np.array(200.0))
    fin = np.array([c["fail"] >= 0 for c in cands])
    d = dict(n_matches=np.array([c["inl"] * 2 for c in cands], float), inliers=np.array([c["inl"] for c in cands], float),
             accepted=np.array([c["fail"] == 0 for c in cands]), fail=np.array([c["fail"] for c in cands]),
             scale=np.array([c["scale"] for c in cands], float), rot_deg=np.zeros(n),
             est_lat=np.where(fin, LAT0 + np.array([c["dy"] for c in cands]) / M, np.nan),
             est_lon=np.where(fin, LON0 + np.array([c["dx"] for c in cands]) / (M * np.cos(np.radians(LAT0))), np.nan),
             conf=np.array([c["inl"] for c in cands], float), t_query_ms=np.array(1.0), matcher=np.array(matcher),
             machine=np.array("m"))
    for t in ("render", "feat", "match", "ransac", "total"):
        d[f"t_{t}_ms"] = np.ones(n)
    if use_cluster:
        d["cluster"] = np.array([-1 if c["cluster"] is None else c["cluster"] for c in cands])
    np.savez(os.path.join(cd, fid + ".npz"), **d)


def frame(tmp_path, cands, use_cluster=False, pos=None):
    root = str(tmp_path)
    write_frame(root, "t", "m", "f", cands, use_cluster, pos)
    L = H.load_lists(os.path.join(root, "results", "t"), "f")
    C = H.S.load_cache(root, "t", "m", "f")
    return H.Frame(L, C)


def sel(F):
    return F.sel("I_heldout", 16)


def test_consensus_clusters_agreeing_neighbours(tmp_path):
    # three neighbours agree within ~sigma but each is below the normal inlier gate (fail=1)
    F = frame(tmp_path, [cand(300, 0, 20, fail=1), cand(2, 1, 15, fail=1), cand(0, 3, 12, fail=1), cand(-2, 0, 10, fail=1)])
    cl = H.best_cluster(F, sel(F), n_low=8, r=1)
    assert cl["count"] == 3 and cl["sum"] == 37 and cl["best_row"] == 1    # row 0 is the isolated far one
    assert H.answer_position(F, sel(F), "consensus", dict(n_low=8, T=30, r=1, c_min=np.inf))[1] == 1
    assert H.answer_position(F, sel(F), "consensus", dict(n_low=8, T=40, r=1, c_min=np.inf)) is None
    assert H.answer_position(F, sel(F), "consensus", dict(n_low=8, T=99, r=1, c_min=3)) is not None
    xy = H.answer_position(F, sel(F), "consensus", dict(n_low=8, T=30, r=1, c_min=np.inf))[0]
    assert abs(xy[0] - (2 * 15 - 2 * 10) / 37) < 0.5 and abs(xy[1] - (1 * 15 + 3 * 12) / 37) < 0.5
    # n_low=14 keeps rows 0 (far, 20) and 1 (15) only; they are not within r*sigma of each other
    assert H.best_cluster(F, sel(F), n_low=14, r=1)["rows"] == [0]


def test_isolated_far_lookalike_rejected(tmp_path):
    # a strong far accepted look-alike (inliers 60) vs agreeing weak neighbours that sum higher
    F = frame(tmp_path, [cand(500, 0, 60, fail=0), cand(0, 0, 25, fail=1), cand(3, 0, 25, fail=1), cand(0, 3, 25, fail=1)])
    cl = H.best_cluster(F, sel(F), 8, 1)
    assert cl["rows"] == [1, 2, 3] and cl["sum"] == 75
    # require count >= 2 only: the look-alike alone (count 1, sum 60 < T=70) is not enough
    F2 = frame(tmp_path, [cand(500, 0, 60, fail=0), cand(0, 0, 8, fail=1)])
    assert H.answer_position(F2, sel(F2), "consensus", dict(n_low=8, T=70, r=1, c_min=2)) is None
    assert H.answer_position(F2, sel(F2), "consensus", dict(n_low=8, T=60, r=1, c_min=2))[1] == 0


def test_dedupe_shared_cluster_results(tmp_path):
    F = frame(tmp_path, [cand(0, 0, 40, fail=0, cluster=7), cand(0, 0, 40, fail=0, cluster=7),
                         cand(0, 0, 40, fail=0, cluster=7)], use_cluster=True)
    cl = H.best_cluster(F, sel(F), 8, 1)
    assert cl["count"] == 1 and cl["sum"] == 40
    assert H.answer_position(F, sel(F), "consensus", dict(n_low=8, T=50, r=1, c_min=2)) is None
    F2 = frame(tmp_path, [cand(0, 0, 40, cluster=1), cand(0, 0, 40, cluster=2)], use_cluster=True)
    assert H.best_cluster(F2, sel(F2), 8, 1)["sum"] == 80


def test_other_failures_still_reject(tmp_path):
    # fail 3 = inliers+scale, 5 = inliers+rot, 8 = outside, 16 = far, 2 = scale only: none eligible; no estimate: -2
    F = frame(tmp_path, [cand(0, 0, 50, fail=f) for f in (3, 5, 8, 16, 2, -2, -1)])
    assert H.best_cluster(F, sel(F), 8, 4) is None
    assert H.answer_position(F, sel(F), "consensus", dict(n_low=8, T=1, r=4, c_min=1)) is None
    F = frame(tmp_path, [cand(0, 0, 5, fail=1)])           # below N_low
    assert H.best_cluster(F, sel(F), 8, 1) is None
    assert H.best_cluster(F, sel(F), 5, 1)["sum"] == 5


def test_learned_fits_separable_set():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, len(H.FEATURES)))
    y = X[:, 0] + 0.5 * X[:, 6] > 0
    m = H.fit_logistic(X, y)
    p = H.predict_proba(m, X)
    assert np.mean((p > 0.5) == y) > 0.95
    assert m["coef"][0] > 0 and m["coef"][6] > 0 and abs(m["coef"][3]) < abs(m["coef"][0])
    assert H.fit_logistic(X, np.zeros(len(X), bool))["intercept"] < 0       # degenerate: all negative


def make_split(root, split, matchers=("m",), nf=6):
    rng = np.random.default_rng(1)
    for m in matchers:
        for i in range(nf):
            cs = [cand(rng.normal(0, 3), rng.normal(0, 3), int(rng.integers(25, 60)), fail=1) for _ in range(3)]
            cs += [cand(float(rng.integers(300, 600)), 0, int(rng.integers(8, 30)), fail=int(rng.choice([0, 1])))
                   for _ in range(3)]
            write_frame(root, split, m, f"f{i}", cs)


def test_select_tune_only_and_missing(tmp_path):
    root = str(tmp_path)
    with pytest.raises(SystemExit, match="tune"):
        H.run_select(root, "test", ["m"])
    with pytest.raises(SystemExit, match="run.py"):
        H.run_select(root, "tune", [])
    make_split(root, "tune")
    os.remove(os.path.join(root, "results", "tune", "cache", "m", "f0.npz"))
    with pytest.raises(SystemExit, match="missing tune caches"):
        H.run_select(root, "tune", ["m"])
    with pytest.raises(SystemExit, match="test split only"):
        H.run_frozen(root, "tune", ["m"])
    with pytest.raises(SystemExit, match="test split only"):
        H.run_frozen(root, "val", ["m"])


def test_frozen_round_trip_and_test_run(tmp_path):
    root = str(tmp_path)
    make_split(root, "tune")
    H.run_select(root, "tune", ["m"])
    fz = json.load(open(H.frozen_path(root, "m")))
    assert {"consensus", "learned", "baseline_tune"} <= set(fz) and len(fz["learned"]["model"]["coef"]) == len(H.FEATURES)
    assert os.path.exists(os.path.join(root, "results", "tune", "harden_grid.csv"))
    # the test run reads only the frozen json + test caches: remove tune data first
    import shutil
    shutil.rmtree(os.path.join(root, "results", "tune"))
    make_split(root, "test")
    res = H.run_frozen(root, "test", None)
    assert {r["rule"] for r in res} == set(H.RULES)
    assert len(res) == 3 * 4 * 4
    rows = list(csv.DictReader(open(os.path.join(root, "results", "harden_results.csv"))))
    assert "frac_gt_8sigma" in rows[0] and "frac_le_4sigma" in rows[0] and "mean_points" in rows[0]
    assert all(r["frozen_params"] for r in rows if r["rule"] != "first_accepted")
    # the frozen json round-trips c_min=inf
    assert H._load_frozen(root, "m")["consensus"]["params"]["c_min"] in (2.0, 3.0, np.inf)
    assert {r["frozen_sha"] for r in rows} == {H._sha256(H.frozen_path(root, "m"))}
    fr = list(csv.DictReader(open(os.path.join(root, "results", "test", "harden_frames.csv"))))
    assert {r["frozen_sha"] for r in fr} == {H._sha256(H.frozen_path(root, "m"))}
    assert "consensus_best" in fz and "oof" in fz["learned"]


def test_frozen_missing_json(tmp_path):
    make_split(str(tmp_path), "test")
    with pytest.raises(SystemExit, match="--select"):
        H.run_frozen(str(tmp_path), "test", ["m"])


def test_select_guard_and_force(tmp_path):
    root = str(tmp_path)
    make_split(root, "tune")
    H.run_select(root, "tune", ["m"])
    sha = H._sha256(H.frozen_path(root, "m"))
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        H.run_select(root, "tune", ["m"])
    assert H._sha256(H.frozen_path(root, "m")) == sha
    H.run_select(root, "tune", ["m"], force=True)


def test_frozen_guard_and_force(tmp_path):
    root = str(tmp_path)
    make_split(root, "tune")
    H.run_select(root, "tune", ["m"])
    make_split(root, "test")
    H.run_frozen(root, "test", ["m"])
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        H.run_frozen(root, "test", ["m"])
    os.remove(os.path.join(root, "results", "harden_results.csv"))        # frames csv alone also blocks
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        H.run_frozen(root, "test", ["m"])
    H.run_frozen(root, "test", ["m"], force=True)
    assert os.path.exists(os.path.join(root, "results", "harden_results.csv"))


def test_load_frozen_validation(tmp_path):
    root = str(tmp_path)
    make_split(root, "tune")
    H.run_select(root, "tune", ["m"])
    path = H.frozen_path(root, "m")
    good = json.load(open(path))

    def put(d):
        json.dump(d, open(path, "w"))

    put(dict(good, matcher="other"))
    with pytest.raises(SystemExit, match="matcher"):
        H._load_frozen(root, "m")
    bad = json.loads(json.dumps(good))
    bad["learned"]["model"]["features"] = bad["learned"]["model"]["features"][::-1]
    put(bad)
    with pytest.raises(SystemExit, match="feature"):
        H._load_frozen(root, "m")
    bad = json.loads(json.dumps(good))
    del bad["consensus_best"]
    put(bad)
    with pytest.raises(SystemExit, match="invalid frozen"):
        H._load_frozen(root, "m")
    put(good)
    assert H._load_frozen(root, "m")["_sha256"] == H._sha256(path)


def test_position_dedupe_collapses_overlap_keeps_distinct(tmp_path):
    # rows 0,1,2: overlapping neighbouring crops (centres 50 m apart, tile 200) agreeing on one look-alike at (400, 0)
    # row 3: another look-alike at the same place but from a far-away tile; row 4: nearby tile, estimate elsewhere
    cs = [cand(400, 0, 20, fail=1), cand(401, 0, 30, fail=1), cand(400, 1, 25, fail=1), cand(400, 0, 22, fail=1),
          cand(0, 0, 40, fail=1)]
    pos = [[0, 0], [50, 0], [100, 0], [5000, 0], [60, 0]]
    F = frame(tmp_path, cs, pos=pos)
    elig = F.eligible(8)
    kept = F.pos_distinct(list(range(5)), elig, 2)
    assert list(kept) == [1, 3, 4]                 # slot of row 0 taken by the stronger row 1; far tile + far estimate stay
    cl = H.best_cluster(F, sel(F), 8, 2)
    assert cl["count"] == 2 and cl["sum"] == 52 and set(cl["rows"]) == {1, 3}
    # without overlap (default spread pos) the same estimates vote separately
    F2 = frame(tmp_path, cs)
    assert H.best_cluster(F2, sel(F2), 8, 2)["count"] == 4
    # cluster ids dedupe first, then position
    F3 = frame(tmp_path, [cand(0, 0, 40, cluster=7), cand(0, 0, 40, cluster=7), cand(0, 0, 30, cluster=2)],
               use_cluster=True, pos=[[0, 0], [10, 0], [20, 0]])
    cl = H.best_cluster(F3, sel(F3), 8, 2)
    assert cl["count"] == 1 and cl["sum"] == 40


def test_oof_folds_grouped_by_frame():
    fids = [f"f{i}" for i in range(12)][::-1] + ["f3"]            # duplicates and unsorted input
    fo = H.oof_folds(fids)
    assert sorted(fo) == sorted(set(fids)) and set(fo.values()) == set(range(5))
    assert fo == H.oof_folds(sorted(fids))                          # deterministic, order independent
    assert fo["f0"] == 0 and fo["f1"] == 1 and fo["f10"] == 2


def test_select_records_oof_and_separate_best(tmp_path):
    root = str(tmp_path)
    make_split(root, "tune", nf=7)
    fr = H.load_frames(root, "tune", "m")
    fz, grid = H.select_matcher(fr)
    assert fz["learned"]["oof"]["n_folds"] == 5 and "mean_points" in fz["learned"]["oof"]
    assert {"params", "tune"} <= set(fz["consensus_best"])
    # each (frame, candidate row) is a training row once: at most 7 frames x 6 rows
    assert fz["learned"]["n_train"] <= 7 * 6
