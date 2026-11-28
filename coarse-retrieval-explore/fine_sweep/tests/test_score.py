import csv
import json
import math
import os

import numpy as np
import pytest

import candidates as C
import score as S

FX = 202.4


def test_sigma():
    assert S.reference_sigma(1000, FX) == pytest.approx(math.hypot(8, 3000 / FX))
    assert S.reference_sigma(1000, FX) == pytest.approx(16.8, abs=0.1)
    assert S.reference_sigma(50, FX) == S.reference_sigma(100, FX)   # alt < 100 clamp
    assert S.reference_sigma(100, FX) == pytest.approx(math.hypot(8, 300 / FX))


def test_points_table():
    s = 10.0
    for err, pts in [(0, 10), (10.0, 10), (10.0001, 6), (20.0, 6), (20.1, 3), (40.0, 3), (40.1, 0), (80.0, 0),
                     (80.1, -20), (1e5, -20), (None, 0)]:
        assert S.points(err, s) == pts


def test_geodesic():
    d = S.geodesic_m([28.0], [71.0], 27.0, 71.0)[0]
    assert d == pytest.approx(110_600, rel=1e-3) or d == pytest.approx(110_700, rel=2e-3)
    assert np.isnan(S.geodesic_m([np.nan], [71.0], 27.0, 71.0)[0])


# ---- synthetic cache ---------------------------------------------------------------------------------------------

LAT, LON, ALT = 27.0, 71.0, 400.0
SIG = S.reference_sigma(ALT, FX)
DLAT = 1 / 110_600.0   # ~1 m


def _est(err_m):
    return LAT + err_m * DLAT, LON


def make_world(tmp_path, accepted, inl, err, with_sthn=True):
    """Union of 6 candidates; coarse A list = [0,1,2,3], B = [4,5], oracle = [0,5]."""
    ctx = {"frame_id": "00000001" + "a" * 24, "true_e": 0.0, "true_n": 0.0, "tile_m": 500.0, "alt": ALT,
           "cam_fx": FX, "lat_gt": LAT, "lon_gt": LON, "band": "300-500"}
    pos = np.array([[0.0, 0], [1000, 0], [2000, 0], [3000, 0], [4000, 0], [5000, 0]])
    idx = {"H_heldout": np.array([1, 0, 2, 3]), "I_heldout": np.array([4, 5]), "oracle": np.array([5, 0])}
    root = str(tmp_path)
    split_dir = os.path.join(root, "results", "test")
    C.save_lists(split_dir, ctx, pos, idx)

    def write(name, conf):
        est = [_est(e) if np.isfinite(e) else (np.nan, np.nan) for e in err]
        d = dict(n_matches=np.array(inl), inliers=np.array(inl), accepted=np.array(accepted), fail=np.zeros(6, int),
                 scale=np.ones(6), rot_deg=np.zeros(6), est_lat=np.array([a for a, _ in est]),
                 est_lon=np.array([b for _, b in est]), conf=conf, t_render_ms=np.full(6, 1.0),
                 t_feat_ms=np.full(6, 2.0), t_match_ms=np.full(6, 3.0), t_ransac_ms=np.full(6, 4.0),
                 t_total_ms=np.full(6, 10.0), t_query_ms=np.array(5.0), matcher=np.array(name),
                 machine=np.array("testbox"))
        p = S.cache_path(root, "test", name, ctx["frame_id"])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.savez(p, **d)
    write("m1", np.array(inl, float))
    if with_sthn:
        write("sthn", np.full(6, np.nan))
    return root


def rows(root, matcher, coarse, k, rule):
    S.run(root, "test")
    with open(os.path.join(root, "results", "test", "frames.csv")) as f:
        r = [x for x in csv.DictReader(f) if (x["matcher"], x["coarse"], x["k"], x["rule"]) ==
             (matcher, coarse, str(k), rule)]
    assert len(r) == 1
    return r[0]


def test_rules(tmp_path):
    # candidate: 0 (truth tile, err 0.5 sigma) accepted inl 40; 1 (wrong tile, err 30 sigma) accepted inl 80;
    # 2 not accepted; 3 accepted inl 60 err 3 sigma
    root = make_world(tmp_path, accepted=[1, 1, 0, 1, 0, 0], inl=[40, 80, 99, 60, 0, 0],
                      err=[0.5 * SIG, 30 * SIG, 0.0, 3 * SIG, np.nan, np.nan])
    # H list order = [1, 0, 2, 3]; k=16 covers all of it
    r = rows(root, "m1", "H_heldout", 16, "first_accepted")
    assert r["chosen_rank"] == "1" and r["chosen_hit"] == "0" and r["points"] == "-20"
    r = rows(root, "m1", "H_heldout", 16, "max_inliers")
    assert r["chosen_rank"] == "1" and r["points"] == "-20"           # inliers 80 wins
    # oracle list [5, 0]: only candidate 0 accepted (truth, 0.5 sigma)
    for rule in ("first_accepted", "max_inliers"):
        r = rows(root, "m1", "oracle", 16, rule)
        assert r["answered"] == "1" and r["chosen_rank"] == "2" and r["chosen_hit"] == "1"
        assert r["points"] == "10" and float(r["err_sigma"]) == pytest.approx(0.5, abs=0.02)
        assert r["coarse_hit_at_k"] == "1"
    # I list [4, 5]: nothing accepted -> no answer, 0 points
    r = rows(root, "m1", "I_heldout", 16, "max_inliers")
    assert r["answered"] == "0" and r["points"] == "0" and r["err_m"] == "" and r["coarse_hit_at_k"] == "0"
    # sthn: conf NaN -> max_inliers falls back to first_accepted
    a = rows(root, "sthn", "H_heldout", 16, "max_inliers")
    b = rows(root, "sthn", "H_heldout", 16, "first_accepted")
    assert a["chosen_rank"] == b["chosen_rank"] == "1"


def test_tie_goes_to_earlier_rank(tmp_path):
    root = make_world(tmp_path, accepted=[1, 1, 1, 0, 0, 0], inl=[50, 50, 50, 0, 0, 0],
                      err=[0.1 * SIG, 9 * SIG, 9 * SIG, np.nan, np.nan, np.nan])
    r = rows(root, "m1", "H_heldout", 16, "max_inliers")   # order [1,0,2,3] -> rank 1 (cand 1)
    assert r["chosen_rank"] == "1" and r["chosen_hit"] == "0"


def test_fine_results_columns_and_values(tmp_path):
    root = make_world(tmp_path, accepted=[1, 1, 0, 1, 0, 0], inl=[40, 80, 99, 60, 0, 0],
                      err=[0.5 * SIG, 30 * SIG, 0.0, 3 * SIG, np.nan, np.nan])
    S.run(root, "test")
    with open(os.path.join(root, "results", "fine_results.csv")) as f:
        rd = csv.DictReader(f)
        res = list(rd)
        cols = rd.fieldnames
    need = ["coarse", "k", "matcher", "rule", "n_frames", "coarse_R@k", "accept_rate", "correct_tile_rate",
            "false_accept_rate", "err_sigma_p50", "err_sigma_p90", "frac_le_1sigma", "frac_le_2sigma",
            "frac_le_4sigma", "frac_le_8sigma", "err_m_p50", "mean_points", 
            "machine"]
    need += ["matcher_ms_p50", "matcher_ms_p90", "feat_ms_p50", "match_ms_p50", "ransac_ms_p50", "render_ms_p50",
             "render_ms_p90", "per_frame_matcher_ms_p50", "per_frame_matcher_ms_p90", "per_frame_render_ms_p50",
             "latency_source"]
    assert not any(c.startswith("lat_") or c == "per_frame_ms_p50" for c in cols)
    need += [f"correct_tile_rate_{b}" for b in S.BANDS] + [f"frac_le_1sigma_{b}" for b in S.BANDS]
    assert all(c in cols for c in need), [c for c in need if c not in cols]
    assert len(res) == 3 * 4 * 2 * 2  # coarse x k x matcher x rule
    r = [x for x in res if (x["coarse"], x["k"], x["matcher"], x["rule"]) == ("oracle", "16", "m1", "first_accepted")][0]
    assert float(r["correct_tile_rate"]) == 1 and float(r["frac_le_1sigma"]) == 1 and r["machine"] == "testbox"
    assert float(r["matcher_ms_p50"]) == 9 and float(r["per_frame_matcher_ms_p50"]) == 23   # 2 x 9 + 5 query
    assert r["render_ms_p50"] == "" and r["latency_source"].endswith("render=none")
    assert float(r["correct_tile_rate_300-500"]) == 1 and r["correct_tile_rate_lt150"] == ""
    # no absolute coordinates in any csv
    for name in ("pairs.csv", "frames.csv"):
        with open(os.path.join(root, "results", "test", name)) as f:
            head = f.readline()
        assert "lat" not in head and "lon" not in head


def test_oracle_per_k_order_and_list_dedupe(tmp_path):
    ctx = {"frame_id": "00000002" + "b" * 24, "true_e": 0.0, "true_n": 0.0, "tile_m": 500.0, "alt": ALT,
           "cam_fx": FX, "lat_gt": LAT, "lon_gt": LON, "band": "300-500"}
    pos = np.array([[0.0, 0], [1000, 0], [2000, 0], [3000, 0], [4000, 0], [5000, 0]])
    # truth (row 0) first in the canonical list, last in oracle@16; row 1 appears twice in H
    idx = {"H_heldout": np.array([1, 1, 2]), "I_heldout": np.array([3]), "oracle": np.array([0, 1, 2]),
           "oracle@16": np.array([1, 2, 0]), "oracle@32": np.array([0, 1]),
           "oracle@48": np.array([0, 1]), "oracle@64": np.array([0, 1])}
    root = str(tmp_path)
    C.save_lists(os.path.join(root, "results", "test"), ctx, pos, idx)
    est = [(LAT + e * DLAT, LON) for e in (0.5 * SIG, 30 * SIG, 30 * SIG, 0, 0, 0)]
    d = dict(n_matches=np.ones(6), inliers=np.ones(6), accepted=np.array([1, 1, 1, 0, 0, 0], bool),
             fail=np.zeros(6, int), scale=np.ones(6), rot_deg=np.zeros(6), est_lat=np.array([a for a, _ in est]),
             est_lon=np.array([b for _, b in est]), conf=np.array([5.0, 5, 5, 0, 0, 0]),
             t_render_ms=np.ones(6), t_feat_ms=np.ones(6), t_match_ms=np.ones(6), t_ransac_ms=np.ones(6),
             t_total_ms=np.full(6, 10.0), t_query_ms=np.array(0.0), matcher=np.array("m1"), machine=np.array("x"))
    p = S.cache_path(root, "test", "m1", ctx["frame_id"])
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez(p, **d)
    S.run(root, "test")
    with open(os.path.join(root, "results", "test", "frames.csv")) as f:
        fr = {(x["coarse"], x["k"], x["rule"]): x for x in csv.DictReader(f)}
    assert fr[("oracle", "16", "first_accepted")]["chosen_rank"] == "1"   # per-k order [1,2,0]: row 1 first (wrong)
    assert fr[("oracle", "16", "first_accepted")]["chosen_hit"] == "0"
    assert fr[("oracle", "32", "first_accepted")]["chosen_hit"] == "1"    # order [0,1]
    with open(os.path.join(root, "results", "fine_results.csv")) as f:
        res = {(x["coarse"], x["k"], x["rule"]): x for x in csv.DictReader(f)}
    # H list [1,1,2] deduped to 2 candidates -> per-frame time 2*10
    assert float(res[("H_heldout", "16", "first_accepted")]["per_frame_matcher_ms_p50"]) == 6


def test_render_from_timing_root_only(tmp_path):
    root = make_world(tmp_path, accepted=[1, 1, 0, 1, 0, 0], inl=[40, 80, 99, 60, 0, 0],
                      err=[0.5 * SIG, 30 * SIG, 0.0, 3 * SIG, np.nan, np.nan])
    fid = "00000001" + "a" * 24
    tdir = tmp_path / "tim" / "test" / "cache" / "m1"
    tdir.mkdir(parents=True)
    np.savez(tdir / f"{fid}.npz", t_render_ms=np.full(6, 7.0))
    S.run(root, "test", timing_root=str(tmp_path / "tim"))
    with open(os.path.join(root, "results", "fine_results.csv")) as f:
        res = [x for x in csv.DictReader(f) if (x["coarse"], x["k"], x["matcher"], x["rule"]) ==
               ("oracle", "16", "m1", "first_accepted")][0]
    assert float(res["render_ms_p50"]) == 7 and float(res["per_frame_render_ms_p50"]) == 16 * 7
    assert float(res["matcher_ms_p50"]) == 9          # main-run render (1 ms) never enters
    assert res["latency_source"] == "matcher=main_run;render=timing_run"


# ---- uncertainty rules ------------------------------------------------------------------------------------------

def make_unc_frame(root, split, fid, unc_sigma, accepted, truth_row0_err):
    """Union 3 rows; list H=[0,1,2] (row 0 = truth tile). unc given in sigma units; row 1 is a wrong tile."""
    ctx = {"frame_id": fid, "true_e": 0.0, "true_n": 0.0, "tile_m": 500.0, "alt": ALT, "cam_fx": FX,
           "lat_gt": LAT, "lon_gt": LON, "band": "300-500"}
    pos = np.array([[0.0, 0], [1000, 0], [2000, 0]])
    ar = np.arange(3)
    idx = {"H_heldout": ar, "I_heldout": ar, "oracle": ar, **{f"oracle@{k}": ar for k in S.KS}}
    C.save_lists(os.path.join(root, "results", split), ctx, pos, idx)
    errs = [truth_row0_err * SIG, 30 * SIG, 30 * SIG]
    est = [(LAT + e * DLAT, LON) for e in errs]
    d = dict(n_matches=np.ones(3), inliers=np.ones(3), accepted=np.array(accepted, bool), fail=np.zeros(3, int),
             scale=np.ones(3), rot_deg=np.zeros(3), est_lat=np.array([a for a, _ in est]),
             est_lon=np.array([b for _, b in est]), conf=-np.array(unc_sigma) * SIG, unc_m_mean=np.array(unc_sigma) * SIG,
             t_render_ms=np.ones(3), t_feat_ms=np.ones(3), t_match_ms=np.ones(3), t_ransac_ms=np.ones(3),
             t_total_ms=np.full(3, 4.0), t_query_ms=np.array(1.0), matcher=np.array("uasthn"), machine=np.array("x"))
    p = S.cache_path(root, split, "uasthn", fid)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez(p, **d)


def frames_csv(root, split):
    with open(os.path.join(root, "results", split, "frames.csv")) as f:
        return list(csv.DictReader(f))


def test_min_unc_rule(tmp_path):
    root = str(tmp_path)
    # all accepted; first accepted = row 0 (truth); min unc = row 2 (wrong)
    make_unc_frame(root, "test", "00000003" + "c" * 24, [2.0, 1.5, 0.5], [1, 1, 1], 0.5)
    S.run(root, "test")
    fr = {(x["coarse"], x["k"], x["rule"]): x for x in frames_csv(root, "test")}
    assert fr[("H_heldout", "16", "first_accepted")]["chosen_hit"] == "1"
    assert fr[("H_heldout", "16", "min_unc")]["chosen_rank"] == "3"
    assert fr[("H_heldout", "16", "min_unc")]["points"] == "-20"
    assert ("H_heldout", "16", "min_unc_reject") not in fr                # no frozen json -> skipped


def test_select_unc_tune_and_apply_on_test(tmp_path):
    root = str(tmp_path)
    # tune: 6 frames. Correct answers (row 0 accepted) have unc 1..3 sigma; wrong answers (row 0 err 30 sigma)
    # have unc 8..10 sigma. Best gate: keep unc <= 3.
    for i, u in enumerate([1.0, 2.0, 3.0]):
        make_unc_frame(root, "tune", f"1000000{i}" + "d" * 24, [u, 5, 5], [1, 0, 0], 0.5)
    for i, u in enumerate([8.0, 9.0, 10.0]):
        make_unc_frame(root, "tune", f"2000000{i}" + "d" * 24, [u, 5, 5], [1, 0, 0], 30.0)
    chosen, outp = S.run(root, "tune", do_select_unc=True)
    assert chosen == [] and outp is None
    with open(os.path.join(root, "frozen", "uasthn_unc.json")) as f:
        js = json.load(f)
    sc = float(js["first_accepted"]["H_heldout"]["16"])
    assert 3.0 <= sc < 8.0
    with open(os.path.join(root, "results", "tune", "unc_curve.csv")) as f:
        cur = list(csv.DictReader(f))
    assert {"s_c", "mean_points", "accept_rate", "correct_tile_rate", "false_accept_rate"} <= set(cur[0])
    # test: reads frozen json only; a frame with unc just above s_c is rejected, one below is answered
    make_unc_frame(root, "test", "30000001" + "e" * 24, [sc * 0.5, 5, 5], [1, 0, 0], 0.5)
    make_unc_frame(root, "test", "30000002" + "e" * 24, [sc * 2.0, 5, 5], [1, 0, 0], 0.5)
    import shutil
    shutil.rmtree(os.path.join(root, "results", "tune"))                  # tune caches must not be needed
    S.run(root, "test")
    fr = [x for x in frames_csv(root, "test") if (x["coarse"], x["k"], x["rule"]) ==
          ("H_heldout", "16", "first_accepted_reject")]
    by = {x["frame_id"][:8]: x for x in fr}
    assert by["30000001"]["answered"] == "1" and by["30000001"]["rejected"] == "0"
    assert by["30000002"]["answered"] == "0" and by["30000002"]["rejected"] == "1" and by["30000002"]["points"] == "0"
    with open(os.path.join(root, "results", "fine_results.csv")) as f:
        rd = csv.DictReader(f)
        res = list(rd)
    assert {"unc_threshold_sigma", "unc_sigma_p50", "reject_rate"} <= set(rd.fieldnames)
    r = [x for x in res if (x["coarse"], x["k"], x["rule"]) == ("H_heldout", "16", "first_accepted_reject")][0]
    assert float(r["reject_rate"]) == 0.5 and float(r["unc_threshold_sigma"]) == pytest.approx(sc, rel=1e-4)
    r2 = [x for x in res if (x["coarse"], x["k"], x["rule"]) == ("H_heldout", "16", "min_unc")][0]
    assert r2["reject_rate"] == "" and r2["unc_threshold_sigma"] == "" and r2["unc_sigma_p50"] != ""


def test_select_unc_refuses_test(tmp_path):
    with pytest.raises(SystemExit):
        S.run(str(tmp_path), "test", do_select_unc=True)


def test_tune_runs_leave_test_results_untouched(tmp_path):
    root = str(tmp_path)
    for i, u in enumerate([1.0, 2.0, 3.0]):
        make_unc_frame(root, "tune", f"1000000{i}" + "d" * 24, [u, 5, 5], [1, 0, 0], 0.5)
    os.makedirs(os.path.join(root, "results"), exist_ok=True)
    p = os.path.join(root, "results", "fine_results.csv")
    with open(p, "w") as f:
        f.write("sentinel\n")
    _, out = S.run(root, "tune")
    assert out == os.path.join(root, "results", "fine_results_tune.csv")
    S.run(root, "tune", do_select_unc=True)
    assert open(p).read() == "sentinel\n"
