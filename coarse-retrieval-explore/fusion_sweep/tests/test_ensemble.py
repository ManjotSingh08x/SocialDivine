import csv
import json
import os
import random
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
FS = os.path.dirname(HERE)
CRE = os.path.dirname(FS)
sys.path.insert(0, FS)

import ensemble as en  # noqa: E402
import report as rp  # noqa: E402

COLS = ["frame_id", "split", "band", "alt", "pool", "pool_rank", "e", "n", "hit", "cfog_peak", "cfog_z", "cfog_dx",
        "cfog_dy", "cfog_err_m", "rift_inliers", "rift_matches", "rift_dx", "rift_dy", "rift_err_m", "t_render_ms",
        "t_cfog_ms", "t_rift_ms"]
BANDS = [("lt150", 100.0), ("150-300", 200.0)]


def make_root(tmp_path, split, n_frames=8, depth=40, seed=0):
    rnd = random.Random(seed)
    root = tmp_path / "fs"
    rdir = root / "results" / split
    rdir.mkdir(parents=True, exist_ok=True)
    rows, meta = [], []
    for i in range(n_frames):
        fid = f"{split}_{i}"
        band, alt = BANDS[i % 2]
        true = rnd.randrange(0, depth)
        meta.append(dict(frame_id=fid, split=split, band=band, alt=alt, prior_offset_m=50 + i, tile_m=100,
                         n_unique=depth, true_in_pool_c2_all_base=true + 1, t_query_ms=5, t_frame_s=1))
        for pool in en.POOLS:
            for k in range(depth):
                hit = int(k == true)
                rows.append(dict(frame_id=fid, split=split, band=band, alt=alt, pool=pool, pool_rank=k + 1,
                                 e=0, n=0, hit=hit,
                                 cfog_peak="" if k == 3 else (5.0 if hit else rnd.random()),
                                 cfog_z=1.0 if hit else rnd.random(), cfog_dx=0, cfog_dy=0, cfog_err_m=10,
                                 rift_inliers=(20 if hit else rnd.randrange(0, 8)), rift_matches=30,
                                 rift_dx=0, rift_dy=0, rift_err_m=10, t_render_ms=2, t_cfog_ms=3, t_rift_ms=4))
    with open(rdir / "candidates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)
    with open(rdir / "frames_meta.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    return root


def frame_of(hits, **sig):
    n = len(hits)
    rows = [dict(pool_rank=i + 1, band="b", alt="100", hit=int(h), cfog_peak=sig.get("cfog", [""] * n)[i],
                 cfog_z="", rift_inliers=sig.get("rift", [""] * n)[i]) for i, h in enumerate(hits)]
    return en.Frame("f", rows)


def test_single_and_ties_keep_pool_order():
    F = frame_of([0, 0, 0, 1], cfog=[1, 1, 1, 1])
    order = en.final_order(F, dict(members=["cfog"], kind="single", N=4, weights=None))
    assert list(order) == [0, 1, 2, 3]  # all tied -> pool order
    F = frame_of([0, 0, 0, 1], cfog=[1, 2, 2, 5])
    assert list(en.final_order(F, dict(members=["cfog"], kind="single", N=4, weights=None))) == [3, 1, 2, 0]


def test_missing_counts_as_min():
    F = frame_of([0, 0, 1], cfog=["", 3.0, 5.0])  # missing -> 3.0, ties with idx 1, pool order wins
    order = en.final_order(F, dict(members=["cfog"], kind="single", N=3, weights=None))
    assert list(order) == [2, 0, 1]
    F = frame_of([0, 0, 1], cfog=["", 3.0, 1.0])  # missing -> min=1.0, ties with index 2, pool order wins
    assert list(en.final_order(F, dict(members=["cfog"], kind="single", N=3, weights=None))) == [1, 0, 2]


def test_rrf_z_zw_ordering():
    # pipe prefers 0, cfog prefers 2, rift prefers 2
    F = frame_of([0, 0, 1], cfog=[1.0, 2.0, 9.0], rift=[0, 1, 5])
    rrf = en.final_order(F, dict(members=["pipe", "cfog"], kind="rrf", N=3, weights=None))
    # rrf: idx0 1/61+1/63, idx2 1/63+1/61 tie -> pool order (0 first)
    assert list(rrf)[:2] == [0, 2]
    z = en.final_order(F, dict(members=["pipe", "cfog", "rift"], kind="z", N=3, weights=None))
    assert z[0] == 2
    zw = en.final_order(F, dict(members=["pipe", "cfog"], kind="zw", N=3, weights=[0.9, 0.1]))
    assert zw[0] == 0
    zw = en.final_order(F, dict(members=["pipe", "cfog"], kind="zw", N=3, weights=[0.1, 0.9]))
    assert zw[0] == 2


def test_depth_rule_and_first_hit():
    hits = [0] * 20 + [1]  # hit at pool position 21
    cf = list(range(21))   # cfog prefers the end
    F = frame_of(hits, cfog=cf)
    o = en.final_order(F, dict(members=["cfog"], kind="single", N=16, weights=None))
    assert list(o[:16]) == list(range(15, -1, -1))
    assert list(o[16:]) == list(range(16, 21))
    assert en.first_hit(F, o) == 21  # beyond N, kept in pool order
    o = en.final_order(F, dict(members=["cfog"], kind="single", N=32, weights=None))
    assert en.first_hit(F, o) == 1
    assert en.first_hit(frame_of([0, 0]), np.arange(2)) is None
    r = [1, 2, 9, None]
    assert en.recall(r, 1) == 0.25 and en.recall(r, 8) == 0.5 and en.recall(r, 16) == 0.75
    assert en.median_rank([1, 2, 9, None]) == 5.5


def test_variant_sets():
    names = {r: en.enumerate_variants(r) for r in en.ROWS}
    assert names["A"] == [] and names["B"] == []
    c = names["C"]
    assert {tuple(v["members"]) for v in c} == {("cfog",), ("cfog_z",), ("pipe", "cfog"), ("pipe", "cfog_z")}
    assert {tuple(v["members"]) for v in names["J"]} == {("cfog", "rift"), ("cfog_z", "rift")}
    assert all(v["kind"] == "single" for v in c if len(v["members"]) == 1)
    assert {v["N"] for v in c} == set(en.NS)
    assert {v["kind"] for v in names["H"]} == {"rrf", "z", "zw"}
    assert all(v["members"] != ["pipe"] for r in names.values() for v in r)


def test_select_tune_only_and_frozen_roundtrip(tmp_path):
    tune = make_root(tmp_path, "tune")
    rows = en.run_select(str(tune))
    assert len(rows) > 100
    for W in en.WS:
        for r in en.ROWS:
            j = json.load(open(tune / "frozen" / f"{r}_{W}.json"))
            assert j["row"] == r and j["W"] == W and j["name"].startswith(f"{r}_{W}")
            if r in "AB":
                assert j["kind"] == "none" and j["N"] == 0
    assert (tune / "results" / "tune" / "variants.csv").exists()
    # test root shares the frozen dir
    test = make_root(tmp_path, "test", n_frames=10, seed=5)
    en.run_frozen(str(test))
    ab = rp.read(str(test / "results" / "test" / "ablation.csv"))
    assert len(ab) == 20
    # frozen JSON applied unchanged: recompute row H_all by hand
    spec = json.load(open(test / "frozen" / "H_all.json"))
    pools = en.load_candidates(str(test / "results" / "test" / "candidates.csv"))
    frames = [pools[spec["pool"]][f] for f in sorted(pools[spec["pool"]])]
    ranks = [en.first_hit(F, en.final_order(F, spec)) for F in frames]
    h = next(r for r in ab if r["row"] == "H" and r["W"] == "all")
    assert float(h["R@16"]) == pytest.approx(en.recall(ranks, 16), abs=1e-4)
    assert float(h["upper_bound"]) == 1.0
    t = test / "results" / "test"
    for fn in ("frames.csv", "timings.csv", "variants_all.csv", "rows/H_all/frames.csv", "rows/A_heldout/frames.csv"):
        assert (t / fn).exists(), fn
    rows_ = rp.read(str(t / "rows" / "H_all" / "frames.csv"))
    assert list(rows_[0])[:4] == ["frame_id", "band", "alt", "first_hit_rank"] and "hit_at_128" in rows_[0]
    fr = rp.read(str(t / "frames.csv"))
    assert len(fr) == 10 and "first_hit_J_heldout" in fr[0] and "true_in_pool_c2_all_base" in fr[0]
    va = rp.read(str(t / "variants_all.csv"))
    assert all("tune-only" in v["selection_split"] for v in va)
    tm = rp.read(str(t / "timings.csv"))
    hrow = next(x for x in tm if x["row"] == "H" and x["W"] == "all")
    n = int(hrow["N"])
    n = min(n, 40)
    assert float(hrow["rerank_ms_p50"]) == pytest.approx(5 + n * (2 + 3 + 4))


def test_select_refuses_test_rows(tmp_path):
    root = make_root(tmp_path, "tune")
    path = root / "results" / "tune" / "candidates.csv"
    rows = list(csv.DictReader(open(path)))
    rows[0]["split"] = "test"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError):
        en.run_select(str(root))
    with pytest.raises(ValueError):
        en.run_select(str(root), split="test")


def test_sign_test_and_contribution():
    assert rp.sign_test(0, 0) == 1.0
    assert rp.sign_test(10, 0) == pytest.approx(2 / 1024)
    assert rp.sign_test(5, 5) == 1.0
    assert rp.sign_test(3, 1) == pytest.approx(0.625)
    frames = [{"first_hit_H_all": "1", "first_hit_G_all": "20"}, {"first_hit_H_all": "", "first_hit_G_all": "3"},
              {"first_hit_H_all": "2", "first_hit_G_all": "2"}]
    d, w, l, p = rp.contribution(frames, "H", "G", "all", 16)
    assert (w, l) == (1, 1) and d == 0 and p == 1.0


def test_report_renders(tmp_path):
    tune = make_root(tmp_path, "tune")
    en.run_select(str(tune))
    make_root(tmp_path, "test", n_frames=10, seed=5)
    en.run_frozen(str(tune))
    with open(tune / "results" / "gpu_util.csv", "w") as f:
        f.write("t,gpu_util\n0,50\n1,70\n")
    os.makedirs(tune / "results" / "test", exist_ok=True)
    with open(tune / "results" / "test" / "gpu_util.csv", "w") as f:
        f.write("t,gpu_util_pct,mem_mb\n0,50\n1,70\n".replace("0,50\n1,70", "0,50,100\n1,70,100"))
    with open(tune / "results" / "parity.csv", "w") as f:
        f.write("check,value\ncfog_peak_maxabs,1e-5\n")
    rp.main(["--root", str(tune), "--reports-dir", str(tmp_path / "none")])
    md = (tune / "results" / "RESULTS_fusion_sweep.md").read_text()
    for s in ("EXPERIMENTS.md", "Main table", "CNN-VLAD (H-I)", "pipeline score (H-J)", "not the Orin",
              "cfog_peak_maxabs", "Frozen choice", "median %"):
        assert s in md
    assert "| H | all |" in md


def test_experiments_md_mentions_ids():
    text = open(os.path.join(CRE, "EXPERIMENTS.md")).read()
    for r in "ABCDEFGHIJ":
        assert f"`{r}_W`" in text, r
    for c in range(5):
        assert f"c{c}_W" in text
    for s in ("p0_cls_cover", "f3v2_fused_grid", "il_k", "rr_a", "cfog_z", "rrf", "zw", "DSMAC", "tune180", "test320"):
        assert s in text


def test_frame_missing_from_pool_and_refined(tmp_path):
    root = make_root(tmp_path, "tune")
    path = root / "results" / "tune" / "candidates.csv"
    rows = [r for r in csv.DictReader(open(path))
            if not (r["frame_id"] == "tune_0" and r["pool"] == "c2_all:dsmac")]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)
    en.run_select(str(root))  # must not raise
    assert (root / "frozen" / "H_all.json").exists()
    # refined_R@1: tile_m only in frames_meta
    test = make_root(tmp_path / "t2", "test")
    import shutil
    shutil.copytree(root / "frozen", test / "frozen", dirs_exist_ok=True)
    en.run_frozen(str(test))
    ab = rp.read(str(test / "results" / "test" / "ablation.csv"))
    h = next(r for r in ab if r["row"] == "C" and r["W"] == "all")
    spec = json.load(open(test / "frozen" / "C_all.json"))
    if len(spec["members"]) and len({m.startswith("cfog") for m in spec["members"] if m != "pipe"}) == 1:
        assert h["refined_R@1"] != ""


def test_band_order_columns(tmp_path):
    assert sorted(["ge1200", "lt150", "500-800", "150-300"], key=en.band_key) == \
        ["lt150", "150-300", "500-800", "ge1200"]


def test_refined_uses_meta_tile(tmp_path):
    root = make_root(tmp_path, "test")
    pools = en.load_candidates(str(root / "results" / "test" / "candidates.csv"))
    meta = en.load_meta(str(root / "results" / "test" / "frames_meta.csv"))
    frames = [pools["c2_all:base"][f] for f in sorted(pools["c2_all:base"])]
    spec = dict(members=["cfog"], kind="single", N=16, weights=None)
    assert "tile_m" not in frames[0].rows[0]
    v = en.refined_r1(spec, frames, meta)
    assert 0.0 <= v <= 1.0  # err 10 m <= 50 m for every frame whose top-1 has a value
