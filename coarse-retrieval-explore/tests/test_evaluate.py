"""scripts/evaluate.py and scripts/compare.py on the synthetic tree (CPU, seconds)."""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, HERE)                        # build_synth lives in test_retriever.py
sys.path.insert(0, ROOT)

from test_retriever import LAT0, LON0, PATCH_STORE, build_synth  # noqa: E402

from cre.types import Candidate, Frame, RetrievalResult  # noqa: E402
from cre.vendor.geo import m_per_deg  # noqa: E402


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPTS, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


evaluate = _load_script("evaluate")
compare = _load_script("compare")

FRAME_COLUMNS = evaluate.FRAME_COLUMNS
CAND_COLUMNS = evaluate.CAND_COLUMNS
LOSS = {"hit", "outside_index", "nms_drop", "shortlist_miss", "rerank_drop", "global_miss"}


# ---- evaluate: main on the synthetic tree ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def run_dirs(tmp_path_factory):
    base = tmp_path_factory.mktemp("eval")
    synth = build_synth(base)
    pd = synth["pd"]
    cfgs = {
        "p0_cls": {"id": "p0_cls", "aspect": "squash", "scorer": {"type": "cls", "layer": 24, "centre": True},
                   "reranker": None, "shortlist_n": 100, "shortlist_nms": False, "fuse_alpha": 1.0,
                   "top_k": 16, "nms_tiles": 0.5, "notes": "test"},
        "p1_cls_chamfer": {"id": "p1_cls_chamfer", "aspect": "squash",
                           "scorer": {"type": "cls", "layer": 24, "centre": True},
                           "reranker": {"type": "chamfer", "store": PATCH_STORE, "params": {}},
                           "shortlist_n": 100, "shortlist_nms": False, "fuse_alpha": 0.5, "top_k": 16,
                           "nms_tiles": 0.5, "notes": "test"},
    }
    paths = []
    for cid, c in cfgs.items():
        p = base / f"{cid}.json"
        p.write_text(json.dumps(c))
        paths.append(str(p))
    rd = str(base / "reports")
    rc = evaluate.main(paths + ["--split", "tune", "--processed-dir", pd, "--reports-dir", rd])
    assert rc == 0
    return {"reports": rd, "pd": pd, "synth": synth}


def test_evaluate_writes_contract_outputs(run_dirs):
    rd = run_dirs["reports"]
    for pid in ("p0_cls", "p1_cls_chamfer"):
        out = os.path.join(rd, "tune", pid)
        with open(os.path.join(out, "frames.csv"), newline="") as f:
            r = csv.DictReader(f)
            assert r.fieldnames == FRAME_COLUMNS
            frames = list(r)
        assert len(frames) == 4
        assert all(row["loss_cause"] in LOSS for row in frames)
        assert all(row["hit_at_16"] == "1" for row in frames)     # the synthetic true tile is always found
        with open(os.path.join(out, "candidates.csv"), newline="") as f:
            r = csv.DictReader(f)
            assert r.fieldnames == CAND_COLUMNS
            cands = list(r)
        assert 4 <= len(cands) <= 4 * 16
        with open(os.path.join(out, "summary.json")) as f:
            s = json.load(f)
        assert {"pipeline", "split", "n_frames", "created", "hit_at", "hit_at_by_band", "shortlist_recall",
                "loss_causes", "loss_causes_by_band", "mean_first_hit_rank_le16", "timings_ms_median",
                "stores"} <= set(s)
        assert s["n_frames"] == 4 and s["split"] == "tune"
        assert set(s["hit_at"]) == {str(k) for k in range(1, 201)}
        assert set(s["loss_causes"]) == LOSS
        assert set(s["shortlist_recall"]) == {"16", "32", "50", "100", "200", "400", "1000"}
        assert s["hit_at"]["16"] == 1.0
        if pid == "p1_cls_chamfer":
            assert PATCH_STORE in s["stores"] and "cls_L24" in s["stores"]
        else:
            assert set(s["stores"]) == {"cls_L24"}


def test_debug_npz_keys(run_dirs):
    rd = run_dirs["reports"]
    p0 = np.load(os.path.join(rd, "tune", "p0_cls", "debug", "fr_tune_0.npz"))
    for key in ("disc_rows", "disc_lat", "disc_lon", "disc_scores", "order_rows", "order_fused",
                "shortlist_rows", "true_row", "fp_lat", "fp_lon", "cand_rows", "cand_lat", "cand_lon",
                "cand_hit", "q_pca3", "preview", "preview_valid", "tile_m", "level"):
        assert key in p0.files, key
    assert "t_pca3" not in p0.files          # tile patches are not stored, so the tile side is omitted
    assert "tile_u8" not in p0.files         # no tiles_u8.npy in the synthetic tree
    assert p0["q_pca3"].shape == (12, 12, 3)
    assert 0.0 <= p0["q_pca3"].min() and p0["q_pca3"].max() <= 1.0
    p1 = np.load(os.path.join(rd, "tune", "p1_cls_chamfer", "debug", "fr_tune_0.npz"))
    assert p1["rr_maxsim"].shape[0] == 6                    # cand_rows[:5] + true_row
    assert p1["rr_maxsim"].shape[1:] == (12, 12)            # query grid, NaN on invalid cells
    assert p1["shortlist_rows"].size == min(100, p1["disc_rows"].size)
    # non-debug frames get no npz
    assert not os.path.exists(os.path.join(rd, "tune", "p0_cls", "debug", "fr_tune_1.npz"))


# ---- evaluate: hand-built loss causes -------------------------------------------------------------------------

M_LAT, M_LON = m_per_deg(LAT0)
TILE_M = 256.0                                   # level 1.0
HALF = TILE_M / 2.0


def _ll(e, n):
    return LAT0 + n / M_LAT, LON0 + e / M_LON


def _case(positions, cand_rows, order_rows, shortlist_rows=()):
    """positions[row] = (east, north) of the tile centre relative to the footprint (= tile at 0,0 is a hit)."""
    lat, lon = zip(*[_ll(e, n) for e, n in positions])
    index = SimpleNamespace(lat=np.array(lat), lon=np.array(lon))
    N = len(positions)
    rows = np.arange(N, dtype=np.int64)
    res = RetrievalResult(
        frame_id="c", level=1.0, tile_m=TILE_M, disc_rows=rows,
        disc_scores=np.arange(N, 0, -1, dtype=np.float32),
        order_rows=np.asarray(order_rows, np.int64), order_fused=np.full(len(order_rows), np.nan),
        shortlist_rows=np.asarray(shortlist_rows, np.int64),
        candidates=[Candidate(rank=i + 1, row=r, lat=float(lat[r]), lon=float(lon[r]), tile_lat=float(lat[r]),
                              tile_lon=float(lon[r]), level=1.0, global_score=0.0, rerank_score=None,
                              fused_score=float("nan"), offset_m=None)
                    for i, r in enumerate(cand_rows)],
        timings_ms={"global": 1.0, "shortlist": 0.0, "rerank": 0.0, "nms": 0.5, "total": 2.0},
    )
    frame = Frame(frame_id="c", filename="c.png", image_path="", split="tune", band="lt150", alt=100.0,
                  lat_sc=LAT0, lon_sc=LON0, lat_gt=LAT0, lon_gt=LON0, centre_off_e=0.0, centre_off_n=0.0,
                  debug=False)
    return res, frame, index


FAR = [(300.0 * (i + 1), 0.0) for i in range(16)]   # 16 well-separated, non-hit tiles, 300 m apart


def test_loss_hit():
    res, fr, idx = _case([(0.0, 0.0), (1000.0, 0.0)], cand_rows=[0], order_rows=[0, 1])
    m = evaluate.frame_metrics(res, fr, idx, "squash", has_reranker=False)
    assert m["loss_cause"] == "hit" and m["first_hit_rank"] == 1 and m["hit_at_1"] == 1
    assert m["best_hit_global_rank"] == 1


def test_loss_outside_index():
    res, fr, idx = _case([(1000.0, 0.0), (0.0, 1000.0)], cand_rows=[0, 1], order_rows=[0, 1])
    m = evaluate.frame_metrics(res, fr, idx, "squash", has_reranker=False)
    assert m["loss_cause"] == "outside_index" and m["best_hit_global_rank"] is None
    assert m["first_hit_rank"] is None and m["hit_at_16"] == 0


def test_loss_nms_drop():
    # A (200 m east, not a hit) is kept first; the hit H (100 m east) lies within 128 m of A and is suppressed
    res, fr, idx = _case([(200.0, 0.0), (100.0, 0.0)], cand_rows=[0], order_rows=[0, 1])
    m = evaluate.frame_metrics(res, fr, idx, "squash", has_reranker=False)
    assert m["loss_cause"] == "nms_drop"
    assert m["best_hit_order_rank"] == 2 and m["best_hit_global_rank"] == 2


def test_loss_shortlist_miss():
    # 16 kept candidates precede the hit H, which is not in the shortlist
    positions = FAR + [(0.0, 0.0)]
    res, fr, idx = _case(positions, cand_rows=list(range(16)), order_rows=list(range(17)),
                         shortlist_rows=list(range(16)))
    m = evaluate.frame_metrics(res, fr, idx, "squash", has_reranker=True)
    assert m["loss_cause"] == "shortlist_miss" and m["in_shortlist"] == 0


def test_loss_rerank_drop():
    positions = FAR + [(0.0, 0.0)]
    res, fr, idx = _case(positions, cand_rows=list(range(16)), order_rows=list(range(17)),
                         shortlist_rows=list(range(17)))
    m = evaluate.frame_metrics(res, fr, idx, "squash", has_reranker=True)
    assert m["loss_cause"] == "rerank_drop" and m["in_shortlist"] == 1


def test_loss_global_miss():
    positions = FAR + [(0.0, 0.0)]
    res, fr, idx = _case(positions, cand_rows=list(range(16)), order_rows=list(range(17)))
    m = evaluate.frame_metrics(res, fr, idx, "squash", has_reranker=False)
    assert m["loss_cause"] == "global_miss" and m["in_shortlist"] is None


def test_summarise_counts_causes():
    rows = []
    for cause, band, rank in [("hit", "lt150", 1), ("global_miss", "lt150", None), ("nms_drop", "150-300", None)]:
        rows.append({"band": band, "loss_cause": cause, "first_hit_rank": rank, "best_hit_global_rank": 3,
                     "t_global_ms": 1.0, "t_rerank_ms": 0.0, "t_nms_ms": 0.1, "t_total_ms": 2.0})
    s = evaluate.summarise(rows, {"id": "x"}, "tune")
    assert s["loss_causes"] == {"hit": 1, "outside_index": 0, "nms_drop": 1, "shortlist_miss": 0,
                                "rerank_drop": 0, "global_miss": 1}
    assert s["loss_causes_by_band"]["lt150"]["hit"] == 1
    assert s["hit_at"]["1"] == pytest.approx(1 / 3)
    assert s["shortlist_recall"]["16"] == 1.0
    assert s["mean_first_hit_rank_le16"] == 1.0


# ---- compare --------------------------------------------------------------------------------------------------

def _write_run(d, hits):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "frames.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_id", "hit_at_1", "hit_at_4", "hit_at_8", "hit_at_16"])
        for fid, h in hits.items():
            w.writerow([fid, h[0], h[1], h[2], h[3]])


def test_compare_keys_values_and_determinism(tmp_path):
    rng = np.random.default_rng(3)
    ids = [f"f{i:03d}" for i in range(60)]
    A, B = {}, {}
    for fid in ids:
        a16 = int(rng.random() < 0.5)
        b16 = int(rng.random() < 0.6) if a16 else int(rng.random() < 0.4)
        A[fid] = (a16, a16, a16, a16)
        B[fid] = (b16, b16, b16, b16)
    A["only_a"] = (1, 1, 1, 1)                       # not in B: must be ignored
    ra, rb = str(tmp_path / "tune" / "A"), str(tmp_path / "tune" / "B")
    _write_run(ra, A)
    _write_run(rb, B)

    out = str(tmp_path / "tune" / "compare_A__B.json")
    assert compare.main([ra, rb, "--out", out]) == 0
    with open(out) as f:
        res = json.load(f)
    assert {"a", "b", "split", "n_frames", "resamples", "seed", "delta", "gained", "lost", "n_gained",
            "n_lost"} <= set(res)
    assert res["a"] == "A" and res["b"] == "B" and res["split"] == "tune"
    assert res["n_frames"] == 60 and res["resamples"] == 10000 and res["seed"] == 0
    assert set(res["delta"]) == {"1", "4", "8", "16"}
    for k in ("1", "4", "8", "16"):
        assert set(res["delta"][k]) == {"delta", "ci95"}
        lo, hi = res["delta"][k]["ci95"]
        assert -1 <= lo <= hi <= 1
        assert -1 <= res["delta"][k]["delta"] <= 1
    gained = [f for f in ids if A[f][3] == 0 and B[f][3] == 1]
    lost = [f for f in ids if A[f][3] == 1 and B[f][3] == 0]
    assert res["gained"] == gained and res["lost"] == lost
    assert res["n_gained"] == len(gained) and res["n_lost"] == len(lost)
    expected = np.mean([B[f][3] - A[f][3] for f in ids])
    assert res["delta"]["16"]["delta"] == pytest.approx(expected)

    # deterministic: same inputs give identical bytes; default output path is reports/<split>/compare_A__B.json
    assert compare.main([ra, rb]) == 0
    default = str(tmp_path / "tune" / "compare_A__B.json")
    with open(default, "rb") as f:
        first = f.read()
    assert compare.main([ra, rb, "--out", str(tmp_path / "again.json")]) == 0
    with open(str(tmp_path / "again.json"), "rb") as f:
        assert f.read() == first
