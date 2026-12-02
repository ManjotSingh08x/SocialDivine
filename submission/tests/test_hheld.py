"""Coarse mode h_heldout (sd/hh) against the reference H_heldout pipeline (coarse-retrieval-explore online_bench).

    SD_HH_REF_ROOT=<copy of coarse-retrieval-explore with processed_data/>  SD_HH_REF_PRE=<tools/hheld_refstore.py out>
    SD_HH_EVAL=<tools/hheld_eval.py out on SD_HH_REF_PRE, test split>  SD_MODELS=<models>  SD_MAP=<maps>
    python -m pytest -q tests/test_hheld.py

Every test skips cleanly when its reference data is absent. Synthetic tests (fusion, interleave, NMS) always run.
Bit-level equivalence needs the reference's OpenCV (5.1): OpenCV 4.11 (our image, the Jetson) rounds bilinear remap
differently (map renders and the query's north-up warp differ by up to 3 grey levels on ~13 % of pixels), and the
CNN-VLAD descriptor is very sensitive to that (tile cosine ~0.6 to the 5.1-built store, CAEVL 0.997). Those tests
check the cv2 major version and skip with that reason under 4.x; run them with OpenCV 5.1 on the path
(e.g. PYTHONPATH=<dir with opencv-python-headless 5.1.0.95>).
"""
import csv
import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

from sd import settings  # noqa: E402
from sd.hh import pipeline as P  # noqa: E402

REF_ROOT = os.environ.get("SD_HH_REF_ROOT", "")
REF = os.path.join(REF_ROOT, "processed_data") if REF_ROOT else ""
REF_PRE = os.environ.get("SD_HH_REF_PRE", "")
EVAL = os.environ.get("SD_HH_EVAL", "")
ONLINE = os.path.join(REF_ROOT, "fusion_sweep", "results_online") if REF_ROOT else ""
BASE_CSV = os.path.join(ONLINE, "kratos", "test", "candidates.csv")          # c2:base@B (DSMAC 1.6, base unaffected)
DSMAC_CSV = os.path.join(ONLINE, "kratos_g32", "test", "candidates.csv")     # c2:dsmac@B, DSMAC at 3.2 m/px
OFFLINE_CSV = os.path.join(REF_ROOT, "fusion_sweep", "results", "test", "candidates.csv")  # cached-descriptor pools
CV5 = int(cv2.__version__.split(".")[0]) >= 5
NEED_CV5 = "bit-level parity needs the reference's OpenCV 5.x (remap rounding; see module docstring)"


def need(*paths):
    for p in paths:
        if not p or not os.path.exists(p):
            pytest.skip(f"reference data absent: {p or '(env not set)'}")


def weights_present(variant):
    w, d = settings.HH_CAEVL_WEIGHTS[variant], settings.HH_VLAD_DIR[variant]
    if not (os.path.isfile(w) and os.path.isdir(d)):
        pytest.skip(f"weights absent: {w}")


def read_pool(path, pool, fids=None):
    out = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["pool"] == pool and (fids is None or r["frame_id"] in fids):
                out[r["frame_id"]].append(r)
    for v in out.values():
        v.sort(key=lambda r: int(r["pool_rank"]))
    return out


def fl(x):
    return float(x) if x not in ("", None) else float("nan")


def positions(rows):
    return [(round(fl(r["e"]), 2), round(fl(r["n"]), 2)) for r in rows]


def r_at(first_hits, k):
    return sum(1 for v in first_hits if v is not None and v <= k) / len(first_hits)


def first_hit_of(rows, w):
    hit = np.array([int(r["hit"]) for r in rows], bool)
    order, _ = P.fuse_order([fl(r["cfog_peak"]) for r in rows], [fl(r["rift_inliers"]) for r in rows], w, 128)
    h = hit[order]
    return int(np.argmax(h)) + 1 if h.any() else None


# ------------------------------------------------------------------ synthetic (always run)
def test_fusion_ties_nan_and_order():
    """ensemble.final_order semantics: NaN -> that signal's minimum, z-scores, ties in pool order."""
    cfog = [0.1, np.nan, 0.3, 0.3]
    rift = [5, 5, np.nan, 9]
    order, s = P.fuse_order(cfog, rift, (0.4, 0.3, 0.3))
    pipe = -np.log(np.arange(1, 5))
    c = np.array([0.1, 0.1, 0.3, 0.3])
    r = np.array([5, 5, 5, 9.0])
    z = lambda v: (v - v.mean()) / v.std()  # noqa: E731
    ref = 0.4 * z(pipe) + 0.3 * z(c) + 0.3 * z(r)
    np.testing.assert_allclose(s, ref)
    assert list(order) == list(np.lexsort((np.arange(4), -np.round(ref, 12))))
    o2, _ = P.fuse_order([1.0, 1.0], [2.0, 2.0], (0, 1, 1))           # equal scores: pool order
    assert list(o2) == [0, 1]


def test_interleave_il8():
    """rerank_dsmac.rank_variant il_k: r1 d1 r2 d2 ... (first k peaks), then the rest of the list, NMS half a tile."""
    ce, cn = np.arange(10) * 1000.0, np.zeros(10)
    pe, pn = np.array([500.0, 1000.0 + 10, 2500.0]), np.array([0.0, 0.0, 0.0])
    e, n, src = P.interleave(ce, cn, pe, pn, 2, 256.0, 200)
    assert list(src[:5]) == ["r", "d", "r", "r", "r"]          # d2 (1010) suppressed by r2 (1000): within 128 m
    assert list(e[:3]) == [0.0, 500.0, 1000.0] and len(e) == 11


def test_greedy_nms_limit():
    e = np.array([0.0, 10.0, 300.0, 600.0])
    n = np.zeros(4)
    assert P.greedy_nms(np.arange(4), e, n, 128.0, 2) == [0, 2]


def test_cover_level():
    lv = [0.57, 0.8, 1.13, 1.6, 2.26, 3.2]
    assert P.cover_level(lv, 1.6) == 1.6 and P.cover_level(lv, 1.61) == 2.26 and P.cover_level(lv, 9.0) == 3.2


def test_next_fast_len_matches_scipy():
    sfft = pytest.importorskip("scipy.fft")
    from sd.hh.fftcompat import next_fast_len
    assert all(next_fast_len(n) == sfft.next_fast_len(n, True) for n in range(1, 20001))


# ------------------------------------------------------------------ reference data
def test_query_means_frozen():
    """sd/hh/query_means.json = ClsScorer.prepare's tune-180 mean from the reference ext_queries, bit for bit."""
    need(os.path.join(REF, "ext_queries"))
    from hheld_common import REF_EXT, load_frames
    from hheld_query_means import tune_mean
    tune = [f["frame_id"] for f in load_frames(REF, "tune")]
    assert len(tune) == 180
    for v, parts in REF_EXT.items():
        got = P.load_query_means(v)
        for p, name in parts.items():
            assert np.array_equal(got[p], tune_mean(REF, name, tune)), (v, p)


def _cached_previews():
    d = os.path.join(REF, "queries", "native@cover")
    need(d)
    files = sorted(f for f in os.listdir(d) if f.endswith(".npz"))
    if not files:
        pytest.skip(f"no cached previews in {d}")
    return d, files


@pytest.mark.parametrize("variant", ["heldout", "all"])
def test_encoder_on_reference_previews(variant):
    """HHEncoder on the reference's own cached native@cover previews (+ masks) = ext_queries/<name>/native@cover.npz
    (float16-stored): cosine >= 0.9999 for both parts. Isolates the encoder (no OpenCV-version dependence: cos 1.0)."""
    weights_present(variant)
    d, files = _cached_previews()
    from hheld_common import REF_EXT
    from sd.hh.caevl import HHEncoder
    enc = HHEncoder(settings.HH_CAEVL_WEIGHTS[variant], settings.HH_VLAD_DIR[variant], "cuda")
    tabs = {}
    for p, name in REF_EXT[variant].items():
        z = np.load(os.path.join(REF, "ext_queries", name, "native@cover.npz"))
        tabs[p] = {str(k): v.astype(np.float32) for k, v in zip(z["frame_ids"], z["desc"])}
    for fn in files:
        z = np.load(os.path.join(d, fn))
        c, v = enc.encode(z["preview"][None], z["preview_valid"].astype(bool)[None], query=True)
        for p, x in (("caevl", c[0]), ("cvlad", v[0])):
            t = tabs[p][fn[:-4]]
            assert x @ t / np.linalg.norm(t) >= 0.9999, (fn, p)


def test_query_preview_from_raw_frame():
    """sd.query.prepare + native_preview reproduce the reference's cached native@cover previews from the raw frame:
    same level, shape and mask, at most +-1 grey level on <= 0.1 % of pixels (numpy/BLAS float differences in the
    north-up warp maps). Descriptors: CAEVL cos >= 0.9998 on every frame (>= 0.9999 on >= 95 %); CNN-VLAD, which
    amplifies such +-1 changes (whitened 1024-d projection), >= 0.9999 on >= 80 % and >= 0.95 on every frame
    (measured on 50 frames: CAEVL min 0.99988, 98 % >= 0.9999; CNN-VLAD min 0.971, 84 % >= 0.9999)."""
    if not CV5:
        pytest.skip(NEED_CV5)
    weights_present("heldout")
    d, files = _cached_previews()
    from hheld_common import load_frames
    from sd.hh.caevl import HHEncoder
    from sd.query import prepare
    frames = {f["frame_id"]: f for f in load_frames(REF)}
    levels = sorted(set(float(x) for x in np.load(os.path.join(REF, "tiles.npy"))[:, 0]))
    enc = HHEncoder(settings.HH_CAEVL_WEIGHTS["heldout"], settings.HH_VLAD_DIR["heldout"], "cuda")
    cc, cv = [], []
    for fn in files:
        f = frames[fn[:-4]]
        c = np.load(os.path.join(d, fn))
        pv, pm, g = P.native_preview(prepare(f["meta"], f["image_path"]), levels)
        assert g == float(c["level"]) and pv.shape == c["preview"].shape
        diff = np.abs(pv.astype(int) - c["preview"].astype(int))
        assert diff.max() <= 1 and (diff > 0).mean() <= 1e-3
        assert (pm == c["preview_valid"].astype(bool)).all()
        a = enc.encode(pv[None], pm[None], query=True)
        b = enc.encode(c["preview"][None], c["preview_valid"].astype(bool)[None], query=True)
        cc.append(float(a[0][0] @ b[0][0]))
        cv.append(float(a[1][0] @ b[1][0]))
    cc, cv = np.array(cc), np.array(cv)
    assert cc.min() >= 0.9998 and (cc >= 0.9999).mean() >= 0.95, cc
    assert cv.min() >= 0.95 and (cv >= 0.9999).mean() >= 0.80, cv


@pytest.mark.parametrize("variant", ["heldout", "all"])
def test_tile_descriptors_vs_reference_store(variant):
    """Builder path (render at the tile's level, rint * 255, tile_valid, CAEVL tile Canny, one CNN pass) on a sample
    of reference rows = the reference store rows (cos >= 0.9999 for every sampled row, both parts)."""
    if not CV5:
        pytest.skip(NEED_CV5)
    weights_present(variant)
    need(REF_PRE, os.path.join(REF_PRE, "tiles.npy"), settings.MAP_DIR)
    from sd.hh import build as B
    from sd.hh.caevl import HHEncoder
    tiles = np.load(os.path.join(REF_PRE, "tiles.npy"))
    rng = np.random.default_rng(1)
    idx = np.unique(np.concatenate([rng.choice(len(tiles), 48, replace=False),
                                    np.flatnonzero(tiles[:, 3] < 1)[::997][:16]]))
    B._init(json.load(open(os.path.join(REF_PRE, "index.json"))), None, REF_PRE)
    u8 = B.render_rows(tiles[idx])
    enc = HHEncoder(settings.HH_CAEVL_WEIGHTS[variant], settings.HH_VLAD_DIR[variant], "cuda")
    c, v = enc.encode(list(u8), None, query=False)
    for p, x in (("caevl", c), ("cvlad", v)):
        ref = np.load(P.token_file(REF_PRE, variant, p), mmap_mode="r")[idx].astype(np.float32)
        cs = (x * ref).sum(1) / np.linalg.norm(ref, axis=1)
        assert cs.min() >= 0.9999, (p, float(cs.min()))


def test_retrieval_maths_injected_descriptors():
    """HHIndex.retrieve with the reference's cached (float16) query descriptors = the offline c2_heldout:base pool
    (cached descriptors, same stores): the same 128 positions in the same order on >= 95 % of 40 test frames, and
    >= 99.5 % of all (frame, rank) entries. (Exact ties can order differently across numpy versions.)"""
    need(REF_PRE, OFFLINE_CSV, os.path.join(REF, "ext_queries"))
    from hheld_common import REF_EXT, load_frames
    frames = load_frames(REF, "test")[:40]
    fids = {f["frame_id"] for f in frames}
    off = read_pool(OFFLINE_CSV, "c2_heldout:base", fids)
    tiles = np.load(os.path.join(REF_PRE, "tiles.npy"))
    tokens = {p: np.load(P.token_file(REF_PRE, "heldout", p), mmap_mode="r") for p in P.PARTS}
    with np.load(P.means_file(REF_PRE, "heldout")) as z:
        mu = {p: {float(g): m for g, m in zip(z["levels"], z[p])} for p in P.PARTS}
    idx = P.HHIndex(tiles, tokens, mu, P.load_query_means("heldout"), settings.HH_PART_WEIGHTS)
    q = {p: np.load(os.path.join(REF, "ext_queries", n, "native@cover.npz")) for p, n in REF_EXT["heldout"].items()}
    q = {p: {str(k): v.astype(np.float32) for k, v in zip(z["frame_ids"], z["desc"])} for p, z in q.items()}
    ident, eq, tot = 0, 0, 0
    for f in frames:
        rl = positions(off[f["frame_id"]])
        g = float(np.load(os.path.join(REF, "queries", "native@cover", f["frame_id"] + ".npz"))["level"]) \
            if os.path.exists(os.path.join(REF, "queries", "native@cover", f["frame_id"] + ".npz")) else None
        if g is None:   # level from the reference list's tile spacing is not recoverable: use the eval output
            need(os.path.join(EVAL, "frames.csv"))
            g = {r["frame_id"]: float(r["level"]) for r in csv.DictReader(open(os.path.join(EVAL, "frames.csv")))}[
                f["frame_id"]]
        _, e, n, _ = idx.retrieve({p: q[p][f["frame_id"]] for p in P.PARTS}, g, f["lat_sc"], f["lon_sc"],
                                  (f["centre_off_e"], f["centre_off_n"]), settings.HH_LIST)
        ol = list(zip(np.round(e, 2), np.round(n, 2)))[:len(rl)]
        m = sum(1 for a, b in zip(ol, rl) if abs(a[0] - b[0]) <= 0.011 and abs(a[1] - b[1]) <= 0.011)
        eq, tot, ident = eq + m, tot + len(rl), ident + (m == len(rl))
    assert ident >= 0.95 * len(frames) and eq >= 0.995 * tot, (ident, eq, tot)


def test_dsmac_interleave_injected():
    """DSMAC (cre/dsmac.py copy) + il_8 with the reference's own inputs (cached native@cover preview as template,
    retrieval list from the cached descriptors) at 1.6 m/px = the offline c2_heldout:dsmac pool (built from the same
    cached inputs at 1.6): identical 128-lists on every cached frame >= 300 m (30/30 measured). Map renders depend on
    the OpenCV version (4.11: 25/30), so this needs 5.x."""
    if not CV5:
        pytest.skip(NEED_CV5)
    need(REF_PRE, OFFLINE_CSV, os.path.join(REF, "queries", "native@cover"), settings.MAP_DIR)
    import torch
    from hheld_common import REF_EXT, load_frames
    from sd.hh import dsmac as D
    from sd.mapsrc import MapSet
    off = read_pool(OFFLINE_CSV, "c2_heldout:dsmac")
    tiles = np.load(os.path.join(REF_PRE, "tiles.npy"))
    tokens = {p: np.load(P.token_file(REF_PRE, "heldout", p), mmap_mode="r") for p in P.PARTS}
    with np.load(P.means_file(REF_PRE, "heldout")) as z:
        mu = {p: {float(g): m for g, m in zip(z["levels"], z[p])} for p in P.PARTS}
    idx = P.HHIndex(tiles, tokens, mu, P.load_query_means("heldout"), settings.HH_PART_WEIGHTS)
    q = {p: np.load(os.path.join(REF, "ext_queries", n, "native@cover.npz")) for p, n in REF_EXT["heldout"].items()}
    q = {p: {str(k): v.astype(np.float32) for k, v in zip(z["frame_ids"], z["desc"])} for p, z in q.items()}
    maps = MapSet.from_index(json.load(open(os.path.join(REF_PRE, "index.json"))), None, REF_PRE)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n = ident = 0
    for f in load_frames(REF, "test"):
        cp = os.path.join(REF, "queries", "native@cover", f["frame_id"] + ".npz")
        if not os.path.exists(cp) or f["alt"] < 300:
            continue
        c = np.load(cp)
        g, pv, pm = float(c["level"]), c["preview"], c["preview_valid"].astype(bool)
        _, e, nn, _ = idx.retrieve({p: q[p][f["frame_id"]] for p in P.PARTS}, g, f["lat_sc"], f["lon_sc"],
                                   (f["centre_off_e"], f["centre_off_n"]), settings.HH_LIST)
        args = (maps, pv, pm, g, f["lat_sc"], f["lon_sc"], f["centre_off_e"], f["centre_off_n"])
        ds = D.correlate_disc(*args, ("orient",), 1.6, dev, rendered=D.render_disc(*args, 1.6))
        pe, pn, _ = D.disc_peaks(ds, "orient", D.MAX_PEAKS, separable=True)
        del ds
        oe, on, _ = P.interleave(e, nn, pe, pn, 8, settings.TILE_PX * g, settings.HH_LIST)
        ol = list(zip(np.round(oe[:128], 2), np.round(on[:128], 2)))
        rl = positions(off[f["frame_id"]])
        n += 1
        ident += len(ol) == len(rl) and all(abs(a[0] - b[0]) <= 0.011 and abs(a[1] - b[1]) <= 0.011
                                            for a, b in zip(ol, rl))
    if n == 0:
        pytest.skip("no cached preview of a frame >= 300 m")
    assert ident == n, (ident, n)


# ------------------------------------------------------------------ full test320 run (tools/hheld_eval.py output)
def _eval():
    need(os.path.join(EVAL, "candidates.csv"), os.path.join(EVAL, "done.txt"), BASE_CSV, DSMAC_CSV)
    fids = set(open(os.path.join(EVAL, "done.txt")).read().split())
    if len(fids) < 320:
        pytest.skip(f"{EVAL}: {len(fids)} of 320 test frames")
    return fids


def _list_stats(ours, ref):
    eq = tot = ident = 0
    ov = []
    for f, rl in ref.items():
        ol = ours.get(f, [])
        m = sum(1 for i in range(len(rl)) if i < len(ol) and abs(ol[i][0] - rl[i][0]) <= 0.011
                and abs(ol[i][1] - rl[i][1]) <= 0.011)
        eq, tot, ident = eq + m, tot + len(rl), ident + (m == len(rl))
        s = set(ol[:len(rl)])
        ov.append(sum(1 for p in rl if p in s) / max(1, len(rl)))
    return ident / len(ref), eq / tot, float(np.mean(ov))


def test_eval_base_list_vs_reference():
    """Our 200-list (first 128) vs c2:base@B. With OpenCV 5.x: same set (>= 98 % mean overlap); order differences
    come only from near-tied fused scores (float16 query vs live float32, numpy/BLAS versions)."""
    fids = _eval()
    if not CV5 and json.load(open(os.path.join(EVAL, "run.json"))).get("cv2", "5").startswith("4"):
        pytest.skip(NEED_CV5)
    ret = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(EVAL, "retrieval.csv"))):
        ret[r["frame_id"]].append((round(fl(r["e"]), 2), round(fl(r["n"]), 2)))
    ref = {f: positions(rs) for f, rs in read_pool(BASE_CSV, "c2:base@B", fids).items()}
    _, _, overlap = _list_stats(ret, ref)
    assert overlap >= 0.98


def test_eval_dsmac_pool_and_signals_vs_reference():
    """Pool vs c2:dsmac@B (>= 98 % overlap) and, on shared positions, CFOG peak within 1e-3 (99th pct) and RIFT
    inliers within 1 on >= 95 % (GPU numerics: the reference reports +-1 on ~30 % between kratos and the Orin)."""
    fids = _eval()
    ours = read_pool(os.path.join(EVAL, "candidates.csv"), "hh:dsmac@B", fids)
    ref = read_pool(DSMAC_CSV, "c2:dsmac@B", fids)
    _, _, overlap = _list_stats({f: positions(r) for f, r in ours.items()}, {f: positions(r) for f, r in ref.items()})
    assert overlap >= 0.98
    dc, dr = [], []
    for f, rows in ref.items():
        mine = dict(zip(positions(ours[f]), ours[f]))
        for p, r in zip(positions(rows), rows):
            if p in mine:
                a, b = fl(mine[p]["cfog_peak"]), fl(r["cfog_peak"])
                if np.isfinite(a) or np.isfinite(b):
                    dc.append(abs(a - b) if np.isfinite(a) and np.isfinite(b) else np.inf)
                dr.append(abs(fl(mine[p]["rift_inliers"]) - fl(r["rift_inliers"])))
    assert np.percentile(dc, 99) <= 1e-3 and np.mean(np.array(dr) <= 1) >= 0.95


def test_eval_final_r16():
    """Final order (zw, HH_FUSION_WEIGHTS of the run) on the 320 test frames: R@16 in [0.922, 0.928], i.e. 295 to
    297 of 320 frames (reference c2:dsmac@B: 296/320 = 0.925 with 0.4/0.3/0.3, 295/320 = 0.9219 with the frozen H
    0.4/0.4/0.2). Measured (OpenCV 5.1, reference stores): 295/320 with either weight set."""
    fids = _eval()
    w = json.load(open(os.path.join(EVAL, "run.json")))["settings"]["HH_FUSION_WEIGHTS"]
    ours = read_pool(os.path.join(EVAL, "candidates.csv"), "hh:dsmac@B", fids)
    fh = [first_hit_of(ours[f], w) if f in ours else None for f in sorted(fids)]
    assert 295 <= round(r_at(fh, 16) * 320) <= 297, r_at(fh, 16)


def test_reference_fusion_reproduces_published_r16():
    """sd/hh fusion on the REFERENCE signals gives the published test320 R@16 0.925 / R@1 0.762 (c2:dsmac@B, @B)."""
    need(DSMAC_CSV)
    ref = read_pool(DSMAC_CSV, "c2:dsmac@B")
    fh = [first_hit_of(rows, (0.4, 0.3, 0.3)) for rows in ref.values()]
    assert len(fh) == 320 and round(r_at(fh, 16), 3) == 0.925 and round(r_at(fh, 1), 3) == 0.762
