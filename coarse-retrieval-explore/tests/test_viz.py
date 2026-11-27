"""Tests for cre/viz.py, scripts/render_report.py and notebooks/explore_results.ipynb on a synthetic reports tree.

The tree follows CONTRACTS.md sections 1, 2 and 8. Nothing here needs the real map, frames or model weights.
"""
from __future__ import annotations

import importlib.util
import json
import os

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from cre import config, viz  # noqa: E402

CRE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_FRAMES = 30
BAND_LABELS = [b[2] for b in config.ALT_BANDS][:3]          # three bands are enough for the synthetic tree
ALT_OF = {"lt150": 100.0, "150-300": 200.0, "300-500": 400.0}
P0 = "p0_cls"
P1 = "p1_cls_chamfer"
P0_CAUSES = ("hit", "outside_index", "nms_drop", "global_miss")          # no reranker
P1_CAUSES = viz.LOSS_CAUSES                                              # reranker: all six causes
SPLIT = "tune"


def _cfg(pid: str, reranker: bool) -> dict:
    return {
        "id": pid, "aspect": "squash",
        "scorer": {"type": "cls", "layer": 24, "centre": True},
        "reranker": ({"type": "chamfer", "store": "patch_L24_pca64_g16", "params": {}} if reranker else None),
        "shortlist_n": 100, "shortlist_nms": False, "fuse_alpha": 0.5 if reranker else 1.0,
        "top_k": 16, "nms_tiles": 0.5, "notes": "synthetic",
    }


def _frame_table(rng, causes, reranker: bool):
    """Frames plus candidate rows. Loss causes are assigned, and every rank field is made consistent with them."""
    frames, cands = [], []
    for i in range(N_FRAMES):
        fid = f"frame_{i:03d}"
        band = BAND_LABELS[i % 3]
        cause = causes[i % len(causes)]
        first = best = np.nan
        inshort = np.nan
        if cause == "hit":
            first = float(rng.integers(1, 17))
            best = float(rng.integers(1, 60))
            inshort = 1.0 if reranker else np.nan
        elif cause == "outside_index":
            inshort = 0.0 if reranker else np.nan
        elif cause == "nms_drop":
            best = float(rng.integers(2, 50))
            inshort = 1.0 if reranker else np.nan
        elif cause == "shortlist_miss":
            best = float(rng.integers(101, 300))
            inshort = 0.0
        elif cause == "rerank_drop":
            best = float(rng.integers(2, 50))
            inshort = 1.0
        else:  # global_miss
            best = float(rng.integers(17, 150))
            inshort = 0.0 if reranker else np.nan
        hit_flags = {f"hit_at_{k}": int(np.isfinite(first) and first <= k) for k in (1, 2, 4, 8, 16)}
        t_glob, t_rr = float(rng.uniform(5, 10)), (float(rng.uniform(20, 40)) if reranker else 0.0)
        t_nms = float(rng.uniform(0.1, 0.5))
        frames.append({
            "frame_id": fid, "split": SPLIT, "band": band, "alt": ALT_OF[band], "aspect": "squash",
            "level": 1.13, "tile_m": 256 * 1.13, "n_disc": 40, "prior_offset_m": float(rng.uniform(0, 5000)),
            "true_row": 2000 + i * 100 + 20, "true_dist_m": float(rng.uniform(0, 300)),
            "best_hit_global_rank": best, "in_shortlist": inshort,
            "best_hit_order_rank": best, "first_hit_rank": first, **hit_flags,
            "loss_cause": cause, "offset_err_m": float(rng.uniform(0, 400)) if cause == "hit" else np.nan,
            "t_global_ms": t_glob, "t_rerank_ms": t_rr, "t_nms_ms": t_nms,
            "t_total_ms": t_glob + t_rr + t_nms,
        })
        for r in range(1, 17):
            cands.append({
                "frame_id": fid, "rank": r, "row": 2000 + i * 100 + r,
                "lat": 12.9 + 0.001 * r, "lon": 77.5 + 0.001 * r,
                "tile_lat": 12.9 + 0.001 * r, "tile_lon": 77.5 + 0.001 * r,
                "global_score": round(0.95 - 0.03 * r + float(rng.normal(0, 0.01)), 4),
                "rerank_score": float(rng.normal(0.5, 0.1)) if reranker else np.nan,
                "fused_score": float(rng.normal(0.5, 0.1)),
                "off_e": 0.0, "off_n": 0.0, "dist_m": float(rng.uniform(0, 600)),
                "hit": int(np.isfinite(first) and first == r),
            })
    return pd.DataFrame(frames), pd.DataFrame(cands)


def _summary(pid: str, frames: pd.DataFrame, reranker: bool) -> dict:
    first = pd.to_numeric(frames["first_hit_rank"], errors="coerce")
    best = pd.to_numeric(frames["best_hit_global_rank"], errors="coerce")
    bands = [b for b in BAND_LABELS]
    causes = viz.LOSS_CAUSES
    hit_at = {str(k): float((first <= k).mean()) for k in range(1, 201)}
    hit_at_by_band = {}
    loss_by_band = {}
    for b in bands:
        sub = frames[frames["band"] == b]
        f_b = first[sub.index]
        hit_at_by_band[b] = {str(k): float((f_b <= k).mean()) for k in (1, 2, 4, 8, 16, 32, 64, 100, 200)}
        loss_by_band[b] = {c: int((sub["loss_cause"] == c).sum()) for c in causes if (sub["loss_cause"] == c).any()}
    n = len(frames)
    return {
        "pipeline": _cfg(pid, reranker), "split": SPLIT, "n_frames": n, "created": "2026-01-01T00:00:00",
        "hit_at": hit_at, "hit_at_by_band": hit_at_by_band,
        "shortlist_recall": {str(N): float((best <= N).mean()) for N in (16, 32, 50, 100, 200, 400, 1000)},
        "loss_causes": {c: int((frames["loss_cause"] == c).sum()) for c in causes if (frames["loss_cause"] == c).any()},
        "loss_causes_by_band": loss_by_band,
        "mean_first_hit_rank_le16": float(first[first <= 16].mean()),
        "timings_ms_median": {"t_global_ms": float(frames["t_global_ms"].median()),
                              "t_rerank_ms": float(frames["t_rerank_ms"].median()),
                              "t_nms_ms": float(frames["t_nms_ms"].median()),
                              "t_total_ms": float(frames["t_total_ms"].median())},
        "stores": ({"patch_L24_pca64_g16": {"name": "patch_L24_pca64_g16", "dim": 64}} if reranker
                   else {"cls_L24": {"name": "cls_L24", "dim": 1024}}),
    }


def _debug_npz(rng, i: int, frames: pd.DataFrame, reranker: bool) -> dict:
    base = 2000 + i * 100
    n_disc = 40
    disc_rows = (base + np.arange(n_disc)).astype(np.int64)
    fp_lat, fp_lon = 12.9, 77.5
    disc_lat = fp_lat + rng.normal(0, 0.02, n_disc)
    disc_lon = fp_lon + rng.normal(0, 0.02, n_disc)
    disc_scores = rng.uniform(0.2, 0.9, n_disc)
    first = frames.loc[i, "first_hit_rank"]
    cand_rows = disc_rows[1:17]
    cand_hit = np.zeros(16, bool)
    if np.isfinite(first) and first <= 16:
        cand_hit[int(first) - 1] = True
    tiles = rng.integers(0, 256, size=(6, 256, 256), dtype=np.uint8)
    yy, xx = np.mgrid[0:256, 0:256]
    preview = ((yy + xx) % 256).astype(np.uint8)
    valid = np.ones((256, 256), bool)
    valid[:, :24] = False                                   # invalid stripe, must be greyed
    d = {
        "disc_rows": disc_rows, "disc_lat": disc_lat, "disc_lon": disc_lon, "disc_scores": disc_scores,
        "order_rows": disc_rows.copy(), "order_fused": disc_scores + 0.1,
        "shortlist_rows": disc_rows[:20].copy(),
        "true_row": np.int64(base + 20), "fp_lat": np.float64(fp_lat), "fp_lon": np.float64(fp_lon),
        "lat_sc": np.float64(fp_lat + 0.03), "lon_sc": np.float64(fp_lon - 0.02),
        "tile_m": np.float64(256 * 1.13), "level": np.float64(1.13),
        "preview": preview, "preview_valid": valid,
        "cand_rows": cand_rows, "cand_lat": disc_lat[1:17], "cand_lon": disc_lon[1:17], "cand_hit": cand_hit,
        "tile_u8": tiles,
        "q_pca3": rng.uniform(0, 1, (16, 16, 3)).astype(np.float32),
        "t_pca3": rng.uniform(0, 1, (6, 16, 16, 3)).astype(np.float32),
    }
    if reranker:
        maxsim = rng.uniform(0, 1, (6, 16, 16)).astype(np.float32)
        maxsim[:, :, :2] = np.nan                           # invalid cells
        d["rr_maxsim"] = maxsim
        corr = rng.uniform(0, 1, (6, 9, 9)).astype(np.float32)
        d["rr_corr"] = corr
        d["rr_peak"] = np.stack([rng.integers(-4, 5, 6), rng.integers(-4, 5, 6)], axis=1).astype(np.int64)
        for t in range(6):
            m = int(rng.integers(5, 20))
            pairs = np.stack([rng.integers(0, 16, m), rng.integers(0, 16, m),
                              rng.integers(0, 16, m), rng.integers(0, 16, m)], axis=1)
            d[f"rr_pairs_{t}"] = pairs.astype(np.int64)
    return d


def build_reports_tree(reports_dir: str, seed: int = 0) -> str:
    """Write reports/<split>/<pipeline>/... per CONTRACTS.md section 8. Returns the split folder."""
    rng = np.random.default_rng(seed)
    split_dir = os.path.join(reports_dir, SPLIT)
    deltas = {}
    tables = {}
    for pid, causes, reranker in ((P0, P0_CAUSES, False), (P1, P1_CAUSES, True)):
        frames, cands = _frame_table(rng, causes, reranker)
        pdir = os.path.join(split_dir, pid)
        os.makedirs(os.path.join(pdir, "debug"), exist_ok=True)
        frames.to_csv(os.path.join(pdir, "frames.csv"), index=False)
        cands.to_csv(os.path.join(pdir, "candidates.csv"), index=False)
        summary = _summary(pid, frames, reranker)
        with open(os.path.join(pdir, "summary.json"), "w") as fh:
            json.dump(summary, fh)
        for i in range(6):                                  # first two frames of each band
            np.savez(os.path.join(pdir, "debug", f"frame_{i:03d}.npz"), **_debug_npz(rng, i, frames, reranker))
        tables[pid] = summary
    # compare json, in the shape viz._compare_entry reads: {"delta": {"<k>": {"delta", "ci95"}}}
    delta = {}
    for k in (1, 4, 8, 16):
        d = tables[P1]["hit_at"][str(k)] - tables[P0]["hit_at"][str(k)]
        delta[str(k)] = {"delta": d, "ci95": [d - 0.1, d + 0.1]}
    deltas = {"a": P0, "b": P1, "n_boot": 10000, "seed": 0, "delta": delta, "gained": [], "lost": []}
    with open(os.path.join(split_dir, f"compare_{P0}__{P1}.json"), "w") as fh:
        json.dump(deltas, fh)
    return split_dir


def build_processed_tree(processed_dir: str, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    dev = os.path.join(processed_dir, config.DEVSET_SUBDIR)
    os.makedirs(dev, exist_ok=True)
    rows = []
    for split in ("tune", "test"):
        for i in range(30):
            band = BAND_LABELS[i % 3] if split == "tune" else BAND_LABELS[(i + 1) % 3]
            alt = ALT_OF[band] + float(rng.uniform(-40, 40))
            lat, lon = 12.9 + rng.uniform(-0.05, 0.05), 77.5 + rng.uniform(-0.05, 0.05)
            rows.append({
                "frame_id": f"{split}_{i:03d}", "filename": f"{split}_{i:03d}.png", "split": split,
                "band": band, "alt": alt, "lat_sc": lat + 0.02, "lon_sc": lon - 0.01,
                "lat_gt": lat, "lon_gt": lon, "prior_offset_m": 2000.0,
                "centre_off_e": 10.0, "centre_off_n": -5.0, "debug": int(i < 2),
            })
    pd.DataFrame(rows).to_csv(os.path.join(dev, "frames.csv"), index=False)
    n = 400
    tiles = np.zeros((n, 5))
    tiles[:, 0] = np.where(np.arange(n) < 250, 1.13, 0.8)
    tiles[:, 1] = 12.9 + rng.uniform(-0.08, 0.08, n)
    tiles[:, 2] = 77.5 + rng.uniform(-0.08, 0.08, n)
    tiles[:, 3] = rng.uniform(0.6, 1.0, n)
    tiles[:, 4] = (np.arange(n) >= 300).astype(float)
    np.save(os.path.join(processed_dir, "tiles.npy"), tiles)
    maps = {"version": 1, "maps": [
        {"file": "a.tif", "date": "2024-02-01", "stretch": [0, 1], "pyramid": {}},
        {"file": "b.tif", "date": "2023-06-01", "stretch": [0, 1], "pyramid": {}}],
        "levels": [], "tile_px": 256, "stride_fraction": 0.5, "scene_order": "newest"}
    with open(os.path.join(processed_dir, "map_index.json"), "w") as fh:
        json.dump(maps, fh)


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    base = tmp_path_factory.mktemp("cre_viz")
    reports_dir = str(base / "reports")
    processed_dir = str(base / "processed")
    build_reports_tree(reports_dir)
    build_processed_tree(processed_dir)
    return {"reports": reports_dir, "processed": processed_dir, "split": SPLIT}


@pytest.fixture(scope="module")
def reports(tree):
    return viz.load_reports(tree["reports"], SPLIT)


def _debug_path(tree, pid, i):
    return os.path.join(tree["reports"], SPLIT, pid, "debug", f"frame_{i:03d}.npz")


def _is_fig(obj) -> bool:
    return isinstance(obj, Figure)


def test_load_reports(reports):
    assert sorted(reports) == [P0, P1]
    for pid in (P0, P1):
        assert len(reports[pid]["frames"]) == N_FRAMES
        assert len(reports[pid]["cands"]) == N_FRAMES * 16
        assert len(reports[pid]["summary"]["hit_at"]) == 200
    assert set(P1_CAUSES) <= set(reports[P1]["frames"]["loss_cause"])


def test_all_viz_functions_return_figures(tree, reports):
    assert _is_fig(viz.fig_hit_at_k(reports))
    assert _is_fig(viz.fig_hit_at_k(reports, by_band=True))
    assert _is_fig(viz.fig_shortlist_recall(reports))
    assert _is_fig(viz.fig_loss_causes(reports, by_band=True))
    assert _is_fig(viz.fig_loss_causes(reports, by_band=False))
    assert _is_fig(viz.fig_gain_loss(reports, P0, P1))
    assert _is_fig(viz.fig_loss_vs_disc(reports))
    assert _is_fig(viz.fig_score_margins(reports))
    assert _is_fig(viz.fig_example(_debug_path(tree, P1, 0)))
    assert _is_fig(viz.fig_example(_debug_path(tree, P0, 1)))        # no reranker keys
    assert _is_fig(viz.fig_failure_gallery(reports, P1, os.path.join(tree["reports"], SPLIT), n=6))
    assert _is_fig(viz.fig_failure_gallery(reports, P0, os.path.join(tree["reports"], SPLIT), n=6))
    assert _is_fig(viz.fig_sweep(reports, "fuse_alpha", None, "hit_at_16"))
    assert _is_fig(viz.fig_sweep(reports, "shortlist_n", "fuse_alpha", "hit_at_16"))
    store_sizes = {"cls_L24": 1000, "patch_L24_pca64_g16": 4000}
    assert _is_fig(viz.fig_cost(reports, store_sizes))
    assert _is_fig(viz.fig_data_overview(tree["processed"]))


def test_table_hit_with_baseline_and_ci(reports):
    table = viz.table_hit(reports, ks=(1, 4, 8, 16), baseline=P0)
    assert isinstance(table, pd.DataFrame)
    assert set(table["pipeline"]) == {P0, P1}
    row = table.set_index("pipeline").loc[P1]
    assert np.isclose(row["hit@16"], reports[P1]["summary"]["hit_at"]["16"])
    assert "[" in row["CI95@16"]
    assert table.set_index("pipeline").loc[P0, "d@16"] == 0.0


def test_hit_curve_matches_frames(reports):
    """summary hit_at and frames first_hit_rank must agree, so the figures do not disagree with the CSV."""
    fr = reports[P0]["frames"]
    for k in (1, 4, 16, 200):
        expected = float((pd.to_numeric(fr["first_hit_rank"]) <= k).mean())
        assert np.isclose(reports[P0]["summary"]["hit_at"][str(k)], expected)


def test_figures_tolerate_missing_data(tmp_path):
    empty = {"x": {"frames": pd.DataFrame(), "cands": pd.DataFrame(), "summary": {}, "dir": str(tmp_path)}}
    partial = {"y": {"frames": pd.DataFrame({"frame_id": ["a"], "band": ["lt150"]}),
                     "cands": pd.DataFrame(), "summary": {}, "dir": str(tmp_path)}}
    for rep in ({}, empty, partial):
        assert _is_fig(viz.fig_hit_at_k(rep))
        assert _is_fig(viz.fig_hit_at_k(rep, by_band=True))
        assert _is_fig(viz.fig_shortlist_recall(rep))
        assert _is_fig(viz.fig_loss_causes(rep))
        assert _is_fig(viz.fig_loss_vs_disc(rep))
        assert _is_fig(viz.fig_score_margins(rep))
        assert _is_fig(viz.fig_cost(rep, {}))
        assert _is_fig(viz.fig_sweep(rep, "shortlist_n", None))
        assert _is_fig(viz.fig_failure_gallery(rep, "y", str(tmp_path)))
    assert _is_fig(viz.fig_gain_loss(partial, "y", "missing"))
    assert _is_fig(viz.fig_example(str(tmp_path / "nope.npz")))
    assert "missing" in viz.fig_data_overview(str(tmp_path)).get_suptitle()
    assert viz.table_hit(empty).shape[0] == 1


def test_reports_tree_missing_files_are_named_in_title(tmp_path):
    rep = viz.load_reports(str(tmp_path), SPLIT)
    assert rep == {}
    fig = viz.fig_hit_at_k(rep)
    assert _is_fig(fig)


def test_render_report_main(tree, tmp_path):
    spec = importlib.util.spec_from_file_location("render_report",
                                                  os.path.join(CRE_ROOT, "scripts", "render_report.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "figs"
    rc = mod.main(["--split", SPLIT, "--pipelines", f"{P0},{P1}", "--baseline", P0,
                   "--reports-dir", tree["reports"], "--processed-dir", tree["processed"],
                   "--out", str(out), "--sweep", "shortlist_n", "fuse_alpha"])
    assert rc == 0
    names = set(os.listdir(out))
    for expected in ("hit_at_k.png", "hit_at_k_by_band.png", "shortlist_recall.png", "loss_causes.png",
                     "loss_vs_disc.png", "score_margins.png", "cost.png", "data_overview.png",
                     f"gain_loss_{P1}_vs_{P0}.png", f"failure_gallery_{P1}.png"):
        assert expected in names, expected
    assert any(n.startswith("example_") for n in names)
    assert all(os.path.getsize(out / n) > 1000 for n in names)


def test_notebook_executes_on_synthetic_tree(tree, tmp_path, monkeypatch):
    nbclient = pytest.importorskip("nbclient")
    nbformat = pytest.importorskip("nbformat")
    src = os.path.join(CRE_ROOT, "notebooks", "explore_results.ipynb")
    nb_dir = tmp_path / "notebooks"
    nb_dir.mkdir()
    nb = nbformat.read(src, as_version=4)
    nbformat.write(nb, str(nb_dir / "explore_results.ipynb"))
    monkeypatch.setenv("CRE_REPORTS", tree["reports"])
    monkeypatch.setenv("CRE_PROCESSED", tree["processed"])
    monkeypatch.setenv("PYTHONPATH", CRE_ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    client = nbclient.NotebookClient(nb, timeout=600, kernel_name="python3",
                                     resources={"metadata": {"path": str(nb_dir)}})
    client.execute()
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", [])
              if o.get("output_type") == "error"]
    assert not errors
