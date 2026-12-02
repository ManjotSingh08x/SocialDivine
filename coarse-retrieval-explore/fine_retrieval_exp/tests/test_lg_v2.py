"""Unit tests for Core LightGlue v2 engine changes:
- zero-pad vs replicate-pad in descloss.pad_batch & feats.FeatNet.extract_batch
- edge-preserving GPU thermal augmentation jitter_query_v2 & gpu_query(v2=True)
- train.py CLI flags, save_cfg legacy compatibility, and spawn_milestone_eval --subpixel forwarding
- exp.py widened A.THRESHOLDS, M_disk_lg_v2 / M_disk_p67_v2 subpixel arms, and docs parity
- milestone_eval.py _local_cache_ctx, _write_json_safe, safe_thr (wrong <= 0.005), and full per-frame CSV
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from fre import paths  # noqa: E402

paths.setup()
torch = pytest.importorskip("torch")


def test_pad_batch_zero_vs_replicate():
    from fre import descloss, feats

    a = torch.full((3, 20, 30), 0.75, dtype=torch.float32)
    b = torch.linspace(0.2, 0.9, 3 * 40 * 50, dtype=torch.float32).reshape(3, 40, 50)

    # Default mode must match explicit "replicate"
    xb_def, sz_def = descloss.pad_batch([a, b], multiple=32)
    xb_rep, sz_rep = descloss.pad_batch([a, b], multiple=32, pad_mode="replicate")
    xb_zero, sz_zero = descloss.pad_batch([a, b], multiple=32, pad_mode="constant")

    assert sz_def == sz_rep == sz_zero == [(20, 30), (40, 50)]
    assert xb_def.shape == xb_rep.shape == xb_zero.shape == (2, 3, 64, 64)
    assert torch.equal(xb_def, xb_rep)

    # Original unpadded regions match identically in both modes
    assert torch.equal(xb_rep[0, :, :20, :30], a)
    assert torch.equal(xb_zero[0, :, :20, :30], a)
    assert torch.equal(xb_rep[1, :, :40, :50], b)
    assert torch.equal(xb_zero[1, :, :40, :50], b)

    # Replicate repeats border pixels; constant fills with exact zeros
    assert torch.all(xb_rep[0, :, 20:, :] == 0.75)
    assert torch.all(xb_rep[0, :, :, 30:] == 0.75)
    assert torch.all(xb_zero[0, :, 20:, :] == 0.0)
    assert torch.all(xb_zero[0, :, :, 30:] == 0.0)
    assert torch.all(xb_zero[1, :, 40:, :] == 0.0)
    assert torch.all(xb_zero[1, :, :, 50:] == 0.0)
    assert torch.allclose(xb_rep[1, :, 40:, :50], b[:, 39:40, :].expand(-1, 24, -1))
    assert torch.allclose(xb_rep[1, :, :40, 50:], b[:, :, 49:50].expand(-1, -1, 14))

    # FeatNet.extract_batch exposes pad_mode="replicate"
    sig = inspect.signature(feats.FeatNet.extract_batch)
    assert "pad_mode" in sig.parameters
    assert sig.parameters["pad_mode"].default == "replicate"


def test_jitter_query_v2_range_and_mask():
    import train

    H, W = 64, 80
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, H),
        torch.linspace(0.0, 1.0, W),
        indexing="ij",
    )
    img_t = (0.5 * xx + 0.5 * yy).clamp(0.0, 1.0)
    mask_t = torch.ones((H, W), dtype=torch.bool)
    mask_t[:8, :] = False
    mask_t[:, -10:] = False

    # Put NaN inside invalid region to verify blur / quantile never leak NaN into valid pixels
    noisy_in = img_t.clone()
    noisy_in[~mask_t] = float("nan")

    outputs = []
    for seed in range(20):
        g = torch.Generator().manual_seed(seed)
        y = train.jitter_query_v2(noisy_in, mask_t, g)
        assert y.shape == (H, W)
        assert y.dtype == torch.float32
        assert torch.isfinite(y).all()
        assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0
        outputs.append(y)

    # Different seeds produce genuinely different augmentations
    diffs = [float((outputs[i] - outputs[0]).abs().mean()) for i in range(1, len(outputs))]
    assert max(diffs) > 0.05

    # Edge cases: constant image (hi - lo < 1e-5) and all-False mask stay finite in [0, 1]
    const = torch.full((H, W), 0.42, dtype=torch.float32)
    y_const = train.jitter_query_v2(const, mask_t, torch.Generator().manual_seed(0))
    assert torch.isfinite(y_const).all() and float(y_const.min()) >= 0.0 and float(y_const.max()) <= 1.0

    y_empty = train.jitter_query_v2(img_t, torch.zeros((H, W), dtype=torch.bool), torch.Generator().manual_seed(1))
    assert torch.isfinite(y_empty).all() and float(y_empty.min()) >= 0.0 and float(y_empty.max()) <= 1.0

    # gpu_query(v2=True) fills invalid pixels with exact mean of valid pixels after jitter_query_v2
    img_np = noisy_in.numpy()
    mask_np = mask_t.numpy()
    q_v2 = train.gpu_query(img_np, mask_np, torch.Generator().manual_seed(5), torch.device("cpu"), v2=True)
    assert q_v2.shape == (H, W) and torch.isfinite(q_v2).all()
    assert float(q_v2.min()) >= 0.0 and float(q_v2.max()) <= 1.0
    valid_mean = q_v2[mask_t].mean()
    assert torch.allclose(q_v2[~mask_t], valid_mean.expand_as(q_v2[~mask_t]), atol=1e-6)

    q_v1 = train.gpu_query(img_np, mask_np, torch.Generator().manual_seed(5), torch.device("cpu"), v2=False)
    assert q_v1.shape == (H, W) and torch.isfinite(q_v1).all()
    assert torch.allclose(q_v1[~mask_t], q_v1[mask_t].mean().expand_as(q_v1[~mask_t]), atol=1e-6)


def test_save_cfg_v2_legacy_compat(tmp_path, monkeypatch):
    import train

    run_dir = tmp_path / "legacy_run"
    run_dir.mkdir()
    legacy_cfg = {
        "cmd": "lg",
        "feature": "disk",
        "extractor": "official",
        "lr": 5e-5,
        "seed": 0,
        "max_kp_train": 1024,
    }
    (run_dir / "config.json").write_text(json.dumps(legacy_cfg))

    # Resuming with all new v2 flags at False must succeed against legacy config.json
    a_default = argparse.Namespace(
        **legacy_cfg,
        subpixel=False,
        zero_pad=False,
        thermal_aug_v2=False,
        crop_shift_frac=0.125,
        wide_meta_err=False,
        p_neg=0.0,
    )
    train.save_cfg(str(run_dir), a_default)
    saved = json.loads((run_dir / "config.json").read_text())
    assert saved["subpixel"] is False
    assert saved["zero_pad"] is False
    assert saved["thermal_aug_v2"] is False

    # Turning any v2 flag ON against the legacy config must raise SystemExit
    for flag in ("subpixel", "zero_pad", "thermal_aug_v2"):
        (run_dir / "config.json").write_text(json.dumps(legacy_cfg))
        a_changed = argparse.Namespace(**vars(a_default))
        setattr(a_changed, flag, True)
        with pytest.raises(SystemExit):
            train.save_cfg(str(run_dir), a_changed)

    # Verify spawn_milestone_eval appends --subpixel iff kind == "lg" and subpixel=True
    spawned = []

    def fake_popen(cmd, **kw):
        spawned.append(list(cmd))
        return None

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    ck = str(run_dir / "ckpt_p33.pt")
    ns_sub = argparse.Namespace(no_milestone_eval=False, extractor="official", subpixel=True)
    ns_nosub = argparse.Namespace(no_milestone_eval=False, extractor="official", subpixel=False)

    train.spawn_milestone_eval(ns_sub, "lg", ck, 33, lambda **kw: None)
    train.spawn_milestone_eval(ns_nosub, "lg", ck, 67, lambda **kw: None)
    train.spawn_milestone_eval(ns_sub, "desc", ck, 33, lambda **kw: None)

    assert "--subpixel" in spawned[0]
    assert "--subpixel" not in spawned[1]
    assert "--subpixel" not in spawned[2]


def test_exp_v2_arms_and_widened_thresholds(monkeypatch):
    import exp

    try:
        monkeypatch.delenv("FRE_LG_CKPT", raising=False)
        exp.register()

        assert exp.A.THRESHOLDS == (8, 12, 15, 20, 25, 30, 40, 60, 80, 100, 120, 150, 180, 220, 260)
        assert set(exp.A.ARM_DOCS) == set(exp.A.ARMS)
        for arm, doc in exp.A.ARM_DOCS.items():
            assert isinstance(doc, tuple) and len(doc) == 5, (arm, doc)
            assert all(isinstance(s, str) and len(s.strip()) > 0 for s in doc), (arm, doc)

        assert exp.SPEC["M_disk_lg_v2"] == (
            "disk",
            os.path.join(exp.RUNS, "lg_disk_official_v2", "best.pt"),
            "disk",
        )
        assert exp.SPEC["M_disk_p67_v2"] == (
            os.path.join(exp.RUNS, "desc_disk_adapter", "ckpt_p67.pt"),
            os.path.join(exp.RUNS, "lg_disk_p67_v2", "best.pt"),
            "disk",
        )

        # Both v2 arms must enable subpixel=True across all settings without mutating exp.SETTINGS
        for arm in ("M_disk_lg_v2", "M_disk_p67_v2"):
            assert arm in exp.A.ARMS and arm in exp.A.ARM_DOCS
            _, sets, desc = exp.A.ARMS[arm]
            assert len(sets) == len(exp.SETTINGS)
            assert all(st["kw"].get("subpixel") is True for st in sets)
            assert "subpixel=True" in desc

        for st in exp.SETTINGS:
            assert "subpixel" not in st["kw"]
        assert all("subpixel" not in st["kw"] for st in exp.A.ARMS["F_disk"][1])
        assert all("subpixel" not in st["kw"] for st in exp.A.ARMS["M_disk_p67"][1])

        # FRE_LG_CKPT override propagates to v2 arms
        monkeypatch.setenv("FRE_LG_CKPT", "ckpt_p67.pt")
        exp.register()
        assert exp.SPEC["M_disk_p67_v2"][1] == os.path.join(exp.RUNS, "lg_disk_p67_v2", "ckpt_p67.pt")
        assert exp.SPEC["M_disk_lg_v2"][1] == os.path.join(exp.RUNS, "lg_disk_official_v2", "ckpt_p67.pt")
    finally:
        monkeypatch.delenv("FRE_LG_CKPT", raising=False)
        exp.register()


def _make_synth_tune_frame(fid, band, alt, cands, t_query_ms=11.5, lat0=26.9, lon0=71.9, tile_m=200.0, cam_fx=320.0):
    """Build synthetic (ctx, L, results, rows, geo, t_query_ms) matching ablate.write_npz & margin_sweep.score_frame."""
    import margin_sweep as MS

    sigma = MS.SC.reference_sigma(alt, cam_fx)
    n = len(cands)
    m_per_deg_lat = 111_132.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(lat0))

    pos = np.array([[i * 100.0, 0.0] for i in range(n)], dtype=np.float64)
    hit = np.array([bool(c.get("hit", False)) for c in cands], dtype=bool)

    ctx = {"frame_id": fid}
    L = {
        "frame_id": fid,
        "band": band,
        "alt": float(alt),
        "cam_fx": float(cam_fx),
        "lat_gt": float(lat0),
        "lon_gt": float(lon0),
        "tile_m": float(tile_m),
        "pos": pos,
        "hit": hit,
        "idx": {
            "H_heldout": np.arange(n, dtype=np.int64),
            "I_heldout": np.arange(n, dtype=np.int64),
        },
    }

    results = []
    for c in cands:
        dx_m = c["offset_sigma"] * sigma
        est_lat = lat0
        est_lon = lon0 + dx_m / m_per_deg_lon
        inl = int(c["inliers"])
        fail = int(c.get("fail", 0))
        results.append({
            "n_matches": max(inl * 2, 10),
            "inliers": inl,
            "accepted": (fail == 0 and inl >= 30),
            "fail": fail,
            "scale": 1.0,
            "rot_deg": 0.0,
            "est_lat": est_lat,
            "est_lon": est_lon,
            "conf": float(inl),
            "t_render_ms": 2.0,
            "t_feat_ms": 5.0,
            "t_match_ms": 4.0,
            "t_ransac_ms": 1.5,
            "t_total_ms": float(c.get("t_total_ms", 12.5)),
            "n_kp0": 1024,
            "n_kp1": 1024,
            "n_raw": max(inl * 3, 20),
            "lg_layers": 5,
        })
    rows = np.arange(n, dtype=np.int32)
    geo = {"g_m": 1.25, "wc": 512, "hc": 512, "rw": 320, "rh": 256}
    return ctx, L, results, rows, geo, float(t_query_ms)


def test_milestone_eval_local_cache_safe_thr_and_frames_csv(tmp_path, monkeypatch):
    import milestone_eval as ME

    orig_a_out = ME.A.OUT
    orig_outdir = ME.OUTDIR

    # 1. _local_cache_ctx: env var redirect + restore on normal exit and exception
    local_cache = str(tmp_path / "local_cache")
    fake_drive_out = str(tmp_path / "results")
    fake_ms_out = str(tmp_path / "results" / "milestones")
    monkeypatch.setattr(ME.A, "OUT", fake_drive_out)
    monkeypatch.setattr(ME, "OUTDIR", fake_ms_out)

    monkeypatch.setenv("FRE_LOCAL_CACHE", local_cache)
    with ME._local_cache_ctx() as active:
        assert active == local_cache
        assert ME.A.OUT == local_cache
        assert ME.OUTDIR == fake_ms_out
    assert ME.A.OUT == fake_drive_out

    with pytest.raises(RuntimeError):
        with ME._local_cache_ctx():
            assert ME.A.OUT == local_cache
            raise RuntimeError("boom")
    assert ME.A.OUT == fake_drive_out

    # Without FRE_LOCAL_CACHE, /content/drive realpath triggers redirect
    monkeypatch.delenv("FRE_LOCAL_CACHE", raising=False)
    real_realpath = os.path.realpath
    monkeypatch.setattr(os.path, "realpath", lambda p: "/content/drive/MyDrive/fre/results" if p == fake_drive_out else real_realpath(p))
    with ME._local_cache_ctx() as active:
        assert active == "/tmp/fre_ms_cache"
        assert ME.A.OUT == "/tmp/fre_ms_cache"
    assert ME.A.OUT == fake_drive_out
    monkeypatch.setattr(os.path, "realpath", real_realpath)

    # 2. _write_json_safe: direct-write fallback when os.replace raises FileNotFoundError
    jp = str(tmp_path / "out" / "fallback.json")
    real_replace = os.replace
    monkeypatch.setattr(os, "replace", lambda src, dst: (_ for _ in ()).throw(FileNotFoundError("fuse race")))
    ME._write_json_safe(jp, {"ok": True, "n": 42})
    monkeypatch.setattr(os, "replace", real_replace)
    assert json.loads(open(jp).read()) == {"ok": True, "n": 42}

    # 3. register(..., subpixel=True) sets subpixel without mutating exp.SETTINGS
    arm = "MS_test_v2_p33"
    ME.register(arm, "disk", "official", subpixel=True)
    assert all(st["kw"].get("subpixel") is True for st in ME.A.ARMS[arm][1])
    assert all("subpixel" not in st["kw"] for st in ME.exp.SETTINGS)

    # 4. protocol(arm): 20 synthetic frames with unique thr30 (7.0), best_thr=40 (8.0), safe_thr=60 (6.0)
    #    - 12 frames: truth hit with 65 inliers (err 0.2 sigma -> +10 pts)
    #    -  6 frames: truth hit with 50 inliers (err 0.2 sigma -> +10 pts)
    #    -  1 frame:  wrong cand with 45 inliers (err 12 sigma -> -20 pts), truth hit fails B_INSIDE only
    #    -  1 frame:  wrong cand with 32 inliers (err 12 sigma -> -20 pts)
    bands = ["150-300", "300-500", "500-800", "800-1200", "ge1200"]
    alts = [200.0, 400.0, 600.0, 1000.0, 1500.0]
    synth = []
    for i in range(20):
        fid = f"f{i:03d}"
        band, alt = bands[i % 5], alts[i % 5]
        if i < 12:
            cands = [{"inliers": 65, "offset_sigma": 0.2, "hit": True, "fail": 0, "t_total_ms": 12.0},
                     {"inliers": 5, "offset_sigma": 20.0, "hit": False, "fail": ME.A.FM.B_INLIERS, "t_total_ms": 10.0}]
        elif i < 18:
            cands = [{"inliers": 50, "offset_sigma": 0.2, "hit": True, "fail": 0, "t_total_ms": 14.0},
                     {"inliers": 5, "offset_sigma": 20.0, "hit": False, "fail": ME.A.FM.B_INLIERS, "t_total_ms": 10.0}]
        elif i == 18:
            cands = [{"inliers": 45, "offset_sigma": 12.0, "hit": False, "fail": 0, "t_total_ms": 15.0},
                     {"inliers": 80, "offset_sigma": 0.1, "hit": True, "fail": ME.MS.B_INSIDE, "t_total_ms": 11.0}]
        else:
            cands = [{"inliers": 32, "offset_sigma": 12.0, "hit": False, "fail": 0, "t_total_ms": 13.0},
                     {"inliers": 4, "offset_sigma": 15.0, "hit": False, "fail": ME.A.FM.B_INLIERS, "t_total_ms": 9.0}]
        synth.append(_make_synth_tune_frame(fid, band, alt, cands, t_query_ms=11.0 + i * 0.1))

    fr_list = [(ctx, L) for ctx, L, *_ in synth]
    monkeypatch.setenv("FRE_LOCAL_CACHE", local_cache)
    monkeypatch.setattr(ME.MS, "frames", lambda split, limit=None, frame_ids=None: fr_list)

    # Write synthetic gate_{arm}.csv into OUTDIR
    os.makedirs(fake_ms_out, exist_ok=True)
    gate_rows = [
        {"arm": arm, "setting": 0, "frame_id": ctx["frame_id"], "group": ME.MS.GROUPS[L["band"]],
         "rep6": 0.45, "nnprec6": 0.31, "n_match": 180, "match_gt12": 95, "n_inl": 60, "inl_gt12": 58}
        for ctx, L in fr_list
    ]
    pd.DataFrame(gate_rows).to_csv(os.path.join(fake_ms_out, f"gate_{arm}.csv"), index=False)

    # Fake A.run writes .npz caches directly into the redirected A.OUT (local_cache!)
    run_seen_a_out = []

    def fake_run(split, arm_names, margin_names, settings=None, log=print, **kw):
        run_seen_a_out.append(ME.A.OUT)
        for ctx, L, results, rows, geo, tq in synth:
            p = ME.A.cache_file(split, arm_names[0], margin_names[0], 0, ctx["frame_id"])
            ME.A.write_npz(p, results, rows, geo, tq, {"arm": arm_names[0]}, {})

    monkeypatch.setattr(ME.A, "run", fake_run)

    res = ME.protocol(arm)

    # Local cache was used during run and restored afterwards
    assert run_seen_a_out == [local_cache]
    assert ME.A.OUT == fake_drive_out

    # Verify protocol summary stats
    assert res["frames"] == 20
    assert res["points_thr30"] == 7.0
    assert res["best_thr"] == 40
    assert res["points_best_thr"] == 8.0
    assert res["safe_thr"] == 60
    assert res["points_safe_thr"] == 6.0
    assert "t30" in res and "t40" in res and "t60" in res
    assert res["t30"]["wrong"] == 0.1
    assert res["t40"]["wrong"] == 0.05
    assert res["t60"]["wrong"] == 0.0
    assert res["ms_per_cand_mean"] is not None and res["ms_per_cand_mean"] > 0
    assert res["gpu_mem_peak_mb"] >= 0.0
    assert res["rss_mb"] > 0.0

    # Verify full per-query diagnostic CSV written to OUTDIR (NOT local_cache!)
    csv_path = os.path.join(fake_ms_out, f"frames_{arm}.csv")
    assert os.path.exists(csv_path)
    assert not os.path.exists(os.path.join(local_cache, f"frames_{arm}.csv"))

    fdf = pd.read_csv(csv_path)
    assert len(fdf) == 40  # 20 frames x 2 coarse lists (H_heldout, I_heldout)

    required_base = [
        "frame_id", "group", "coarse", "alt_m", "g_m", "query_w", "query_h", "crop_w", "crop_h", "sigma_m",
        "t_query_ms", "t_ms_per_cand", "t_total_frame_ms", "n_cands_matched", "gpu_mem_peak_mb", "rss_mb",
        "rep6", "nnprec6", "n_match", "match_gt12", "n_inl", "inl_gt12",
    ]
    required_outcomes = [
        f"{c}_{suf}"
        for suf in ("t30", "best", "safe")
        for c in ("answered", "points", "err_m", "err_sigma", "wrong_gt8",
                  "chosen_rank", "chosen_hit", "chosen_inliers", "truth_fail_only_inside")
    ]
    for col in required_base + required_outcomes:
        assert col in fdf.columns, f"missing column {col}"

    # Spot-check frame f000 (65 inliers truth hit), f018 (45 inliers wrong + B_INSIDE truth), f019 (32 inliers wrong)
    r0 = fdf[(fdf["frame_id"] == "f000") & (fdf["coarse"] == "H_heldout")].iloc[0]
    assert r0["n_cands_matched"] == 2
    assert math.isclose(r0["t_query_ms"], 11.0, rel_tol=1e-5)
    assert math.isclose(r0["t_total_frame_ms"], 11.0 + 12.0 + 10.0, rel_tol=1e-5)
    assert math.isclose(r0["nnprec6"], 0.31, rel_tol=1e-5)
    assert int(r0["inl_gt12"]) == 58
    assert bool(r0["answered_t30"]) and bool(r0["answered_best"]) and bool(r0["answered_safe"])
    assert int(r0["chosen_inliers_t30"]) == 65
    assert int(r0["chosen_inliers_best"]) == 65
    assert int(r0["chosen_inliers_safe"]) == 65
    assert not bool(r0["wrong_gt8_safe"])

    r18 = fdf[(fdf["frame_id"] == "f018") & (fdf["coarse"] == "H_heldout")].iloc[0]
    assert bool(r18["wrong_gt8_t30"]) and bool(r18["wrong_gt8_best"]) and not bool(r18["wrong_gt8_safe"])
    assert int(r18["chosen_inliers_best"]) == 45
    assert int(r18["chosen_inliers_safe"]) == -1
    assert bool(r18["truth_fail_only_inside_t30"])

    r19 = fdf[(fdf["frame_id"] == "f019") & (fdf["coarse"] == "H_heldout")].iloc[0]
    assert bool(r19["wrong_gt8_t30"]) and not bool(r19["wrong_gt8_best"]) and not bool(r19["wrong_gt8_safe"])
    assert int(r19["chosen_inliers_t30"]) == 32
    assert int(r19["chosen_inliers_best"]) == -1

    # 5. safe_thr = None when NO threshold satisfies wrong <= 0.005
    arm_unsafe = "MS_test_unsafe_p33"
    ME.register(arm_unsafe, "disk", "official")
    unsafe_synth = [
        _make_synth_tune_frame(
            "u000", "500-800", 600.0,
            [{"inliers": 300, "offset_sigma": 12.0, "hit": False, "fail": 0, "t_total_ms": 10.0}],
        )
    ]
    monkeypatch.setattr(ME.MS, "frames", lambda split, limit=None, frame_ids=None: [(unsafe_synth[0][0], unsafe_synth[0][1])])

    def fake_run_unsafe(split, arm_names, margin_names, settings=None, log=print, **kw):
        ctx, L, results, rows, geo, tq = unsafe_synth[0]
        p = ME.A.cache_file(split, arm_names[0], margin_names[0], 0, ctx["frame_id"])
        ME.A.write_npz(p, results, rows, geo, tq, {"arm": arm_names[0]}, {})

    monkeypatch.setattr(ME.A, "run", fake_run_unsafe)
    res_u = ME.protocol(arm_unsafe)
    assert res_u["safe_thr"] is None and res_u["points_safe_thr"] is None
    fdf_u = pd.read_csv(os.path.join(fake_ms_out, f"frames_{arm_unsafe}.csv"))
    assert "points_safe" in fdf_u.columns and fdf_u["points_safe"].isna().all()

    # Restore globals cleanly
    ME.A.OUT = orig_a_out
    ME.OUTDIR = orig_outdir
    ME.A.ARMS.pop(arm, None)
    ME.A.ARM_DOCS.pop(arm, None)
    ME.A.ARMS.pop(arm_unsafe, None)
    ME.A.ARM_DOCS.pop(arm_unsafe, None)
