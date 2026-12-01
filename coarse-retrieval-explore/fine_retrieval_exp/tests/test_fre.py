"""Synthetic tests (no competition data needed; a procedural map stands in for the Cartosat pyramid). CPU is enough:
    python -m pytest coarse-retrieval-explore/fine_retrieval_exp/tests -q
DISK / ALIKED / LightGlue weights are downloaded once by the lightglue package (torch hub cache)."""
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from fre import paths  # noqa: E402

paths.setup()
torch = pytest.importorskip("torch")
from fre import camsim, fakemap, lgtrain, sites, thermal  # noqa: E402
import margin_sweep as MS  # noqa: E402


@pytest.fixture(scope="module")
def fm():
    return fakemap.FakeMap()


@pytest.fixture(scope="module")
def site(fm):
    return fakemap.fake_site(fm)


def texture(h, w, seed=0):
    return fakemap.FakeMap(size=512, seed=seed).render(26.9, 71.9, 1.0, w, h)[0]


def warped_corr(d):
    """Correlation between the query and the crop warped into the query frame by the GT homography."""
    h0, w0 = d["img0"].shape
    back = cv2.warpPerspective(d["img1"], d["H_0to1"], (w0, h0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    vb = cv2.warpPerspective(d["mask1"].astype(np.uint8), d["H_0to1"], (w0, h0),
                             flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    m = d["mask0"] & vb
    m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return float(np.corrcoef(back[m], d["img0"][m])[0, 1])


def test_prepare_raw_is_production_prepare(tmp_path, fm, site):
    from cre.vendor import query as Q
    rng = np.random.default_rng(0)
    c = camsim.sample_camera(site["camera"], rng, alt=600.0)
    meta = camsim.metadata_of(c, rng)
    raw = rng.uniform(3000, 9000, (c["h"], c["w"])).astype(np.float32)
    raw = cv2.GaussianBlur(raw, (0, 0), 2).round()
    p = tmp_path / "f.png"
    cv2.imwrite(str(p), raw.astype(np.uint16))
    a = Q.prepare({k: str(v) for k, v in meta.items()}, str(p))
    b = camsim.prepare_raw(meta, raw)
    assert a["info"] == b["info"]
    assert np.array_equal(a["valid"], b["valid"]) and np.allclose(a["image"], b["image"], atol=1e-6)


@pytest.mark.parametrize("alt", [250.0, 800.0, 1700.0])
@pytest.mark.parametrize("err", [False, True])
def test_simulated_pair_has_exact_homography(fm, site, alt, err):
    rng = np.random.default_rng(int(alt))
    c = camsim.sample_camera(site["camera"], rng, alt=alt)
    e = camsim.META_ERR if err else {"alt_frac": 0.0, "yaw_deg": 0.0, "tilt_deg": 0.0}
    d = camsim.simulate(fm, fm.lat0 + 0.02, fm.lon0 - 0.03, c, rng, MS.CONFIGS["m0.20_g0.50"], 1.0, site["camera"],
                        modality="visible", meta_err=e)
    assert d is not None
    r = warped_corr(d)
    assert r > 0.8, r                     # GT H lines the crop up with the query (metadata errors included)


def test_query_gsd_follows_altitude(fm, site):
    gq = []
    for alt in (250.0, 800.0, 1700.0):
        rng = np.random.default_rng(1)
        c = camsim.sample_camera(site["camera"], rng, alt=alt)
        d = camsim.simulate(fm, fm.lat0, fm.lon0, c, rng, MS.CONFIGS["m0.10_g0.50"], 1.0, site["camera"])
        gq.append(d["g_query"])
    assert gq[0] < gq[1] < gq[2] and gq[2] / gq[0] > 5


def test_thermal_changes_statistics():
    rng = np.random.default_rng(2)
    sat = texture(256, 320, 3)
    th = thermal.to_thermal(sat, np.ones_like(sat, bool), rng)
    assert th.shape == sat.shape and 0 <= th.min() and th.max() <= 1 and not np.allclose(th, sat)


def test_gt_assignment_recovers_matches():
    rng = np.random.default_rng(0)
    kp0 = torch.tensor(rng.uniform(20, 300, (200, 2)), dtype=torch.float32)
    H = torch.tensor([[1.1, 0.05, 30], [-0.04, 0.95, 12], [1e-5, 0, 1]], dtype=torch.float32)
    kp1 = torch.cat([lgtrain.warp(H, kp0)[:150], torch.tensor(rng.uniform(600, 700, (40, 2)), dtype=torch.float32)])
    mask = torch.ones(800, 800, dtype=torch.bool)
    m0, m1 = lgtrain.gt_assignment(kp0, kp1, H, mask, mask)
    assert (m0[:150] == torch.arange(150)).all() and (m1[150:] == -1).all()


@pytest.fixture(scope="module")
def sites_dir(tmp_path_factory, site):
    d = tmp_path_factory.mktemp("sites")
    json.dump(site, open(d / "sites.json", "w"))
    return str(d)


def test_dataset_never_renders_a_query_footprint(tmp_path, fm):
    json.dump(fakemap.fake_site(fm, n_excl=120), open(tmp_path / "sites.json", "w"))   # dense exclusion zone
    ds = sites.SimDataset(str(tmp_path), "train", epoch_len=12, seed=3, maps=fm)
    for i in range(len(ds)):
        d = ds[i]
        for lat, lon, r in ((d["nadir_lat"], d["nadir_lon"], d["sensor_radius_m"]),
                            (d["crop_lat"], d["crop_lon"], d["crop_radius_m"])):
            assert not ds.ex.contains_gt(lat, lon, r) and ds.ex.clearance(lat, lon, r) >= 0
            assert sites.disc_class(ds.ex, lat, lon, r) == "train"
    assert sum(ds.rejects.values()) > 0       # the exclusion / cell rules were exercised


def test_altitude_sampler_covers_range_and_oversamples_high(site):
    cam = {**site["camera"], "alt_range": [100.0, 2500.0], "high_range": [1200.0, 2500.0], "p_high": 0.35}
    rng = np.random.default_rng(0)
    alt = np.array([camsim.sample_camera(cam, rng)["alt"] for _ in range(4000)])
    assert alt.min() >= 100 and alt.max() <= 2500
    # log-uniform alone puts ln(2500/1200)/ln(25) = 23 % at >= 1200 m; with 35 % oversampling: 0.35 + 0.65 * 0.23 = 50 %
    assert 0.45 < (alt >= 1200).mean() < 0.55
    assert (alt < 300).mean() > 0.15                      # low flights still covered


def test_upsample_weights(tmp_path, fm, site):
    json.dump(site, open(tmp_path / "sites.json", "w"))
    ds = sites.SimDataset(str(tmp_path), "train", epoch_len=4, seed=0, maps=fm)
    assert ds.upsamples == [1.0, 1.5] and np.allclose(ds.upsample_p, [0.75, 0.25])
    assert ds.margins == list(sites.DEFAULT_MARGINS) and all(m in MS.CONFIGS for m in ds.margins)


def test_bank_round_trip(tmp_path, fm, site):
    from fre import bank
    json.dump(site, open(tmp_path / "sites.json", "w"))
    ds = sites.SimDataset(str(tmp_path), "train", epoch_len=3, seed=5, maps=fm)
    d = ds[0]
    z = {f"0_{k}": v for k, v in bank.encode({**d, "margin_name": "m0.10"}).items()}
    np.savez_compressed(tmp_path / "s.npz", **z)
    with np.load(tmp_path / "s.npz") as zz:
        r = bank.decode(zz, 0)
    q = bank.quantise(d)
    assert np.array_equal(r["img0"], q["img0"]) and np.array_equal(r["img1"], q["img1"])
    assert np.array_equal(r["mask0"], d["mask0"]) and np.array_equal(r["mask1"], d["mask1"])
    assert np.array_equal(r["H_0to1"], d["H_0to1"]) and r["modality"] == d["modality"] and r["alt"] == d["alt"]


def test_schedule_is_in_samples():
    from fre import autotune
    a, b = autotune.Schedule(100_000, 8, 1e-4), autotune.Schedule(100_000, 64, 1e-4)
    assert a.steps == 12_500 and b.steps == 1563
    assert abs(b.lr_peak / a.lr_peak - (64 / 8) ** 0.5) < 1e-9
    assert a.warmup == b.warmup == 4000                   # warmup in samples, not steps
    for seen in (0, 3999, 50_000, 99_999):                # same position -> same fraction of the peak
        assert abs(a.lr(seen) / a.lr_peak - b.lr(seen) / b.lr_peak) < 0.02
    assert b.crossed_val(49_990, 50_010) and not b.crossed_val(10, 20) and b.crossed_val(99_990, 100_000)


def test_micro_batches_respect_budget():
    from fre import descloss
    items = [{"img0": np.zeros((h, h)), "img1": np.zeros((2 * h, 2 * h))} for h in (100, 400, 120, 380, 90)]
    area = lambda d: d["img0"].size + d["img1"].size        # noqa: E731
    g = descloss.micro_batches(items, area, budget=2 * area(items[1]))
    assert sorted(i for x in g for i in x) == list(range(5))
    assert all(len(x) * max(area(items[i]) for i in x) <= 2 * area(items[1]) or len(x) == 1 for x in g)


def test_batched_dense_equals_single_for_equal_sizes():
    from fre import descloss, feats
    net = feats.FeatNet("disk", "adapter", 256).eval()
    xs = [torch.from_numpy(texture(96, 128, s)).float()[None].repeat(3, 1, 1) for s in (1, 2)]
    with torch.no_grad():
        st, _ = descloss.dense_batch(net, xs)
        for i, x in enumerate(xs):
            one = net.dense(descloss.pad_batch([x])[0])
            assert torch.allclose(st[i]["desc"], one["desc"][..., :96, :128], atol=1e-4)
            assert torch.allclose(st[i]["det"], one["det"][..., :96, :128], atol=1e-4)


def test_batched_lightglue_matches_single_pair():
    """Padded + masked batched forward == per-pair forward on each pair's own block (two pairs, different sizes)."""
    lg = lgtrain.make_lg("disk", flash=False).eval()
    g = torch.Generator().manual_seed(0)

    def f(n, w=320, h=256):
        kp = torch.rand(1, n, 2, generator=g) * torch.tensor([w - 1.0, h - 1.0])
        return {"keypoints": kp, "descriptors": torch.nn.functional.normalize(torch.randn(1, n, 128, generator=g), dim=-1),
                "image_size": torch.tensor([[w, h]], dtype=torch.float32)}
    pairs = [(f(40), f(70)), (f(55), f(30))]
    with torch.no_grad():
        sb, _, _, _ = lgtrain.forward_train_batched(lg, [p[0] for p in pairs], [p[1] for p in pairs])
        for i, (f0, f1) in enumerate(pairs):
            ss, _ = lgtrain.forward_train(lg, f0, f1)
            blk = lgtrain._slice_scores(sb[-1], i, f0["keypoints"].shape[1], f1["keypoints"].shape[1])
            assert torch.allclose(blk, ss[-1].float(), atol=1e-3), (blk - ss[-1]).abs().max()


def _rand_lg_batch(g, counts, device="cpu"):
    """Random padded-friendly pair batch: (f0s, f1s, Hs, mask0s, mask1s); f1 keypoints are noisy warps of f0's."""
    sizes = [(320, 256), (288, 224), (256, 256)]
    f0s, f1s, Hs, m0s, m1s = [], [], [], [], []
    for (n0, n1), (w, h) in zip(counts, sizes):
        H = torch.eye(3) + 0.03 * torch.randn(3, 3, generator=g)
        H[2, :2] *= 0.01
        H[2, 2] = 1.0
        kp0 = torch.rand(1, n0, 2, generator=g) * torch.tensor([w - 1.0, h - 1.0])
        k = min(n0, n1)
        kp1 = torch.rand(1, n1, 2, generator=g) * torch.tensor([w - 1.0, h - 1.0])
        kp1[0, :k] = lgtrain.warp(H, kp0[0, :k]) + 1.5 * torch.randn(k, 2, generator=g)   # many near-GT, some ignore / neg

        def f(kp):
            return {"keypoints": kp, "descriptors": torch.nn.functional.normalize(torch.randn(1, kp.shape[1], 128, generator=g), dim=-1),
                    "image_size": torch.tensor([[w, h]], dtype=torch.float32)}
        f0s.append(f(kp0)); f1s.append(f(kp1)); Hs.append(H)
        m0s.append(torch.rand(h, w, generator=g) > 0.05)
        m1s.append(torch.rand(h + 3, w - 5, generator=g) > 0.05)
    return f0s, f1s, Hs, m0s, m1s


def test_gt_assignment_batched_matches_per_pair():
    g = torch.Generator().manual_seed(1)
    f0s, f1s, Hs, m0s, m1s = _rand_lg_batch(g, [(60, 80), (45, 3), (2, 50)])
    M, N = max(f["keypoints"].shape[1] for f in f0s) + 1, max(f["keypoints"].shape[1] for f in f1s) + 1
    v0 = torch.stack([torch.arange(M) < f["keypoints"].shape[1] for f in f0s])
    v1 = torch.stack([torch.arange(N) < f["keypoints"].shape[1] for f in f1s])
    b0, b1 = lgtrain.gt_assignment_batched(lgtrain._pad_feats(f0s, "keypoints", M), lgtrain._pad_feats(f1s, "keypoints", N), v0, v1,
                                           torch.stack(Hs), lgtrain._pad_masks(m0s), lgtrain._pad_masks(m1s))
    for i, (f0, f1) in enumerate(zip(f0s, f1s)):
        g0, g1 = lgtrain.gt_assignment(f0["keypoints"][0], f1["keypoints"][0], Hs[i], m0s[i], m1s[i])
        assert (b0[i, :len(g0)] == g0).all() and (b1[i, :len(g1)] == g1).all()
        assert (g0 >= 0).any() or i == 2


def test_pair_losses_batched_matches_ref():
    torch.manual_seed(0)
    lg = lgtrain.make_lg("disk", flash=False).train()
    g = torch.Generator().manual_seed(2)
    batch = _rand_lg_batch(g, [(60, 80), (45, 40), (9, 50)])
    outs = []
    for fn in (lgtrain.pair_losses_batched_ref, lgtrain.pair_losses_batched):
        lg.zero_grad()
        loss, st = fn(lg, *batch, conf_weight=1.0)
        loss.backward()
        outs.append((loss.detach(), st, torch.cat([p.grad.flatten() for p in lg.parameters() if p.grad is not None])))
    (lr, sr, gr), (ln, sn, gn) = outs
    assert abs(float(lr) - float(ln)) <= 1e-5 * abs(float(lr)), (float(lr), float(ln))
    assert torch.nn.functional.cosine_similarity(gr, gn, dim=0) > 0.9999
    for a, b in zip(sr, sn):
        assert all(a[k] == b[k] for k in ("n_gt", "n_pred", "correct")), (a, b)
        assert all(abs(a[k] - b[k]) <= 1e-5 * max(1.0, abs(a[k])) for k in ("nll", "nll_last", "conf")), (a, b)
    assert sum(s["n_gt"] for s in sn) > 0


def test_with_gates_scale():
    import ablate as A
    Z = {"fail": np.array([0, A.FM.B_SCALE, A.FM.B_SCALE | A.FM.B_ROT, -1]), "inliers": np.array([50, 50, 50, 0]),
         "scale": np.array([1.0, 1.55, 1.55, np.nan]), "accepted": np.array([True, False, False, False])}
    assert list(A.with_gates(Z, 30)["accepted"]) == [True, False, False, False]
    assert list(A.with_gates(Z, 30, (0.6, 1.6))["accepted"]) == [True, True, False, False]   # rotation still fails
    assert list(A.with_gates(Z, 60, (0.6, 1.6))["accepted"]) == [False, False, False, False]


@pytest.mark.parametrize("feature", ["disk", "aliked"])
def test_adapter_starts_as_official(feature):
    from fre import feats
    img = texture(256, 320, 5)
    mask = np.ones_like(img, bool)
    a = feats.FeatNet(feature, "frozen", 512).eval().extract(img, mask)
    ad = feats.FeatNet(feature, "adapter", 512).eval()
    b = ad.extract(img, mask)
    assert a["keypoints"].shape == b["keypoints"].shape
    assert torch.allclose(a["keypoints"], b["keypoints"], atol=1e-3)
    assert (a["descriptors"][0] * b["descriptors"][0]).sum(-1).min() > 0.99
    assert len(ad.trainable_parameters()) > 0


def test_losses_backward(fm, site):
    from fre import descloss, feats
    rng = np.random.default_rng(4)
    c = camsim.sample_camera(site["camera"], rng, alt=500.0)
    d = camsim.simulate(fm, fm.lat0, fm.lon0, c, rng, MS.CONFIGS["m0.20_g0.50"], 1.0, site["camera"])
    net = feats.FeatNet("disk", "adapter", 256).train()
    x = lambda im, m: torch.from_numpy(np.where(m, im, im[m].mean())).float()[None, None].repeat(1, 3, 1, 1)  # noqa
    loss, _ = descloss.pair_loss(net, x(d["img0"], d["mask0"]), x(d["img1"], d["mask1"]),
                                 torch.from_numpy(d["mask0"]), torch.from_numpy(d["mask1"]),
                                 torch.from_numpy(d["H_0to1"]).float())
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in net.ext.parameters())       # detector / backbone untouched
    assert any(p.grad is not None for p in net.trainable_parameters())
    lg = lgtrain.make_lg("disk", flash=False).train()
    f0, f1 = net.extract(d["img0"], d["mask0"]), net.extract(d["img1"], d["mask1"])
    l2, st = lgtrain.pair_loss(lg, f0, f1, torch.from_numpy(d["H_0to1"]).float(), torch.from_numpy(d["mask0"]),
                               torch.from_numpy(d["mask1"]))
    assert torch.isfinite(l2) and st["n_gt"] > 0
    l2.backward()


def test_train_cli_smoke(sites_dir, tmp_path):
    env = {**os.environ, "FRE_FAKE_MAP": "1"}
    common = ["--sites", sites_dir, "--samples", "4", "--batch", "2", "--workers", "0", "--val-every-samples", "4",
              "--val-n", "2", "--log-every", "1", "--max-kp-train", "256", "--device", "cpu", "--epoch-len", "8",
              "--probe-samples", "2", "--no-milestone-eval"]
    out1 = tmp_path / "desc_disk_adapter"
    r = subprocess.run([sys.executable, os.path.join(HERE, "train.py"), "desc", "--feature", "disk", "--mode",
                        "adapter", "--out", str(out1), *common], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    assert (out1 / "best.pt").exists()
    ev = [json.loads(x) for x in open(out1 / "log.jsonl")]
    assert any(e["event"] == "start" and e["schedule"]["samples"] == 4 for e in ev)
    assert any(e["event"] == "probe" for e in ev)
    assert sum(e["event"] == "milestone" for e in ev) == 3 and (out1 / "ckpt_p100.pt").exists()
    out2 = tmp_path / "lg"
    r = subprocess.run([sys.executable, os.path.join(HERE, "train.py"), "lg", "--feature", "disk", "--extractor",
                        str(out1 / "best.pt"), "--out", str(out2), *common], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    assert any(json.loads(x)["event"] == "val" for x in open(out2 / "log.jsonl"))


def test_crop_pair_keeps_exact_homography(fm, site):
    sys.path.insert(0, HERE)
    import train
    rng = np.random.default_rng(3)
    c = camsim.sample_camera(site["camera"], rng, alt=600.0)
    d = camsim.simulate(fm, fm.lat0, fm.lon0, c, rng, MS.CONFIGS["m0.20"], 1.0, site["camera"], modality="visible")
    assert d is not None and warped_corr(d) > 0.8
    for k in range(3):
        e = train.crop_pair(d, 160, np.random.default_rng(k))
        assert max(e["img0"].shape) <= 160 and max(e["img1"].shape) <= 160
        assert warped_corr(e) > 0.75, k          # cropped windows still line up under the re-expressed H


def _write_frame_csv(path, by_variant):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("frame_id,rule,k,variant,points\n")
        for var, pts in by_variant.items():
            for i, p in enumerate(pts):
                f.write(f"f{i},{MS.OBJ_RULE},{MS.OBJ_K},{var},{p}\n")


def test_sweep_bool_serialization_and_legacy_string_guards(tmp_path, monkeypatch):
    import fallback
    import refine
    import sweep

    out_dir, frozen_dir = str(tmp_path / "results"), str(tmp_path / "frozen")
    monkeypatch.setattr(sweep.A, "OUT", out_dir)
    monkeypatch.setattr(sweep.A, "FROZEN", frozen_dir)
    monkeypatch.setattr(sweep, "ABL_DISK_X15", str(tmp_path / "missing_x15.csv"))
    monkeypatch.setattr(sweep.A, "load_frozen", lambda arm, m: ({"variants": {"best": {"setting": 0, "thr": 30}}}, None))
    monkeypatch.setattr(sweep, "guards", lambda *a, **kw: {"points": 5.0, "wrong": 0.0, "nadir_outside": 0.0, "answered": 0.5})
    calls = []
    monkeypatch.setattr(sweep, "pool_strict", lambda cmds, *a, **kw: calls.extend(cmds) or [])
    monkeypatch.setattr(refine, "score", lambda *a, **kw: (None, {
        "delta": np.float64(0.02), "wrong_refined": np.float64(0.0), "wrong_base": np.float64(0.0)}))
    monkeypatch.setattr(fallback, "chain", lambda *a, **kw: (None, {
        "delta": np.float64(-0.05), "wrong_chain": np.float64(0.0)}))

    sweep.save_state("M_disk", margin="m0.30", margin_variant={"setting": 0, "thr": 30})
    sweep.step_extras("M_disk")
    raw = json.load(open(sweep.state_path("M_disk")))
    assert raw["refine"]["use"] is False and raw["fallback"]["use"] is False

    os.makedirs(out_dir, exist_ok=True)
    open(os.path.join(out_dir, "test_M_disk_m0.30.csv"), "w").close()
    _write_frame_csv(os.path.join(out_dir, "test_M_disk_m0.30_frames.csv"),
                     {"best": [5.0, 6.0], "production": [3.0, 4.0], "production_tuned": [4.0, 4.0]})

    def boom(*a, **kw):
        raise AssertionError("refine/fallback should not run when disabled")

    monkeypatch.setattr(refine, "score", boom)
    monkeypatch.setattr(fallback, "chain", boom)
    for val in (False, "False"):
        calls.clear()
        sweep.save_state("M_disk", refine={"use": val}, fallback={"use": val})
        st = sweep.step_test("M_disk")
        assert "refine_test" not in st["test"] and "fallback_test" not in st["test"]
        assert calls == []


def test_sweep_step_test_vs_f_disk(tmp_path, monkeypatch):
    import sweep

    out_dir, frozen_dir = str(tmp_path / "results"), str(tmp_path / "frozen")
    monkeypatch.setattr(sweep.A, "OUT", out_dir)
    monkeypatch.setattr(sweep.A, "FROZEN", frozen_dir)
    monkeypatch.setattr(sweep, "ABL_DISK_X15", str(tmp_path / "missing_x15.csv"))
    monkeypatch.setattr(sweep.A, "load_frozen", lambda arm, m: ({"variants": {"best": {"setting": 0, "thr": 30}}}, None))
    monkeypatch.setattr(sweep, "pool_strict", lambda cmds, *a, **kw: [])

    os.makedirs(out_dir, exist_ok=True)
    open(os.path.join(out_dir, "test_M_disk_m0.30.csv"), "w").close()
    _write_frame_csv(os.path.join(out_dir, "test_M_disk_m0.30_frames.csv"),
                     {"best": [4.0, 6.0, 8.0, 10.0], "production": [1.0, 1.0, 1.0, 1.0],
                      "production_tuned": [2.0, 2.0, 2.0, 2.0]})

    # Uses F_disk's frozen margin and recorded test variant when sweep_F_disk.json exists
    sweep.save_state("F_disk", margin="m0.20", test={"variant": "safe"})
    _write_frame_csv(os.path.join(out_dir, "test_F_disk_m0.20_frames.csv"), {"safe": [2.0, 4.0, 6.0, 8.0]})
    sweep.save_state("M_disk", margin="m0.30", margin_variant={"setting": 0, "thr": 30},
                     refine={"use": False}, fallback={"use": False})
    st = sweep.step_test("M_disk")
    assert st["test"]["vs_f_disk"] == {"n": 4, "delta": 2.0, "ci95": [2.0, 2.0], "gained": 4, "lost": 0}
    assert "vs_production" in st["test"] and "vs_production_tuned" in st["test"]

    # Falls back to m0.30 / "best" when sweep_F_disk.json is absent
    os.remove(sweep.state_path("F_disk"))
    _write_frame_csv(os.path.join(out_dir, "test_F_disk_m0.30_frames.csv"),
                     {"best": [3.0, 6.0, 7.0, 10.0], "production": [1.0, 1.0, 1.0, 1.0],
                      "production_tuned": [2.0, 2.0, 2.0, 2.0]})
    st2 = sweep.step_test("M_disk")
    vs2 = st2["test"]["vs_f_disk"]
    assert vs2["n"] == 4 and vs2["delta"] == 0.5 and vs2["gained"] == 2 and vs2["lost"] == 0
    assert 0.0 <= vs2["ci95"][0] <= 0.5 <= vs2["ci95"][1] <= 1.0

    # F_disk does not compare against itself
    open(os.path.join(out_dir, "test_F_disk_m0.30.csv"), "w").close()
    sweep.save_state("F_disk", margin="m0.30", margin_variant={"setting": 0, "thr": 30},
                     refine={"use": False}, fallback={"use": False})
    assert "vs_f_disk" not in sweep.step_test("F_disk")["test"]


def test_exp_pilot_arms_and_lg_ckpt_override(monkeypatch):
    import exp

    try:
        monkeypatch.delenv("FRE_LG_CKPT", raising=False)
        exp.register()
        for arm in ("M_disk_p67", "M_disk_p33", "M_disk_lg", "M_disk"):
            assert arm in exp.A.ARMS and arm in exp.A.ARM_DOCS
            assert len(exp.A.ARM_DOCS[arm]) == 5
        assert exp.SPEC["M_disk_p67"] == (os.path.join(exp.RUNS, "desc_disk_adapter", "ckpt_p67.pt"),
                                          os.path.join(exp.RUNS, "lg_disk_pilot_p67", "best.pt"), "disk")
        assert exp.SPEC["M_disk_p33"] == (os.path.join(exp.RUNS, "desc_disk_adapter", "ckpt_p33.pt"),
                                          os.path.join(exp.RUNS, "lg_disk_pilot_p33", "best.pt"), "disk")
        assert "adapter (p67)" in exp.A.ARM_DOCS["M_disk_p67"][0]
        assert "adapter (p33)" in exp.A.ARM_DOCS["M_disk_p33"][0]

        monkeypatch.setenv("FRE_LG_CKPT", "ckpt_p67.pt")
        exp.register()
        assert exp.SPEC["M_disk_p67"] == (os.path.join(exp.RUNS, "desc_disk_adapter", "ckpt_p67.pt"),
                                          os.path.join(exp.RUNS, "lg_disk_pilot_p67", "ckpt_p67.pt"), "disk")
        assert exp.SPEC["M_disk_p33"] == (os.path.join(exp.RUNS, "desc_disk_adapter", "ckpt_p33.pt"),
                                          os.path.join(exp.RUNS, "lg_disk_pilot_p33", "ckpt_p67.pt"), "disk")
        assert exp.SPEC["M_disk_lg"] == ("disk", os.path.join(exp.RUNS, "lg_disk_official", "ckpt_p67.pt"), "disk")
        assert exp.SPEC["M_disk"] == (os.path.join(exp.RUNS, "desc_disk_adapter", "best.pt"),
                                      os.path.join(exp.RUNS, "lg_disk_desc_disk_adapter", "ckpt_p67.pt"), "disk")
        assert exp.A.ARMS["M_disk_p67"][0].endswith(os.path.join("lg_disk_pilot_p67", "ckpt_p67.pt"))
    finally:
        monkeypatch.delenv("FRE_LG_CKPT", raising=False)
        exp.register()
