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


def test_split_is_stratified(monkeypatch, tmp_path):
    labels = ["lt300", "300_800", "800_1200", "ge1200"]
    fr = [({"frame_id": f"{i:04d}"}, {"band": labels[i % 4]}) for i in range(500)]
    monkeypatch.setattr(sites, "all_frames", lambda: fr)
    monkeypatch.setattr(sites, "SPLITS_DIR", str(tmp_path))
    val, test = sites.make_splits(seed=0)
    assert len(val) == 100 and len(test) == 400 and not set(val) & set(test)
    assert [sum(int(v) % 4 == b for v in val) for b in range(4)] == [25, 25, 25, 25]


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
    common = ["--sites", sites_dir, "--steps", "2", "--batch", "2", "--workers", "0", "--val-every", "2",
              "--val-n", "2", "--log-every", "1", "--max-kp-train", "256", "--device", "cpu", "--epoch-len", "8"]
    out1 = tmp_path / "desc_disk_adapter"
    r = subprocess.run([sys.executable, os.path.join(HERE, "train.py"), "desc", "--feature", "disk", "--mode",
                        "adapter", "--out", str(out1), *common], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    assert (out1 / "best.pt").exists()
    out2 = tmp_path / "lg"
    r = subprocess.run([sys.executable, os.path.join(HERE, "train.py"), "lg", "--feature", "disk", "--extractor",
                        str(out1 / "best.pt"), "--out", str(out2), *common], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    assert any(json.loads(x)["event"] == "val" for x in open(out2 / "log.jsonl"))
