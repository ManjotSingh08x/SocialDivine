"""Parity: Akul's reference DISK+LightGlue (fre.feats.load + fre.lgtrain.make_lg with pip kornia 0.9.2 / lightglue,
exactly FreLG of fine_retrieval_exp/exp.py) vs the vendored sd.disklg.DiskLG ("ref" and "fast"), on real pipeline pairs.

PYTHONPATH=pkgs:rs:akul TORCH_HOME=torchhome python parity.py pairs.npz WEIGHTS_DIR [variant ...]
Reports, per pair and in total: keypoint sets / scores / descriptors of both images, match sets, match scores.
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.expanduser("" + os.environ.get("SD_CODE", "~/SocialDivine-trt/submission/code") + ""))
from fre import feats, lgtrain  # noqa: E402  (Akul's working copy: disk_weights="epipolar")
from sd.disklg import DiskLG  # noqa: E402

pairs_path, wdir = sys.argv[1], sys.argv[2]
variants = sys.argv[3:] or ["ref", "fast"]
Z = np.load(pairs_path)
n = int(Z["n"])
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
ck = os.path.join(wdir, "lg_disk_epipolar_v1_p67.pt")

# ---- reference: FreLG("disk", "disk", ck, max_kp=2048, adaptive=True, filter_threshold=0.1, disk_weights="epipolar")
ref_ext = feats.load("disk", 2048, dev, disk_weights="epipolar")
ref_lg = lgtrain.make_lg("disk", ck, dev, filter_threshold=0.1).eval()


def ref_match(a, ma, b, mb):
    with torch.no_grad():
        q = ref_ext.extract(a, ma)
        s = ref_ext.extract(b, mb)
        with torch.inference_mode():
            r = ref_lg({"image0": q, "image1": s})
    mt = r["matches"][0]
    return q, s, (q["keypoints"][0][mt[:, 0]].cpu().numpy().astype(np.float64),
                  s["keypoints"][0][mt[:, 1]].cpu().numpy().astype(np.float64),
                  r["scores"][0].cpu().numpy().astype(np.float32))


def cmp_feats(f, g):
    k = torch.equal(f["keypoints"].float(), g["keypoints"].float())
    s = (f["keypoint_scores"].float() - g["keypoint_scores"].float()).abs().max().item() if k else float("nan")
    d = (f["descriptors"].float() - g["descriptors"].float()).abs().max().item() if k else float("nan")
    return k, s, d


tot = {}
for v in variants:
    m = DiskLG(os.path.join(wdir, "epipolar-save.pth"), ck, device="cuda", impl=v)
    # weights identical?
    same_w = all(torch.equal(p, q) for p, q in zip(m.disk.state_dict().values(), ref_ext.ext.model.state_dict().values()))
    same_lg = all(torch.equal(p, q) for p, q in zip(m.lg.state_dict().values(), ref_lg.state_dict().values()))
    print(f"== {v}: DISK weights identical {same_w}, LightGlue weights identical {same_lg}")
    ok_kp = ok_m = 0
    worst_s = worst_d = worst_ms = 0.0
    for i in range(n):
        a, ma, b, mb = (Z[f"{k}_{i}"] for k in ("q", "qm", "s", "sm"))
        torch.backends.cudnn.benchmark = False      # the reference always runs with default cuDNN heuristics
        q, s, (r0, r1, rs) = ref_match(a, ma, b, mb)
        torch.backends.cudnn.benchmark = "bench" in v.split("+")
        fq, fs = m.extract(a, ma), m.extract(b, mb, crop=True)
        kq, sq, dq = cmp_feats(q, fq)
        ks, ss, ds = cmp_feats(s, fs)
        m._q = None
        p0, p1, sc = m(a, ma, b, mb)
        same_m = r0.shape == p0.shape and np.array_equal(r0, p0) and np.array_equal(r1, p1)
        dsc = float(np.abs(rs - sc).max()) if same_m and len(sc) else 0.0
        ok_kp += kq and ks
        ok_m += same_m
        worst_s, worst_d, worst_ms = max(worst_s, sq, ss), max(worst_d, dq, ds), max(worst_ms, dsc)
        print(f"  pair {i:2d} q{a.shape} s{b.shape}: kp q {int(q['keypoints'].shape[1])}/{kq} "
              f"s {int(s['keypoints'].shape[1])}/{ks} | score diff {max(sq, ss):.2e} desc diff {max(dq, ds):.2e} | "
              f"matches ref {len(r0)} new {len(p0)} identical {same_m} score diff {dsc:.2e}")
    print(f"  {v}: identical keypoints {ok_kp}/{n}, identical match sets {ok_m}/{n}, max |score| {worst_s:.2e}, "
          f"max |desc| {worst_d:.2e}, max |match score| {worst_ms:.2e}")
    tot[v] = (ok_kp, ok_m)
print("SUMMARY", tot, "of", n)
