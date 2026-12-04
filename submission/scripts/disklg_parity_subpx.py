"""Parity of DiskLG(subpx=True) vs the team's stage-2 'up15_subpx' matcher: fre.feats.load(disk, subpixel=True,
epipolar) + lgtrain.make_lg(depth_confidence=-1, width_confidence=-1), on real pipeline pairs.
PYTHONPATH=pkgs:rs:legacy TORCH_HOME=torchhome python parity_subpx.py pairs.npz WEIGHTS_DIR"""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.expanduser("~/SocialDivine-disk/submission/code"))
from fre import feats, lgtrain  # noqa: E402
from sd.disklg import DiskLG  # noqa: E402
Z = np.load(sys.argv[1]); wdir = sys.argv[2]; n = int(Z["n"])
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
ck = os.path.join(wdir, "lg_disk_epipolar_v1_p67.pt")
ref_ext = feats.load("disk", 2048, dev, subpixel=True, disk_weights="epipolar")
ref_lg = lgtrain.make_lg("disk", ck, dev, filter_threshold=0.1, depth_confidence=-1, width_confidence=-1).eval()
m = DiskLG(os.path.join(wdir, "epipolar-save.pth"), ck, device="cuda", impl="ref")
ok_k = ok_m = 0; wd = wsc = 0.0
for i in range(n):
    a, ma, b, mb = (Z[f"{k}_{i}"] for k in ("q", "qm", "s", "sm"))
    with torch.no_grad():
        q, s = ref_ext.extract(a, ma), ref_ext.extract(b, mb)
        r = ref_lg({"image0": q, "image1": s})
    mt = r["matches"][0]
    r0 = q["keypoints"][0][mt[:, 0]].cpu().numpy().astype(np.float64)
    r1 = s["keypoints"][0][mt[:, 1]].cpu().numpy().astype(np.float64)
    rs = r["scores"][0].cpu().numpy().astype(np.float32)
    fq, fs = m.extract_subpx(a, ma), m.extract_subpx(b, mb)
    kk = torch.equal(q["keypoints"], fq["keypoints"]) and torch.equal(s["keypoints"], fs["keypoints"])
    dd = max((q["descriptors"] - fq["descriptors"]).abs().max().item(), (s["descriptors"] - fs["descriptors"]).abs().max().item()) if kk else float("nan")
    m._q = None
    p0, p1, sc = m(a, ma, b, mb, subpx=True)
    same = r0.shape == p0.shape and np.array_equal(r0, p0) and np.array_equal(r1, p1)
    ds = float(np.abs(rs - sc).max()) if same and len(sc) else 0.0
    ok_k += kk; ok_m += same; wd = max(wd, dd if kk else wd); wsc = max(wsc, ds)
    print(f"pair {i:2d}: kp identical {kk} (q {q['keypoints'].shape[1]}, s {s['keypoints'].shape[1]}) desc diff {dd:.1e} | matches ref {len(r0)} ours {len(p0)} identical {same} score diff {ds:.1e}")
print(f"SUBPX SUMMARY: identical keypoints {ok_k}/{n}, identical match sets {ok_m}/{n}, max desc diff {wd:.1e}, max score diff {wsc:.1e}")
