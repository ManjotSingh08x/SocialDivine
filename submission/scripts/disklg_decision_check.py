"""Decision-equivalence of non-bit-exact DiskLG variants (fp16, lg16, trt, trt32, ...) against the exact "ref" path.

For every captured (query, crop) pair (scripts/disklg_capture_pairs.py output: q_i, qm_i, s_i, sm_i), both variants
match the pair, then the same downstream steps as the pipeline's acceptance test are applied: RANSAC homography
(cv2.findHomography, RANSAC 3 px = settings.RANSAC_PX, cv2.setRNGSeed(0) before each call), inlier count, and
accept = inliers >= MIN_INLIERS_DISK (80). Reported per variant: accept flips vs ref, inlier differences, and the
pixel distance in the crop between the query centre projected through each H (the position the pipeline answers).

python disklg_decision_check.py pairs.npz WEIGHTS_DIR variant [variant ...]   (SD_CODE: the submission/code dir)
"""
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.expanduser(os.environ.get("SD_CODE", os.path.join(os.path.dirname(__file__), "..", "code"))))
from sd import settings  # noqa: E402
from sd.disklg import DiskLG  # noqa: E402

THR = settings.MIN_INLIERS_DISK


def fit(p0, p1, qshape):
    if len(p0) < 4:
        return 0, None
    cv2.setRNGSeed(0)
    H, inl = cv2.findHomography(p0.astype(np.float32), p1.astype(np.float32), cv2.RANSAC, settings.RANSAC_PX)
    if H is None:
        return 0, None
    h, w = qshape
    c = H @ np.array([(w - 1) / 2, (h - 1) / 2, 1.0])
    pos = None if abs(c[2]) < 1e-9 else (c[0] / c[2], c[1] / c[2])
    return int(inl.sum()), pos


Z = np.load(sys.argv[1])
wdir = sys.argv[2]
n = int(Z["n"])
pairs = [tuple(Z[f"{k}_{i}"] for k in ("q", "qm", "s", "sm")) for i in range(n)]


def run(impl):
    m = DiskLG(os.path.join(wdir, "epipolar-save.pth"), os.path.join(wdir, "lg_disk_epipolar_v1_p67.pt"),
               device="cuda", impl=impl)
    out = []
    for a, ma, b, mb in pairs:
        p0, p1, _ = m(a, ma, b, mb)
        inl, pos = fit(p0, p1, a.shape)
        out.append((len(p0), inl, pos))
    info = getattr(m, "trt_info", None)
    del m
    torch.cuda.empty_cache()
    return out, info


ref, _ = run("ref")
print(f"ref: accepts {sum(r[1] >= THR for r in ref)}/{n} at >= {THR} inliers; "
      f"inliers {[r[1] for r in ref]}")
for v in sys.argv[3:]:
    res, info = run(v)
    if info and "error" in info:
        print(f"{v}: TensorRT error {info['error']}")
    flips, dinl, dmatch, shift = [], [], [], []
    for i, (r, x) in enumerate(zip(ref, res)):
        if (r[1] >= THR) != (x[1] >= THR):
            flips.append((i, r[1], x[1]))
        dinl.append(x[1] - r[1])
        dmatch.append(x[0] - r[0])
        if r[1] >= THR and x[1] >= THR and r[2] and x[2]:
            shift.append(float(np.hypot(r[2][0] - x[2][0], r[2][1] - x[2][1])))
    print(f"{v}: accept flips {len(flips)} {flips} | inliers diff min {min(dinl)} max {max(dinl)} "
          f"mean |d| {np.mean(np.abs(dinl)):.1f} | matches diff min {min(dmatch)} max {max(dmatch)} | "
          f"position shift on accepted pairs (px) max {max(shift) if shift else 0:.2f} "
          f"mean {np.mean(shift) if shift else 0:.2f} over {len(shift)}")
