"""COPIED verbatim from coarse-retrieval-explore/fusion_sweep/rift_cpu.py.

Torch-free CPU half of RIFT (FAST keypoints + MIM histograms), picklable for process pools."""
import cv2
import numpy as np

from .handcrafted_ref import clean_mask


def rift_from_pc(gray, valid, M, m, mim, nscale=4, norient=6, patch=48, max_kp=300, min_kp=50, grid=6):
    """ref.rift_features after its phase_congruency call: FAST on m then M, inner mask, MIM histograms.
    Returns (pts (n,2) f32, desc (n, grid*grid*norient) f32). Top-level, picklable."""
    mim = np.asarray(mim).astype(np.int64)
    half = patch // 2
    inner = clean_mask(valid, 1, 6)
    inner[:half, :] = inner[-half:, :] = False
    inner[:, :half] = inner[:, -half:] = False

    def fast(resp):
        u8 = cv2.normalize(resp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        kps = cv2.FastFeatureDetector_create(threshold=5, nonmaxSuppression=True).detect(u8)
        kps = [kp for kp in kps if inner[int(round(kp.pt[1])), int(round(kp.pt[0]))]]
        return sorted(kps, key=lambda kp: -kp.response)

    kps = fast(m)
    if len(kps) < min_kp:
        seen = {(int(round(k.pt[0])), int(round(k.pt[1]))) for k in kps}
        kps += [k for k in fast(M) if (int(round(k.pt[0])), int(round(k.pt[1]))) not in seen]
    kps = kps[:max_kp]
    if not kps:
        return np.zeros((0, 2), np.float32), np.zeros((0, grid * grid * norient), np.float32)
    pts = np.array([kp.pt for kp in kps], np.float32)
    cell = patch / grid
    cy, cx = np.divmod(np.arange(patch * patch), patch)
    cid = (np.minimum(cy // cell, grid - 1) * grid + np.minimum(cx // cell, grid - 1)).astype(int)
    desc, keep = [], []
    for n, (x, y) in enumerate(pts):
        x0, y0 = int(round(x)) - half, int(round(y)) - half
        win = mim[y0:y0 + patch, x0:x0 + patch]
        vwin = valid[y0:y0 + patch, x0:x0 + patch]
        if win.shape != (patch, patch) or vwin.mean() < 0.5:
            continue
        sel = vwin.ravel()
        h = np.bincount(cid[sel] * norient + win.ravel()[sel], minlength=grid * grid * norient).astype(np.float32)
        nrm = np.linalg.norm(h)
        if nrm > 0:
            desc.append(h / nrm)
            keep.append(n)
    if not keep:
        return np.zeros((0, 2), np.float32), np.zeros((0, grid * grid * norient), np.float32)
    return pts[keep], np.stack(desc)
