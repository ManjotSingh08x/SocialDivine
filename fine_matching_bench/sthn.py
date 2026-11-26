"""STHN / UASTHN adapter: direct homography regression, thermal square -> satellite square.

Geometry follows their training set-up (datasets_4cor_img.py, database_size 1536, resize_width 256): a square
thermal crop T metres wide, and a satellite square 3T wide rendered at 1536 px around the candidate centre, so the
thermal sits in the middle third when the candidate is right. Both are grey replicated to 3 channels (STHN's
thermal input is already grey -> 3 channels; its satellite input was RGB: this is the domain shift we test).

Output per candidate: UAV lat/lon, homography scale (1 = same scale as expected) and rotation, and for UASTHN the
CropTTA corner std in metres (its uncertainty, used as the reject score).
"""
import math
import os
import sys

import cv2
import numpy as np
import torch

from common import THIRD_PARTY, WEIGHTS, fill_invalid

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RW, DB = 256, 1536


def _corners(four_pred):
    """[1, 2, 2, 2] displacement at RW scale -> (4, 2) absolute corners TL, TR, BL, BR at DB scale."""
    org = np.array([[0, 0], [RW - 1, 0], [0, RW - 1], [RW - 1, RW - 1]], np.float64)
    d = four_pred[0].detach().cpu().numpy().astype(np.float64)  # [xy, row, col]
    disp = np.stack([d[:, 0, 0], d[:, 0, 1], d[:, 1, 0], d[:, 1, 1]])
    return (org + disp) * (DB / RW)


def thermal_square(qimg, qmask, min_valid=0.97):
    """Largest centred square of the north-up query that is >= min_valid valid. Returns (crop, x0, y0, side)."""
    h, w = qmask.shape
    s = min(h, w)
    while s >= 32:
        x0, y0 = (w - s) // 2, (h - s) // 2
        if qmask[y0:y0 + s, x0:x0 + s].mean() >= min_valid:
            return fill_invalid(qimg, qmask)[y0:y0 + s, x0:x0 + s], x0, y0, s
        s = int(s * 0.95)
    raise ValueError("no valid thermal square")


class STHN:
    def __init__(self, name):
        repo = "UASTHN" if name == "uasthn" else "STHN"
        sys.path.insert(0, os.path.join(THIRD_PARTY, repo))
        if name == "uasthn":
            from UASTHN_demo import UASTHN as Net
            wdir = "UASTHN"
        else:
            from STHN_demo import STHN as Net
            wdir = "STHN-two-stages"
        import json

        from safetensors.torch import load_model

        wpath = os.path.join(WEIGHTS, "sthn", wdir)  # local HF snapshot; their from_pretrained only takes hub ids
        with open(os.path.join(wpath, "config.json")) as f:
            cfg = json.load(f)["model_config"]
        assert (cfg["database_size"], cfg["resize_width"]) == (DB, RW), cfg
        self.net = Net(model_config=cfg)
        load_model(self.net, os.path.join(wpath, "model.safetensors"), strict=True)
        self.net = self.net.to(DEV).eval()
        self.uncertainty = name == "uasthn"

    @torch.inference_mode()
    def localise(self, q, maps, lat_c, lon_c):
        """q: dict(image, valid, gsd, uav_px) of the north-up query. Returns a result dict like evaluate_matches."""
        from sd import geo

        crop, x0, y0, s = thermal_square(q["image"], q["valid"])
        t_m = s * q["gsd"]
        g_s = 3 * t_m / DB
        sat, smask = maps.render(lat_c, lon_c, g_s, DB, DB)
        if sat is None or smask.mean() < 0.2:
            return None
        th = torch.from_numpy(cv2.resize(crop, (RW, RW), interpolation=cv2.INTER_AREA))[None, None]
        sa = torch.from_numpy(fill_invalid(sat, smask))[None, None]
        th, sa = th.expand(-1, 3, -1, -1).to(DEV), sa.expand(-1, 3, -1, -1).to(DEV)
        if self.uncertainty:
            four, std = self.net.forward_with_uncertainty(sa, th)
            unc_m = float(std.mean().item()) * (DB / RW) * g_s
        else:
            four, unc_m = self.net(sa, th), float("nan")
        dst = _corners(four).astype(np.float32)
        src = np.array([[0, 0], [RW - 1, 0], [0, RW - 1], [RW - 1, RW - 1]], np.float32)
        H = cv2.getPerspectiveTransform(src, dst).astype(np.float64)
        # UAV nadir pixel: query px -> thermal-square px (0..RW-1 spans the s-px square)
        ux, uy = q["uav_px"]
        p = np.array([(ux - x0 + 0.5) * RW / s - 0.5, (uy - y0 + 0.5) * RW / s - 0.5, 1.0])
        u = H @ p
        if abs(u[2]) < 1e-9:
            return None
        sx, sy = u[0] / u[2], u[1] / u[2]
        east, north = (sx + 0.5 - DB / 2) * g_s, (DB / 2 - sy - 0.5) * g_s
        lat, lon = geo.local_to_latlon(east, north, lat_c, lon_c)
        A = H[:2, :2]
        scale = math.sqrt(abs(np.linalg.det(A))) / (DB / (3 * RW))  # 1 = thermal square spans a third
        rot = math.degrees(math.atan2(A[1, 0], A[0, 0]))
        return {"lat": float(lat), "lon": float(lon), "scale": scale, "rot": rot, "unc_m": unc_m,
                "inside": bool(0 <= sx < DB and 0 <= sy < DB), "matches": 0, "inliers": 0}
