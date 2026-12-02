"""COPIED verbatim from coarse-retrieval-explore/cre/dsmac.py (the Orin-benchmarked online_bench DSMAC; separable peaks).
Only change: cre.config -> sd.settings (same SEARCH_RADIUS_M, SEARCH_MARGIN_M, TILE_PX values).

DSMAC core (moved from scripts/dsmac_eval.py): FFT correlation of the north-up thermal preview over a map render.

score_maps() / peaks() are unchanged. correlate_disc() is the per-frame body of dsmac_eval.py: render the square
around the prior covering the harness search disc at gsd_c = max(level, min_gsd), correlate, and return the score map
with the (east, north) offset of each position's footprint centre from the prior and the mask of usable positions
(>= 60 % valid map under the template, inside the disc).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .. import settings as config

MAX_PEAKS = 200
MIN_VALID = 0.6


def _fft_corr(A: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """sum_{u,v} A[y+u, x+v] * conj(K[u, v]) for every top-left (y, x), circular (caller masks the wrap)."""
    H, W = A.shape
    Kp = torch.zeros((H, W), dtype=K.dtype, device=K.device)
    Kp[: K.shape[0], : K.shape[1]] = K
    return torch.fft.ifft2(torch.fft.fft2(A) * torch.conj(torch.fft.fft2(Kp)))


def _grad(img: torch.Tensor):
    x = img[None, None]
    k = cv2.getGaussianKernel(7, 1.0)
    g = torch.tensor(k @ k.T, dtype=img.dtype, device=img.device)[None, None]
    x = F.conv2d(F.pad(x, (3, 3, 3, 3), mode="replicate"), g)
    sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=img.dtype, device=img.device)[None, None] / 8
    gx = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), sx)[0, 0]
    gy = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), sx.transpose(-1, -2))[0, 0]
    return gx, gy


def score_maps(I: torch.Tensor, Vi: torch.Tensor, T: torch.Tensor, Vt: torch.Tensor, variants):
    """I, Vi: map (H, W) float / valid; T, Vt: template (h, w). Returns {variant: (H-h+1, W-w+1) score}, overlap."""
    H, W = I.shape
    h, w = T.shape
    M = Vt.float()
    n = M.sum().clamp_min(1)
    Ii = I * Vi
    out = {}
    valid_frac = (_fft_corr(Vi.float().to(torch.complex64), M.to(torch.complex64)).real / n)
    for v in variants:
        if v in ("raw", "grad"):
            if v == "raw":
                a, t = Ii, T
            else:
                gx, gy = _grad(I)
                a = torch.sqrt(gx * gx + gy * gy) * Vi
                tx, ty = _grad(T)
                t = torch.sqrt(tx * tx + ty * ty)
            t0 = (t - (t * M).sum() / n) * M
            tn = torch.sqrt((t0 * t0).sum()).clamp_min(1e-8)
            num = _fft_corr(a.to(torch.complex64), t0.to(torch.complex64)).real
            s1 = _fft_corr(a.to(torch.complex64), M.to(torch.complex64)).real
            s2 = _fft_corr((a * a).to(torch.complex64), M.to(torch.complex64)).real
            var = (s2 - s1 * s1 / n).clamp_min(1e-8)
            out[v] = num / (torch.sqrt(var) * tn)
        elif v == "orient":
            gx, gy = _grad(I)
            mag = torch.sqrt(gx * gx + gy * gy) * Vi
            ang = torch.atan2(gy, gx)
            Gi = torch.polar(mag, 2 * ang)
            tx, ty = _grad(T)
            tmag = torch.sqrt(tx * tx + ty * ty) * M
            Gt = torch.polar(tmag, 2 * torch.atan2(ty, tx))
            num = _fft_corr(Gi, Gt).real
            e_i = _fft_corr((mag * mag).to(torch.complex64), M.to(torch.complex64)).real.clamp_min(1e-8)
            e_t = (tmag * tmag).sum().clamp_min(1e-8)
            out[v] = num / torch.sqrt(e_i * e_t)
        else:
            raise ValueError(v)
    crop = lambda s: s[: H - h + 1, : W - w + 1]  # noqa: E731  (drop circular wrap)
    return {k: crop(s) for k, s in out.items()}, crop(valid_frac)


def peaks(S: torch.Tensor, ok: torch.Tensor, nms_px: float, k: int = MAX_PEAKS, separable: bool = True):
    """Greedy NMS over local maxima -> list of (y, x) top-left positions, best first.

    separable: the (2r+1)^2 window maximum as a row pass then a column pass (identical result, O(r) instead of
    O(r^2) per pixel; ported from the end-term submission sd/dsmac.py, where it took the Orin from about 60 s to
    under 1 s per frame at r = half a tile). False keeps the original single square max_pool2d."""
    S = torch.where(ok, S, torch.full_like(S, -1e9))
    r = max(1, int(nms_px))
    if separable:
        mx = F.max_pool2d(S[None, None], (1, 2 * r + 1), stride=1, padding=(0, r))
        mx = F.max_pool2d(mx, (2 * r + 1, 1), stride=1, padding=(r, 0))[0, 0]
    else:
        mx = F.max_pool2d(S[None, None], 2 * r + 1, stride=1, padding=r)[0, 0]
    cand = torch.nonzero((S == mx) & ok)
    if cand.numel() == 0:
        return []
    vals = S[cand[:, 0], cand[:, 1]]
    order = torch.argsort(vals, descending=True)
    cand = cand[order][: 20 * k].cpu().numpy()
    kept = []
    for y, x in cand:
        if all((y - a) ** 2 + (x - b) ** 2 > nms_px * nms_px for a, b in kept):
            kept.append((int(y), int(x)))
            if len(kept) >= k:
                break
    return kept


@dataclass
class DiscScores:
    scores: Dict[str, torch.Tensor]   # variant -> (hh, ww) score per template top-left position
    east: torch.Tensor                # (1, ww) footprint-centre east offset from the prior, metres
    north: torch.Tensor               # (hh, 1)
    ok: torch.Tensor                  # (hh, ww) bool usable positions
    gsd_c: float
    tile_m: float


def template(preview_u8: np.ndarray, preview_valid: np.ndarray, level: float, gsd_c: float):
    prev = preview_u8.astype(np.float32) / 255.0
    s = level / gsd_c
    th, tw = max(8, int(round(prev.shape[0] * s))), max(8, int(round(prev.shape[1] * s)))
    T = cv2.resize(prev, (tw, th), interpolation=cv2.INTER_AREA)
    Vt = cv2.resize(preview_valid.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
    return T, Vt


def render_disc(maps, preview_u8, preview_valid, level, lat_sc, lon_sc, centre_off_e, centre_off_n, min_gsd=1.6):
    """CPU part of one frame: the map square around the prior covering the search disc at gsd_c. Returns
    (img, valid). Separate from correlate_disc so the next frame can be rendered while the GPU correlates."""
    gsd_c = max(float(level), float(min_gsd))
    T, _ = template(preview_u8, preview_valid, level, gsd_c)
    th, tw = T.shape
    tile_m = config.TILE_PX * float(level)
    R = config.SEARCH_RADIUS_M + config.SEARCH_MARGIN_M + math.hypot(centre_off_e, centre_off_n) + tile_m / 2
    S_px = int(math.ceil(2 * R / gsd_c)) + max(th, tw)
    return maps.render(lat_sc, lon_sc, gsd_c, S_px, S_px)


def correlate_disc(maps, preview_u8, preview_valid, level, lat_sc, lon_sc, centre_off_e, centre_off_n,
                   variants=("orient",), min_gsd=1.6, device="cuda", rendered=None) -> DiscScores:
    """One frame: render (unless `rendered` = render_disc(...) of the same arguments) + correlate. GPU OOM falls
    back to the CPU per variant."""
    gsd_c = max(float(level), float(min_gsd))
    T, Vt = template(preview_u8, preview_valid, level, gsd_c)
    th, tw = T.shape
    tile_m = config.TILE_PX * float(level)
    R = config.SEARCH_RADIUS_M + config.SEARCH_MARGIN_M + math.hypot(centre_off_e, centre_off_n) + tile_m / 2
    S_px = int(math.ceil(2 * R / gsd_c)) + max(th, tw)
    img, val = rendered if rendered is not None else maps.render(lat_sc, lon_sc, gsd_c, S_px, S_px)
    if img.shape != (S_px, S_px):
        raise ValueError(f"rendered map {img.shape} != {(S_px, S_px)}")

    def run(v, d):
        I = torch.from_numpy(np.ascontiguousarray(img, np.float32)).to(d)
        Vi = torch.from_numpy(np.ascontiguousarray(val)).to(d).float()
        sm, vf = score_maps(I, Vi, torch.from_numpy(T).to(d), torch.from_numpy(Vt).to(d), [v])
        return sm[v], vf

    smap, vfrac = {}, None
    for v in variants:
        try:
            smap[v], vfrac = run(v, torch.device(device))
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            smap[v], vfrac = run(v, torch.device("cpu"))
    dev_f = torch.device("cpu") if any(s.device.type == "cpu" for s in smap.values()) else vfrac.device
    smap = {k: s.to(dev_f) for k, s in smap.items()}
    vfrac = vfrac.to(dev_f)
    hh, ww = vfrac.shape
    yy = torch.arange(hh, device=dev_f, dtype=torch.float32)[:, None]
    xx = torch.arange(ww, device=dev_f, dtype=torch.float32)[None, :]
    east = (xx + tw / 2 - S_px / 2) * gsd_c
    north = (S_px / 2 - (yy + th / 2)) * gsd_c
    ok = (vfrac >= MIN_VALID) & (east * east + north * north <= R * R)
    return DiscScores(smap, east, north, ok, gsd_c, tile_m)


def window_max(ds: DiscScores, variant: str, e: np.ndarray, n: np.ndarray, radius_m: float):
    """For candidate footprint centres (e, n) (m from the prior): the best usable score within radius_m and the
    (east, north) where it occurs. Candidates with no usable position get -inf and keep their own position."""
    S = torch.where(ds.ok, ds.scores[variant], torch.full_like(ds.scores[variant], -float("inf")))
    ex, ny = ds.east[0], ds.north[:, 0]
    best = np.full(len(e), -np.inf)
    be, bn = np.asarray(e, np.float64).copy(), np.asarray(n, np.float64).copy()
    for i, (ce, cn) in enumerate(zip(e, n)):
        xs = torch.nonzero((ex - ce).abs() <= radius_m).flatten()
        ys = torch.nonzero((ny - cn).abs() <= radius_m).flatten()
        if xs.numel() == 0 or ys.numel() == 0:
            continue
        sub = S[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
        dy = (ny[ys[0]:ys[-1] + 1, None] - cn) ** 2 + (ex[None, xs[0]:xs[-1] + 1] - ce) ** 2
        sub = torch.where(dy <= radius_m * radius_m, sub, torch.full_like(sub, -float("inf")))
        j = int(torch.argmax(sub))
        v = float(sub.reshape(-1)[j])
        if np.isfinite(v):
            y, x = divmod(j, sub.shape[1])
            best[i], be[i], bn[i] = v, float(ex[xs[0] + x]), float(ny[ys[0] + y])
    return best, be, bn


def disc_peaks(ds: DiscScores, variant: str, k: int = MAX_PEAKS, separable: bool = True):
    """Full-disc DSMAC candidates: (east, north, score) arrays, best first, NMS at half a tile."""
    pk = peaks(ds.scores[variant], ds.ok, 0.5 * ds.tile_m / ds.gsd_c, k, separable)
    pe = np.array([float(ds.east[0, x]) for _, x in pk])
    pn = np.array([float(ds.north[y, 0]) for y, _ in pk])
    sc = np.array([float(ds.scores[variant][y, x]) for y, x in pk])
    return pe, pn, sc
