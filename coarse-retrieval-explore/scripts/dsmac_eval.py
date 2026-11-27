"""DSMAC-style coarse retrieval: correlate the north-up thermal preview over the whole search disc (no tiles).

usage: dsmac_eval.py [--split test] [--variants raw,grad,orient] [--min-gsd 1.6] [--limit N]

Classic Digital Scene Matching Area Correlation: scale and heading are known, so the sensed image is slid over
the reference map and the correlation peaks are the candidate positions. Per frame:
  1. query = queries/native@cover/<id>.npz preview (north-up, GSD = its tile level, centred on the footprint centre)
  2. map   = MapSet.render of the square around the prior (lat_sc, lon_sc) covering the harness search radius,
             at gsd_c = max(level, --min-gsd) (the query is resampled to gsd_c too)
  3. score maps by FFT correlation (GPU), one per variant:
       raw     masked zero-mean NCC of intensities
       grad    masked NCC of the gradient magnitude (Gaussian sigma 1 px, Sobel)
       orient  gradient-orientation correlation with doubled angles, exp(2i theta) weighted by magnitude: invariant
               to contrast polarity (thermal vs optical), normalised by the window / template energies
  4. peaks: local maxima, greedy NMS at 0.5 tile (= the harness), up to 200, positions with < 60 % valid map dropped
  5. hit = peak within tile/2 of the true footprint centre (= scripts/evaluate.py)
Writes results/<split>/dsmac/frames.csv (first hit rank per variant) and candidates_<variant>.npz, and prints
hit@1/8/16/32/64 per variant and per altitude band.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

CRE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CRE_ROOT not in sys.path:
    sys.path.insert(0, CRE_ROOT)

from cre import config  # noqa: E402
from cre.vendor import geo  # noqa: E402

KS = (1, 8, 16, 32, 64)
MAX_PEAKS = 200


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


def peaks(S: torch.Tensor, ok: torch.Tensor, nms_px: float, k: int = MAX_PEAKS):
    """Greedy NMS over local maxima -> list of (y, x) top-left positions, best first."""
    S = torch.where(ok, S, torch.full_like(S, -1e9))
    r = max(1, int(nms_px))
    row_max = F.max_pool2d(S[None, None], (1, 2 * r + 1), stride=1, padding=(0, r))
    mx = F.max_pool2d(row_max, (2 * r + 1, 1), stride=1, padding=(r, 0))[0, 0]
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


def main(argv=None):
    from cre.vendor.mapsrc import MapSet

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["tune", "test"])
    ap.add_argument("--variants", default="raw,grad,orient")
    ap.add_argument("--min-gsd", type=float, default=1.6)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    a = ap.parse_args(argv)
    pd_ = a.processed_dir
    variants = a.variants.split(",")
    torch.set_num_threads(os.cpu_count() or 8)  # CPU fallback when the shared GPU is full
    dev = torch.device("cuda")
    with open(os.path.join(pd_, "map_index.json")) as f:
        maps = MapSet.from_index(json.load(f), config.SAT_DIR, pd_)
    with open(os.path.join(pd_, "devset", "frames.csv")) as f:
        frames = [r for r in csv.DictReader(f) if r["split"] == a.split]
    if a.limit:
        frames = frames[: a.limit]
    out_dir = os.path.join(CRE_ROOT, "results", a.split, "dsmac")
    os.makedirs(out_dir, exist_ok=True)
    rows, t0 = [], time.time()
    for i, fr in enumerate(frames, 1):
        fid = fr["frame_id"]
        z = np.load(os.path.join(pd_, "queries", "native@cover", fid + ".npz"))
        level = float(z["level"])
        prev, pv = z["preview"].astype(np.float32) / 255.0, z["preview_valid"].astype(bool)
        gsd_c = max(level, a.min_gsd)
        s = level / gsd_c
        th, tw = max(8, int(round(prev.shape[0] * s))), max(8, int(round(prev.shape[1] * s)))
        T = cv2.resize(prev, (tw, th), interpolation=cv2.INTER_AREA)
        Vt = cv2.resize(pv.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
        lat_sc, lon_sc = float(fr["lat_sc"]), float(fr["lon_sc"])
        tile_m = config.TILE_PX * level
        R = (config.SEARCH_RADIUS_M + config.SEARCH_MARGIN_M
             + math.hypot(float(fr["centre_off_e"]), float(fr["centre_off_n"])) + tile_m / 2)
        S_px = int(math.ceil(2 * R / gsd_c)) + max(th, tw)
        img, val = maps.render(lat_sc, lon_sc, gsd_c, S_px, S_px)
        def run_variant(v, d):
            I = torch.from_numpy(np.ascontiguousarray(img, np.float32)).to(d)
            Vi = torch.from_numpy(np.ascontiguousarray(val)).to(d).float()
            sm, vf = score_maps(I, Vi, torch.from_numpy(T).to(d), torch.from_numpy(Vt).to(d), [v])
            return sm[v], vf

        smap, vfrac = {}, None
        for v in variants:  # one variant at a time (GPU shared with other users); CPU if the GPU is full
            try:
                smap[v], vfrac = run_variant(v, dev)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                smap[v], vfrac = run_variant(v, torch.device("cpu"))
        # variants may have landed on different devices (GPU OOM fallback): put everything on one
        dev_f = torch.device("cpu") if any(s.device.type == "cpu" for s in smap.values()) else vfrac.device
        smap = {k: s.to(dev_f) for k, s in smap.items()}
        vfrac = vfrac.to(dev_f)
        # footprint-centre offsets (m) of each top-left position, relative to the prior
        hh, ww = vfrac.shape
        yy = torch.arange(hh, device=dev_f, dtype=torch.float32)[:, None]
        xx = torch.arange(ww, device=dev_f, dtype=torch.float32)[None, :]
        east = (xx + tw / 2 - S_px / 2) * gsd_c
        north = (S_px / 2 - (yy + th / 2)) * gsd_c
        ok = (vfrac >= 0.6) & (east * east + north * north <= R * R)
        fp_lat, fp_lon = geo.local_to_latlon(float(fr["centre_off_e"]), float(fr["centre_off_n"]),
                                             float(fr["lat_gt"]), float(fr["lon_gt"]))
        te, tn = geo.approx_offsets_m(np.array([fp_lat]), np.array([fp_lon]), lat_sc, lon_sc)
        te, tn = float(np.asarray(te)[0]), float(np.asarray(tn)[0])
        row = {"frame_id": fid, "band": fr["band"], "alt": fr["alt"], "level": level, "gsd_c": gsd_c}
        nms_px = 0.5 * tile_m / gsd_c
        for v in variants:
            pk = peaks(smap[v], ok, nms_px)
            pe = np.array([float(east[0, x]) for _, x in pk])
            pn = np.array([float(north[y, 0]) for y, _ in pk])
            d = np.hypot(pe - te, pn - tn) if len(pk) else np.array([])
            hits = np.flatnonzero(d <= tile_m / 2)
            row[f"first_hit_{v}"] = int(hits[0] + 1) if hits.size else -1
            np.savez(os.path.join(out_dir, f"cand_{v}_{fid}.npz"), east=pe, north=pn,
                     score=np.array([float(smap[v][y, x]) for y, x in pk]), dist=d)
        rows.append(row)
        del smap, vfrac
        torch.cuda.empty_cache()
        if i % 20 == 0:
            el = time.time() - t0
            print(f"{i}/{len(frames)} frames, {el / i:.1f} s/frame", flush=True)
    with open(os.path.join(out_dir, "frames.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nDSMAC [{a.split}] n={len(rows)} (gsd_c = max(level, {a.min_gsd}))")
    for v in variants:
        r = np.array([row[f"first_hit_{v}"] for row in rows])
        hk = "  ".join(f"hit@{k}={((r >= 1) & (r <= k)).mean():.3f}" for k in KS)
        print(f"  {v:7s} {hk}")
    bands = [b[2] for b in config.ALT_BANDS]
    print("  hit@32 by band:", "  ".join(
        f"{b}: " + "/".join(f"{((np.array([row[f'first_hit_{v}'] for row in rows if row['band'] == b]) >= 1) & (np.array([row[f'first_hit_{v}'] for row in rows if row['band'] == b]) <= 32)).mean():.2f}"
                            for v in variants) for b in bands if any(row['band'] == b for row in rows)))


if __name__ == "__main__":
    main()
