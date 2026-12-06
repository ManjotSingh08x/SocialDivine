"""DSMAC: correlate the north-up thermal frame against the map over the whole search disc (coarse stage).

Port of coarse-retrieval-explore/cre/dsmac.py, "orient" variant only: gradient-orientation correlation
(doubled-angle complex gradients, normalised by the local map gradient energy under the template), computed with
FFTs in torch. Its peaks (NMS at half a tile) are interleaved with the retrieval list before the rerank
(Localiser.candidates, DSMAC_INTERLEAVE):

    il_k   retrieval #1, DSMAC #1, retrieval #2, DSMAC #2, ... for the first k of each, then the rest of the retrieval
           list; NMS at half a tile.

fusion_sweep row I (CAEVL -> DSMAC il_16 -> z(pipe, CFOG, RIFT) weights 0.1/0.8/0.1 over the top 128), chosen on the
180 tune frames, scored once on the 320 test frames: R@16 0.934, R@32 0.947, against 0.875 / 0.897 without DSMAC
(row E); DSMAC on/off paired: 24 frames gained, 3 lost at R@16 (p = 5e-5). RESULTS_fusion_sweep.md.

Differences from cre: the template is the native-aspect north-up frame (q["image"], GSD q["info"]["gsd"]) resampled to
the correlation GSD, rather than cre's cached native@cover preview; same disc radius, minimum GSD, validity threshold
and peak NMS.
"""
import math
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import geo, kernels, settings

MIN_VALID = 0.6      # usable position: >= 60 % valid map under the template (cre)


_GAUSS = cv2.getGaussianKernel(7, 1.0)
_GAUSS = (_GAUSS @ _GAUSS.T).astype(np.float32)


def _grad(img):
    x = img[None, None]
    g = torch.from_numpy(_GAUSS).to(img)[None, None]
    x = F.conv2d(F.pad(x, (3, 3, 3, 3), mode="replicate"), g)
    sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=img.dtype, device=img.device)[None, None] / 8
    gx = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), sx)[0, 0]
    gy = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), sx.transpose(-1, -2))[0, 0]
    return gx, gy


def _rcorr(A, Kf, shape):
    """Real circular correlation of A (padded to `shape`) with a kernel already in rfft2 form (conjugated)."""
    return torch.fft.irfft2(torch.fft.rfft2(A, s=shape) * Kf, s=shape)


def orient_scores(I, Vi, T, Vt):
    """I, Vi: map (H, W) float / valid (float); T, Vt: template (h, w). -> (score, valid fraction), both
    (H-h+1, W-w+1), indexed by the template's top-left position. cre/dsmac.score_maps, variant "orient".

    Memory-lean: the FFT size is padded to a 5-smooth length (zero map / zero validity in the pad, cropped away), the
    two real-valued correlations use rfft2, and intermediates are freed as they go. A 7.4k px disc (290-400 m frames
    at 1.6 m/px) needs ~1.3 GB here; the straight port OOMed on a shared 16 GB GPU and fell back to the CPU (60 s)."""
    from .handcrafted import next_fast_len
    H, W = I.shape
    h, w = T.shape
    shape = (next_fast_len(H), next_fast_len(W))
    oh, ow = H - h + 1, W - w + 1
    M = Vt.float()
    n = M.sum().clamp_min(1)
    Mf = torch.conj(torch.fft.rfft2(M, s=shape))
    valid_frac = (_rcorr(Vi, Mf, shape)[:oh, :ow] / n).contiguous()
    if I.is_cuda and kernels.enabled("dsmac_grad"):
        # sd/kernels dsmac_grad: blur + Sobel + mag / atan2 / polar in two kernels per image, bit-identical to the
        # branch below under the production cuDNN flags (tests/test_kernels_dsmac_grad.py). Inline, not a helper,
        # so every `del` frees what the reference frees at the same point (a helper's caller kept Mf alive through
        # the FFTs: +1 spectrum, ~62 MB on a 3.9k disc). mag*mag is freed before the complex FFT input exists.
        ops = kernels.load()
        g = torch.from_numpy(_GAUSS).to(I)
        Vi = Vi.contiguous()
        xb = ops.gauss7(I, g, GRAD_MODE)
        mag2 = ops.sobel_orient(xb, Vi, shape[0], shape[1], GRAD_MODE, False, 2)[1]
        e_i = _rcorr(mag2, Mf, shape)[:oh, :ow].clamp_min(1e-8).contiguous()
        del mag2, Mf
        Gi = ops.sobel_orient(xb, Vi, shape[0], shape[1], GRAD_MODE, False, 1)[0]
        del xb
        tb = ops.gauss7(T.contiguous(), g, GRAD_MODE)
        Gt, tmag2, _, _ = ops.sobel_orient(tb, M.contiguous(), shape[0], shape[1], GRAD_MODE, False, 3)
        e_t = tmag2.sum().clamp_min(1e-8)
        del tb, tmag2
    else:
        gx, gy = _grad(I)
        mag = torch.sqrt(gx * gx + gy * gy) * Vi
        ang2 = 2 * torch.atan2(gy, gx)
        del gx, gy
        e_i = _rcorr(mag * mag, Mf, shape)[:oh, :ow].clamp_min(1e-8).contiguous()
        del Mf
        Gi = torch.zeros(shape, dtype=torch.complex64, device=I.device)
        Gi[:H, :W] = torch.polar(mag, ang2)
        del mag, ang2
        tx, ty = _grad(T)
        tmag = torch.sqrt(tx * tx + ty * ty) * M
        Gt = torch.zeros(shape, dtype=torch.complex64, device=I.device)
        Gt[:h, :w] = torch.polar(tmag, 2 * torch.atan2(ty, tx))
        e_t = (tmag * tmag).sum().clamp_min(1e-8)
    Gi = torch.fft.fft2(Gi)
    Gi *= torch.conj(torch.fft.fft2(Gt))
    del Gt
    num = torch.fft.ifft2(Gi).real[:oh, :ow]
    del Gi
    return num / torch.sqrt(e_i * e_t), valid_frac


GRAD_MODE = 0   # sd/kernels/csrc/dsmac_grad.cu accumulation mode (tests/test_kernels_dsmac_grad.py picks it)


def peaks(S, ok, nms_px, k):
    """Greedy NMS over local maxima -> [(y, x)] top-left positions, best first (cre/dsmac.peaks).
    KERNELS["dsmac_peaks"]: the same in sd/kernels/csrc/dsmac_peaks.cu (bit-identical, tests/test_kernels_dsmac.py)."""
    if S.is_cuda and kernels.enabled("dsmac_peaks"):
        return [(int(y), int(x)) for y, x in kernels.load().dsmac_peaks(S, ok, float(nms_px), int(k)).tolist()]
    S = torch.where(ok, S, torch.full_like(S, -1e9))
    r = max(1, int(nms_px))
    # separable (2r+1)^2 max filter: rows then columns, identical to one square max_pool2d at O(r) instead of O(r^2)
    # per pixel (r = half a tile = 128 px when the disc is at the level GSD: 60 s -> < 1 s on the Orin)
    mx = F.max_pool2d(S[None, None], (1, 2 * r + 1), stride=1, padding=(0, r))
    mx = F.max_pool2d(mx, (2 * r + 1, 1), stride=1, padding=(r, 0))[0, 0]
    cand = torch.nonzero((S == mx) & ok)
    if cand.numel() == 0:
        return []
    vals = S[cand[:, 0], cand[:, 1]]
    cand = cand[torch.argsort(vals, descending=True)][:20 * k].cpu().numpy()
    kept = []
    for y, x in cand:
        if all((y - a) ** 2 + (x - b) ** 2 > nms_px * nms_px for a, b in kept):
            kept.append((int(y), int(x)))
            if len(kept) >= k:
                break
    return kept


def template(q, gsd_c):
    """North-up frame resampled to gsd_c: (T float32 0..1, valid bool)."""
    img, val, g = q["image"], q["valid"], float(q["info"]["gsd"])
    s = g / gsd_c
    th, tw = max(8, int(round(img.shape[0] * s))), max(8, int(round(img.shape[1] * s)))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    T = cv2.resize(np.asarray(img, np.float32), (tw, th), interpolation=interp)
    Vt = cv2.resize(val.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
    return T * Vt, Vt


class DSMAC:
    def __init__(self, maps, device="auto", cancel=None):
        from .models import pick_device
        self.maps = maps
        self.device = pick_device(device) if isinstance(device, str) else device
        self.cancel = cancel          # threading.Event from Localiser (code/run's hard deadline)

    def __call__(self, q, g, lat_sc, lon_sc, k, *, erode_border=False, sweep_k=1, max_disc_px=None,
                 export_global_peaks=False, min_gsd=None, max_spx=None, erode_ks=None):
        """Top k DSMAC peaks over the search disc at level g: ([(lat, lon, score)] best first, info).

        When `erode_border=False` and `sweep_k == 1` (default for T8..T11), runs verbatim `orient_scores`.
        When `erode_border=True` or `sweep_k > 1` (T12 B1/B2), runs scale-adaptive erosion and OPT-4
        single-buffer FFT sweep while preserving all CUDA kernels (`render`, `dsmac_grad`, `dsmac_peaks`).
        """
        from . import t12_ops
        sk = int(sweep_k)
        if sk not in t12_ops.SWEEP_GRIDS:
            raise ValueError(f"unsupported DSMAC sweep_k={sweep_k!r}; expected one of {sorted(t12_ops.SWEEP_GRIDS)}")
        pairs = t12_ops.SWEEP_GRIDS[sk]
        use_t12 = bool(erode_border or len(pairs) > 1)
        gsd_c = max(float(g), float(settings.DSMAC_MIN_GSD if min_gsd is None else min_gsd))   # min_gsd: T13 B13
        tile_m = settings.TILE_PX * float(g)
        ce, cn = q["centre_offset_m"]
        R = settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + tile_m / 2
        if max_disc_px is not None and max_disc_px > 0:
            gsd_c = max(gsd_c, (2.0 * R) / float(max_disc_px))

        def run(dev, im, vl, tpl, vt):
            t = lambda a: (a.to(dev, torch.float32) if torch.is_tensor(a)  # noqa: E731
                           else torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(dev))
            if not use_t12:
                s_map, vf = orient_scores(t(im), t(vl), t(tpl), t(vt))
                return s_map, vf, None
            ts_np, m_np = t12_ops.build_sweep_templates(tpl, vt, pairs, erode_border=bool(erode_border),
                                                        erode_ks=erode_ks)
            return t12_ops.orient_scores_sweep_opt(
                t(im), t(vl), [t(x) for x in ts_np], t(m_np), return_best_idx=(len(pairs) > 1), cancel=self.cancel
            )

        spx_over = None   # T13: disc side still above max_spx after the cap loop (logged, reported in info)
        if max_spx and gsd_c < 3.2:   # T13: disc side <= max_spx px (Orin cuFFT: 7,200 px 4.2 s vs 7,290 px 18.9 s)
            for _ in range(8):
                th0, tw0 = template(q, gsd_c)[0].shape
                s_px = int(math.ceil(2 * R / gsd_c)) + max(th0, tw0)
                if s_px <= int(max_spx):
                    break
                gsd_c *= s_px / float(max_spx) * 1.001
            else:   # 8 rounds without a break: check the last gsd_c
                th0, tw0 = template(q, gsd_c)[0].shape
                s_px = int(math.ceil(2 * R / gsd_c)) + max(th0, tw0)
                if s_px > int(max_spx):
                    spx_over = s_px
                    print(f"WARNING: DSMAC disc side {s_px} px > max_spx {int(max_spx)} after 8 rounds "
                          f"(gsd {gsd_c:.3f} m/px); running anyway", file=sys.stderr, flush=True)
        gpu_render = self.device.type == "cuda" and kernels.enabled("render")
        S = best_idx = east = north = pk = None
        th = tw = S_px = 0
        for attempt in range(2):
            T, Vt = template(q, gsd_c)
            th, tw = T.shape
            S_px = int(math.ceil(2 * R / gsd_c)) + max(th, tw)
            img = val = vfrac = ok = None
            if gpu_render:   # KERNELS["render"]: bit-identical to maps.render (tests/test_kernels_render.py)
                try:
                    img, val = self.maps.render_gpu(lat_sc, lon_sc, gsd_c, S_px, S_px, self.device)
                except torch.OutOfMemoryError:
                    img = val = None
                    torch.cuda.empty_cache()
            if img is None:
                img, val = self.maps.render(lat_sc, lon_sc, gsd_c, S_px, S_px)
            if not bool(val.any()) or not Vt.any() or (self.cancel is not None and self.cancel.is_set()):
                return [], {"dsmac_peaks": 0}
            try:
                S, vfrac, best_idx = run(self.device, img, val, T, Vt)
                img = val = None
                if S is None or vfrac is None:
                    return [], {"dsmac_peaks": 0, "dsmac_cancelled": True}
                hh, ww = vfrac.shape
                yy = torch.arange(hh, device=S.device, dtype=torch.float32)[:, None]
                xx = torch.arange(ww, device=S.device, dtype=torch.float32)[None, :]
                east = (xx + tw / 2 - S_px / 2) * gsd_c          # footprint-centre offset from the prior, m
                north = (S_px / 2 - (yy + th / 2)) * gsd_c
                ok = (vfrac >= MIN_VALID) & (east * east + north * north <= R * R)
                del vfrac
                vfrac = None
                pk = peaks(S, ok, 0.5 * tile_m / gsd_c, k)
                del ok
                ok = None
                break
            except torch.OutOfMemoryError:
                # Never fall back to a 15-60 s CPU FFT on Jetson: retry once on GPU at 1.5x coarser GSD, else skip.
                img = val = S = vfrac = best_idx = ok = east = north = pk = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if attempt == 0 and self.device.type == "cuda":
                    gsd_c *= 1.5
                    continue
                return [], {"dsmac_peaks": 0, "dsmac_oom": True, "dsmac_gsd": round(gsd_c, 2), "dsmac_px": S_px}
        if S is None or pk is None:
            return [], {"dsmac_peaks": 0, "dsmac_oom": True}
        if not pk:
            return [], {"dsmac_peaks": 0, "dsmac_gsd": round(gsd_c, 2), "dsmac_px": S_px}
        e = np.array([float(east[0, x]) for _, x in pk])
        n = np.array([float(north[y, 0]) for y, _ in pk])
        lat, lon = geo.local_to_latlon(e, n, lat_sc, lon_sc)
        lat_1d, lon_1d = np.atleast_1d(lat), np.atleast_1d(lon)
        out = [(float(a), float(b), float(S[y, x])) for (y, x), a, b in zip(pk, lat_1d, lon_1d)]
        dinfo = {"dsmac_peaks": len(out), "dsmac_gsd": round(gsd_c, 2), "dsmac_px": S_px}
        if use_t12:
            dinfo["dsmac_sweep_k"] = int(len(pairs))
        if spx_over is not None:
            dinfo["dsmac_spx_over_cap"] = spx_over
        if export_global_peaks:
            from .render_compare_pnp import wgs84_local_to_latlon
            from .ttiers import geodesic_m
            global_uav = []
            max_r = float(settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M)
            for (y, x), la_f, lo_f in zip(pk, lat_1d, lon_1d):
                u_la, u_lo = wgs84_local_to_latlon(-ce, -cn, float(la_f), float(lo_f))
                if geodesic_m(u_la, u_lo, lat_sc, lon_sc) <= max_r:
                    ti = int(best_idx[y, x].item()) if best_idx is not None else 0
                    y_best, s_best = pairs[ti]
                    global_uav.append({
                        "score": float(S[y, x]),
                        "fp_lat": float(la_f),
                        "fp_lon": float(lo_f),
                        "uav_lat": float(u_la),
                        "uav_lon": float(u_lo),
                        "yaw_off_deg": float(y_best),
                        "scale_off": float(s_best),
                    })
            dinfo["global_peaks_uav"] = global_uav[:8]
        return out, dinfo


def interleave(base, extra, k, tile_m, lat0, lon0):
    """il_k: base[0], extra[0], base[1], extra[1], ... for the first k of extra, then the rest of base; greedy NMS at
    NMS_RADIUS_TILES. Entries are (lat, lon, score); returns the kept entries and, for each, its source ("r" / "d")."""
    seq = []
    for i in range(max(len(base), k)):
        if i < len(base):
            seq.append((base[i], "r"))
        if i < min(k, len(extra)):
            seq.append((extra[i], "d"))
    if not seq:
        return [], []
    e, n = geo.approx_offsets_m(np.array([c[0] for c, _ in seq]), np.array([c[1] for c, _ in seq]), lat0, lon0)
    r2 = (settings.NMS_RADIUS_TILES * tile_m) ** 2
    kept = []
    for i in range(len(seq)):
        if all((e[i] - e[j]) ** 2 + (n[i] - n[j]) ** 2 > r2 for j in kept):
            kept.append(i)
    return [seq[i][0] for i in kept], [seq[i][1] for i in kept]


def make_dsmac(maps, device="auto", cancel=None):
    return DSMAC(maps, device, cancel) if settings.DSMAC_INTERLEAVE > 0 else None
