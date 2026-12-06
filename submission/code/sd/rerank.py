"""Handcrafted rerank of the coarse pool: CFOG + RIFT against each candidate tile, fused with the retrieval cosine.

Between retrieval and fine matching (Localiser.candidates). The retrieval keeps its top RERANK_N after NMS (cosine
order), this module reorders them, and the first TOP_K go to fine matching.

Per frame, as fine_tuning/caevl/rerank_handcrafted.py (ref2 defaults, nothing tuned on dev frames):
  query  the full north-up thermal image (sd.query.prepare, before the square stretch) resampled to the candidate
         level's GSD; validity mask closed (7 px) and its border band dropped (3 px)
  tile   the TILE_PX x TILE_PX map render at that level, exactly as build.py embeds it (uint8 / 255)
  CFOG   9 orientation channels; masked NCC over all integer shifts by FFT (Padfield 2012), peak of the NCC
  RIFT   phase-congruency keypoints, MIM descriptors, mutual NN + translation consensus: inlier count
  fuse   RERANK_WEIGHTS-weighted sum of per-frame z-scores of the RERANK_SIGNALS (pipe = -log pool rank, cosine,
         CFOG peak, RIFT inliers); a missing CFOG peak (no valid overlap) counts as the pool's lowest; ties keep the
         pool order. The pool may hold DSMAC peaks interleaved with the retrieval list (sd/dsmac.py).

fine_tuning/caevl README (CAEVL + centring, top 128, test 320 frames): funnel R@16 0.734 -> 0.888, R@32 0.822 ->
0.909 with z(cosine, CFOG, RIFT). That run was numpy on CPU; here the FFT-heavy parts (CFOG NCC, RIFT phase
congruency) run batched in torch (GPU when available), CFOG features and RIFT keypoints / descriptors / matching
run in RERANK_WORKERS threads. Candidates not scored within RERANK_BUDGET_S
keep their cosine and count as the pool's lowest CFOG / RIFT.

Speed-ups that leave the output unchanged (tests/test_rerank_gpu.py, scripts/rerank_equiv.py):
  RERANK_CFOG_GPU        (CUDA) tiles' CFOG features batched in torch, float64 like numpy (cfog_features_torch);
                         RERANK_CFOG_GPU_SHARE of each batch on the GPU, the rest in the CPU threads
  RERANK_CFOG_PIPELINE   CPU features as soon as a batch is rendered, NCC of a batch while the threads do the next
  RERANK_PC_FAST         phase congruency without the per-image float64 quantile, filter re-upload and A transfer
  RERANK_RENDER_THREADS  tiles rendered in threads, each with its own map handles, one batch ahead
  BLAS_THREADS           (sd/blas.py, Localiser) single-threaded OpenBLAS: its locked pool serialised the render's
                         tiny grid products across threads
  the CFOG robust z (median / MAD over all shifts) is no longer computed: the fusion never used it.
"""
import math
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import handcrafted as hc
from . import kernels as _kernels
from . import settings
from .rerank_procs import cfog_task as _rp_cfog, rift_task as _rp_rift

P = dict(cfog_orients=9, cfog_sigma=1.5, rift_scales=4, rift_orients=6, rift_patch=48, rift_tol=3.0, min_overlap=0.5)


def _tensor(a):
    if isinstance(a, torch.Tensor):
        return a
    a = np.ascontiguousarray(a)
    return torch.from_numpy(a.astype(np.float32) if a.dtype == bool else a)


def _masked_median(x, mask):
    """Per-row median of x[row][mask[row]] as np.median (mean of the two middle values); NaN if empty. (B, N)."""
    xs = torch.where(mask, x, torch.full_like(x, math.inf)).sort(1).values
    n = mask.sum(1)
    lo = ((n - 1).clamp(min=0) // 2).unsqueeze(1)
    hi = (n // 2).clamp(max=x.shape[1] - 1).unsqueeze(1)
    med = (xs.gather(1, lo) + xs.gather(1, hi)).squeeze(1) / 2
    return torch.where(n > 0, med, torch.full_like(med, math.nan))


_GAUSS = {}


def _gauss_kernel(sigma, device, dtype):
    """cv2.GaussianBlur(src, (0, 0), sigma)'s kernel for float32 / float64 images: ksize round(8 sigma + 1) | 1."""
    key = (sigma, str(device), dtype)
    if key not in _GAUSS:
        ks = int(round(sigma * 4 * 2 + 1)) | 1
        k = cv2.getGaussianKernel(ks, sigma, cv2.CV_64F if dtype == torch.float64 else cv2.CV_32F).ravel()
        _GAUSS[key] = torch.from_numpy(k.copy()).to(device, dtype)
    return _GAUSS[key]


def cfog_features_torch(grays, valids, device, n_orient=9, sigma=1.5, soft=0.05, dtype=torch.float64):
    """_cfog_features_torch in chunks within RERANK_GPU_CHUNK_MB (its (B*C, 1, H, W+12) padded channels)."""
    B, H, W = np.shape(grays)
    c = _chunk(n_orient * H * (W + 16) * torch.finfo(dtype).bits // 8, device)
    if B <= c:
        return _cfog_features_torch(grays, valids, device, n_orient, sigma, soft, dtype)
    parts = [_cfog_features_torch(grays[a:a + c], valids[a:a + c], device, n_orient, sigma, soft, dtype)
             for a in range(0, B, c)]
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


@torch.inference_mode()
def _cfog_features_torch(grays, valids, device, n_orient=9, sigma=1.5, soft=0.05, dtype=torch.float64):
    """hc.cfog_features for a batch of same-size images: grays (B, H, W) float32, valids (B, H, W) bool (numpy)
    -> ((B, C, H, W) float32 tensor, inner (B, H, W) bool tensor) on `device`.

    The same operations in the same order, in float64 like numpy (its cos(theta) float64 * float32 gradient promotes
    the channels to float64 until the final float32 cast): fill value = numpy mean of the valid pixels (on the CPU),
    central differences with 1 px reflected border (= filter2D [-1, 0, 1], BORDER_REFLECT), |cos gx + sin gy|,
    separable Gaussian (cv2's kernel, reflect-101 border), circular [1/4, 1/2, 1/4] over orientations, channel norm
    summed in numpy's order, median over the inner mask (9x9 erosion, image border not eroded, as cv2.erode).
    Only the blur's float64 rounding differs (cv2 sums the taps with SIMD fused multiply-adds: ~1e-16 relative); on
    CUDA it never reached the float32 output on the dev frames (scripts/rerank_equiv.py: all values bit-identical).
    float32 (dtype) is ~1.5x faster but no longer bit-identical."""
    grays = np.asarray(grays, np.float32)
    valids = np.asarray(valids, bool)
    fill = np.empty_like(grays)
    for b in range(len(grays)):
        v = valids[b]
        fill[b] = np.where(v, grays[b], float(grays[b][v].mean()) if v.any() else 0.0)
    x = torch.from_numpy(fill).to(device)
    v = torch.from_numpy(valids).to(device)
    B, H, W = x.shape
    xp = F.pad(x[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
    gx = (xp[:, 1:-1, 2:] - xp[:, 1:-1, :-2]).to(dtype)[:, None]
    gy = (xp[:, 2:, 1:-1] - xp[:, :-2, 1:-1]).to(dtype)[:, None]
    th = np.arange(n_orient) * np.pi / n_orient
    c = torch.from_numpy(np.cos(th)).to(device, dtype)[None, :, None, None]
    s = torch.from_numpy(np.sin(th)).to(device, dtype)[None, :, None, None]
    ch = (c * gx + s * gy).abs().reshape(B * n_orient, 1, H, W)
    k = _gauss_kernel(sigma, device, dtype)
    r = len(k) // 2
    ch = F.conv2d(F.pad(ch, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    ch = F.conv2d(F.pad(ch, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1)).reshape(B, n_orient, H, W)
    ch = 0.25 * torch.roll(ch, 1, 1) + 0.5 * ch + 0.25 * torch.roll(ch, -1, 1)
    sq = ch * ch
    norm = sq[:, 0]
    for i in range(1, n_orient):                      # numpy's axis-0 sum: one channel after the other
        norm = norm + sq[:, i]
    norm = torch.sqrt(norm)
    e = int(math.ceil(2 * sigma)) + 1
    inner = F.max_pool2d((~v).to(torch.float32)[:, None], 2 * e + 1, 1, e)[:, 0] == 0
    med = _masked_median(norm.reshape(B, -1), inner.reshape(B, -1))
    ref = torch.where(torch.isnan(med), torch.ones_like(med), med)[:, None, None]
    ch = ch / (norm + soft * ref + 1e-12)[:, None]
    ch = torch.where(inner[:, None], ch, torch.zeros_like(ch))
    return ch.to(torch.float32), inner


def query_at_level(q, g):
    """The prepared query's full image and validity mask resampled to g m/px (both axes)."""
    ho, wo = q["image"].shape
    g0 = q["info"]["gsd"]
    w, h = max(8, round(wo * g0 / g)), max(8, round(ho * g0 / g))
    interp = cv2.INTER_AREA if w < wo else cv2.INTER_LINEAR
    img = cv2.resize(q["image"].astype(np.float32), (w, h), interpolation=interp)
    val = cv2.resize(q["valid"].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    return img, val


class TorchNCC:
    """hc.fft_shift_scores for one query against a batch of same-size tiles, in torch. Query spectra once."""

    def __init__(self, Q, Mq, H, W, device, min_overlap=0.5, dtype=torch.float32):
        C, h, w = Q.shape
        self.C, self.device, self.dtype, self.min_overlap = C, device, dtype, min_overlap
        self.Hs, self.Ws = hc.next_fast_len(H + h - 1), hc.next_fast_len(W + w - 1)
        Qm = torch.from_numpy(np.ascontiguousarray(Q * Mq)).to(device, dtype)
        Mqf = torch.from_numpy(Mq.astype(np.float32)).to(device, dtype)
        self.FQ = self._r(Qm)
        self.FQs = self._r(Qm.sum(0))
        self.FQ2 = self._r((Qm * Qm).sum(0))
        self.FMq = self._r(Mqf)
        self.nq = max(1, int(Mq.sum()))
        self.iy = torch.from_numpy(np.arange(-(h - 1), H) % self.Hs).to(device)
        self.ix = torch.from_numpy(np.arange(-(w - 1), W) % self.Ws).to(device)

    def _r(self, x):
        return torch.fft.rfft2(x, s=(self.Hs, self.Ws))

    def _corr(self, Fa, Fb):
        return torch.fft.irfft2(Fa * torch.conj(Fb), s=(self.Hs, self.Ws))

    def _crop(self, x):
        return x[..., self.iy, :][..., self.ix]

    @torch.inference_mode()
    def scores(self, T, Mt):
        """(B, h+H-1, w+W-1) NCC per shift (-inf where the overlap is too small) and the ok mask."""
        T = _tensor(T).to(self.device, self.dtype)
        Mt = _tensor(Mt).to(self.device, self.dtype)
        Tm = T * Mt[:, None]
        FMt = self._r(Mt)
        sTQ = torch.fft.irfft2((self._r(Tm) * torch.conj(self.FQ)[None]).sum(1), s=(self.Hs, self.Ws))
        sT = self._corr(self._r(Tm.sum(1)), self.FMq)
        sT2 = self._corr(self._r((Tm * Tm).sum(1)), self.FMq)
        sQ = self._corr(FMt, self.FQs)
        sQ2 = self._corr(FMt, self.FQ2)
        ov = self._corr(FMt, self.FMq)
        sTQ, sT, sT2, sQ, sQ2, ov = (self._crop(x) for x in (sTQ, sT, sT2, sQ, sQ2, ov))
        ov = torch.round(ov)
        n = torch.clamp(ov * self.C, min=1.0)
        num = sTQ - sT * sQ / n
        den = torch.sqrt(torch.clamp(sT2 - sT * sT / n, min=0) * torch.clamp(sQ2 - sQ * sQ / n, min=0))
        ok = (ov >= self.min_overlap * self.nq) & (den > 1e-9)
        score = torch.where(ok, num / torch.where(den > 1e-9, den, torch.ones_like(den)),
                            torch.full_like(num, -math.inf))
        return score, ok

    def peak(self, T, Mt):
        """(B,) float64 numpy: NCC peak per tile (the score's float32 max, as peaks()), NaN when no shift has
        enough overlap. peaks() without the robust z, which the fusion does not use."""
        c = _chunk(self.C * self.Hs * (self.Ws // 2 + 1) * 8, self.device)       # the (B, C, Hs, Ws/2+1) complex64 tile spectra
        out = []
        for a in range(0, len(T), c):
            score, ok = self.scores(T[a:a + c], Mt[a:a + c])
            pk = score.flatten(1).amax(1).double()
            out.append(torch.where(ok.flatten(1).any(1), pk, torch.full_like(pk, math.nan)).cpu().numpy())
        return np.concatenate(out)

    def peaks(self, T, Mt):
        """[(peak, robust z of the peak)] per tile, as hc.cfog_match (NaN when no shift has enough overlap)."""
        score, ok = self.scores(T, Mt)
        out = []
        for s, k in zip(score, ok):
            if not bool(k.any()):
                out.append((math.nan, math.nan))
                continue
            peak = float(s.max())
            vals = s[k].double()
            med = torch.quantile(vals, 0.5) if vals.numel() <= 16_000_000 else vals.median()
            mad = float(torch.quantile((vals - med).abs(), 0.5)) * 1.4826
            out.append((peak, (peak - float(med)) / mad if mad > 1e-12 else 0.0))
        return out


_FILT = OrderedDict()   # (rows, cols, ...) -> filters; LRU of 2: the tile size and the current frame's query size
                        # (query sizes differ per frame: an unbounded cache grew the GPU memory ~6.5 MB per frame)


def _log_gabor_filters(rows, cols, nscale, norient, mult, device):
    """(O, S, H, W) float32 log-Gabor filters on `device`, cached (the same values phase_congruency_torch builds)."""
    key = (rows, cols, nscale, norient, mult, str(device))
    if key in _FILT:
        _FILT.move_to_end(key)
        return _FILT[key]
    radial, angular = hc.log_gabor_bank(rows, cols, nscale, norient, mult=mult)
    _FILT[key] = torch.from_numpy(np.stack([[(radial[s] * angular[o]).astype(np.float32) for s in range(nscale)]
                                            for o in range(norient)])).to(device)
    while len(_FILT) > 2:
        _FILT.popitem(last=False)
    return _FILT[key]


def _chunk(per_item_bytes, device):
    """Items per GPU call so that no single tensor of per_item_bytes per item exceeds RERANK_GPU_CHUNK_MB (Orin:
    NvMap fails large allocations when memory is fragmented). On CUDA the per-item results do not depend on the
    chunking (tests, scripts/rerank_equiv.py); torch's CPU reductions do, so CPU devices are not chunked."""
    if torch.device(device).type != "cuda":
        return 1 << 30
    return max(1, int(settings.RERANK_GPU_CHUNK_MB * 2 ** 20 // max(1, per_item_bytes)))


def _median_like_quantile(x, mask):
    """torch.quantile(x[r][mask[r]].double(), 0.5) for every row r of x (..., N) float32 at once, bit for bit: the two
    middle values found by a float32 sort (float32 -> float64 is exact and monotonic, so they are the values the
    float64 sort would pick), then quantile's own rank / lerp arithmetic in float64. mask (..., N) bool, rows with
    no True must not occur. -> float64 (...)."""
    xs = torch.where(mask, x, torch.full_like(x, math.inf)).sort(-1).values
    n = mask.sum(-1, keepdim=True).double().expand(*xs.shape[:-1], 1)
    rank = 0.5 * (n - 1)
    below, above = rank.long(), rank.ceil().long()
    return torch.lerp(xs.gather(-1, below).double(), xs.gather(-1, above).double(), rank - below.double())[..., 0]


def phase_congruency_torch(grays, valids, device, nscale=4, norient=6, k=2.0, cutoff=0.5, g=10.0, mult=1.6,
                           fast=False):
    """_phase_congruency_torch in chunks: its largest tensor, the (B, O, S, H, W) complex64 filter responses, stays
    within RERANK_GPU_CHUNK_MB (16 tiles of 256 px: 192 MiB in one piece)."""
    c = _chunk(norient * nscale * grays.shape[1] * grays.shape[2] * 8, device)
    f = _phase_congruency_torch
    if (fast and nscale == 4 and norient == 6 and torch.device(device).type == "cuda"
            and _kernels.enabled("phasecong")):
        f = _phase_congruency_kernel
    out = []
    for a in range(0, len(grays), c):
        out += f(grays[a:a + c], valids[a:a + c], device, nscale, norient, k, cutoff, g, mult, fast)
    return out


# sd/kernels/csrc/phasecong.cu (amode, smode, omode), measured by tests/test_kernels_phasecong.py inside
# team4389:mid2-scipy on real tiles: |z| = hypotf and sequential sums over the 4 scales reproduce torch's abs / sum(2)
# on 100 % (sqrt(re^2+im^2) 89 %, pairwise 58-76 %); over the 6 orientations only torch's 4-accumulator split
# (a0+a4, a1+a5, a2, a3, combined in order) reproduces M on 100 % (sequential 95-99 %).
PC_MODES = (0, 0, 1)


@torch.inference_mode()
def _phase_congruency_kernel(grays, valids, device, nscale=4, norient=6, k=2.0, cutoff=0.5, g=10.0, mult=1.6,
                             fast=True):
    """_phase_congruency_torch(fast=True) with the per-pixel maths after the inverse FFTs in two sd/kernels kernels
    (pc_scales, pc_moments): the same values (tests/test_kernels_phasecong.py). FFTs, filters, the noise median and
    the noise level are the same torch code."""
    ops = _kernels.load()
    amode, smode, omode = PC_MODES
    eps = 1e-4
    B, rows, cols = grays.shape
    filt = _log_gabor_filters(rows, cols, nscale, norient, mult, device)
    x = torch.from_numpy(np.ascontiguousarray(grays, np.float32)).to(device)
    v = torch.from_numpy(np.ascontiguousarray(valids, bool)).to(device)
    nv = v.flatten(1).sum(1)
    fill = torch.where(nv > 0, (x * v).flatten(1).sum(1) / nv.clamp(min=1), torch.zeros_like(nv, dtype=x.dtype))
    img = torch.where(v, x, fill[:, None, None])
    eo = torch.fft.ifft2(torch.fft.fft2(img)[:, None, None] * filt[None])                 # (B, O, S, H, W)
    sumAn, maxAn, energy, an0 = ops.pc_scales(eo.contiguous(), eps, amode, smode)
    del eo
    vm = v.flatten(1)
    vm = torch.where(vm.any(1, keepdim=True), vm, torch.ones_like(vm))
    tau = _median_like_quantile(an0.flatten(2), vm[:, None]).float() / math.sqrt(math.log(4))
    total_tau = (tau * (1 - (1 / mult) ** nscale) / (1 - 1 / mult))[:, :, None, None]
    noise = total_tau * math.sqrt(math.pi / 2) + k * total_tau * math.sqrt((4 - math.pi) / 2)
    ang = torch.arange(norient, device=device, dtype=torch.float32) * math.pi / norient
    M, m, A = ops.pc_moments(sumAn, maxAn, energy, noise.reshape(B, norient).contiguous(),
                             torch.cos(ang).contiguous(), torch.sin(ang).contiguous(), eps, cutoff, g, omode)
    M, m, A = M.cpu().numpy(), m.cpu().numpy(), A.cpu().numpy()
    return [(M[b], m[b], A[b]) for b in range(B)]


@torch.inference_mode()
def _phase_congruency_torch(grays, valids, device, nscale=4, norient=6, k=2.0, cutoff=0.5, g=10.0, mult=1.6,
                            fast=False):
    """hc.phase_congruency for a batch of same-size images (B, H, W) in torch: [(M, m, A)] as numpy float32.

    fast (RERANK_PC_FAST): the same values with less overhead: cached filters, the noise median of all images in one
    float32 sort (_median_like_quantile) instead of a float64 torch.quantile per image, and the maximum-index map
    A.argmax(0) (first maximum, as numpy) on the GPU: [(M, m, mim uint8)], which hc.rift_from_pc accepts for A."""
    eps = 1e-4
    B, rows, cols = grays.shape
    if fast:
        filt = _log_gabor_filters(rows, cols, nscale, norient, mult, device)
    else:
        radial, angular = hc.log_gabor_bank(rows, cols, nscale, norient, mult=mult)
        filt = torch.from_numpy(np.stack([[(radial[s] * angular[o]).astype(np.float32) for s in range(nscale)]
                                          for o in range(norient)])).to(device)           # (O, S, H, W)
    x = torch.from_numpy(np.ascontiguousarray(grays, np.float32)).to(device)
    v = torch.from_numpy(np.ascontiguousarray(valids, bool)).to(device)
    nv = v.flatten(1).sum(1)
    fill = torch.where(nv > 0, (x * v).flatten(1).sum(1) / nv.clamp(min=1), torch.zeros_like(nv, dtype=x.dtype))
    img = torch.where(v, x, fill[:, None, None])
    eo = torch.fft.ifft2(torch.fft.fft2(img)[:, None, None] * filt[None])                 # (B, O, S, H, W)
    an = eo.abs()
    sumAn, maxAn = an.sum(2), an.amax(2)
    sumE, sumO = eo.real.sum(2), eo.imag.sum(2)
    if fast:                               # noise level from the smallest scale, over valid pixels (all if none)
        vm = v.flatten(1)
        vm = torch.where(vm.any(1, keepdim=True), vm, torch.ones_like(vm))
        tau = _median_like_quantile(an[:, :, 0].flatten(2), vm[:, None]).float() / math.sqrt(math.log(4))
    else:
        tau = torch.empty(B, norient, device=device)
        for b in range(B):
            sel = an[b, :, 0][:, v[b]] if bool(v[b].any()) else an[b, :, 0].flatten(1)
            tau[b] = torch.quantile(sel.double(), 0.5, dim=1).float() / math.sqrt(math.log(4))
    xe = torch.sqrt(sumE ** 2 + sumO ** 2) + eps
    me, mo = (sumE / xe)[:, :, None], (sumO / xe)[:, :, None]
    e, od = eo.real, eo.imag
    energy = (e * me + od * mo - (e * mo - od * me).abs()).sum(2)                          # (B, O, H, W)
    total_tau = (tau * (1 - (1 / mult) ** nscale) / (1 - 1 / mult))[:, :, None, None]
    noise = total_tau * math.sqrt(math.pi / 2) + k * total_tau * math.sqrt((4 - math.pi) / 2)
    energy = torch.clamp(energy - noise, min=0)
    width = (sumAn / (maxAn + eps) - 1) / (nscale - 1)
    weight = 1.0 / (1.0 + torch.exp((cutoff - width) * g))
    pc = weight * energy / (sumAn + eps)
    ang = torch.arange(norient, device=device, dtype=torch.float32) * math.pi / norient
    c, s_ = torch.cos(ang)[None, :, None, None], torch.sin(ang)[None, :, None, None]
    covx = ((pc * c) ** 2).sum(1) / (norient / 2)
    covy = ((pc * s_) ** 2).sum(1) / (norient / 2)
    covxy = (pc ** 2 * c * s_).sum(1) * (4 / norient)
    denom = torch.sqrt(covxy ** 2 + (covx - covy) ** 2) + eps
    M, m = (covy + covx + denom) / 2, (covy + covx - denom) / 2
    A = sumAn.argmax(1).to(torch.uint8) if fast else sumAn
    M, m, A = M.cpu().numpy(), m.cpu().numpy(), A.cpu().numpy()
    return [(M[b], m[b], A[b]) for b in range(B)]


def zscores(v):
    v = np.asarray(v, np.float64)
    sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)


def fuse(signals, weights=None):
    """Order (indices into the pool) by the weighted sum of per-frame z-scores (equal weights by default); NaN ->
    the signal's lowest value in the pool; ties keep the pool order."""
    weights = [1.0] * len(signals) if weights is None else list(weights)
    total = None
    for v, w in zip(signals, weights):
        v = np.asarray(v, np.float64)
        fin = np.isfinite(v)
        v = np.where(fin, v, v[fin].min() if fin.any() else 0.0)
        z = w * zscores(v)
        total = z if total is None else total + z
    return sorted(range(len(total)), key=lambda i: (-total[i], i)), total


class HandcraftedReranker:
    def __init__(self, maps, device="auto", cancel=None):
        from .models import pick_device
        self.maps = maps
        self.cancel = cancel          # threading.Event from Localiser: code/run's hard deadline passed, stop scoring
        self.device = pick_device(device) if isinstance(device, str) else device
        self.signals = tuple(settings.RERANK_SIGNALS)
        bad = set(self.signals) - {"pipe", "cos", "cfog", "rift"}
        if bad:
            raise ValueError(f"RERANK_SIGNALS: unknown {sorted(bad)}")
        self.weights = tuple(float(w) for w in settings.RERANK_WEIGHTS)
        if len(self.weights) != len(self.signals):
            raise ValueError(f"RERANK_WEIGHTS {self.weights} does not match RERANK_SIGNALS {self.signals}")
        self.pool = ThreadPoolExecutor(max(1, int(settings.RERANK_WORKERS)))
        self.cfog_gpu = bool(settings.RERANK_CFOG_GPU) and self.device.type == "cuda"
        # tiles rendered in RERANK_RENDER_THREADS threads, each with its own map handles (MapSet.clone); 0 = on the
        # calling thread with `maps` (also for map sets that cannot be cloned)
        nr = int(settings.RERANK_RENDER_THREADS) if hasattr(maps, "clone") else 0
        self.rpool = ThreadPoolExecutor(nr) if nr > 0 else None
        self._local = threading.local()
        # RERANK_PROCS > 0: RIFT and the CPU share of CFOG in worker processes (sd/rerank_procs.py), same functions on
        # the same arrays through shared memory; the threads above held the GIL (1.47 of 4 cores busy on the Orin)
        self.procs = None
        if int(settings.RERANK_PROCS) > 0:
            import atexit
            from .rerank_procs import Procs
            B = max(1, int(settings.RERANK_BATCH))
            n_tiles = max(int(settings.RERANK_N), int(settings.TOP_K), 64)
            self.procs = Procs(int(settings.RERANK_PROCS), n_tiles, int(settings.TILE_PX),
                               n_feat=n_tiles, n_orient=P["cfog_orients"])
            atexit.register(self.procs.close)

    def close(self):
        if self.procs is not None:
            try:
                self.procs.close()
            finally:
                self.procs = None
        if self.rpool is not None:
            try:
                self.rpool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        try:
            self.pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass

    def _pc(self, grays, valids):
        return phase_congruency_torch(grays, valids, self.device, P["rift_scales"], P["rift_orients"],
                                      fast=bool(settings.RERANK_PC_FAST))

    def _tile(self, lat, lon, g, maps=None):
        T = settings.TILE_PX
        if self.device.type == "cuda" and _kernels.enabled("rerank_render"):   # bit-identical (equiv_rerank.py)
            im, m = (maps or self.maps).render_gpu(lat, lon, g, T, T, self.device)
            im, m = im.cpu().numpy(), m.cpu().numpy()
        else:
            im, m = (maps or self.maps).render(lat, lon, g, T, T)
        return (np.rint(im * 255) / 255).astype(np.float32), hc.clean_mask(m.astype(bool), 7, 3)

    def _tile_thread(self, lat, lon, g):
        maps = getattr(self._local, "maps", None)
        if maps is None:
            maps = self._local.maps = self.maps.clone()
        return self._tile(lat, lon, g, maps)

    def __call__(self, q, g, cands, deadline=None, weights=None):
        """(cands reordered, info). cands: [(lat, lon, cosine)] in cosine order, as Localiser.candidates.
        weights: per-call RERANK_WEIGHTS (same order as RERANK_SIGNALS); None = the configured ones (T13 B13)."""
        t0 = time.time()
        t_end = t0 + settings.RERANK_BUDGET_S
        if deadline is not None:
            t_end = min(t_end, float(deadline))
        n = len(cands)
        if n < 2:
            return cands, {"rerank_n": n}
        qimg, qval = query_at_level(q, g)
        qv = hc.clean_mask(qval, 7, 3)
        use_cfog, use_rift = "cfog" in self.signals, "rift" in self.signals
        Qf, qin = hc.cfog_features(qimg, qv, P["cfog_orients"], P["cfog_sigma"]) if use_cfog else (None, None)
        pq = dq = None
        if use_rift:
            pq, dq = hc.rift_from_pc(qimg, qv, *self._pc(qimg[None], qv[None])[0], P["rift_orients"], P["rift_patch"])
        pr = self.procs
        use_procs = (pr is not None and use_rift and bool(settings.RERANK_PC_FAST)
                     and pr.fits(n, n, pq, dq))
        nq = pr.set_query(pq, dq) if use_procs else 0
        a = pr.a if use_procs else None
        slot_of = {}
        # rendered batch by batch, just before the batch is scored (render threads: one batch ahead), so tiles the
        # budget never reaches cost nothing; rasterio dataset handles are not thread-safe: one set per render thread
        tiles = [None] * n
        B = max(1, int(settings.RERANK_BATCH))
        feats, rift, cfog = [None] * n, np.full(n, math.nan), np.full(n, math.nan)
        gpu_cfog = use_cfog and self.cfog_gpu
        tm = dict.fromkeys(("render", "pc", "cfog", "wait"), 0.0)   # main-thread seconds per stage

        stop = lambda: time.time() > t_end or (self.cancel is not None and self.cancel.is_set())  # noqa: E731

        def work(i, pc):
            if stop():
                return i, None, math.nan
            tg, tv = tiles[i]
            feat = hc.cfog_features(tg, tv, P["cfog_orients"], P["cfog_sigma"]) if cpu_split else None
            inl = math.nan
            if pc is not None:
                pt, dt = hc.rift_from_pc(tg, tv, *pc, P["rift_orients"], P["rift_patch"])
                inl = float(hc.rift_match(pq, dq, pt, dt, P["rift_tol"])[0])
            return i, feat, inl

        def cfog_work(i):
            if stop():
                return None
            return hc.cfog_features(*tiles[i], P["cfog_orients"], P["cfog_sigma"])

        def ncc_batch(idx):        # NCC on the GPU for the tiles of idx whose CPU features exist
            done = [i for i in idx if feats[i] is not None]
            if done:
                cfog[done] = ncc.peak(np.stack([feats[i][0] for i in done]), np.stack([feats[i][1] for i in done]))

        # Where each batch's CFOG features are computed:
        #   RERANK_CFOG_GPU, share 1      all on the GPU (cfog_features_torch), NCC right away
        #   RERANK_CFOG_GPU, 0 < share < 1  the first share of the batch on the GPU, the rest as CPU thread tasks;
        #                                 one NCC call for the whole batch once the CPU part is done (next batch)
        #   CPU, RERANK_CFOG_PIPELINE     all as CPU thread tasks right after the render, NCC per batch as above
        #   CPU, no pipeline (as before)  inside the RIFT task, NCC of everything at the end
        # The NCC always sees the same batches of RERANK_BATCH tiles, so the peaks do not depend on the split.
        share = min(1.0, max(0.0, float(settings.RERANK_CFOG_GPU_SHARE))) if gpu_cfog else 0.0
        pipe = use_cfog and (share < 1.0) and (gpu_cfog or bool(settings.RERANK_CFOG_PIPELINE))
        cpu_split = use_cfog and not gpu_cfog and not pipe
        futs, ncc, cfut, pending = [], None, {}, []
        dt_feat = getattr(torch, settings.RERANK_CFOG_DTYPE)

        def drain(batches):
            t = time.time()
            for idx, ng, Tf, tin in batches:
                if self.cancel is not None and self.cancel.is_set():
                    for i in idx[ng:]:
                        f = cfut.pop(i, None)
                        if f is not None and not f.cancel():
                            try:
                                f.result()
                            except Exception:
                                pass
                    continue
                for i in idx[ng:]:
                    r = cfut.pop(i).result()
                    if use_procs:
                        s_ = slot_of[i]
                        r = (a["feat"][s_].copy(), a["inner"][s_].copy()) if r[1] else None
                    feats[i] = r
                if self.cancel is not None and self.cancel.is_set():
                    continue
                cpu = [i for i in idx[ng:] if feats[i] is not None]
                Ts, Ms = ([Tf], [tin]) if ng else ([], [])
                if cpu:
                    Ts.append(torch.from_numpy(np.stack([feats[i][0] for i in cpu])).to(self.device))
                    Ms.append(torch.from_numpy(np.stack([feats[i][1] for i in cpu])).to(self.device))
                if Ts:
                    cfog[idx[:ng] + cpu] = ncc.peak(torch.cat(Ts), torch.cat(Ms))
            tm["cfog"] += time.time() - t

        rfut = {}

        def prefetch(b):
            for i in range(b, min(b + B, n)) if self.rpool is not None else ():
                if i not in rfut:
                    rfut[i] = self.rpool.submit(self._tile_thread, cands[i][0], cands[i][1], g)

        try:
            prefetch(0)
            for b in range(0, n, B):   # phase congruency of a batch on the GPU while the CPU threads work on the last
                if stop():
                    break
                idx = list(range(b, min(b + B, n)))
                t = time.time()
                prefetch(b + B)
                for i in idx:
                    tiles[i] = rfut.pop(i).result() if i in rfut else self._tile(cands[i][0], cands[i][1], g)
                grays, valids = np.stack([tiles[i][0] for i in idx]), np.stack([tiles[i][1] for i in idx])
                if use_procs:                       # the batch's tiles into their shared-memory slots (b .. b + len)
                    a["gray"][b:b + len(idx)] = grays
                    a["valid"][b:b + len(idx)] = valids
                tm["render"] += time.time() - t
                if use_cfog and ncc is None:
                    ncc = TorchNCC(Qf, qin, *grays.shape[1:], self.device, P["min_overlap"])
                ng = int(round(share * len(idx)))
                if pipe:
                    if use_procs:
                        for i in idx[ng:]:
                            slot_of[i] = len(slot_of)
                            cfut[i] = pr.pool.submit(_rp_cfog, i, slot_of[i], P["cfog_orients"], P["cfog_sigma"], t_end)
                    else:
                        cfut.update((i, self.pool.submit(cfog_work, i)) for i in idx[ng:])
                t = time.time()
                pcs = self._pc(grays, valids) if use_rift else [None] * len(idx)
                tm["pc"] += time.time() - t
                if use_procs and not cpu_split:
                    for i, pc in zip(idx, pcs):
                        a["M"][i], a["m"][i], a["mim"][i] = pc
                        futs.append(pr.pool.submit(_rp_rift, i, nq, P["rift_tol"], P["rift_orients"], P["rift_patch"],
                                                   t_end))
                else:
                    futs += [self.pool.submit(work, i, pc) for i, pc in zip(idx, pcs)]
                Tf = tin = None
                if ng:                 # CFOG features (+ NCC if all on the GPU) while the threads do the batch's RIFT
                    t = time.time()
                    Tf, tin = cfog_features_torch(grays[:ng], valids[:ng], self.device, P["cfog_orients"],
                                                  P["cfog_sigma"], dtype=dt_feat)
                    if not pipe:
                        cfog[idx] = ncc.peak(Tf, tin)
                    tm["cfog"] += time.time() - t
                if pipe:
                    drain(pending)
                    pending = [(idx, ng, Tf, tin)]
            for i in list(rfut):
                f = rfut.pop(i)
                if not f.cancel():
                    try:
                        f.result()
                    except Exception:
                        pass
            drain(pending)
            for i in list(cfut):        # tasks of batches never drained (the loop stopped early): none may outlive the frame
                f = cfut.pop(i)
                if not f.cancel():
                    f.result()
            t = time.time()
            if use_procs and self.cancel is not None and self.cancel.is_set():
                for f in futs:
                    f.cancel()
            for f in futs:
                if f.cancelled():
                    continue
                r = f.result()
                i, feat, inl = r if len(r) == 3 else (r[0], None, r[1])
                rift[i] = inl
                if cpu_split:
                    feats[i] = feat
            tm["wait"] += time.time() - t
        finally:
            # Guarantee no render/CFOG/RIFT future outlives this frame on exception or early cancel.
            for i in list(rfut):
                f = rfut.pop(i)
                if not f.cancel():
                    try:
                        f.result()
                    except Exception:
                        pass
            for i in list(cfut):
                f = cfut.pop(i)
                if not f.cancel():
                    try:
                        f.result()
                    except Exception:
                        pass
            for f in futs:
                if not f.done() and not f.cancel():
                    try:
                        f.result()
                    except Exception:
                        pass
        if cpu_split:
            t = time.time()
            done = [i for i in range(n) if feats[i] is not None]
            for b in range(0, len(done), B):
                ncc_batch(done[b:b + B])
            tm["cfog"] += time.time() - t
        sig = {"pipe": -np.log(np.arange(1, n + 1, dtype=np.float64)),
               "cos": np.array([c[2] for c in cands], np.float64), "cfog": cfog, "rift": rift}
        self.last_signals = sig            # for scripts/rerank_equiv.py and the tests
        order, total = fuse([sig[s] for s in self.signals], self.weights if weights is None else weights)
        info = {"rerank_n": n, "rerank_s": round(time.time() - t0, 3),
                "rerank_scored": int(np.isfinite(cfog).sum() if use_cfog else np.isfinite(rift).sum()),
                "rerank_from": [int(i) for i in order[:settings.TOP_K]],
                "rerank_t": {k: round(v, 3) for k, v in tm.items()}}
        return [cands[i] for i in order], info


def make_reranker(maps, device="auto", cancel=None):
    if settings.RERANK == "none":
        return None
    if settings.RERANK == "handcrafted":
        return HandcraftedReranker(maps, device, cancel)
    raise ValueError(f"RERANK = {settings.RERANK!r}: expected 'none' or 'handcrafted'")
