"""Batched torch port of the FFT-heavy parts of handcrafted_ref.py (CFOG features, masked-NCC shift search,
RIFT phase congruency), with the same maths and defaults. FAST keypoints / MIM histograms stay on the CPU
(`rift_from_pc`, picklable, for a process pool); `rift_match` is reused from handcrafted_ref unchanged.

Public API: GpuMatcher(prep_query, cfog_batch, pc_batch), rift_from_pc, bench.
"""
import math
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import handcrafted_ref as ref
from .handcrafted_ref import clean_mask, rift_match  # noqa: F401  (re-exported)
from .rift_cpu import rift_from_pc  # noqa: F401  (torch-free module, re-exported)


# ------------------------------------------------------------------------------------------------ helpers
def _masked_median(x, mask):
    """Per-row median of x[row][mask[row]] (average of the two middle values, like np.median); NaN if empty.
    x, mask: (B, N)."""
    xs = torch.where(mask, x, torch.full_like(x, float("inf"))).sort(1).values
    n = mask.sum(1)
    lo = ((n - 1).clamp(min=0) // 2).unsqueeze(1)
    hi = (n // 2).clamp(max=x.shape[1] - 1).unsqueeze(1)
    med = (xs.gather(1, lo) + xs.gather(1, hi)).squeeze(1) / 2
    return torch.where(n > 0, med, torch.full_like(med, float("nan")))


def _gauss1d(sigma, device):
    # cv2.GaussianBlur(float32, (0,0), sigma) uses ksize = round(sigma*4*2+1)|1
    ks = int(round(sigma * 4 * 2 + 1)) | 1
    return torch.from_numpy(cv2.getGaussianKernel(ks, sigma, cv2.CV_32F).ravel().copy()).to(device)


def _blur(x, k):
    """Separable Gaussian blur with reflect-101 borders (cv2 default). x (N,1,H,W)."""
    r = len(k) // 2
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))


def _erode(valid, r):
    """cv2.erode with a (2r+1)^2 box; image border does not erode. valid (B,H,W) bool."""
    if r <= 0:
        return valid
    inv = (~valid).float().unsqueeze(1)
    return (F.max_pool2d(inv, 2 * r + 1, 1, r) == 0).squeeze(1)


def _cfog_features_t(gray, valid, n_orient=9, sigma=1.5, soft=0.05):
    """gray (B,H,W) f32, valid (B,H,W) bool tensors -> ((B,C,H,W) f32, inner (B,H,W) bool)."""
    dev = gray.device
    cnt = valid.sum((1, 2))
    mean = torch.where(valid, gray, torch.zeros_like(gray)).sum((1, 2), dtype=torch.float64) / cnt.clamp(min=1)
    g = torch.where(valid, gray, mean.float().view(-1, 1, 1))
    gp = F.pad(g.unsqueeze(1), (1, 1, 1, 1), mode="replicate")      # BORDER_REFLECT, 1px
    gx = (gp[..., 1:-1, 2:] - gp[..., 1:-1, :-2])[:, 0]
    gy = (gp[..., 2:, 1:-1] - gp[..., :-2, 1:-1])[:, 0]
    th = torch.from_numpy(np.arange(n_orient) * np.pi / n_orient).to(dev)
    c, s = torch.cos(th).float().view(1, -1, 1, 1), torch.sin(th).float().view(1, -1, 1, 1)
    ch = (c * gx[:, None] + s * gy[:, None]).abs()
    B, C, H, W = ch.shape
    ch = _blur(ch.reshape(B * C, 1, H, W), _gauss1d(sigma, dev)).reshape(B, C, H, W)
    ch = 0.25 * torch.roll(ch, 1, 1) + 0.5 * ch + 0.25 * torch.roll(ch, -1, 1)
    norm = torch.sqrt((ch ** 2).sum(1))
    inner = _erode(valid, int(math.ceil(2 * sigma)) + 1)
    med = _masked_median(norm.reshape(B, -1), inner.reshape(B, -1))
    refv = torch.where(torch.isnan(med), torch.ones_like(med), med).view(-1, 1, 1)
    ch = ch / (norm + soft * refv + 1e-12).unsqueeze(1)
    ch = ch * inner.unsqueeze(1)
    return ch.float(), inner


def _next_fast_len(n):
    from scipy import fft as sfft
    return sfft.next_fast_len(n, True)


# ------------------------------------------------------------------------------------------------ matcher
class GpuMatcher:
    def __init__(self, device="cuda", corr_dtype=torch.float32, chunk=16):
        if isinstance(device, str) and device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.cdtype = corr_dtype      # dtype of the correlation sums (float32 matches the float32 ref to ~5e-6 and is 3x faster than float64)
        self.chunk = chunk
        self._banks = {}

    # ---- CFOG
    def prep_query(self, gray, valid):
        t = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a)).to(self.device, dt)[None]
        Qf, qin = _cfog_features_t(t(gray, torch.float32), t(valid, torch.bool))
        return dict(Qf=Qf[0], Mq=qin[0], qcache={}, nq=max(1, int(qin.sum())))

    def _qspectra(self, q, Hs, Ws):
        key = (Hs, Ws)
        qc = q["qcache"].get(key)
        if qc is None:
            dt = self.cdtype
            Mq = q["Mq"].to(dt)
            Qm = q["Qf"].to(dt) * Mq
            r = lambda x: torch.fft.rfft2(x, s=(Hs, Ws))
            qc = dict(FQ=r(Qm), FQs=r(Qm.sum(0)), FQ2=r((Qm * Qm).sum(0)), FMq=r(Mq))
            q["qcache"][key] = qc
        return qc

    @torch.no_grad()
    def cfog_batch(self, q, tiles_gray, tiles_valid, min_overlap=0.5):
        B = len(tiles_gray)
        peak, z, shift = (np.full(B, np.nan), np.full(B, np.nan), np.full((B, 2), np.nan))
        for a in range(0, B, self.chunk):
            sl = slice(a, a + self.chunk)
            p, zz, s = self._cfog_chunk(q, tiles_gray[sl], tiles_valid[sl], min_overlap)
            peak[sl], z[sl], shift[sl] = p, zz, s
        return peak, z, shift

    def _cfog_chunk(self, q, tg, tv, min_overlap):
        dev, dt = self.device, self.cdtype
        tg = torch.from_numpy(np.ascontiguousarray(tg, dtype=np.float32)).to(dev)
        tv = torch.from_numpy(np.ascontiguousarray(tv)).to(dev)
        T, Mt = _cfog_features_t(tg, tv)
        B, C, H, W = T.shape
        _, h, w = q["Qf"].shape
        Hs, Ws = _next_fast_len(H + h - 1), _next_fast_len(W + w - 1)
        qc = self._qspectra(q, Hs, Ws)
        r = lambda x: torch.fft.rfft2(x, s=(Hs, Ws))
        irf = lambda x: torch.fft.irfft2(x, s=(Hs, Ws))
        corr = lambda Fa, Fb: irf(Fa * Fb.conj())
        Mtd = Mt.to(dt)
        Tm = T.to(dt) * Mtd.unsqueeze(1)
        sTQ = irf((r(Tm) * qc["FQ"].conj()).sum(1))
        sT = corr(r(Tm.sum(1)), qc["FMq"])
        sT2 = corr(r((Tm * Tm).sum(1)), qc["FMq"])
        FMt = r(Mtd)
        sQ = corr(FMt, qc["FQs"])
        sQ2 = corr(FMt, qc["FQ2"])
        ov = corr(FMt, qc["FMq"])
        dys = torch.arange(-(h - 1), H, device=dev)
        dxs = torch.arange(-(w - 1), W, device=dev)
        iy, ix = dys % Hs, dxs % Ws
        sTQ, sT, sT2, sQ, sQ2, ov = (x[:, iy][:, :, ix] for x in (sTQ, sT, sT2, sQ, sQ2, ov))
        ov = torch.round(ov)
        n = torch.clamp(ov * C, min=1.0)
        num = sTQ - sT * sQ / n
        den = torch.sqrt(torch.clamp(sT2 - sT * sT / n, min=0) * torch.clamp(sQ2 - sQ * sQ / n, min=0))
        ok = (ov >= min_overlap * q["nq"]) & (den > 1e-9)
        score = torch.where(ok, num / torch.where(den > 1e-9, den, torch.ones_like(den)),
                            torch.full_like(den, float("-inf")))
        nW = score.shape[2]
        flat = score.reshape(B, -1)
        okf = ok.reshape(B, -1)
        best = flat.argmax(1)
        pk = flat.gather(1, best[:, None])[:, 0]
        med = _masked_median(flat, okf)
        mad = _masked_median((flat - med[:, None]).abs(), okf) * 1.4826
        zz = torch.where(mad > 1e-12, (pk - med) / mad.clamp(min=1e-12), torch.zeros_like(pk))
        sx = dxs[best % nW].double()
        sy = dys[best // nW].double()
        has = okf.any(1)
        nan = torch.full_like(pk, float("nan"))
        pk, zz = torch.where(has, pk, nan), torch.where(has, zz, nan)
        sx = torch.where(has, sx, nan.double())
        sy = torch.where(has, sy, nan.double())
        return (pk.double().cpu().numpy(), zz.double().cpu().numpy(),
                torch.stack([sx, sy], 1).cpu().numpy())

    # ---- RIFT phase congruency
    def _bank(self, H, W, nscale, norient, mult):
        key = (H, W, nscale, norient, mult)
        if key not in self._banks:
            radial, angular = ref.log_gabor_bank(H, W, nscale, norient, mult=mult)
            f = np.stack([np.stack([(radial[s] * angular[o]).astype(np.float32) for s in range(nscale)])
                          for o in range(norient)])
            self._banks[key] = torch.from_numpy(f).to(self.device)
        return self._banks[key]

    @torch.no_grad()
    def pc_batch(self, grays, valids, nscale=4, norient=6, k=2.0, cutoff=0.5, g=10.0, mult=1.6, chunk=None):
        """(M, m, mim): float32 (B,H,W) maximum / minimum moment and uint8 (B,H,W) argmax-orientation map."""
        chunk = chunk or 2 * self.chunk
        if len(grays) == 0:
            H, W = np.shape(grays)[1:] if np.ndim(grays) == 3 else (0, 0)
            return (np.zeros((0, H, W), np.float32), np.zeros((0, H, W), np.float32), np.zeros((0, H, W), np.uint8))
        out = [self._pc_chunk(grays[a:a + chunk], valids[a:a + chunk], nscale, norient, k, cutoff, g, mult)
               for a in range(0, len(grays), chunk)]
        return tuple(np.concatenate([o[i] for o in out]) for i in range(3))

    def _pc_chunk(self, grays, valids, nscale, norient, k, cutoff, g, mult):
        dev = self.device
        eps = 1e-4
        gray = torch.from_numpy(np.ascontiguousarray(grays, dtype=np.float32)).to(dev)
        valid = torch.from_numpy(np.ascontiguousarray(valids)).to(dev)
        B, H, W = gray.shape
        cnt = valid.sum((1, 2))
        mean = (torch.where(valid, gray, torch.zeros_like(gray)).sum((1, 2), dtype=torch.float64) / cnt.clamp(min=1)).float()
        img = torch.where(valid, gray, mean.view(-1, 1, 1))
        bank = self._bank(H, W, nscale, norient, mult)
        IM = torch.fft.fft2(img)
        medmask = torch.where((cnt > 0).view(-1, 1), valid.reshape(B, -1), torch.ones_like(valid.reshape(B, -1)))
        covx, covy, covxy = (torch.zeros_like(img) for _ in range(3))
        A = torch.zeros(B, norient, H, W, device=dev)
        total_mult = (1 - (1 / mult) ** nscale) / (1 - 1 / mult)
        for o in range(norient):
            ang = o * np.pi / norient
            eo = torch.fft.ifft2(IM[:, None] * bank[o][None])           # (B, S, H, W) complex
            an = eo.abs()
            sumAn = an.sum(1)
            sumE = eo.real.sum(1)
            sumO = eo.imag.sum(1)
            maxAn = an.amax(1)
            tau = _masked_median(an[:, 0].reshape(B, -1), medmask).double() / math.sqrt(math.log(4))
            A[:, o] = sumAn
            xe = torch.sqrt(sumE ** 2 + sumO ** 2) + eps
            me, mo = sumE / xe, sumO / xe
            e, od = eo.real, eo.imag
            energy = (e * me[:, None] + od * mo[:, None] - (e * mo[:, None] - od * me[:, None]).abs()).sum(1)
            total_tau = tau * total_mult
            noise = (total_tau * math.sqrt(math.pi / 2) + k * total_tau * math.sqrt((4 - math.pi) / 2))
            energy = torch.clamp(energy - noise.float().view(-1, 1, 1), min=0)
            width = (sumAn / (maxAn + eps) - 1) / (nscale - 1)
            weight = 1.0 / (1.0 + torch.exp((cutoff - width) * g))
            pc = weight * energy / (sumAn + eps)
            covx += (pc * math.cos(ang)) ** 2
            covy += (pc * math.sin(ang)) ** 2
            covxy += pc ** 2 * math.cos(ang) * math.sin(ang)
        covx /= norient / 2
        covy /= norient / 2
        covxy *= 4 / norient
        denom = torch.sqrt(covxy ** 2 + (covx - covy) ** 2) + eps
        M = (covy + covx + denom) / 2
        m = (covy + covx - denom) / 2
        mim = A.argmax(1).to(torch.uint8)
        return M.cpu().numpy(), m.cpu().numpy(), mim.cpu().numpy()


# ------------------------------------------------------------------------------------------------ synthetic + bench
def synth_tile(rng, size=256):
    """Selftest-style scene: blurred noise plus random filled rectangles."""
    base = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), 4)
    base = cv2.normalize(base, None, 0, 1, cv2.NORM_MINMAX)
    blobs = np.zeros((size, size), np.float32)
    for _ in range(40):
        x, y, w, h = rng.integers(0, size - 26, 4)
        cv2.rectangle(blobs, (int(x), int(y)), (int(x + w % 40 + 5), int(y + h % 40 + 5)), float(rng.random()), -1)
    return np.clip(0.4 * base + 0.6 * blobs, 0, 1).astype(np.float32)


def bench(n_candidates=64, device="cuda"):
    """Per-candidate milliseconds. Ref paths run single-threaded."""
    cv2.setNumThreads(1)
    nt = torch.get_num_threads()
    torch.set_num_threads(1)
    rng = np.random.default_rng(1)
    big = synth_tile(rng, 320)
    qimg = np.clip(1 - cv2.GaussianBlur(big[20:212, 30:222], (0, 0), 0.8), 0, 1).astype(np.float32)
    qv = np.ones(qimg.shape, bool)
    tiles = np.stack([synth_tile(rng) for _ in range(n_candidates)])
    tv = np.ones(tiles.shape, bool)
    out = {}
    cvq = clean_mask(qv, 7, 3)
    cv_t = [clean_mask(v, 7, 3) for v in tv]

    t0 = time.perf_counter()
    Qf, qin = ref.cfog_features(qimg, cvq)
    out["ref_cfog_query_ms"] = (time.perf_counter() - t0) * 1e3
    qc = {}
    t0 = time.perf_counter()
    for t, v in zip(tiles, cv_t):
        Tf, tin = ref.cfog_features(t, v)
        ref.cfog_match(Qf, qin, Tf, tin, qcache=qc)
    out["ref_cfog_ms"] = (time.perf_counter() - t0) * 1e3 / n_candidates

    pq, dq = ref.rift_features(qimg, cvq)
    t0 = time.perf_counter()
    for t, v in zip(tiles, cv_t):
        pt, dt = ref.rift_features(t, v)
        rift_match(pq, dq, pt, dt)
    out["ref_rift_ms"] = (time.perf_counter() - t0) * 1e3 / n_candidates
    torch.set_num_threads(nt)

    gm = GpuMatcher(device)
    sync = torch.cuda.synchronize if gm.device.type == "cuda" else (lambda: None)
    q = gm.prep_query(qimg, cvq)
    gm.cfog_batch(q, tiles[:4], np.stack(cv_t[:4]))                      # warm-up
    gm.pc_batch(tiles[:4], np.stack(cv_t[:4]))
    sync()
    t0 = time.perf_counter()
    gm.cfog_batch(q, tiles, np.stack(cv_t))
    sync()
    out["gpu_cfog_ms"] = (time.perf_counter() - t0) * 1e3 / n_candidates
    t0 = time.perf_counter()
    M, m, mim = gm.pc_batch(tiles, np.stack(cv_t))
    sync()
    out["gpu_pc_ms"] = (time.perf_counter() - t0) * 1e3 / n_candidates
    cv2.setNumThreads(1)
    Mq, mq, mimq = gm.pc_batch(qimg[None], cvq[None])
    pq, dq = rift_from_pc(qimg, cvq, Mq[0], mq[0], mimq[0])
    t0 = time.perf_counter()
    for i in range(n_candidates):
        pt, dt = rift_from_pc(tiles[i], cv_t[i], M[i], m[i], mim[i])
        rift_match(pq, dq, pt, dt)
    out["rift_from_pc_match_ms"] = (time.perf_counter() - t0) * 1e3 / n_candidates
    out["device"] = str(gm.device)
    return out
