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
"""
import math
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from . import handcrafted as hc
from . import settings

P = dict(cfog_orients=9, cfog_sigma=1.5, rift_scales=4, rift_orients=6, rift_patch=48, rift_tol=3.0, min_overlap=0.5)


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
        T = torch.from_numpy(np.ascontiguousarray(T)).to(self.device, self.dtype)
        Mt = torch.from_numpy(np.ascontiguousarray(Mt.astype(np.float32))).to(self.device, self.dtype)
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


@torch.inference_mode()
def phase_congruency_torch(grays, valids, device, nscale=4, norient=6, k=2.0, cutoff=0.5, g=10.0, mult=1.6):
    """hc.phase_congruency for a batch of same-size images (B, H, W) in torch: [(M, m, A)] as numpy float32."""
    eps = 1e-4
    B, rows, cols = grays.shape
    radial, angular = hc.log_gabor_bank(rows, cols, nscale, norient, mult=mult)
    filt = torch.from_numpy(np.stack([[(radial[s] * angular[o]).astype(np.float32) for s in range(nscale)]
                                      for o in range(norient)])).to(device)               # (O, S, H, W)
    x = torch.from_numpy(np.ascontiguousarray(grays, np.float32)).to(device)
    v = torch.from_numpy(np.ascontiguousarray(valids, bool)).to(device)
    nv = v.flatten(1).sum(1)
    fill = torch.where(nv > 0, (x * v).flatten(1).sum(1) / nv.clamp(min=1), torch.zeros_like(nv, dtype=x.dtype))
    img = torch.where(v, x, fill[:, None, None])
    eo = torch.fft.ifft2(torch.fft.fft2(img)[:, None, None] * filt[None])                 # (B, O, S, H, W)
    an = eo.abs()
    sumAn, maxAn = an.sum(2), an.amax(2)
    sumE, sumO = eo.real.sum(2), eo.imag.sum(2)
    tau = torch.empty(B, norient, device=device)
    for b in range(B):                     # noise level from the smallest scale, over valid pixels (all if none)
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
    M, m, A = M.cpu().numpy(), m.cpu().numpy(), sumAn.cpu().numpy()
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

    def _pc(self, grays, valids):
        return phase_congruency_torch(grays, valids, self.device, P["rift_scales"], P["rift_orients"])

    def _tile(self, lat, lon, g):
        T = settings.TILE_PX
        im, m = self.maps.render(lat, lon, g, T, T)
        return (np.rint(im * 255) / 255).astype(np.float32), hc.clean_mask(m.astype(bool), 7, 3)

    def __call__(self, q, g, cands):
        """(cands reordered, info). cands: [(lat, lon, cosine)] in cosine order, as Localiser.candidates."""
        t0 = time.time()
        t_end = t0 + settings.RERANK_BUDGET_S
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
        # rendered batch by batch, just before the batch is scored, so tiles the budget never reaches cost nothing;
        # rendering stays on this thread: rasterio dataset handles are not thread-safe
        tiles = [None] * n
        B = max(1, int(settings.RERANK_BATCH))
        feats, rift = [None] * n, np.full(n, math.nan)

        stop = lambda: time.time() > t_end or (self.cancel is not None and self.cancel.is_set())  # noqa: E731

        def work(i, pc):
            if stop():
                return i, None, math.nan
            tg, tv = tiles[i]
            feat = hc.cfog_features(tg, tv, P["cfog_orients"], P["cfog_sigma"]) if use_cfog else None
            inl = math.nan
            if pc is not None:
                pt, dt = hc.rift_from_pc(tg, tv, *pc, P["rift_orients"], P["rift_patch"])
                inl = float(hc.rift_match(pq, dq, pt, dt, P["rift_tol"])[0])
            return i, feat, inl

        futs = []
        for b in range(0, n, B):   # phase congruency of a batch on the GPU while the CPU threads work on the last
            if stop():
                break
            idx = list(range(b, min(b + B, n)))
            for i in idx:
                tiles[i] = self._tile(cands[i][0], cands[i][1], g)
            pcs = self._pc(np.stack([tiles[i][0] for i in idx]), np.stack([tiles[i][1] for i in idx])) \
                if use_rift else [None] * len(idx)
            futs += [self.pool.submit(work, i, pc) for i, pc in zip(idx, pcs)]
        for f in futs:
            i, feat, inl = f.result()
            feats[i], rift[i] = feat, inl
        cfog = np.full(n, math.nan)
        cfog_z = np.full(n, math.nan)
        if use_cfog:
            done = [i for i in range(n) if feats[i] is not None]
            if done:
                H, W = feats[done[0]][0].shape[1:]
                ncc = TorchNCC(Qf, qin, H, W, self.device, P["min_overlap"])
                for b in range(0, len(done), B):
                    idx = done[b:b + B]
                    res = ncc.peaks(np.stack([feats[i][0] for i in idx]), np.stack([feats[i][1] for i in idx]))
                    for i, (pk, z) in zip(idx, res):
                        cfog[i], cfog_z[i] = pk, z
        sig = {"pipe": -np.log(np.arange(1, n + 1, dtype=np.float64)),
               "cos": np.array([c[2] for c in cands], np.float64), "cfog": cfog, "rift": rift}
        order, total = fuse([sig[s] for s in self.signals], self.weights)
        info = {"rerank_n": n, "rerank_s": round(time.time() - t0, 3),
                "rerank_scored": int(np.isfinite(cfog).sum() if use_cfog else np.isfinite(rift).sum()),
                "rerank_from": [int(i) for i in order[:settings.TOP_K]]}
        return [cands[i] for i in order], info


def make_reranker(maps, device="auto", cancel=None):
    if settings.RERANK == "none":
        return None
    if settings.RERANK == "handcrafted":
        return HandcraftedReranker(maps, device, cancel)
    raise ValueError(f"RERANK = {settings.RERANK!r}: expected 'none' or 'handcrafted'")
