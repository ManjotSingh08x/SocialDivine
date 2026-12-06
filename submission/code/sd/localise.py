"""Per-image localisation: coarse retrieval (CAEVL -> DSMAC -> CFOG/RIFT rerank) -> T11 fine matching
(DISK+LightGlue + satellite-on-DEM stratified MAP-PnP) -> UAV lat/lon.

Every answer depends only on the image, its metadata row, the map,
preprocess/, models/ and code/ (SPEC section 6): nothing is kept between
images except loaded data.
"""
import inspect
import math
import os
import sys
import threading
import time

import cv2
import numpy as np

from . import centring, diag, geo, kernels, settings
from .dem import FlatDem, dem_bounds, dem_contains, load_dem_from_index
from .dsmac import interleave, make_dsmac
from .kernels import retrieval as kret
from .mapsrc import MapSet, load_index
from .models import MinimaMatcher, XoFTRMatcher, make_encoder, pick_device, seed_all, warmup
from .rerank import make_reranker
from .query import fnum, prepare


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def _accepted_kwargs(fn, kw):
    """kw restricted to the keyword arguments fn accepts (all of kw if fn takes **kwargs or has no signature)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return dict(kw)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kw)
    return {k: v for k, v in kw.items() if k in params}


def valid_points(points, mask, margin):
    m = cv2.erode(mask.astype(np.uint8), np.ones((2 * margin + 1,) * 2, np.uint8),
                  borderType=cv2.BORDER_CONSTANT, borderValue=0)
    h, w = m.shape
    xy = np.rint(points).astype(int)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    keep = np.zeros(len(points), bool)
    keep[inside] = m[xy[inside, 1], xy[inside, 0]] > 0
    return keep


def homography(p0, p1):
    if len(p0) < 8:
        return None, np.zeros(len(p0), bool)
    cv2.setRNGSeed(0)  # deterministic: the organisers may re-run images and compare
    try:
        H, m = cv2.findHomography(p0, p1, getattr(cv2, "USAC_MAGSAC", cv2.RANSAC), settings.RANSAC_PX,
                                  maxIters=10000, confidence=0.9999)
    except cv2.error:
        return None, np.zeros(len(p0), bool)
    if H is None or not np.isfinite(H).all() or abs(H[2, 2]) < 1e-12:
        return None, np.zeros(len(p0), bool)
    return H / H[2, 2], m.ravel().astype(bool)


def match_long_side(agl):
    """Cap on the matcher crop's long side for a frame at altitude agl (m): MATCH_LONG_SIDE, or MATCH_LONG_SIDE_LOW's
    cap below its altitude."""
    alt_m, low = settings.MATCH_LONG_SIDE_LOW
    return low if alt_m > 0 and agl < alt_m else settings.MATCH_LONG_SIDE


def nms_topk(scores, e, n, tile_m, k):
    """Indices into scores of the top k by score, greedily skipping any closer than NMS_RADIUS_TILES tiles
    (e, n in metres) to one already picked: the coarse funnel that feeds fine matching."""
    picked, r2 = [], (settings.NMS_RADIUS_TILES * tile_m) ** 2
    for i in np.argsort(-scores):
        if all((e[i] - e[j]) ** 2 + (n[i] - n[j]) ** 2 > r2 for j in picked):
            picked.append(int(i))
            if len(picked) >= k:
                break
    return np.array(picked, dtype=np.int64)


def match_geom(qi, g, margin, upsample, long_side, gsd_margin=None):
    """Matching resolution, satellite crop size, query resize and nadir pixel for crop margin `margin` (tiles per
    side), match upsample and crop long-side cap: = coarse-retrieval-explore/fine_match_candidates/geometry.py
    match_geometry with those settings, or fine_sweep/live.py gsd_margin_geometry (g_m as if the margin were
    gsd_margin, crop sized with margin) when gsd_margin is given. Returns (g_m, wc, hc, rw, rh, quav)."""
    ho, wo = qi["shape"]
    gq = qi["gsd"]

    def g_of(m):
        margin_m = m * settings.TILE_PX * g
        wc_m, hc_m = wo * gq + 2 * margin_m, ho * gq + 2 * margin_m
        return max(gq / upsample, max(wc_m, hc_m) / long_side)

    g_m = g_of(margin if gsd_margin is None else gsd_margin)
    margin_m = margin * settings.TILE_PX * g
    wc_m, hc_m = wo * gq + 2 * margin_m, ho * gq + 2 * margin_m
    wc, hc = int(round(wc_m / g_m)), int(round(hc_m / g_m))
    rw, rh = max(16, int(round(wo * gq / g_m))), max(16, int(round(ho * gq / g_m)))
    ux, uy = qi["uav_px"]
    if gsd_margin is None:
        sx, sy = rw / wo, rh / ho
        quav = ((ux + 0.5) * sx - 0.5, (uy + 0.5) * sy - 0.5)
    else:
        quav = ((ux + 0.5) * rw / wo - 0.5, (uy + 0.5) * rh / ho - 0.5)
    return g_m, wc, hc, rw, rh, quav


def tier2_pick(results, thr, min_ratio):
    """= fine_retrieval_exp/cascade.py select_stage1_tier2 on evaluate_matches results (coarse order): among results
    with a position that pass every check but the inlier count and have >= thr inliers, the one with the most inliers
    (first on ties); answered only if it is also the top-1 over ALL results (no position = 0 inliers) and
    top-1 / max(1, top-2) >= min_ratio. Returns (index or None, ratio)."""
    inls = [float(r.get("inliers") or 0) for r in results]
    fin = [r.get("lat") is not None for r in results]
    valid = [i for i, r in enumerate(results)
             if fin[i] and "fail" in r and not [f for f in r["fail"] if f != "inliers"] and inls[i] >= float(thr)]
    if not valid:
        return None, float("nan")
    j = max(valid, key=lambda i: (inls[i], -i))
    srt = sorted((inls[i] if fin[i] else 0.0 for i in range(len(results))), reverse=True)
    top1 = srt[0]
    top2 = srt[1] if len(srt) > 1 else 0.0
    ratio = top1 / max(1.0, top2)
    return (j if inls[j] == top1 and ratio >= float(min_ratio) else None), ratio


def fallback_pick(results, min_inliers, min_ratio):
    """= fine_retrieval_exp/cascade.py select_stage2_xoftr on evaluate_matches results (coarse order): among the
    results that pass every check except the inlier count (whose threshold is min_inliers here) and have a position,
    the one with the most inliers (first on ties); None unless top-1 / max(1, top-2) inliers over ALL results (valid or
    not) >= min_ratio. Returns (index or None, ratio)."""
    inls = [float(r.get("inliers") or 0) for r in results]
    valid = [i for i, r in enumerate(results)
             if r.get("lat") is not None and "fail" in r and not [f for f in r["fail"] if f != "inliers"]
             and inls[i] >= float(min_inliers)]
    if not valid:
        return None, float("nan")
    best = max(valid, key=lambda i: (inls[i], -i))
    srt = sorted(inls, reverse=True)
    ratio = srt[0] / max(1.0, srt[1] if len(srt) > 1 else 0.0)
    return (best if ratio >= float(min_ratio) else None), ratio


class Localiser:
    _tl, _t0 = None, 0.0

    def _mark(self, stage, start):
        if self._tl is not None:
            self._tl.append((stage, round(start - self._t0, 3), round(time.time() - self._t0, 3)))
        diag.progress(stage)

    @staticmethod
    def _level_slice(slices, g, n_rows):
        """Return validated (a, b) slice for level g from index['level_slices'], or None."""
        if not slices:
            return None
        sl = slices.get(str(g))
        if sl is None:
            for k, v in slices.items():
                try:
                    if math.isclose(float(k), g, rel_tol=1e-6, abs_tol=1e-6):
                        sl = v
                        break
                except (TypeError, ValueError):
                    continue
        if sl is None or len(sl) != 2:
            return None
        a, b = int(sl[0]), int(sl[1])
        return (a, b) if (0 <= a < b <= n_rows) else None

    def _load_tokens(self, pre, tiles, t):
        """COARSE "default": tokens.npy (RETRIEVAL_ENCODER), centred per level, kept per level as TOKENS_DTYPE.

        When index.json sets `tokens_centred: true` (map_processing/build_map.py), tokens.npy is already centred and
        L2-normalised in contiguous level slices: keep pure mmap_mode='r' views (~0 GB RAM, no double-centring, no
        full-file isfinite scan that would fault gigabytes into Linux page cache on Jetson Orin NX).
        """
        built_with = self.index.get("settings", {}).get("RETRIEVAL_ENCODER", "dinov3")
        if built_with != settings.RETRIEVAL_ENCODER:
            raise ValueError(f"preprocess tokens are {built_with}, settings.RETRIEVAL_ENCODER is "
                             f"{settings.RETRIEVAL_ENCODER}: re-run code/preprocess")
        tok_path = os.path.join(pre, "tokens.npy")
        self.tokens_path = tok_path
        tokens = np.load(tok_path, mmap_mode="r")  # (N, D) float16, L2-normalised
        self._tokens_mmap = tokens
        pre_centred = bool(self.index.get("tokens_centred", False))
        enc_w = getattr(self, "_encoder_weights_path", None)
        enc_art = bool(getattr(self, "_encoder_from_artefacts", False))
        built_sha = (self.index.get("builder") or {}).get("weights_sha256")
        if built_sha and enc_w and os.path.isfile(enc_w):
            active_sha = centring.file_sha256(enc_w)
            if active_sha != built_sha:
                raise ValueError(
                    f"preprocess tokens were embedded with weights_sha256={built_sha[:12]}..., "
                    f"but active encoder {enc_w} has sha256={active_sha[:12]}...: re-run code/preprocess"
                )
        if pre_centred:
            if not settings.CENTRE_DESCRIPTORS:
                raise ValueError("preprocess/tokens.npy is pre-centred (tokens_centred=true) but "
                                 "CENTRE_DESCRIPTORS is False")
            qm_path = centring.query_mean_path(settings.RETRIEVAL_ENCODER, preprocess_dir=pre)
            self.thermal_mean = centring.load_thermal_mean(
                qm_path, tokens.shape[1], settings.RETRIEVAL_ENCODER,
                weights_path=enc_w, require_sha_match=enc_art,
            )
            slices = self.index.get("level_slices")
            self.by_level = {}
            for g in self.levels:
                sl = self._level_slice(slices, g, len(tokens))
                if sl is not None:
                    a, b = sl
                    self.by_level[g] = (tiles[a:b, 1].copy(), tiles[a:b, 2].copy(), tokens[a:b])
                else:
                    sel = np.flatnonzero(np.isclose(tiles[:, 0], g))
                    if sel.size > 0 and sel[-1] - sel[0] + 1 == sel.size:
                        a, b = int(sel[0]), int(sel[-1]) + 1
                        self.by_level[g] = (tiles[a:b, 1].copy(), tiles[a:b, 2].copy(), tokens[a:b])
                    else:
                        self.by_level[g] = (tiles[sel, 1].copy(), tiles[sel, 2].copy(), tokens[sel])
            log(f"index: {len(tiles)} tiles, levels {self.levels}, {len(self.maps.sources)} map file(s), "
                f"centring on (pre-centred mmap) ({time.time() - t:.1f} s)")
            return

        if not np.isfinite(tokens).all():
            raise ValueError("preprocess/tokens.npy has non-finite values: re-run code/preprocess")
        # centred retrieval: tile tokens - their level's satellite mean, query - the thermal mean, re-normalised
        self.thermal_mean, sat_means = None, None
        if settings.CENTRE_DESCRIPTORS:
            qm_path = centring.query_mean_path(settings.RETRIEVAL_ENCODER, preprocess_dir=pre)
            self.thermal_mean = centring.load_thermal_mean(
                qm_path, tokens.shape[1], settings.RETRIEVAL_ENCODER,
                weights_path=enc_w, require_sha_match=enc_art,
            )
            sat_means = centring.load_sat_means(pre, tiles, tokens, log)
        self.by_level = {}  # level -> (lats, lons, tokens as ranked: float32, L2-normalised, centred if enabled)
        for g in self.levels:
            sel = np.flatnonzero(np.isclose(tiles[:, 0], g))
            toks = np.asarray(tokens[sel], dtype=np.float32)
            if sat_means is not None:
                toks = centring.unit(toks - sat_means[g])
            # kept as TOKENS_DTYPE (float16: 711k x 1024 = 1.4 GB instead of 2.7); a disc's few thousand rows are
            # turned back into float32 for the cosine in candidates()
            self.by_level[g] = (tiles[sel, 1].copy(), tiles[sel, 2].copy(), toks.astype(settings.TOKENS_DTYPE))
            del toks
        log(f"index: {len(tiles)} tiles, levels {self.levels}, {len(self.maps.sources)} map file(s), "
            f"centring {'on' if settings.CENTRE_DESCRIPTORS else 'off'} ({time.time() - t:.1f} s)")

    def __init__(self, preprocess_dir=None, map_dir=None, device="auto"):
        seed_all(settings.SEED)
        from .hostmem import apply_process_policy
        apply_process_policy(log)
        if settings.BLAS_THREADS:
            from . import blas
            blas.set_threads(settings.BLAS_THREADS)
        t = time.time()
        pre = preprocess_dir or settings.PREPROCESS_DIR
        self.index = load_index(pre)
        if settings.COARSE not in ("default", "h_heldout"):
            raise ValueError(f"COARSE {settings.COARSE!r} not in ('default', 'h_heldout')")
        self.ttier = settings.FINE_SCHEDULE in settings.T_TIERS   # sd/ttiers.py: DISK+LG only, the tier's checkpoint
        if self.ttier and settings.MIN_INLIER_RATIO > 0:
            raise ValueError("T tiers: his evaluate_pair has no inlier-ratio check (MIN_INLIER_RATIO must be 0)")
        # Load & warm up GPU models BEFORE opening large map pyramids / tiles / tokens so Linux page cache
        # does not starve NvMap CUDA allocations on Jetson Orin NX.
        # Support unseen-map self-supervised finetuned weights bundled in <preprocess_dir>/models/.
        self._encoder_from_artefacts = False
        self._encoder_weights_path = (
            settings.MIXVPR_WEIGHTS if settings.RETRIEVAL_ENCODER == "mixvpr"
            else (settings.CAEVL_WEIGHTS if settings.RETRIEVAL_ENCODER == "caevl" else None)
        )
        enc_kw = {}
        art_enc_cands = [os.path.join(pre, "models", f"{settings.RETRIEVAL_ENCODER}.pt")]
        if settings.RETRIEVAL_ENCODER == "caevl":
            art_enc_cands.append(os.path.join(pre, "models", "caevl.pt"))
        for art_enc in art_enc_cands:
            if os.path.isfile(art_enc):
                enc_kw["weights"] = art_enc
                self._encoder_weights_path = art_enc
                self._encoder_from_artefacts = True
                log(f"encoder: using artefacts-bundled weights {art_enc}")
                break
        self.encoder = make_encoder(device=device, **enc_kw)
        self.matcher = None
        if not self.ttier:
            if settings.MATCHER in ("xoftr", "minima_xoftr"):  # same network; minima_xoftr = MINIMA's XoFTR weights
                ck = None if settings.MATCHER == "xoftr" else os.path.join(settings.MINIMA_WEIGHTS, "minima_xoftr.ckpt")
                self.matcher = XoFTRMatcher(checkpoint=ck, device=device)
            else:
                self.matcher = MinimaMatcher(settings.MATCHER, device)
        if self.matcher is not None:
            warmup(self.encoder, self.matcher, log)
        self.matcher2 = None
        if settings.MATCHER2 or self.ttier:
            if settings.MATCHER2 == "disk_lg" or self.ttier:
                from .disklg import DiskLG
                art_disk = os.path.join(pre, "models", "disk.pt")
                if os.path.isfile(art_disk):
                    disk_weights = art_disk
                    log(f"DISK+LG: using artefacts-bundled DISK weights {art_disk}")
                else:
                    disk_weights = settings.DISK_LG_WEIGHTS
                art_lg = os.path.join(pre, "models", "lg_disk.pt")
                if os.path.isfile(art_lg):
                    ckpt = art_lg
                    log(f"DISK+LG: using artefacts-bundled weights {art_lg}")
                else:
                    ckpt = (os.path.join(settings.MODELS_DIR, "disklg", settings.T_TIER_CKPT[settings.FINE_SCHEDULE])
                            if self.ttier else settings.DISK_LG_CKPT)
                self.matcher2 = DiskLG(disk_weights, ckpt, device=str(pick_device(device)),
                                       max_kp=settings.DISK_LG_MAX_KP, impl=settings.DISK_LG_IMPL,
                                       fp16=settings.DISK_LG_FP16, load_adaptive=not self.ttier)
                log(f"DISK+LG disk={os.path.basename(disk_weights)} lg={os.path.basename(ckpt)}")
            else:
                self.matcher2 = MinimaMatcher(settings.MATCHER2, device)
            warmup(self.encoder, self.matcher2, log)
        self.maps = MapSet.from_index(self.index, map_dir, pre)
        tiles = np.load(os.path.join(pre, "tiles.npy"))        # (N, 4): level gsd, lat, lon, valid fraction
        self.levels = sorted(set(float(g) for g in tiles[:, 0]))
        self.thermal_mean, self.by_level, self.hh = None, {}, None
        self._tokens_mmap = None
        if settings.COARSE == "default":
            self._load_tokens(pre, tiles, t)
        else:
            log(f"index: {len(tiles)} tiles, levels {self.levels}, {len(self.maps.sources)} map file(s), "
                f"coarse mode h_heldout ({time.time() - t:.1f} s)")
        self.cancel = threading.Event()   # set by code/run at HARD_DEADLINE_S: stop at the next check, answer is sent
        if settings.COARSE == "h_heldout":
            from .hh.pipeline import HHCoarse
            self.hh = HHCoarse(pre, tiles, self.index, self.maps, map_dir, device=pick_device(device), log=log,
                               cancel=self.cancel)
            self.reranker = self.dsmac = None
        else:
            self.reranker = make_reranker(self.maps, device, self.cancel)
            self.dsmac = make_dsmac(self.maps, device, self.cancel)
        self.pnp = None
        if settings.FINE_SCHEDULE == "legacy_final" and settings.PNP:
            from .pnp import PnPRefiner
            self.pnp = PnPRefiner(log, index=self.index, preprocess_dir=pre)
        self.tdem = None
        self.tdem_bounds = None
        self._tdem_oob_warned = False
        if self.ttier:
            self.tdem = self._t_dem(self.index, pre)
            self.tdem_bounds = self._dem_bounds(self.tdem)

    # -- coarse ------------------------------------------------------------------
    def query_descriptor(self, preview, valid=None):
        """The query's retrieval descriptor (D,): encoder output, centred on the thermal mean if enabled."""
        qt = self.encoder(preview, valid, query=True)
        if self.thermal_mean is not None:
            qt = centring.unit(qt - self.thermal_mean).astype(np.float32)
        return qt[0]

    def candidates(self, q, lat_sc, lon_sc, info=None, k=None, meta=None, blk=None, deadline=None, alt_csv=None):
        """(level, [(lat, lon, cosine)]): the top k (default TOP_K) after NMS, reranked from the top RERANK_N when
        RERANK is on.
        With DSMAC on, its disc peaks are interleaved with the retrieval list before the rerank (a peak's cosine is
        that of its nearest indexed tile). COARSE "h_heldout": sd/hh/pipeline.HHCoarse (its own pool and rerank)."""
        if self.hh is not None:
            g, cands = self.hh.candidates(q, lat_sc, lon_sc, info, self._mark)
            return g, cands[:k or settings.TOP_K]
        g = min(self.levels, key=lambda L: abs(math.log(q["preview_gsd"] / L)))
        lats, lons, toks = self.by_level[g]
        tile_m = settings.TILE_PX * g
        ce, cn = q["centre_offset_m"]
        e, n = geo.approx_offsets_m(lats, lons, lat_sc, lon_sc)
        radius = settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + tile_m / 2
        near = np.flatnonzero(e * e + n * n <= radius * radius)
        if near.size == 0:
            return g, []
        t_enc = time.time()
        qt = self.query_descriptor(q["preview"], q["preview_valid"])
        self._mark("encode", t_enc)
        t_srch = time.time()
        k = k or settings.TOP_K
        # T13 low-altitude blocks: only frames whose altitude is below b13_lowalt_max_agl; all others run as T12.
        # The gate uses the drone CSV "alt" (alt_csv, before B4), so it does not depend on whether a DEM is present;
        # q["agl"] (after B4) only if alt_csv is missing or not finite.
        gate_alt = float(alt_csv) if alt_csv is not None and math.isfinite(float(alt_csv)) else float(q["agl"])
        low = bool(blk) and gate_alt < float(blk.get("b13_lowalt_max_agl") or 0.0)
        b13 = (lambda key, dflt: blk[key] if (low and blk.get(key) is not None) else dflt)  # noqa: E731
        rerank_n = int(b13("b13_rerank_n", settings.RERANK_N))
        il = int(b13("b13_dsmac_interleave", settings.DSMAC_INTERLEAVE))
        if info is not None and low:
            info["b13_low"] = True
        pool = max(k, rerank_n) if self.reranker is not None else k
        pk_kept = []
        if kernels.enabled("retrieval") and kret.usable(toks):   # bit-identical (tests/test_kernels_retrieval.py)
            scores = kret.tile_scores(toks, near, qt)
            picked = near[kret.nms_topk(scores, e[near], n[near], tile_m, pool)]
        else:
            scores = toks[near].astype(np.float32) @ qt
            picked = near[nms_topk(scores, e[near], n[near], tile_m, pool)]
        score_of = dict(zip(near.tolist(), scores.tolist()))
        cands = [(float(lats[i]), float(lons[i]), score_of[int(i)]) for i in picked]
        self._mark("search", t_srch)
        q_grad = q
        if blk and blk.get("b3_coarse_flatfield") and meta is not None:
            from . import t12_ops
            t_ff = time.time()
            q_grad = t12_ops.ensure_shared_flatfield(q, meta)
            self._mark("flatfield", t_ff)
        cancel = getattr(self, "cancel", None)
        if self.dsmac is not None and not (cancel is not None and cancel.is_set()):
            t = time.time()
            dsmac_kw = {}
            if blk:
                if blk.get("b1_dsmac_border_erode"):
                    dsmac_kw["erode_border"] = True
                if int(blk.get("b2_dsmac_sweep_k") or 1) > 1:
                    dsmac_kw["sweep_k"] = int(blk["b2_dsmac_sweep_k"])
                if blk.get("b2_dsmac_max_disc_px") is not None:
                    dsmac_kw["max_disc_px"] = int(blk["b2_dsmac_max_disc_px"])
                if blk.get("b6_stage2e_orient_rc") and not (low and "b6" in (blk.get("b13_low_off_stages") or ())):
                    dsmac_kw["export_global_peaks"] = True
            if b13("b13_dsmac_gsd", None) is not None:
                dsmac_kw["min_gsd"] = float(blk["b13_dsmac_gsd"])
            if b13("b13_dsmac_max_spx", None) is not None:
                dsmac_kw["max_spx"] = int(blk["b13_dsmac_max_spx"])
            if b13("b13_dsmac_erode_ks", None) is not None:
                dsmac_kw["erode_ks"] = int(blk["b13_dsmac_erode_ks"])
            pk, dinfo = self.dsmac(q_grad, g, lat_sc, lon_sc, il, **dsmac_kw)
            if pk:
                pe, pn = geo.approx_offsets_m(np.array([p[0] for p in pk]), np.array([p[1] for p in pk]),
                                              lat_sc, lon_sc)
                en, nn = e[near], n[near]
                nearest = [int(np.argmin((en - a) ** 2 + (nn - b) ** 2)) for a, b in zip(pe, pn)]
                pk = [(la, lo, float(scores[j])) for (la, lo, _), j in zip(pk, nearest)]
            pk_kept = pk
            dsmac_only = b13("b13_dsmac_only", None) if pk else None   # T13: "pool" | "direct" | None
            if dsmac_only:
                cands, src = list(pk), ["d"] * len(pk)
            else:
                cands, src = interleave(cands, pk, il, tile_m, lat_sc, lon_sc)
            self._mark("dsmac", t)
            cands = cands[:pool]
            if info is not None:
                info.update(dinfo, dsmac_s=round(time.time() - t, 3),
                            dsmac_in_pool=sum(s == "d" for s in src[:pool]))
                if dsmac_only:
                    info["b13_dsmac_only"] = dsmac_only
            if dsmac_only == "direct":   # DSMAC score order straight to the fine stage: no rerank
                return g, cands[:k]
        if self.reranker is not None and not (cancel is not None and cancel.is_set()):
            t_rr = time.time()
            rw = b13("b13_rerank_weights", None)   # T13: low frames only
            rr_kw = {"deadline": deadline}
            if rw is not None:
                rr_kw["weights"] = tuple(rw)
            use_kw = _accepted_kwargs(self.reranker, rr_kw)   # not `except TypeError`: that hid real errors
            if "weights" in rr_kw and "weights" not in use_kw:
                log(f"WARNING: reranker {type(self.reranker).__name__} takes no weights: "
                    f"T13 low-frame rerank weights {rr_kw['weights']} not applied")
                if info is not None:
                    info["b13_rerank_weights_dropped"] = True
            cands, rinfo = self.reranker(q_grad, g, cands, **use_kw)
            self._mark("rerank", t_rr)
            if info is not None:
                info.update(rinfo)
            post = int(b13("b13_post_rerank_il", 0) or 0)
            if post > 0 and self.dsmac is not None and pk_kept:   # T13: DSMAC peaks back in after the rerank
                cands, _ = interleave(cands, pk_kept, post, tile_m, lat_sc, lon_sc)
        return g, cands[:k]

    # -- fine ---------------------------------------------------------------------
    def match_candidate(self, qimg, qmask, quav, g_m, lat_c, lon_c, wc, hc, lat_sc, lon_sc, t0=None):
        t_r = time.time()
        sat, smask = self.maps.render(lat_c, lon_c, g_m, wc, hc)
        self._mark("render", t_r)
        if smask.mean() < 0.2:
            return None, None
        r2 = None
        if self.matcher2 is not None:  # cascade: the second matcher first; an accept there skips MATCHER
            t_m2 = time.time()
            p0, p1, _ = self.matcher2(qimg, qmask, sat, smask)
            r2 = self.evaluate_matches(p0, p1, qmask, smask, quav, g_m, lat_c, lon_c, wc, hc, lat_sc, lon_sc,
                                       min_inliers=(settings.MIN_INLIERS_DISK if settings.MATCHER2 == "disk_lg"
                                                    else settings.MIN_INLIERS2))
            self._mark("m2", t_m2)
            if r2["ok"]:
                return None, r2
            # the MATCHER pass of this candidate would start past the deadline: skip it (the SP+LG result stands)
            if self.cancel.is_set() or (t0 is not None and time.time() - t0 > settings.DEADLINE_S):
                return None, r2
        t_m1 = time.time()
        p0, p1, conf = self.matcher(qimg, qmask, sat, smask)
        r1 = self.evaluate_matches(p0, p1, qmask, smask, quav, g_m, lat_c, lon_c, wc, hc, lat_sc, lon_sc)
        self._mark("m1", t_m1)
        return r1, r2

    def evaluate_matches(self, p0, p1, qmask, smask, quav, g_m, lat_c, lon_c, wc, hc, lat_sc, lon_sc, min_inliers=None,
                         keep_inliers=False):
        """Filtering, homography, UAV position and acceptance checks for one candidate's matches. keep_inliers: the
        homography inliers are kept as res["_p0"], res["_p1"] (for PnP; never logged)."""
        keep = valid_points(p0, qmask, settings.VALID_MARGIN_PX) & valid_points(p1, smask, settings.VALID_MARGIN_PX)
        p0, p1 = p0[keep], p1[keep]
        H, inl = homography(p0, p1)
        res = {"matches": int(len(p0)), "inliers": int(inl.sum()), "ok": False}
        if keep_inliers and H is not None:
            res["_p0"], res["_p1"] = p0[inl], p1[inl]
        if H is None:
            return res
        A = H[:2, :2]
        scale = math.sqrt(abs(np.linalg.det(A)))
        rot = math.degrees(math.atan2(A[1, 0], A[0, 0]))
        uav = H @ np.array([quav[0], quav[1], 1.0])
        if abs(uav[2]) < 1e-9:
            return res
        ux, uy = uav[0] / uav[2], uav[1] / uav[2]
        east = (ux + 0.5 - wc / 2) * g_m
        north = (hc / 2 - uy - 0.5) * g_m
        lat, lon = geo.local_to_latlon(east, north, lat_c, lon_c)
        dist_sc = float(geo.haversine_m(lat, lon, lat_sc, lon_sc))
        ratio = res["inliers"] / max(1, res["matches"])
        res.update(lat=float(lat), lon=float(lon), scale=scale, rot=rot, ratio=ratio, dist_sc=dist_sc)
        checks = {"inliers": res["inliers"] >= (settings.MIN_INLIERS if min_inliers is None else min_inliers),
                  "ratio": ratio >= settings.MIN_INLIER_RATIO,
                  "scale": settings.SCALE_RANGE[0] <= scale <= settings.SCALE_RANGE[1],
                  "rot": abs(rot) <= settings.MAX_ROTATION_DEG,
                  "inside": bool(0 <= ux < wc and 0 <= uy < hc),
                  "prior": dist_sc <= settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M}
        res["fail"] = [k for k, v in checks.items() if not v]
        res["ok"] = not res["fail"]
        return res

    # -- fine: FINE_SCHEDULE "legacy_final" -------------------------------------------------------------------------
    def _geom(self, q, g, geom):
        qi = q["info"]
        ho, wo = qi["shape"]
        g_m, wc, hc, rw, rh, quav = match_geom(qi, g, **geom)
        qimg = cv2.resize(q["image"], (rw, rh), interpolation=cv2.INTER_AREA if rw <= wo else cv2.INTER_LINEAR)
        qmask = cv2.resize(q["valid"].astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
        return {"g_m": g_m, "wc": wc, "hc": hc, "rw": rw, "rh": rh, "quav": quav, "qimg": qimg, "qmask": qmask}

    def _try(self, G, lat_c, lon_c, matcher, thr, lat_sc, lon_sc, stage, **kw):
        """Render the crop centred on (lat_c, lon_c) at geometry G, match, evaluate (None: crop < MIN_CROP_VALID)."""
        t = time.time()
        sat, smask = self.maps.render(lat_c, lon_c, G["g_m"], G["wc"], G["hc"])
        self._mark("render", t)
        if smask.mean() < 0.2:
            return None
        t = time.time()
        p0, p1, _ = matcher(G["qimg"], G["qmask"], sat, smask, **kw)
        r = self.evaluate_matches(p0, p1, G["qmask"], smask, G["quav"], G["g_m"], lat_c, lon_c, G["wc"], G["hc"],
                                  lat_sc, lon_sc, min_inliers=thr, keep_inliers=True)
        self._mark(stage, t)
        r["_crop"] = (G, lat_c, lon_c)
        return r

    @staticmethod
    def _tup(k, r):
        return (k, r["inliers"], round(r.get("ratio", 0.0), 3), round(r.get("scale", 0.0), 3), round(r.get("rot", 0.0), 1),
                r.get("fail", ["nofit"]), r.get("lat"), r.get("lon"))

    def fine_legacy(self, meta, q, g, cands, lat_sc, lon_sc, t0, info):
        """Stage 1 DISK+LG (LEGACY_S1_GEOM) first accept over the top LEGACY_S1_K -> tier 2 -> stage 2 up15_subpx on the
        top LEGACY_S2_K (LEGACY_S2_GEOM) first accept -> tier 2 -> stage 3 XoFTR on the top LEGACY_S3_K (LEGACY_S3_GEOM),
        fallback_pick; then (any answer) the REFIT crop and PnP. Returns the answer dict (ok=True) or the best
        rejected result, without the private keys."""
        disk, thr = self.matcher2, settings.MIN_INLIERS_DISK
        ans, by, tried2, tried_up, tried = None, None, [], [], []

        def late(slow, end):
            return time.time() - t0 + slow > end or self.cancel.is_set()

        # stage 1
        G1 = self._geom(q, g, settings.LEGACY_S1_GEOM)
        res1, slow = [], 0.0
        for k, (lat_t, lon_t, _sc) in enumerate(cands[:settings.LEGACY_S1_K]):
            if late(slow, settings.DEADLINE_S - settings.LEGACY_RESERVE_S):
                info["stopped_at"] = k
                break
            t = time.time()
            r = self._try(G1, lat_t, lon_t, disk, thr, lat_sc, lon_sc, "m2")
            if r is None:
                continue
            if res1:  # the first candidate also extracts the query features once
                slow = max(slow, time.time() - t)
            r["rank"] = k
            res1.append(r)
            tried2.append(self._tup(k, r))
            if r["ok"]:
                ans, by = r, "disk_lg"
                break
        if ans is None and res1:
            j, ratio = tier2_pick(res1, settings.LEGACY_TIER2_THR, settings.LEGACY_TIER2_MIN_RATIO)
            info["tier2_ratio"] = None if ratio != ratio else round(ratio, 3)
            if j is not None:
                ans, by = dict(res1[j], ok=True, fail=[]), "disk_lg_t2"
        # stage 2: up15_subpx
        if ans is None and settings.LEGACY_S2:
            G2 = self._geom(q, g, settings.LEGACY_S2_GEOM)
            res2, slow2 = [], 0.0
            for k, (lat_t, lon_t, _sc) in enumerate(cands[:settings.LEGACY_S2_K]):
                if late(slow2, settings.DEADLINE_S - settings.LEGACY_S3_RESERVE_S):
                    info["stopped_at_up"] = k
                    break
                t = time.time()
                r = self._try(G2, lat_t, lon_t, disk, thr, lat_sc, lon_sc, "up", subpx=True)
                if r is None:
                    continue
                if res2:
                    slow2 = max(slow2, time.time() - t)
                r["rank"] = k
                res2.append(r)
                tried_up.append(self._tup(k, r))
                if r["ok"]:
                    ans, by = r, "disk_lg_up15"
                    break
            if ans is None and res2:
                j, ratio = tier2_pick(res2, settings.LEGACY_TIER2_THR, settings.LEGACY_TIER2_MIN_RATIO)
                if j is not None:
                    ans, by = dict(res2[j], ok=True, fail=[]), "disk_lg_up15_t2"
        # stage 3: XoFTR on the coarse top 4
        rejected = max(res1, key=lambda r: r["inliers"]) if res1 else None
        if ans is None:
            G3 = self._geom(q, g, settings.LEGACY_S3_GEOM)
            res3, slow3 = [], 0.0
            for k, (lat_t, lon_t, _sc) in enumerate(cands[:settings.LEGACY_S3_K]):
                if late(slow3, settings.DEADLINE_S):
                    info["stopped_at1"] = k
                    break
                t = time.time()
                r = self._try(G3, lat_t, lon_t, self.matcher, settings.FALLBACK_MIN_INLIERS, lat_sc, lon_sc, "m1")
                if r is None:
                    continue
                slow3 = max(slow3, time.time() - t)
                r["rank"] = k
                res3.append(r)
                tried.append(self._tup(k, r))
            pick, r12 = fallback_pick(res3, settings.FALLBACK_MIN_INLIERS, settings.FALLBACK_MIN_RATIO)
            info["fallback_ratio"] = None if r12 != r12 else round(r12, 3)
            if pick is not None and settings.FALLBACK_PNP_VETO and q["agl"] < settings.FALLBACK_PNP_VETO_MAX_ALT_M:
                veto = self._pnp_veto(meta, q, res3[pick])
                if veto is not None:
                    info["fallback_veto"] = veto
                    pick = None
            if pick is not None:
                ans, by = dict(res3[pick], ok=True, fail=[]), settings.MATCHER + "_fallback"
        info.update(tried2=tried2, tried_up=tried_up, tried=tried, schedule="legacy_final")
        if settings.FALLBACK_STUDY:
            info["s3_study"] = self._fallback_study(meta, q, g, cands, lat_sc, lon_sc)
        if ans is None:
            return {k: v for k, v in rejected.items() if not k.startswith("_")} if rejected else None
        info["by"] = by
        final = ans
        # T2: tight crop centred on the estimate, stage-1 matcher; replaces the estimate if it passes
        # (team ref_set = stage1 / stage2_up15 / stage3_xoftr answers; rescues are not refitted)
        if settings.REFIT and not by.endswith("_t2") and not late(slow, settings.DEADLINE_S):
            GR = self._geom(q, g, settings.REFIT_GEOM)
            r = self._try(GR, ans["lat"], ans["lon"], disk, settings.REFIT_MIN_INLIERS, lat_sc, lon_sc, "refit")
            info["refit"] = None if r is None else (r["inliers"], r.get("fail", ["nofit"]))
            if r is not None and r["ok"]:
                final = r
                info["refit_shift_m"] = round(float(geo.haversine_m(r["lat"], r["lon"], ans["lat"], ans["lon"])), 2)
        out = {k: v for k, v in ans.items() if not k.startswith("_")}
        out.update(lat=final["lat"], lon=final["lon"], ok=True)
        # T6: PnP on the final crop's inliers, below PNP_MAX_ALT_M
        if self.pnp is not None and q["agl"] < settings.PNP_MAX_ALT_M and "_p0" in final:
            t = time.time()
            G, lat_c, lon_c = final["_crop"]
            try:
                pr = self.pnp(meta, q["info"], G["rw"], G["rh"], final["_p0"], final["_p1"], G["g_m"], G["wc"],
                              G["hc"], lat_c, lon_c, final["lat"], final["lon"])
                info["pnp"] = (bool(pr.used_pnp), pr.reason, round(float(pr.shift_vs_homog_m), 2))
                if pr.used_pnp:
                    out.update(lat=float(pr.est_lat), lon=float(pr.est_lon))
            except Exception as e:  # PnP is a refinement: never lose the homography answer
                info["pnp"] = (False, f"error {type(e).__name__}: {e}", 0.0)
            self._mark("pnp", t)
        return out

    def _pnp_veto(self, meta, q, r):
        """FALLBACK_PNP_VETO: PnP (sd/pnp.py, the T6 gates) on a stage-3 fallback pick's homography inliers. The pick is
        refused when the pose those inliers imply fails a gate (altitude vs metadata, attitude vs IMU, reprojection,
        shift): a tile that only looks alike gives a camera at the wrong height or attitude. Returns the reason
        (refused) or None (kept; also when PnP is off, has no inliers or raises)."""
        if self.pnp is None or "_p0" not in r:
            return None
        G, lat_c, lon_c = r["_crop"]
        t = time.time()
        try:
            pr = self.pnp(meta, q["info"], G["rw"], G["rh"], r["_p0"], r["_p1"], G["g_m"], G["wc"], G["hc"], lat_c,
                          lon_c, r["lat"], r["lon"])
        except Exception as e:
            log(f"fallback PnP veto: {type(e).__name__}: {e} (pick kept)")
            return None
        finally:
            self._mark("veto", t)
        return None if pr.used_pnp else pr.reason

    def _fallback_study(self, meta, q, g, cands, lat_sc, lon_sc):
        """FALLBACK_STUDY (offline tuning only, never in a timed run): stage 3 + fallback_pick on every window of 4
        consecutive coarse candidates (ranks 0-3, 4-7, ...), whatever the frame's own answer, and for each window's
        best valid candidate (ratio gate or not) the refit crop and PnP diagnostics. Windows without the right tile
        stand in for the Orin's frames whose truncated rerank left the right tile out of the top 4."""
        G3 = self._geom(q, g, settings.LEGACY_S3_GEOM)
        GR = self._geom(q, g, settings.REFIT_GEOM)
        out = []
        for w0 in range(0, min(len(cands), settings.FALLBACK_STUDY_K), settings.LEGACY_S3_K):
            res = []
            for k in range(w0, min(w0 + settings.LEGACY_S3_K, len(cands))):
                r = self._try(G3, cands[k][0], cands[k][1], self.matcher, settings.FALLBACK_MIN_INLIERS, lat_sc,
                              lon_sc, "study")
                if r is not None:
                    r["rank"] = k
                    res.append(r)
            pick, ratio = fallback_pick(res, settings.FALLBACK_MIN_INLIERS, settings.FALLBACK_MIN_RATIO)
            anyp, _ = fallback_pick(res, settings.FALLBACK_MIN_INLIERS, 0.0)
            rec = {"w": w0, "n": len(res), "gate": pick is not None, "ratio": None if ratio != ratio else round(ratio, 3),
                   "inls": [r["inliers"] for r in res]}
            if anyp is not None:
                b = res[anyp]
                rec.update(rank=b["rank"], inl=b["inliers"], lat=b["lat"], lon=b["lon"], scale=round(b["scale"], 3),
                           rot=round(b["rot"], 1), iratio=round(b["ratio"], 3), dist_sc=round(b["dist_sc"], 1))
                rr = self._try(GR, b["lat"], b["lon"], self.matcher2, settings.REFIT_MIN_INLIERS, lat_sc, lon_sc,
                               "study")
                if rr is not None:
                    rec["refit"] = (rr["inliers"], rr.get("fail", ["nofit"]),
                                    None if rr.get("lat") is None else
                                    round(float(geo.haversine_m(rr["lat"], rr["lon"], b["lat"], b["lon"])), 1))
                if self.pnp is not None and "_p0" in b:
                    G, lat_c, lon_c = b["_crop"]
                    try:
                        pr = self.pnp(meta, q["info"], G["rw"], G["rh"], b["_p0"], b["_p1"], G["g_m"], G["wc"],
                                      G["hc"], lat_c, lon_c, b["lat"], b["lon"])
                        rec["pnp"] = (bool(pr.used_pnp), pr.reason, round(float(pr.cam_agl_m), 1),
                                      round(float(pr.reproj_med_px), 2), round(float(pr.rot_diff_deg), 1),
                                      round(float(pr.shift_vs_homog_m), 1), int(pr.n_pnp_inliers))
                    except Exception as e:
                        rec["pnp"] = (False, f"error {type(e).__name__}", None, None, None, None, 0)
            out.append(rec)
        return out

    # -- fine: FINE_SCHEDULE "t8" / "t9" / "t10" (sd/ttiers.py) ---------------------------------------------------------
    _FlatDem = FlatDem
    _dem_bounds = staticmethod(dem_bounds)

    @classmethod
    def _t_dem(cls, index=None, preprocess_dir=None):
        """Load DEM tile(s) from index['dem'] (map_processing) or fallback to settings.PNP_DEM; else FlatDem (0 m)."""
        dem, _ = load_dem_from_index(index, preprocess_dir, settings.PNP_DEM,
                                     bbox=settings.T_DEM_BBOX, log=log, prefix="T tiers")
        return dem

    def _t_dem_for(self, lat_sc, lon_sc):
        """(dem, dem_active, dem_reason) for a frame's search centre: uses flat 0 m ground when the DEM file is
        missing or (lat_sc, lon_sc) falls outside all loaded DEM tiles (avoids clamping to a tile border)."""
        if self.tdem is None or getattr(self.tdem, "is_flat", False):
            return self._FlatDem(), False, "missing"
        if not dem_contains(self.tdem, lat_sc, lon_sc, self.tdem_bounds):
            if not self._tdem_oob_warned:
                b = self.tdem_bounds or dem_bounds(self.tdem)
                bstr = f" lat=[{b[1]:.4f}, {b[3]:.4f}] lon=[{b[0]:.4f}, {b[2]:.4f}]" if b else ""
                log(f"WARNING: T tiers: search centre ({lat_sc:.4f}, {lon_sc:.4f}) is outside DEM bounds{bstr}; "
                    f"falling back to flat ground at 0 m (any takeoff_dem_m datum will be disabled)")
                self._tdem_oob_warned = True
            return self._FlatDem(), False, "out_of_bounds"
        return self.tdem, True, "ok"

    def fine_t(self, meta, q, g, cands, lat_sc, lon_sc, t0, info, takeoff_dem_eff=None, global_peaks_uav=None):
        """the team's cascade_v2 tier FINE_SCHEDULE on our candidates (coarse order). Returns his output dict."""
        from . import ttiers
        name = settings.FINE_SCHEDULE
        budget = ttiers.Budget(t0, settings.DEADLINE_S, settings.T_COST_PRIOR_S, self.cancel)
        dem, dem_active, dem_reason = self._t_dem_for(lat_sc, lon_sc)
        rcfg = settings.resolve_tier_config(name)
        cfg = ttiers.tier_cfg(rcfg)
        if info.get("b13_low"):   # T13: fallback stages off on low frames (this frame's cfg copy only)
            off = set(rcfg.get("b13_low_off_stages") or ())
            if "s2a" in off:
                cfg.s2a_enabled = False
            if "s2b" in off:
                cfg.s2b_enabled = False
            if "b6" in off:
                cfg.b6_stage2e_orient_rc = False
                global_peaks_uav = None
        if dem_active and takeoff_dem_eff is not None:
            cfg.takeoff_dem_m = float(takeoff_dem_eff)
        if not dem_active and cfg.takeoff_dem_m is not None:
            # Flat 0 m ground has z_fp = 0: keeping a non-zero takeoff_dem_m override would bias
            # agl_expected_m by +takeoff_dem_m and reject valid altitudes.
            cfg.takeoff_dem_m = None
        env = {"matcher": self.matcher2, "maps": self.maps, "dem": dem, "evaluate": self.evaluate_matches}
        run_kw = dict(budget=budget, mark=self._mark)
        if global_peaks_uav is not None:
            run_kw["global_peaks_uav"] = global_peaks_uav
        out = ttiers.run_on_list(env, q, meta, g, lat_sc, lon_sc, [(c[0], c[1]) for c in cands],
                                 cfg, {}, **run_kw)
        t_info = {"tier": name, "dem_active": dem_active, "dem_reason": dem_reason,
                  "stage": out["stage"], "cand_idx": out["cand_idx"], "inliers": int(out["inliers"]),
                  "reproj_px": out["reproj_px"], "ops": out["ops"],
                  "orin_model_s": round(ttiers.calibrated_orin_nx_15w_s(out["ops"]), 3),
                  "refused": out.get("refused"), "s1": out.get("s1"), "cost": budget.cost}
        if "b6_s" in out:
            t_info["b6_s"] = out["b6_s"]
        if "b7" in out:
            t_info["b7"] = out["b7"]
        info["t"] = t_info
        info["schedule"] = settings.FINE_SCHEDULE
        if out["answered"]:
            info["by"] = f"{name}:{out['stage']}"
        return out

    def localise(self, image_path, meta, t0=None):
        """Returns (status, lat, lon, confidence, info). status is 'match' or 'no_match'."""
        t0 = t0 or time.time()
        self._tl, self._t0 = [("start", round(time.time() - t0, 3), round(time.time() - t0, 3))], t0
        lat_sc, lon_sc = fnum(meta, "lat_sc"), fnum(meta, "lon_sc")
        blk = settings.resolve_tier_config() if self.ttier else None
        meta_eff, takeoff_dem_eff, b4_info = meta, None, None
        if blk and blk.get("b4_flyable_dem_agl"):
            from . import t12_ops
            dem_b4, dem_b4_active, _ = self._t_dem_for(lat_sc, lon_sc)
            if dem_b4_active:
                meta_eff, takeoff_dem_eff, b4_info = t12_ops.apply_b4_flyable_dem_agl(
                    meta, dem_b4, lat_sc, lon_sc,
                    min_flyable_clearance_m=float(blk.get("b4_min_flyable_clearance_m", 20.0)),
                    min_flyable_frac=float(blk.get("b4_min_flyable_frac", 0.25)),
                    deadband_m=float(blk.get("b4_deadband_m", 40.0)),
                )
            else:
                b4_info = {"b4_active": False, "reason": "missing_dem"}
        t_p = time.time()
        q = prepare(meta_eff, image_path)
        self._mark("prepare", t_p)
        info = {"tl": self._tl}
        if b4_info is not None:
            info["b4"] = b4_info
        k = None
        if self.ttier:   # T9..T12 also try coarse ranks s1_k + 1 .. s2b_k_tail_max and B6 local_k
            k = max(
                settings.TOP_K,
                blk["s1_k"],
                blk["s2b_k_tail_max"] if blk["s2b_enabled"] else 0,
                int(blk.get("b6_local_k") or 0) if blk.get("b6_stage2e_orient_rc") else 0,
            )
        g, cands = self.candidates(q, lat_sc, lon_sc, info, k, meta=meta_eff, blk=blk,
                                   deadline=t0 + settings.DEADLINE_S, alt_csv=fnum(meta, "alt", float("nan")))
        global_peaks_uav = info.pop("global_peaks_uav", None)
        if global_peaks_uav is not None:
            info["n_global_peaks"] = len(global_peaks_uav)
        info.update(level=g, preview_gsd=round(q["preview_gsd"], 3), n_cand=len(cands))
        if not cands:
            return "no_match", lat_sc, lon_sc, 0.0, info
        # retrieval-only estimate: top tile centre (= footprint centre) moved back to the nadir
        ce, cn = q["centre_offset_m"]
        rlat, rlon = geo.local_to_latlon(-ce, -cn, cands[0][0], cands[0][1])
        info["ret"] = (round(float(rlat), 7), round(float(rlon), 7), round(cands[0][2], 4))
        if not settings.FINE_MATCHING:
            return "match", float(rlat), float(rlon), max(0.0, min(1.0, cands[0][2])), info

        if self.ttier:
            out = self.fine_t(meta_eff, q, g, cands, lat_sc, lon_sc, t0, info,
                              takeoff_dem_eff=takeoff_dem_eff, global_peaks_uav=global_peaks_uav)
            if out["answered"]:
                conf = min(1.0, float(out["inliers"]) / settings.STRONG_INLIERS)
                return "match", float(out["est_lat"]), float(out["est_lon"]), conf, info
            return "no_match", float(rlat), float(rlon), 0.0, info

        if settings.MATCHER2 == "disk_lg" and settings.FINE_SCHEDULE == "legacy_final":
            best = self.fine_legacy(meta, q, g, cands, lat_sc, lon_sc, t0, info)
            info["best"] = best
            conf = min(1.0, best["inliers"] / settings.STRONG_INLIERS) if best else 0.0
            if best is not None and "lat" in best and best["ok"]:
                return "match", best["lat"], best["lon"], conf, info
            if best is not None and "lat" in best:
                return "no_match", best["lat"], best["lon"], conf, info
            return "no_match", float(rlat), float(rlon), 0.0, info

        # common matching resolution: the satellite crop (query extent + margin) fits MATCH_LONG_SIDE
        qi = q["info"]
        ho, wo = qi["shape"]
        margin_m = settings.CROP_MARGIN_TILES * settings.TILE_PX * g
        wc_m, hc_m = wo * qi["gsd"] + 2 * margin_m, ho * qi["gsd"] + 2 * margin_m
        g_m = max(qi["gsd"] / settings.MATCH_UPSAMPLE, max(wc_m, hc_m) / match_long_side(q["agl"]))
        wc, hc = int(round(wc_m / g_m)), int(round(hc_m / g_m))
        rw, rh = max(16, int(round(wo * qi["gsd"] / g_m))), max(16, int(round(ho * qi["gsd"] / g_m)))
        qimg = cv2.resize(q["image"], (rw, rh), interpolation=cv2.INTER_AREA if rw <= wo else cv2.INTER_LINEAR)
        qmask = cv2.resize(q["valid"].astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
        sx, sy = rw / wo, rh / ho
        quav = ((qi["uav_px"][0] + 0.5) * sx - 0.5, (qi["uav_px"][1] + 0.5) * sy - 0.5)
        best, slowest, tried, tried2, best2 = None, 0.0, [], [], None

        def record(k, score, r):
            nonlocal best
            r.update(rank=k, score=round(score, 4))
            tried.append((k, r["inliers"], round(r.get("ratio", 0.0), 3), round(r.get("scale", 0.0), 3),
                          round(r.get("rot", 0.0), 1), r.get("fail", ["nofit"]), r.get("lat"), r.get("lon")))
            if best is None or (r["ok"], r["inliers"]) > (best["ok"], best["inliers"]):
                best = r
            return r["ok"] and r["inliers"] >= settings.STRONG_INLIERS

        B = max(1, int(settings.XOFTR_BATCH))
        if self.matcher2 is not None and settings.FINE_SCHEDULE == "two_pass":
            m2_thr = settings.MIN_INLIERS_DISK if settings.MATCHER2 == "disk_lg" else settings.MIN_INLIERS2
            pass1_end = settings.DEADLINE_S - settings.FALLBACK_RESERVE_S
            crops, slow2 = {}, 0.0
            # pass 1: MATCHER2 on every candidate in coarse order; the first accept answers the frame
            for k, (lat_t, lon_t, score) in enumerate(cands):
                if time.time() - t0 + slow2 > pass1_end or self.cancel.is_set():
                    info["stopped_at"] = k
                    break
                t = time.time()
                sat, smask = self.maps.render(lat_t, lon_t, g_m, wc, hc)
                self._mark("render", t)
                if smask.mean() < 0.2:
                    slow2 = max(slow2, time.time() - t)
                    continue
                if k < settings.FALLBACK_TOPK:
                    crops[k] = (lat_t, lon_t, score, sat, smask)
                t_m2 = time.time()
                p0, p1, _ = self.matcher2(qimg, qmask, sat, smask)
                r2 = self.evaluate_matches(p0, p1, qmask, smask, quav, g_m, lat_t, lon_t, wc, hc, lat_sc, lon_sc,
                                           min_inliers=m2_thr)
                self._mark("m2", t_m2)
                if tried2:  # the first candidate also extracts the query features once: not a per-candidate cost
                    slow2 = max(slow2, time.time() - t)
                tried2.append((k, r2["inliers"], round(r2.get("ratio", 0.0), 3), round(r2.get("scale", 0.0), 3),
                               round(r2.get("rot", 0.0), 1), r2.get("fail", ["nofit"]), r2.get("lat"), r2.get("lon")))
                if r2["ok"]:
                    best2 = dict(r2, rank=k, score=round(score, 4))
                    break
            # pass 2, only when pass 1 accepted nothing: MATCHER on the first FALLBACK_TOPK candidates (coarse order),
            # all of them (no early stop), then the team's ratio-gated max-inliers pick (fallback_pick)
            if best2 is None and crops:
                res2 = []
                for k in sorted(crops):
                    if time.time() - t0 + slowest > settings.DEADLINE_S or self.cancel.is_set():
                        info["stopped_at1"] = k
                        break
                    lat_t, lon_t, score, sat, smask = crops[k]
                    t = time.time()
                    p0, p1, _ = self.matcher(qimg, qmask, sat, smask)
                    r = self.evaluate_matches(p0, p1, qmask, smask, quav, g_m, lat_t, lon_t, wc, hc, lat_sc, lon_sc)
                    self._mark("m1", t)
                    slowest = max(slowest, time.time() - t)
                    r.update(rank=k, score=round(score, 4))
                    res2.append(r)
                    tried.append((k, r["inliers"], round(r.get("ratio", 0.0), 3), round(r.get("scale", 0.0), 3),
                                  round(r.get("rot", 0.0), 1), r.get("fail", ["nofit"]), r.get("lat"), r.get("lon")))
                pick, r12 = fallback_pick(res2, settings.FALLBACK_MIN_INLIERS, settings.FALLBACK_MIN_RATIO)
                info["fallback_ratio"] = round(r12, 3)
                if pick is not None:
                    best = dict(res2[pick], ok=True, fail=[])
                    info["by"] = settings.MATCHER + "_fallback"
                elif res2:
                    best = dict(max(res2, key=lambda r: r["inliers"]), ok=False)
            info["schedule"] = "two_pass"
        elif B == 1:  # one candidate at a time (the validated path; with MATCHER2: the interleaved cascade)
            for k, (lat_t, lon_t, score) in enumerate(cands):
                if time.time() - t0 + slowest > settings.DEADLINE_S or self.cancel.is_set():
                    info["stopped_at"] = k
                    break
                t = time.time()
                # crop centred on the candidate footprint centre; quav is relative to the query image,
                # whose centre is the footprint centre (extent symmetric about it)
                r, r2 = self.match_candidate(qimg, qmask, quav, g_m, lat_t, lon_t, wc, hc, lat_sc, lon_sc, t0)
                slowest = max(slowest, time.time() - t)
                if r2 is not None:
                    tried2.append((k, r2["inliers"], round(r2.get("ratio", 0.0), 3), round(r2.get("scale", 0.0), 3),
                                   round(r2.get("rot", 0.0), 1), r2.get("fail", ["nofit"]), r2.get("lat"), r2.get("lon")))
                    if r2["ok"]:
                        best2 = dict(r2, rank=k, score=round(score, 4))
                        break
                if r is None:
                    continue
                if record(k, score, r):
                    break
        else:  # XOFTR_BATCH candidates per XoFTR call: all crops of one image have the same size (wc x hc)
            for k0 in range(0, len(cands), B):
                if time.time() - t0 + slowest > settings.DEADLINE_S or self.cancel.is_set():  # slowest = chunk so far
                    info["stopped_at"] = k0
                    break
                t = time.time()
                chunk = []
                for k in range(k0, min(k0 + B, len(cands))):
                    lat_t, lon_t, score = cands[k]
                    sat, smask = self.maps.render(lat_t, lon_t, g_m, wc, hc)
                    if smask.mean() >= 0.2:
                        chunk.append((k, lat_t, lon_t, score, sat, smask))
                strong = False
                if chunk:
                    outs = self.matcher.match_batch(qimg, qmask, [c[4] for c in chunk], [c[5] for c in chunk])
                    for (k, lat_t, lon_t, score, sat, smask), (p0, p1, _) in zip(chunk, outs):
                        r = self.evaluate_matches(p0, p1, qmask, smask, quav, g_m, lat_t, lon_t, wc, hc, lat_sc, lon_sc)
                        strong = record(k, score, r) or strong
                slowest = max(slowest, time.time() - t)
                if strong:
                    break
            info["batch"] = B
        if self.matcher2 is not None:
            info["tried2"] = tried2  # second matcher, same tuple layout
            if best2 is not None and not (best and best["ok"]):  # XoFTR accept wins; else the MATCHER2 accept
                best = best2
                info["by"] = settings.MATCHER2
        info["best"] = best
        info["tried"] = tried  # (rank, inliers, ratio, scale, rot, failed checks, lat, lon): ablations offline
        conf = min(1.0, best["inliers"] / settings.STRONG_INLIERS) if best else 0.0
        if best is not None and "lat" in best and (best["ok"] or not settings.REJECT):
            return "match", best["lat"], best["lon"], conf, info
        # best guess for the record (never scored)
        if best is not None and "lat" in best:
            return "no_match", best["lat"], best["lon"], conf, info
        return "no_match", float(rlat), float(rlon), 0.0, info
