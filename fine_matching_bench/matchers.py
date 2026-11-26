"""Point-matcher adapters with one contract: (qimg, qmask, sat, smask) -> (p0, p1, conf).

Inputs: (H, W) float32 grey in [0, 1] plus validity masks, both images already at the SAME ground resolution
(north-up, as sd/localise.py builds them). Outputs: matches in input pixel coordinates (float64), so the
homography, UAV projection and reject checks are the submission's own (Localiser.evaluate_matches).

One method per process: XoFTR, LoFTR and the MatchAnything ELoFTR each import a top-level `src` package.
"""
import os
import sys
from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F

from common import THIRD_PARTY, WEIGHTS, fill_invalid

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _path(p):
    if p not in sys.path:
        sys.path.insert(0, p)


def _pad(img, mult, square=False):
    """Zero-pad bottom/right to a multiple of `mult` (and to a square if asked); returns (padded, valid mask)."""
    h, w = img.shape
    ph, pw = -(-h // mult) * mult, -(-w // mult) * mult
    if square:
        ph = pw = max(ph, pw)
    out = np.zeros((ph, pw), np.float32)
    out[:h, :w] = img
    m = np.zeros((ph, pw), bool)
    m[:h, :w] = True
    return out, m


def _extend32(img):
    h, w = img.shape
    return np.pad(img, ((0, -h % 32), (0, -w % 32)), constant_values=float(img.mean()))


def _t(a):
    return torch.from_numpy(np.ascontiguousarray(a))[None, None].to(DEV)


def _np(x):
    return x.float().cpu().numpy().astype(np.float64)


class XoFTR:
    """The submission's XoFTRMatcher (autocast fp16, thresholds 0.3 / 0.1) with a given checkpoint."""

    def __init__(self, repo, ckpt):
        from sd.models import XoFTRMatcher

        self.m = XoFTRMatcher(repo_dir=repo, checkpoint=ckpt)

    def __call__(self, qimg, qmask, sat, smask):
        return self.m(qimg, qmask, sat, smask)


class MinimaLoFTR:
    """MINIMA-trained LoFTR (load_model.load_loftr: temp_bug_fix on, coarse threshold 0.2)."""

    def __init__(self, thr=0.2):
        _path(os.path.join(THIRD_PARTY, "MINIMA", "third_party", "LoFTR_minima"))
        from src.loftr import LoFTR, default_cfg

        cfg = deepcopy(default_cfg)
        cfg["coarse"]["temp_bug_fix"] = True
        cfg["match_coarse"]["thr"] = thr
        self.model = LoFTR(config=cfg)
        state = torch.load(os.path.join(WEIGHTS, "minima", "minima_loftr.ckpt"), map_location="cpu", weights_only=False)
        self.model.load_state_dict(state["state_dict"], strict=True)
        self.model = self.model.eval().to(DEV)

    @torch.inference_mode()
    def __call__(self, qimg, qmask, sat, smask):
        a, _ = _pad(fill_invalid(qimg, qmask), 8)
        b, _ = _pad(fill_invalid(sat, smask), 8)
        batch = {"image0": _t(a), "image1": _t(b)}
        self.model(batch)
        return _np(batch["mkpts0_f"]), _np(batch["mkpts1_f"]), _np(batch["mconf"])


def _pil_rgb(img):
    from PIL import Image

    return Image.fromarray(np.rint(np.clip(img, 0, 1) * 255).astype(np.uint8)).convert("RGB")


class MinimaRoMa:
    """MINIMA-trained RoMa (roma_outdoor, coarse 560 / upsample 864, 5000 sampled matches, fixed seed)."""

    def __init__(self, n_sample=5000):
        _path(os.path.join(THIRD_PARTY, "MINIMA", "third_party", "RoMa_minima"))
        from romatch import roma_outdoor

        state = torch.load(os.path.join(WEIGHTS, "minima", "minima_roma.pth"), map_location=DEV)
        self.model = roma_outdoor(device=DEV, weights=state)
        self.n = n_sample

    @torch.inference_mode()
    def __call__(self, qimg, qmask, sat, smask):
        torch.manual_seed(0)  # RoMa samples matches at random
        a, b = _pil_rgb(fill_invalid(qimg, qmask)), _pil_rgb(fill_invalid(sat, smask))
        warp, cert = self.model.match(a, b, device=DEV)
        m, c = self.model.sample(warp, cert, num=self.n)
        ka, kb = self.model.to_pixel_coordinates(m, qimg.shape[0], qimg.shape[1], sat.shape[0], sat.shape[1])
        return _np(ka), _np(kb), _np(c)


class MatchAnything:
    """MatchAnything ELoFTR / RoMa as the authors' HF-space wrapper runs them (thresholds 0.001 / 0.1).

    Difference to the wrapper: images are padded (not resized) to a /32 square, so both keep their common GSD.
    """

    def __init__(self, variant):
        root = os.path.join(THIRD_PARTY, "MatchAnything_space", "imcui", "third_party")
        _path(os.path.join(root, "MatchAnything"))
        _path(root)
        import pytorch_lightning.profilers  # their code imports the pre-2.0 name; same classes, renamed module

        sys.modules.setdefault("pytorch_lightning.profiler", pytorch_lightning.profilers)
        from MatchAnything.src.config.default import get_cfg_defaults
        from MatchAnything.src.lightning.lightning_loftr import PL_LoFTR

        cfg = get_cfg_defaults()
        cfg.merge_from_file(os.path.join(root, "MatchAnything", "configs", "models", f"{variant}_model.py"))
        if variant == "eloftr" and cfg.DATASET.NPE_NAME == "megadepth":
            cfg.LOFTR.COARSE.NPE = [832, 832, 832, 832]
        cfg.METHOD = f"matchanything_{variant}"
        cfg.LOFTR.MATCH_COARSE.THR = 0.001 if variant == "eloftr" else 0.1
        ckpt = os.path.join(WEIGHTS, "matchanything", "weights", f"matchanything_{variant}.ckpt")
        self.net = PL_LoFTR(cfg, pretrained_ckpt=ckpt, test_mode=True).matcher.eval().to(DEV)
        state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
        missing, unexpected = self.net.load_state_dict(state, strict=False)  # PL_LoFTR loads with strict=False
        if missing:
            raise RuntimeError(f"MatchAnything {variant}: {len(missing)} weights missing, e.g. {missing[:3]}")
        self.variant = variant

    @torch.inference_mode()
    def __call__(self, qimg, qmask, sat, smask):
        # their loader resizes images to /32 before the masked square pad (PAN pools the valid region by 4 at 1/8):
        # we extend each image to /32 with its fill value (unmasked), then square-pad with a mask
        a, ma = _pad(_extend32(fill_invalid(qimg, qmask)), 32, square=True)
        b, mb = _pad(_extend32(fill_invalid(sat, smask)), 32, square=True)
        batch = {"image0": _t(a), "image1": _t(b),
                 "image0_rgb_origin": _t(fill_invalid(qimg, qmask)).expand(-1, 3, -1, -1),
                 "image1_rgb_origin": _t(fill_invalid(sat, smask)).expand(-1, 3, -1, -1),
                 "origin_img_size0": torch.tensor([qimg.shape[:2]], device=DEV),
                 "origin_img_size1": torch.tensor([sat.shape[:2]], device=DEV)}
        coarse = lambda m: F.interpolate(torch.from_numpy(m)[None, None].float(), scale_factor=0.125,
                                         mode="nearest", recompute_scale_factor=False)[0].bool().to(DEV)
        batch.update(mask0=coarse(ma), mask1=coarse(mb))
        self.net(batch)
        return _np(batch["mkpts0_f"]), _np(batch["mkpts1_f"]), _np(batch["mconf"])


def build(name):
    x = os.path.join(THIRD_PARTY, "XoFTR")
    return {
        "xoftr640": lambda: XoFTR(x, os.path.join(WEIGHTS, "xoftr", "weights_xoftr_640.ckpt")),
        "xoftr840": lambda: XoFTR(x, os.path.join(WEIGHTS, "xoftr", "weights_xoftr_840.ckpt")),
        "minima_xoftr": lambda: XoFTR(os.path.join(THIRD_PARTY, "MINIMA", "third_party", "XoFTR"),
                                      os.path.join(WEIGHTS, "minima", "minima_xoftr.ckpt")),
        "minima_loftr": MinimaLoFTR,
        "minima_roma": MinimaRoMa,
        "ma_eloftr": lambda: MatchAnything("eloftr"),
        "ma_roma": lambda: MatchAnything("roma"),
    }[name]()


POINT_METHODS = ("xoftr640", "xoftr840", "minima_xoftr", "minima_loftr", "minima_roma", "ma_eloftr", "ma_roma")
