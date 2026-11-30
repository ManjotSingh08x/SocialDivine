"""Query making (CONTRACTS.md section 7): one frame -> Query for one aspect (squash | pad | native).

`prepare_frame` is vendor.query.prepare on a Frame. `make_query` takes its output and never reads the ground truth.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import config
from .levels import LevelPolicy
from .types import Frame, Query
from .vendor import query as vquery


def prepare_frame(frame: Frame) -> dict:
    return vquery.prepare(frame.meta, frame.image_path)


def _resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Same rule as vendor.query.prepare: INTER_AREA when the source's short side is at least PREVIEW_PX."""
    src_short = min(img.shape[:2])
    interp = cv2.INTER_AREA if src_short >= config.PREVIEW_PX else cv2.INTER_LINEAR
    return cv2.resize(img, (w, h), interpolation=interp)


def _resize_valid(valid: np.ndarray, w: int, h: int) -> np.ndarray:
    return cv2.resize(valid.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST) > 0.5


def _pad_to_multiple(img: np.ndarray, fill) -> np.ndarray:
    """Pad to multiples of DINO_PATCH, symmetrically (an odd pixel goes bottom/right)."""
    m = config.DINO_PATCH
    h, w = img.shape
    H, W = -(-h // m) * m, -(-w // m) * m
    top, left = (H - h) // 2, (W - w) // 2
    out = np.full((H, W), fill, dtype=img.dtype)
    out[top:top + h, left:left + w] = img
    return out


def make_query(prepared: dict, frame: Frame, aspect: str, policy: LevelPolicy) -> Query:
    if aspect not in config.ASPECTS:
        raise ValueError(f"aspect {aspect!r} not in {config.ASPECTS}")
    img, valid, info = prepared["image"], prepared["valid"], prepared["info"]
    ho, wo = info["shape"]
    gsd = float(info["gsd"])
    P = config.PREVIEW_PX
    u8 = np.rint(img * 255).astype(np.uint8)
    cen = (float(prepared["centre_offset_m"][0]), float(prepared["centre_offset_m"][1]))

    if aspect == "squash":
        preview = np.asarray(prepared["preview"])
        preview_valid = _resize_valid(valid, P, P)
        preview_gsd = float(prepared["preview_gsd"])
    elif aspect == "pad":
        # long side -> PREVIEW_PX, short side scaled with it, then symmetric zero padding to multiples of 16
        if wo >= ho:
            nw, nh = P, max(1, round(ho * P / wo))
        else:
            nw, nh = max(1, round(wo * P / ho)), P
        preview = _pad_to_multiple(_resize(u8, nw, nh), 0)
        preview_valid = _pad_to_multiple(_resize_valid(valid, nw, nh), False)
        preview_gsd = max(ho, wo) * gsd / P
    else:  # native: GSD equal to the chosen level, image centre kept at the footprint centre
        g0 = max(ho, wo) * gsd / P
        level0 = policy.choose(g0)
        nw = max(1, round(wo * gsd / level0))
        nh = max(1, round(ho * gsd / level0))
        interp = cv2.INTER_AREA if level0 > gsd else cv2.INTER_LINEAR  # shrinking: area; enlarging: bilinear
        resized = cv2.resize(u8, (nw, nh), interpolation=interp)
        preview = _pad_to_multiple(resized, 0)
        preview_valid = _pad_to_multiple(_resize_valid(valid, nw, nh), False)
        preview_gsd = level = level0

    if aspect != "native":
        level = policy.choose(preview_gsd)
    return Query(frame_id=frame.frame_id, aspect=aspect, preview=preview, preview_valid=preview_valid,
                 preview_gsd=float(preview_gsd), level=float(level), centre_offset_m=cen,
                 lat_sc=frame.lat_sc, lon_sc=frame.lon_sc)
