"""Data types shared by every module. Frozen contract: change only together with CONTRACTS.md."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Frame:
    """One dev-set frame (a row of processed_data/devset/frames.csv)."""
    frame_id: str                 # filename without extension
    filename: str
    image_path: str
    split: str                    # "tune" | "test"
    band: str                     # config.ALT_BANDS label
    alt: float
    lat_sc: float                 # seeded offset prior (search centre)
    lon_sc: float
    lat_gt: float                 # ground truth: only evaluation code may read these
    lon_gt: float
    centre_off_e: float           # footprint centre minus nadir, metres (from prepare())
    centre_off_n: float
    debug: bool                   # example frame for the notebook (debug dumps)
    meta: Dict[str, str] = field(default_factory=dict)  # metadata row as strings, *_gtruth columns removed


@dataclass
class Query:
    """The retrieval input made from one frame (cre/querying.py)."""
    frame_id: str
    aspect: str                   # "squash" | "pad" | "native"
    preview: np.ndarray           # (h, w) uint8, north-up; squash: 256x256; pad/native: h, w multiples of 16
    preview_valid: np.ndarray     # (h, w) bool
    preview_gsd: float            # m/px of the preview (squash: geometric mean of x and y)
    level: float                  # tile level (m/px) chosen by the level policy
    centre_offset_m: Tuple[float, float]  # (east, north) footprint centre minus nadir
    lat_sc: float
    lon_sc: float


@dataclass
class TokenBundle:
    """DINOv3 outputs for ONE image. Layer L in 1..24 = output of block L passed through the final LayerNorm
    (L = 24 is last_hidden_state). cls is L2-normalised; patches are raw (not normalised)."""
    grid: Tuple[int, int]                     # (h, w) patches
    cls: Dict[int, np.ndarray]                # layer -> (D,) float32, L2-normalised
    patches: Dict[int, np.ndarray]            # layer -> (h, w, D) float32, raw
    patch_valid: np.ndarray                   # (h, w) bool: >= 50 % of the patch's pixels valid


@dataclass
class Candidate:
    rank: int                     # 1-based, after NMS
    row: int                      # row in tiles.npy
    lat: float                    # candidate centre = tile centre + offset (if a reranker gave one)
    lon: float
    tile_lat: float
    tile_lon: float
    level: float
    global_score: float
    rerank_score: Optional[float]
    fused_score: float
    offset_m: Optional[Tuple[float, float]]   # (east, north) metres, tile centre -> candidate centre


@dataclass
class RerankOutput:
    scores: np.ndarray                         # (N,) float, higher = better
    offsets_m: Optional[np.ndarray] = None     # (N, 2) float (east, north) metres, or None
    debug: Dict[str, object] = field(default_factory=dict)  # reranker-specific, see CONTRACTS.md


@dataclass
class RetrievalResult:
    frame_id: str
    level: float
    tile_m: float                              # tile ground size at this level (TILE_PX * level)
    disc_rows: np.ndarray                      # (n,) int64 rows of tiles.npy in the search disc, table order
    disc_scores: np.ndarray                    # (n,) float32 global scores, aligned with disc_rows
    order_rows: np.ndarray                     # (m,) final pre-NMS order: shortlist by fused score, then the rest
                                               #      of the disc by global score (m = n)
    order_fused: np.ndarray                    # (m,) fused score for shortlist rows, NaN for the rest
    shortlist_rows: np.ndarray                 # (N,) rows sent to the reranker, in global-score order (empty if none)
    candidates: List[Candidate]                # NMS-ed, up to max_k (evaluate uses EVAL_MAX_K, serve uses TOP_K)
    timings_ms: Dict[str, float]               # "global", "shortlist", "rerank", "nms", "total"
    debug: Dict[str, object] = field(default_factory=dict)
