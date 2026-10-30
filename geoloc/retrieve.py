"""CPU exact cosine baseline and coverage-aware translation-only NMS."""

import math
import numpy as np


def rank_candidates(descriptors, records, query, *, top_k, nms_radius_m,
                    stride_m, refinement_margin_m):
    """Return (record index, cosine) in deterministic descending score order.

    Only suppress when a retained full-query window covers the other grid
    centre's +/- half-stride truth domain in both axes. Margins are space
    beyond the *actual* query extent. Rotation/scale need extra allowance;
    this function makes no claim about coverage of missing map pixels.
    """
    desc = np.asarray(descriptors, dtype=np.float32)
    q = np.asarray(query, dtype=np.float32)
    if desc.ndim != 2 or q.shape != (desc.shape[1],) or len(records) != len(desc):
        raise ValueError("descriptor/query/metadata shapes disagree")
    if not np.isfinite(desc).all() or not np.isfinite(q).all():
        raise ValueError("nonfinite features")
    if top_k <= 0 or not all(math.isfinite(v) and v >= 0 for v in (nms_radius_m, stride_m, refinement_margin_m)) or stride_m == 0:
        raise ValueError("invalid search settings")
    norm = np.linalg.norm(q)
    norms = np.linalg.norm(desc, axis=1)
    if norm == 0 or (norms == 0).any():
        raise ValueError("zero feature vector")
    scores = (desc / norms[:, None]) @ (q / norm)
    # Tile identifiers break score ties independently of shard/load order.
    order = np.lexsort((records["col"], records["row"], records["level"], -scores))
    selected = []
    for index in order:
        suppressed = False
        for other, _ in selected:
            dx = abs(records[index]["centre_E"] - records[other]["centre_E"])
            dy = abs(records[index]["centre_N"] - records[other]["centre_N"])
            covered = max(dx, dy) + stride_m / 2 <= refinement_margin_m
            if dx * dx + dy * dy < nms_radius_m**2 and covered:
                suppressed = True
                break
        if not suppressed:
            selected.append((int(index), float(scores[index])))
            if len(selected) == top_k:
                break
    return selected

