"""Production matching geometry, imported from fine_sweep (live.py) so training uses the same code as evaluation:
match_geometry with crop_margin / gsd_margin / match_upsample overrides, resize_query, settings S, patched()."""
from . import paths

paths.setup()

import live  # noqa: E402  (fine_sweep/live.py)

S, geometry, patched = live.S, live.geometry, live.patched


def geometry_patches(margin_ov, match_upsample):
    """margin_ov: margin_sweep config dict ({"crop_margin": m[, "gsd_margin": g]}); -> live.patched items."""
    items = [(S, "CROP_MARGIN_TILES", float(margin_ov["crop_margin"])), (S, "MATCH_UPSAMPLE", float(match_upsample))]
    if margin_ov.get("gsd_margin") is not None:
        items.append((geometry, "match_geometry", live.gsd_margin_geometry(float(margin_ov["gsd_margin"]))))
    return items
