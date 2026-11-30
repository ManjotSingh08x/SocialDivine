# Shim: the vendored modules read their settings from cre.config (see CONTRACTS.md). Nothing extra is needed:
# every name they reference (TILE_PX, QUERY_*, STRETCH_PERCENTILES, PYRAMID_FACTORS, MAX_NATIVE_DECIMATION, TILE_STRIDE_FRACTION, DINO_DTYPE) exists in config.
from ..config import *  # noqa: F401,F403
