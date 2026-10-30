"""Competition score; physical geometry GSD must not replace scoring GSD."""

import math
from pyproj import Geod


def reference_sigma(altitude_m: float, focal_px: float) -> float:
    if not math.isfinite(altitude_m) or not math.isfinite(focal_px) or focal_px <= 0:
        raise ValueError("finite altitude and positive finite focal length required")
    return math.hypot(8, 3 * max(altitude_m, 100) / focal_px)


def points(error_m: float | None, sigma_m: float) -> int:
    if not math.isfinite(sigma_m) or sigma_m <= 0:
        raise ValueError("sigma must be positive and finite")
    if error_m is None:
        return 0
    if not math.isfinite(error_m) or error_m < 0:
        raise ValueError("error must be finite and nonnegative")
    for bound, value in ((1, 10), (2, 6), (4, 3), (8, 0)):
        if error_m <= bound * sigma_m:
            return value
    return -20


def geodesic_error_m(pred_latlon, truth_latlon):
    for lat, lon in (pred_latlon, truth_latlon):
        if not math.isfinite(lat) or not math.isfinite(lon) or not -90 <= lat <= 90 or not -180 <= lon <= 180:
            raise ValueError("invalid WGS84 latitude/longitude")
    _, _, distance = Geod(ellps="WGS84").inv(pred_latlon[1], pred_latlon[0], truth_latlon[1], truth_latlon[0])
    return distance

