"""Small geodesy helpers.

A local frame is an azimuthal-equidistant frame centred on a point:
x = metres east, y = metres north, distances exact from the centre. It is
used for every crop so that satellite pixels and the north-up query share
one metric, north-aligned grid whatever the CRS of the map is.
"""
import math
import threading
import numpy as np
from pyproj import CRS, Transformer

WGS84 = CRS.from_epsg(4326)
_TLS = threading.local()


def transformer(src, dst):
    """Thread-local cached pyproj transformer (always_xy). Safe under concurrent render threads."""
    cache = getattr(_TLS, "transformers", None)
    if cache is None:
        cache = _TLS.transformers = {}
    key = (CRS(src).srs, CRS(dst).srs)
    t = cache.get(key)
    if t is None:
        t = cache[key] = Transformer.from_crs(CRS(src), CRS(dst), always_xy=True)
    return t

_A, _F = 6378137.0, 1 / 298.257223563
_E2 = _F * (2 - _F)


def m_per_deg(lat_deg):
    """(metres per degree of latitude, metres per degree of longitude) on WGS84 at lat_deg."""
    s = math.sin(math.radians(lat_deg))
    w = 1 - _E2 * s * s
    m_lat = math.pi / 180 * _A * (1 - _E2) / w ** 1.5
    m_lon = math.pi / 180 * _A * math.cos(math.radians(lat_deg)) / math.sqrt(w)
    return m_lat, m_lon


def approx_offsets_m(lat, lon, lat0, lon0):
    """Fast east/north offsets (m) of arrays lat/lon from (lat0, lon0). Good to ~0.1 % within 10 km."""
    m_lat, m_lon = m_per_deg(lat0)
    return (np.asarray(lon) - lon0) * m_lon, (np.asarray(lat) - lat0) * m_lat


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(a))


def _radii(lat0):
    """(meridional M, prime-vertical N) radii of curvature of WGS84 at lat0, metres."""
    sl = math.sin(math.radians(lat0))
    w = 1 - _E2 * sl * sl
    return _A * (1 - _E2) / w ** 1.5, _A / math.sqrt(w)


def local_to_latlon(east, north, lat0, lon0):
    """Local frame (metres east/north of (lat0, lon0)) -> WGS84 lat/lon (degrees), vectorised.

    Spherical azimuthal-equidistant inverse on the local radii (north scaled by M, east by N): exact
    distances and true north at the centre; < 0.1 m from the ellipsoidal projection within 5 km.
    """
    M, N = _radii(lat0)
    x = np.asarray(east, np.float64) / N
    y = np.asarray(north, np.float64) / M
    c = np.hypot(x, y)  # angular distance, radians
    p0 = math.radians(lat0)
    sc, cc = np.sin(c), np.cos(c)
    with np.errstate(invalid="ignore", divide="ignore"):
        lat = np.arcsin(np.clip(cc * math.sin(p0) + np.where(c > 0, y * sc * math.cos(p0) / c, 0), -1, 1))
        lon = math.radians(lon0) + np.arctan2(x * sc, c * math.cos(p0) * cc - y * math.sin(p0) * sc)
    lat, lon = np.degrees(lat), np.degrees(lon)
    if np.ndim(east) == 0 and np.ndim(north) == 0:
        return float(lat), float(lon)
    return lat, lon


def local_to_crs(east, north, lat0, lon0, crs):
    """Local frame -> map CRS coordinates (x, y)."""
    lat, lon = local_to_latlon(east, north, lat0, lon0)
    return transformer(WGS84, crs).transform(lon, lat)


def latlon_to_crs(lat, lon, crs):
    return transformer(WGS84, crs).transform(lon, lat)
