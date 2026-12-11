"""Coordinate transformations between WGS84 and Gauss-Kruger projection."""
from __future__ import annotations

import math

WGS84_A = 6378137.0
WGS84_F = 1 / 298.257223563
WGS84_E2 = 2 * WGS84_F - WGS84_F ** 2
DEFAULT_LON0_DEG = 126.0
K0 = 1.0


def wgs84_to_gk(
    lat: float, lon: float, lon0_deg: float = DEFAULT_LON0_DEG
) -> tuple[float, float]:
    """Convert WGS84 (lat, lon in degrees) to Gauss-Kruger (easting, northing in meters)."""
    lat_r = math.radians(lat)
    lon_r = math.radians(lon)
    lon0_r = math.radians(lon0_deg)
    dlon = lon_r - lon0_r

    n_val = WGS84_A / math.sqrt(1 - WGS84_E2 * math.sin(lat_r) ** 2)
    t_val = math.tan(lat_r) ** 2
    c_val = WGS84_E2 * math.cos(lat_r) ** 2 / (1 - WGS84_E2)
    e4, e6 = WGS84_E2 ** 2, WGS84_E2 ** 3

    a0 = 1 - WGS84_E2 / 4 - 3 * e4 / 64 - 5 * e6 / 256
    a2 = 3 * WGS84_E2 / 8 + 3 * e4 / 32 + 45 * e6 / 1024
    a4 = 15 * e4 / 256 + 45 * e6 / 1024
    a6 = 35 * e6 / 3072
    m_val = WGS84_A * (
        a0 * lat_r
        - a2 * math.sin(2 * lat_r)
        + a4 * math.sin(4 * lat_r)
        - a6 * math.sin(6 * lat_r)
    )

    ep2 = WGS84_E2 / (1 - WGS84_E2)
    at = dlon * math.cos(lat_r)
    easting = (
        K0
        * n_val
        * (
            at
            + (1 - t_val + c_val) * at ** 3 / 6
            + (5 - 18 * t_val + t_val * t_val + 72 * c_val - 58 * ep2) * at ** 5 / 120
        )
        + 500000.0
    )
    northing = K0 * (
        m_val
        + n_val
        * math.tan(lat_r)
        * (at ** 2 / 2 + (5 - t_val + 9 * c_val + 4 * c_val * c_val) * at ** 4 / 24)
    )
    return easting, northing


def gk_to_wgs84(
    easting: float, northing: float, lon0_deg: float = DEFAULT_LON0_DEG
) -> tuple[float, float]:
    """Convert Gauss-Kruger (easting, northing in meters) to WGS84 (lat, lon in degrees)."""
    e0 = 500000.0
    lon0_r = math.radians(lon0_deg)
    e4, e6 = WGS84_E2 ** 2, WGS84_E2 ** 3
    a0 = 1 - WGS84_E2 / 4 - 3 * e4 / 64 - 5 * e6 / 256

    lat = northing / (WGS84_A * a0)
    lon = lon0_r
    for _ in range(10):
        sin_lat = math.sin(lat)
        cos_lat = math.cos(lat)
        n_val = WGS84_A / math.sqrt(1 - WGS84_E2 * sin_lat * sin_lat)
        t_val = math.tan(lat) ** 2
        c_val = WGS84_E2 * cos_lat * cos_lat / (1 - WGS84_E2)
        a2 = 3 * WGS84_E2 / 8 + 3 * e4 / 32 + 45 * e6 / 1024
        a4 = 15 * e4 / 256 + 45 * e6 / 1024
        a6 = 35 * e6 / 3072
        m_val = WGS84_A * (
            a0 * lat
            - a2 * math.sin(2 * lat)
            + a4 * math.sin(4 * lat)
            - a6 * math.sin(6 * lat)
        )
        dlon = lon - lon0_r
        ep2 = WGS84_E2 / (1 - WGS84_E2)
        at = dlon * cos_lat
        east_calc = (
            K0
            * n_val
            * (
                at
                + (1 - t_val + c_val) * at ** 3 / 6
                + (5 - 18 * t_val + t_val ** 2 + 72 * c_val - 58 * ep2) * at ** 5 / 120
            )
            + e0
        )
        north_calc = K0 * (
            m_val
            + n_val
            * math.tan(lat)
            * (at ** 2 / 2 + (5 - t_val + 9 * c_val + 4 * c_val ** 2) * at ** 4 / 24)
        )
        de = east_calc - easting
        dn = north_calc - northing
        lat -= dn / (WGS84_A * (1 - WGS84_E2) / (1 - WGS84_E2 * sin_lat ** 2) ** 1.5)
        lon -= de / (n_val * cos_lat)
        if abs(de) < 0.001 and abs(dn) < 0.001:
            break
    return math.degrees(lat), math.degrees(lon)


def distance(e1: float, n1: float, e2: float, n2: float) -> float:
    """Planar Euclidean distance in meters."""
    return math.hypot(e2 - e1, n2 - n1)
