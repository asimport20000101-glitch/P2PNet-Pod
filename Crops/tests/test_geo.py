"""Unit tests for Gauss-Kruger coordinate transformations."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_crop.geo import distance, gk_to_wgs84, wgs84_to_gk


def test_wgs84_gk_roundtrip():
    lat, lon = 35.123456, 126.456789
    e, n = wgs84_to_gk(lat, lon, lon0_deg=126.0)
    lat2, lon2 = gk_to_wgs84(e, n, lon0_deg=126.0)
    assert abs(lat2 - lat) < 1e-7
    assert abs(lon2 - lon) < 1e-7


def test_planar_distance():
    assert abs(distance(0.0, 0.0, 3.0, 4.0) - 5.0) < 1e-9
