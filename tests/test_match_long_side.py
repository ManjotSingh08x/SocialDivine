"""Altitude-adaptive matching crop cap (MATCH_LONG_SIDE_LOW vs MATCH_LONG_SIDE; (0, x) disables).

    PYTHONPATH=src:. python3 -m pytest -q tests/test_match_long_side.py
"""
import pytest

pytest.importorskip("cv2")

from thermal_geoloc import settings  # noqa: E402
from thermal_geoloc.localise import match_long_side  # noqa: E402


def test_match_long_side(monkeypatch):
    monkeypatch.setattr(settings, "MATCH_LONG_SIDE", 1280)
    monkeypatch.setattr(settings, "MATCH_LONG_SIDE_LOW", (0.0, 960))
    assert match_long_side(150.0) == 1280
    monkeypatch.setattr(settings, "MATCH_LONG_SIDE_LOW", (300.0, 960))
    assert match_long_side(150.0) == 960 and match_long_side(299.9) == 960
    assert match_long_side(300.0) == 1280 and match_long_side(1500.0) == 1280
