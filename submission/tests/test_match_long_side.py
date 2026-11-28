"""MATCH_LONG_SIDE_LOW: frames below its altitude use its crop cap, others MATCH_LONG_SIDE; (0, x) is off."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

from sd import settings  # noqa: E402
from sd.localise import match_long_side  # noqa: E402


def test_match_long_side(monkeypatch):
    monkeypatch.setattr(settings, "MATCH_LONG_SIDE", 1280)
    monkeypatch.setattr(settings, "MATCH_LONG_SIDE_LOW", (0.0, 960))
    assert match_long_side(150.0) == 1280
    monkeypatch.setattr(settings, "MATCH_LONG_SIDE_LOW", (300.0, 960))
    assert match_long_side(150.0) == 960 and match_long_side(299.9) == 960
    assert match_long_side(300.0) == 1280 and match_long_side(1500.0) == 1280
