"""Shared pytest configuration for Thermal-GeoLoc tests.

Ensures both `src/` (for `thermal_geoloc`) and the repository root (for `scripts`)
are importable without requiring an editable install.
"""
import os
import sys

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(TESTS_DIR, ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")

for _p in (SRC_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
