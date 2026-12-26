#!/usr/bin/env python3
"""CLI entrypoint for offline satellite reference map preprocessing."""
import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from thermal_geoloc.cli import preprocess_main

if __name__ == "__main__":
    preprocess_main()
