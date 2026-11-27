import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_fs = os.path.dirname(_here)
_cre = os.path.dirname(_fs)
for p in (_cre, _fs):
    if p not in sys.path:
        sys.path.insert(0, p)
