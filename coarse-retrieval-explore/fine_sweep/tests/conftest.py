import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_fs = os.path.dirname(_here)          # fine_sweep
_cre = os.path.dirname(_fs)           # coarse-retrieval-explore
for p in (_cre, _fs):
    if p not in sys.path:
        sys.path.insert(0, p)
