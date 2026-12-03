"""scipy.fft.next_fast_len(n, real=True) without scipy (not in the image): the smallest 2^a 3^b 5^c >= n.
Checked equal to scipy 1.16 for every n in 1..40000 (tests/test_hheld.py::test_next_fast_len when scipy exists)."""
from ..handcrafted import next_fast_len as _nfl


def next_fast_len(n, real=True):
    if not real:
        raise NotImplementedError("only the real-transform lengths (5-smooth) are used")
    return _nfl(int(n))
