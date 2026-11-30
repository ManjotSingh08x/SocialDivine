# Only SuperPoint + LightGlue are used here. The other extractors need a newer kornia than the team image's
# (0.4.1, pinned for XoFTR), so they are optional imports.
from .lightglue import LightGlue  # noqa
from .superpoint import SuperPoint  # noqa
from .utils import match_pair  # noqa

try:  # noqa
    from .aliked import ALIKED  # noqa
    from .disk import DISK  # noqa
    from .dog_hardnet import DoGHardNet  # noqa
    from .sift import SIFT  # noqa
except ImportError:
    pass
