from .base import GlobalScorer  # noqa: F401
from .cls import ClsScorer  # noqa: F401
from .gem import GemScorer  # noqa: F401
from .vlad import VladScorer, raw_vlad, spherical_kmeans  # noqa: F401
from .ext import ExtScorer  # noqa: F401

SCORER_TYPES = {"cls": ClsScorer, "gem": GemScorer, "vlad": VladScorer, "ext": ExtScorer}
