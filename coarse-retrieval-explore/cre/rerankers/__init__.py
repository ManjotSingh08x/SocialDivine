from .base import Reranker  # noqa: F401
from .chamfer import ChamferReranker  # noqa: F401
from .mnn import MnnReranker  # noqa: F401
from .grid import GridReranker  # noqa: F401

RERANKER_TYPES = {"chamfer": ChamferReranker, "mnn": MnnReranker, "grid": GridReranker}
