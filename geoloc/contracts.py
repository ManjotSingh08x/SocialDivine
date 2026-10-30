"""Interfaces for teammate-owned preprocessing and learned encoders."""

from dataclasses import dataclass
import math
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class NadirView:
    image: np.ndarray
    mask: np.ndarray
    nadir_uv: tuple[float, float]
    gsd_m: float
    ground_plane_note: str

    def __post_init__(self):
        if self.image.ndim not in (2, 3) or min(self.image.shape[:2]) <= 0:
            raise ValueError("expected a nonempty HW or HWC image")
        if self.mask.shape != self.image.shape[:2] or self.mask.dtype != bool:
            raise ValueError("expected a boolean validity mask matching the image")
        if not np.isfinite(self.image[self.mask]).all():
            raise ValueError("valid image pixels must be finite")
        if len(self.nadir_uv) != 2 or not all(math.isfinite(v) for v in self.nadir_uv):
            raise ValueError("finite nadir coordinates required")
        if not math.isfinite(self.gsd_m) or self.gsd_m <= 0 or not self.ground_plane_note:
            raise ValueError("positive GSD and explicit ground-plane assumption required")

    def pixel_to_local_m(self, u, v):
        """North-up pixel centres -> east/north offset relative to UAV nadir.

        The nadir may lie outside observed pixels. A later fitted transform
        must map this coordinate, rather than the centre of the array.
        """
        return (u - self.nadir_uv[0]) * self.gsd_m, -(v - self.nadir_uv[1]) * self.gsd_m

    @property
    def nadir_observed(self):
        u, v = self.nadir_uv
        height, width = self.mask.shape
        if not (-0.5 <= u < width - 0.5 and -0.5 <= v < height - 0.5):
            return False
        return bool(self.mask[math.floor(v + 0.5), math.floor(u + 0.5)])


class SatelliteEncoder(Protocol):
    """Implementations must expose a versioned, JSON-serializable contract.

    Include weights hash, projection hash, channels, normalization, resize/
    padding policy, descriptor dimension, patch grid geometry and pixel
    transforms. Input layout here is NCHW; NadirView itself uses HW/HWC.
    Device conversion and batching belong to the adapter, not the store.
    """

    contract: dict

    def encode_cls(self, tiles: np.ndarray) -> np.ndarray:
        """NCHW pixels -> ND global descriptors."""
        ...

