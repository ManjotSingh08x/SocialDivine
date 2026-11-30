"""SuperPoint + LightGlue copied from https://github.com/cvg/LightGlue at commit 5a650c4 (2026-10-26), Apache-2.0
(LICENSE here). SuperPoint's weights are MagicLeap's (non-commercial research licence).

Changes, each marked "FMC patch": no kornia (grey input only, no resizing), weights read from a local file
(`weights_path`) instead of torch.hub downloads, SuperPoint returns per-image lists so a batch of crops may have
different keypoint counts, and the import-time `cudnn.deterministic = True` is removed (it would also slow XoFTR
in the same process). The network maths is unchanged.
"""
from .lightglue import LightGlue  # noqa: F401
from .superpoint import SuperPoint  # noqa: F401
