"""Match an image pair with local XoFTR weights, returning original pixel coordinates."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "XoFTR"))

from src.config.default import get_cfg_defaults
from src.utils.data_io import DataIOWrapper, lower_config
from src.xoftr import XoFTR


class XoFTRMatcher:
    """Load once and reuse for pairs; arrays are uint8 grayscale or OpenCV BGR."""

    def __init__(
        self,
        resolution: int = 640,
        device: str = "auto",
        checkpoint: str | Path | None = None,
        coarse_threshold: float = 0.3,
        fine_threshold: float = 0.1,
        denser: bool = False,
    ):
        if resolution not in (640, 840):
            raise ValueError("resolution must be 640 or 840")
        if not (0 <= coarse_threshold <= 1 and 0 <= fine_threshold <= 1):
            raise ValueError("Matching thresholds must be between 0 and 1")
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        self.checkpoint = Path(checkpoint) if checkpoint else ROOT / "weights" / f"weights_xoftr_{resolution}.ckpt"
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint}")
        config = lower_config(get_cfg_defaults(inference=True))
        config["xoftr"]["match_coarse"]["thr"] = coarse_threshold
        config["xoftr"]["fine"]["thr"] = fine_threshold
        config["xoftr"]["fine"]["denser"] = denser
        config["test"]["img0_resize"] = resolution
        config["test"]["img1_resize"] = resolution
        self.matcher = DataIOWrapper(
            XoFTR(config["xoftr"]), config["test"],
            ckpt=str(self.checkpoint), device=self.device,
        )

    @staticmethod
    def _read(image: str | Path | np.ndarray) -> np.ndarray:
        if isinstance(image, (str, Path)):
            path = Path(image)
            if not path.is_file():
                raise FileNotFoundError(f"Image not found: {path}")
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot decode image: {path}")
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise TypeError("Input must be an image path or a uint8 NumPy array")
        if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
            raise ValueError("Expected a grayscale or three-channel BGR image")
        if min(image.shape[:2]) == 0:
            raise ValueError("Image cannot be empty")
        return image

    @torch.inference_mode()
    def __call__(self, image0: str | Path | np.ndarray, image1: str | Path | np.ndarray) -> dict:
        """Return mkpts0/mkpts1 (N,2), mconf (N,), matches (N,4), and input images."""
        return self.matcher.from_cv_imgs(self._read(image0), self._read(image1))


def estimate_geometry(result: dict, method: str, threshold: float = 3.0) -> dict:
    """Fit image0 -> image1 geometry; a failed fit returns an empty matrix and no inliers."""
    if method not in ("homography", "fundamental"):
        raise ValueError("method must be homography or fundamental")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("RANSAC threshold must be positive and finite")
    pts0, pts1 = result["mkpts0"], result["mkpts1"]
    matrix, mask = None, None
    if len(pts0) >= (4 if method == "homography" else 8):
        kwargs = dict(method=cv2.USAC_MAGSAC, ransacReprojThreshold=threshold,
                      confidence=0.999, maxIters=10000)
        try:
            if method == "homography":
                matrix, mask = cv2.findHomography(pts0, pts1, **kwargs)
            else:
                matrix, mask = cv2.findFundamentalMat(pts0, pts1, **kwargs)
        except cv2.error:
            matrix, mask = None, None
    valid = matrix is not None and mask is not None and matrix.shape == (3, 3) and np.isfinite(matrix).all()
    return {
        method: matrix if valid else np.empty((0, 0), dtype=np.float64),
        "inliers": mask.ravel().astype(bool) if valid else np.zeros(len(pts0), dtype=bool),
        "geometry_valid": np.bool_(valid),
    }


def save_visualization(result: dict, path: Path, inliers: np.ndarray | None = None) -> None:
    selection = np.flatnonzero(inliers) if inliers is not None else np.arange(len(result["mconf"]))
    selection = selection[np.argsort(result["mconf"][selection])[::-1][:1000]]
    points0 = [cv2.KeyPoint(float(x), float(y), 2) for x, y in result["mkpts0"][selection]]
    points1 = [cv2.KeyPoint(float(x), float(y), 2) for x, y in result["mkpts1"][selection]]
    matches = [cv2.DMatch(i, i, 0) for i in range(len(selection))]
    canvas = cv2.drawMatches(result["img0"], points0, result["img1"], points1, matches, None,
                             matchColor=(0, 220, 0), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Could not save visualization: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image0", type=Path)
    parser.add_argument("image1", type=Path)
    parser.add_argument("--resolution", type=int, choices=(640, 840), default=640)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--coarse-threshold", type=float, default=0.3)
    parser.add_argument("--fine-threshold", type=float, default=0.1)
    parser.add_argument("--denser", action="store_true")
    parser.add_argument("--geometry", choices=("none", "homography", "fundamental"), default="none")
    parser.add_argument("--ransac-threshold", type=float, default=3.0, help="Threshold in original image pixels")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "matches.npz")
    parser.add_argument("--visualization", type=Path)
    args = parser.parse_args()
    for path in (args.image0, args.image1):
        if not path.is_file():
            parser.error(f"Image not found: {path}")
    if args.output.suffix.lower() != ".npz":
        parser.error("--output must have a .npz extension")
    matcher = XoFTRMatcher(args.resolution, args.device, args.checkpoint,
                           args.coarse_threshold, args.fine_threshold, args.denser)
    result = matcher(args.image0, args.image1)
    arrays = {key: result[key] for key in ("mkpts0", "mkpts1", "mconf", "matches")}
    if args.geometry != "none":
        arrays.update(estimate_geometry(result, args.geometry, args.ransac_threshold))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    if args.visualization:
        save_visualization(result, args.visualization, arrays.get("inliers"))
    summary = {"device": str(matcher.device), "matches": len(result["mconf"]),
               "resolution": args.resolution, "geometry": args.geometry, "output": str(args.output.resolve())}
    if args.geometry != "none":
        summary.update(inliers=int(arrays["inliers"].sum()), geometry_valid=bool(arrays["geometry_valid"]))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
