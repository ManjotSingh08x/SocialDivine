"""Regression checks for coordinates, empty predictions, and geometric filtering."""

import unittest

import cv2
import numpy as np
import torch

from inference import XoFTRMatcher, estimate_geometry
from src.config.default import get_cfg_defaults
from src.utils.data_io import DataIOWrapper, lower_config
from src.xoftr.xoftr_module.fine_matching import FineSubMatching


class KnownMatches(torch.nn.Module):
    def forward(self, data):
        self.input_shapes = (data["image0"].shape, data["image1"].shape)
        device = data["image0"].device
        data["mkpts0_f"] = torch.tensor([[320., 188.]], device=device)
        data["mkpts1_f"] = torch.tensor([[320., 188.]], device=device)
        data["mconf_f"] = torch.tensor([0.8], device=device)


class InferenceTests(unittest.TestCase):
    def test_cpu_preprocessing_and_original_coordinates(self):
        model = KnownMatches()
        with torch.enable_grad():
            wrapper = DataIOWrapper(model, lower_config(get_cfg_defaults())["test"], device="cpu")
            self.assertTrue(torch.is_grad_enabled())
            result = wrapper.from_cv_imgs(np.zeros((301, 503), np.uint8), np.zeros((602, 1006, 3), np.uint8))
            self.assertTrue(torch.is_grad_enabled())
        self.assertEqual(model.input_shapes[0], (1, 1, 376, 640))
        np.testing.assert_allclose(result["mkpts0"], [[251.5, 150.5]])
        np.testing.assert_allclose(result["mkpts1"], [[503., 301.]])

    def test_inference_config_does_not_change_training_defaults(self):
        self.assertTrue(get_cfg_defaults(inference=True).XOFTR.FINE.INFERENCE)
        self.assertFalse(get_cfg_defaults().XOFTR.FINE.INFERENCE)

    def test_no_fabricated_match_when_fine_threshold_rejects_all(self):
        config = lower_config(get_cfg_defaults(inference=True))["xoftr"]
        config["fine"]["thr"] = 1.0
        matcher = FineSubMatching(config).eval()
        data = dict(hw0_c=(8, 8), hw1_c=(8, 8), hw0_f=(32, 32), hw0_i=(64, 64),
                    b_ids=torch.tensor([0]), i_ids=torch.tensor([20]), j_ids=torch.tensor([20]))
        with torch.inference_mode():
            matcher(torch.zeros(1, 25, 128), torch.zeros(1, 25, 128), data)
        self.assertEqual(data["mkpts0_f"].shape, (0, 2))
        self.assertEqual(data["mconf_f"].shape, (0,))

    def test_homography_direction_and_outlier_filter(self):
        rng = np.random.default_rng(7)
        pts0 = rng.uniform(0, 500, (60, 2)).astype(np.float32)
        expected = np.array([[1.1, 0.03, 21], [-0.02, 0.95, 34], [0.0001, 0.0002, 1]])
        pts1 = cv2.perspectiveTransform(pts0[None], expected)[0]
        pts1[-10:] = rng.uniform(0, 500, (10, 2))
        result = estimate_geometry(dict(mkpts0=pts0, mkpts1=pts1), "homography", threshold=1)
        self.assertTrue(result["geometry_valid"])
        self.assertGreaterEqual(result["inliers"].sum(), 48)
        self.assertLessEqual(result["inliers"][-10:].sum(), 1)
        np.testing.assert_allclose(result["homography"], expected, atol=1e-3)

    def test_insufficient_matches(self):
        pair = dict(mkpts0=np.zeros((3, 2), np.float32), mkpts1=np.zeros((3, 2), np.float32))
        for method in ("homography", "fundamental"):
            result = estimate_geometry(pair, method)
            self.assertFalse(result["geometry_valid"])
            self.assertFalse(result["inliers"].any())
            self.assertEqual(result[method].shape, (0, 0))

    def test_input_validation(self):
        with self.assertRaises(TypeError):
            XoFTRMatcher._read(np.zeros((10, 10), np.float32))
        with self.assertRaises(ValueError):
            XoFTRMatcher._read(np.zeros((10, 10, 4), np.uint8))
        with self.assertRaises(FileNotFoundError):
            XoFTRMatcher._read("/nonexistent/xoftr-test-image.jpg")


if __name__ == "__main__":
    unittest.main()
