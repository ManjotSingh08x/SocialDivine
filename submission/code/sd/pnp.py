"""6-DoF PnP position refinement of an accepted fine-stage answer (the team's T6, fine_ret_cascade_integration):

the accepted crop's homography inliers (query north-up pixels p0 <-> satellite crop pixels p1) are turned into
undistorted sensor pixels (inverting query.north_up + the matcher resize with the nominal metadata pose) and 3D local
NED ground points (crop pixels -> metres, heights from a DEM, or flat ground without one); OpenCV solvePnPRansac
(2 px, from the IMU pose + homography nadir) + solvePnPRefineLM give the camera centre, which replaces the homography
nadir only when every gate passes (median reprojection <= 2.5 px, |altitude - metadata| <= 25 %, attitude within 15 deg
of the IMU, shift <= 200 m, >= 15 PnP inliers, camera > 10 m above ground). Exactly the frozen T6 configuration
(frozen/t6_pnp_dem_test320_manifest.json "T6": mode pnp_lm, DEM Copernicus GLO-30 windowed to PNP_DEM_BBOX), called
as analysis/run_pnp_tune_ablation.py does (pitch/roll wrapped to [-180, 180), inliers as float32)."""
import math
import os

import cv2
import numpy as np

from . import settings
from .dem import dem_contains, load_dem_from_index
from .pnp_pose import (R_BODY_FROM_CAM, body_to_ned, crop_px_to_local_ned,
                       northup_match_to_undistorted_uv, solve_pnp_pose)
from .query import fnum


def _wrap_deg(a):
    return ((a + 180.0) % 360.0) - 180.0


class PnPRefiner:
    def __init__(self, log=print, index=None, preprocess_dir=None):
        self.dem, self.bbox = None, settings.PNP_DEM_BBOX
        dem, src = load_dem_from_index(index, preprocess_dir, settings.PNP_DEM,
                                       bbox=self.bbox, log=log, prefix="PnP")
        if src == "missing":
            self.dem = None
        else:
            self.dem = dem
            if src == "index":
                self.bbox = None   # full tile(s) from index['dem']; dem_contains checks each tile's own bounds

    def dem_for(self, lat, lon):
        """The DEM when (lat, lon) is inside its coverage; flat ground elsewhere (a map outside the DEM tile)."""
        if self.dem is None:
            return None
        if self.bbox is not None:
            lon_min, lat_min, lon_max, lat_max = self.bbox
            return self.dem if (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max) else None
        return self.dem if dem_contains(self.dem, lat, lon) else None

    def __call__(self, meta, q_info, rw, rh, p0_inl, p1_inl, g_m, wc, hc, lat_c, lon_c, homog_lat, homog_lon):
        alt = float(fnum(meta, "alt"))
        yaw = float(fnum(meta, "yaw"))
        pitch = _wrap_deg(float(fnum(meta, "pitch")))
        roll = _wrap_deg(float(fnum(meta, "roll")))
        takeoff = float(fnum(meta, "alt_takeoff_pt_dem", 191.0))
        K = np.array([[float(fnum(meta, "cam_fx")), 0.0, float(fnum(meta, "cam_cx"))],
                      [0.0, float(fnum(meta, "cam_fy")), float(fnum(meta, "cam_cy"))],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        p0 = np.asarray(p0_inl, np.float32)
        p1 = np.asarray(p1_inl, np.float32)
        R = body_to_ned(yaw, pitch, roll) @ R_BODY_FROM_CAM
        uv = northup_match_to_undistorted_uv(p0, q_info, rw, rh, K, R, alt)
        obj, z_ref = crop_px_to_local_ned(p1, g_m, wc, hc, lat_c, lon_c, dem=self.dem_for(lat_c, lon_c))
        cv2.setRNGSeed(0)  # deterministic RANSAC
        return solve_pnp_pose(obj, uv, K, lat_c, lon_c, z_ref, homog_lat=homog_lat, homog_lon=homog_lon,
                              yaw_imu_deg=yaw, pitch_imu_deg=pitch, roll_imu_deg=roll, alt_agl_meta_m=alt,
                              takeoff_dem_m=takeoff, mode="pnp_lm", ransac_reproj_px=2.0,
                              max_reproj_med_px=2.5, max_alt_rel_diff=0.25, max_rot_diff_deg=15.0,
                              max_shift_m=200.0, min_inliers=15)
