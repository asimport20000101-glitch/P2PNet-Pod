"""Camera geometry, pinhole projection, and lens undistortion."""
from __future__ import annotations

import math

import cv2
import numpy as np

from plot_crop.geo import DEFAULT_LON0_DEG, wgs84_to_gk

DEFAULT_IMG_W, DEFAULT_IMG_H = 6000, 4000


def build_rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Build ENU-to-camera rotation matrix R (3x3) where cam_vec = R @ world_vec."""
    yaw_r, pitch_r, roll_r = map(math.radians, (yaw, pitch, roll))
    h_dir = np.array([math.sin(yaw_r), math.cos(yaw_r), 0.0])
    z_cam = np.array(
        [h_dir[0] * math.cos(pitch_r), h_dir[1] * math.cos(pitch_r), math.sin(pitch_r)]
    )
    z_cam /= np.linalg.norm(z_cam)
    up = np.array([0.0, 0.0, 1.0])
    x_cam = np.cross(up, z_cam)
    x_norm = float(np.linalg.norm(x_cam))
    if x_norm < 1e-8:
        # Degenerate nadir/zenith axis (pitch ≈ ±90°): smooth limit from yaw
        x_cam = np.array([-math.cos(yaw_r), math.sin(yaw_r), 0.0])
    else:
        x_cam /= x_norm
    y_cam = np.cross(z_cam, x_cam)
    cr, sr = math.cos(roll_r), math.sin(roll_r)
    x_rolled = x_cam * cr + y_cam * sr
    y_rolled = -x_cam * sr + y_cam * cr
    return np.stack([x_rolled, y_rolled, z_cam])


class CameraModel:
    """Pinhole + Brown-Conrady distortion camera model constructed from frame metadata."""

    def __init__(
        self,
        meta: dict,
        calib: dict | None = None,
        lon0_deg: float = DEFAULT_LON0_DEG,
    ):
        self.cam = meta["camera"]
        self.area = meta["area"]
        self.file = meta["FileName"]
        lat, lon = float(meta["Lat"]), float(meta["Lon"])
        self.e, self.n = wgs84_to_gk(lat, lon, lon0_deg=lon0_deg)
        self.z = float(meta["AbsAlt"])
        self.yaw = float(meta["Yaw"])
        self.pitch = float(meta["Pitch"])
        self.roll = float(meta["Roll"])

        self.img_w = int(float(meta["ImageWidth"])) if meta.get("ImageWidth") else DEFAULT_IMG_W
        self.img_h = int(float(meta["ImageHeight"])) if meta.get("ImageHeight") else DEFAULT_IMG_H

        c = (calib or {}).get(self.cam) or {}
        self.fx = float(c.get("fx", 9123.0))
        self.fy = float(c.get("fy", self.fx))
        self.cx = self.img_w / 2.0 + float(c.get("cx_offset", 0.0))
        self.cy = self.img_h / 2.0 + float(c.get("cy_offset", 0.0))
        self.dist = np.array(
            [float(c.get(k, 0.0)) for k in ("k1", "k2", "p1", "p2", "k3")],
            dtype=np.float64,
        )
        self.K = np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def project(self, pts_world: np.ndarray, distorted: bool = False) -> np.ndarray:
        """Project world coordinates (N, 3) to pixel coordinates (N, 2)."""
        pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
        rot = build_rotation(self.yaw, self.pitch, self.roll)
        tvec = -rot @ np.array([self.e, self.n, self.z])
        rvec, _ = cv2.Rodrigues(rot)
        uv, _ = cv2.projectPoints(pts, rvec, tvec, self.K, self.dist if distorted else None)
        return uv.reshape(-1, 2)

    def undistort_maps(self) -> tuple[np.ndarray, np.ndarray]:
        """Precompute OpenCV remap tables for lens undistortion."""
        return cv2.initUndistortRectifyMap(
            self.K, self.dist, None, self.K, (self.img_w, self.img_h), cv2.CV_32FC1
        )

    def undistort(self, img: np.ndarray, mapxy=None) -> np.ndarray:
        """Undistort a full frame image using cached or provided remap tables."""
        if mapxy is None:
            mapxy = getattr(self, "_mapxy", None)
        if mapxy is None:
            m1, m2 = self.undistort_maps()
        else:
            m1, m2 = mapxy
        return cv2.remap(img, m1, m2, interpolation=cv2.INTER_LINEAR)
