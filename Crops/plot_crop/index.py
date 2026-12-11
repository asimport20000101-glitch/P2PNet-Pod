"""Frame metadata index and spatial coarse lookup."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from plot_crop.camera import CameraModel
from plot_crop.geo import DEFAULT_LON0_DEG, wgs84_to_gk


def parse_calib(meta_csv: str) -> dict[str, dict]:
    """Parse per-camera intrinsics and distortion parameters from DewarpData."""
    calib: dict[str, dict] = {}
    with open(meta_csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            cam = r["camera"]
            if cam in calib:
                continue
            dw = r.get("DewarpData", "")
            if not dw:
                continue
            try:
                nums = [float(x) for x in dw.split(";")[1].split(",")]
                calib[cam] = dict(
                    fx=nums[0],
                    fy=nums[1],
                    cx_offset=nums[2],
                    cy_offset=nums[3],
                    k1=nums[4],
                    k2=nums[5],
                    p1=nums[6],
                    p2=nums[7],
                    k3=nums[8],
                )
            except (IndexError, ValueError):
                continue
    return calib


class FrameIndex:
    """In-memory spatial index over UAV oblique camera frames."""

    def __init__(
        self,
        meta_csv: str,
        img_root: str,
        lon0_deg: float = DEFAULT_LON0_DEG,
    ):
        self.meta_csv = meta_csv
        self.img_root = Path(img_root)
        self.lon0_deg = lon0_deg
        self.calib = parse_calib(meta_csv)
        self.rows: list[dict] = []
        self.E = np.empty(0, dtype=np.float64)
        self.N = np.empty(0, dtype=np.float64)
        self.Z = np.empty(0, dtype=np.float64)
        self.load()

    def load(self) -> None:
        eastings, northings, alts = [], [], []
        with open(self.meta_csv, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                try:
                    e, n = wgs84_to_gk(
                        float(r["Lat"]), float(r["Lon"]), lon0_deg=self.lon0_deg
                    )
                    z = float(r["AbsAlt"])
                except (ValueError, KeyError, TypeError):
                    continue
                self.rows.append(r)
                eastings.append(e)
                northings.append(n)
                alts.append(z)
        self.E = np.asarray(eastings, dtype=np.float64)
        self.N = np.asarray(northings, dtype=np.float64)
        self.Z = np.asarray(alts, dtype=np.float64)

    def frame_img_path(self, row: dict) -> str:
        """Resolve frame path as {img_root}/{area}/{camera}/{FileName}."""
        return str(self.img_root / row["area"] / row["camera"] / row["FileName"])

    def near(self, ce: float, cn: float, radius: float) -> np.ndarray:
        """Return indices of frames within planar radius (meters)."""
        d2 = (self.E - ce) ** 2 + (self.N - cn) ** 2
        return np.where(d2 <= radius * radius)[0]

    def model(self, idx: int) -> CameraModel:
        return CameraModel(self.rows[idx], self.calib, lon0_deg=self.lon0_deg)
