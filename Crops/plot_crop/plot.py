"""Field plot boundary definitions and CSV loader."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Plot:
    plot_id: str
    row: int
    col: int
    center_e: float
    center_n: float
    center_z: float
    corners: np.ndarray | None = None
    min_e: float = field(default=0.0)
    min_n: float = field(default=0.0)
    max_e: float = field(default=0.0)
    max_n: float = field(default=0.0)
    width: float = field(default=0.0)
    height: float = field(default=0.0)

    def corners_gk(self) -> np.ndarray:
        """Return 4 plot corners as (4, 3) array [E, N, Z] ordered SW -> SE -> NE -> NW."""
        if self.corners is not None:
            return self.corners
        z = self.center_z
        return np.array([
            [self.min_e, self.min_n, z],
            [self.max_e, self.min_n, z],
            [self.max_e, self.max_n, z],
            [self.min_e, self.max_n, z],
        ])


def _is_explicit_corners_format(header: list[str]) -> bool:
    return "nw_e" in header and "center_e" in header


def load_plots(csv_path: str) -> list[Plot]:
    """Load plot boundaries from explicit 4-corner CSV or min/max bounding CSV."""
    plots: list[Plot] = []
    with open(csv_path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        if _is_explicit_corners_format(header):
            for r in reader:
                corners = np.array([
                    [float(r["sw_e"]), float(r["sw_n"]), float(r["sw_z"])],
                    [float(r["se_e"]), float(r["se_n"]), float(r["se_z"])],
                    [float(r["ne_e"]), float(r["ne_n"]), float(r["ne_z"])],
                    [float(r["nw_e"]), float(r["nw_n"]), float(r["nw_z"])],
                ])
                plots.append(Plot(
                    plot_id=r["plot_id"],
                    row=int(r["row"]),
                    col=int(r["col"]),
                    center_e=float(r["center_e"]),
                    center_n=float(r["center_n"]),
                    center_z=float(r["center_z"]),
                    corners=corners,
                ))
        else:
            for r in reader:
                plots.append(Plot(
                    plot_id=r["plot_id"],
                    row=int(r["row"]),
                    col=int(r["col"]),
                    center_e=float(r["center_easting"]),
                    center_n=float(r["center_northing"]),
                    center_z=float(r["center_z"]),
                    min_e=float(r["min_easting"]),
                    min_n=float(r["min_northing"]),
                    max_e=float(r["max_easting"]),
                    max_n=float(r["max_northing"]),
                    width=float(r.get("width", 0.0)),
                    height=float(r.get("height", 0.0)),
                ))
    return plots
