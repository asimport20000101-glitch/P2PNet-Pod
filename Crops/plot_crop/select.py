"""Multi-view frame scoring and azimuth-bin deduplication."""
from __future__ import annotations

import math


class Selector:
    """Score candidate frames per plot and retain the best view per azimuth bin."""

    def __init__(self, index, cfg: dict):
        self.idx = index
        self.cfg = cfg
        self.max_dist = cfg.get("max_dist", 20.0)
        self.min_visible = cfg.get("min_visible", 3)
        self.min_crop_px = cfg.get("min_crop_px", 400)
        self.edge_margin = cfg.get("edge_margin", 60)
        self.n_az_bins = cfg.get("n_az_bins", 8)
        self.w = cfg.get(
            "score_weights",
            {"vis": 1.0, "area": 0.5, "gsd": 0.3, "slant": 0.2, "edge": 0.5},
        )

    def azimuth_bin(self, cam_e: float, cam_n: float, plot) -> int:
        """Assign camera azimuth relative to plot center into discrete angular bins."""
        de, dn = cam_e - plot.center_e, cam_n - plot.center_n
        az = math.degrees(math.atan2(de, dn)) % 360
        return int(az / (360 / self.n_az_bins)) % self.n_az_bins

    def evaluate_frame(self, idx: int, plot) -> dict | None:
        """Evaluate visibility, resolution, and framing quality; return None if rejected."""
        row = self.idx.rows[idx]
        cam_e, cam_n, cam_z = self.idx.E[idx], self.idx.N[idx], self.idx.Z[idx]
        de, dn = cam_e - plot.center_e, cam_n - plot.center_n
        horiz = math.hypot(de, dn)
        slant = math.hypot(horiz, cam_z - plot.center_z)

        cam = self.idx.model(idx)
        uv = cam.project(plot.corners_gk())
        inside = (
            (uv[:, 0] >= 0) & (uv[:, 0] < cam.img_w)
            & (uv[:, 1] >= 0) & (uv[:, 1] < cam.img_h)
        )
        n_vis = int(inside.sum())
        if n_vis < self.min_visible:
            return None

        umin, umax = uv[inside, 0].min(), uv[inside, 0].max()
        vmin, vmax = uv[inside, 1].min(), uv[inside, 1].max()
        wpx, hpx = umax - umin, vmax - vmin
        if wpx < self.min_crop_px or hpx < self.min_crop_px:
            return None

        margin = min(umin, cam.img_w - umax, vmin, cam.img_h - vmax)
        if margin < self.edge_margin:
            return None

        gsd = slant / cam.fx
        w = self.w
        score = (
            w["vis"] * n_vis
            + w["area"] * math.log10(wpx * hpx)
            + w["gsd"] * (0.002 / gsd if gsd > 0 else 0.0)
            + w["slant"] * (1.0 / (1.0 + slant / 10.0))
            + w["edge"] * min(margin, 300) / 300.0
        )
        return dict(
            area=row["area"],
            camera=row["camera"],
            file=row["FileName"],
            idx=int(idx),
            n_visible=n_vis,
            wpx=int(wpx),
            hpx=int(hpx),
            margin_px=int(margin),
            horiz_m=round(horiz, 2),
            slant_m=round(slant, 2),
            gsd_mmpx=round(gsd * 1000, 3),
            az_bin=self.azimuth_bin(cam_e, cam_n, plot),
            score=round(score, 3),
        )

    def select_plot(self, plot) -> list[dict]:
        """Select highest-scoring frame per (area, camera, azimuth_bin) for one plot."""
        cand = self.idx.near(plot.center_e, plot.center_n, self.max_dist)
        evals = []
        for i in cand:
            ev = self.evaluate_frame(int(i), plot)
            if ev is not None:
                evals.append(ev)

        best: dict[tuple, dict] = {}
        for ev in evals:
            key = (ev["area"], ev["camera"], ev["az_bin"])
            if key not in best or ev["score"] > best[key]["score"]:
                best[key] = ev

        out = sorted(best.values(), key=lambda x: (x["camera"], x["az_bin"]))
        for ev in out:
            ev["plot_id"] = plot.plot_id
        return out
