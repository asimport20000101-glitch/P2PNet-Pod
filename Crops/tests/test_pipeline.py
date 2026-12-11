"""Synthetic end-to-end tests for FrameIndex, Selector, and cropping pipeline."""

import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_crop.cli import _best_per_camera
from plot_crop.crop import run_crop
from plot_crop.geo import gk_to_wgs84
from plot_crop.index import FrameIndex
from plot_crop.plot import load_plots
from plot_crop.select import Selector


def _write_synthetic_dataset(tmp_path: Path):
    lon0 = 120.0
    # Synthetic plot centered at (500000, 3500000) in local GK coordinates
    ce, cn, cz = 500000.0, 3500000.0, 10.0
    plots_csv = tmp_path / "plots.csv"
    with plots_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "plot_id", "row", "col",
            "nw_e", "nw_n", "nw_z", "sw_e", "sw_n", "sw_z",
            "se_e", "se_n", "se_z", "ne_e", "ne_n", "ne_z",
            "center_e", "center_n", "center_z",
        ])
        w.writerow([
            "sample_plot", 1, 1,
            ce - 1.2, cn + 1.5, cz,
            ce - 1.2, cn - 1.5, cz,
            ce + 1.2, cn - 1.5, cz,
            ce + 1.2, cn + 1.5, cz,
            ce, cn, cz,
        ])

    img_root = tmp_path / "raw_imgs"
    meta_csv = tmp_path / "metadata.csv"
    rows = []
    # Four synthetic oblique views around the plot
    views = [
        ("h", 0.0, -50.0, 0.0, -8.0, "frame_h.JPG"),
        ("q", 90.0, -50.0, -8.0, 0.0, "frame_q.JPG"),
        ("y", 180.0, -50.0, 0.0, 8.0, "frame_y.JPG"),
        ("z", 270.0, -50.0, 8.0, 0.0, "frame_z.JPG"),
    ]
    for cam_name, yaw, pitch, de, dn, fname in views:
        lat, lon = gk_to_wgs84(ce + de, cn + dn, lon0_deg=lon0)
        cam_dir = img_root / "0001" / cam_name
        cam_dir.mkdir(parents=True, exist_ok=True)
        canvas = np.full((1200, 1600, 3), 128, dtype=np.uint8)
        cv2.imwrite(str(cam_dir / fname), canvas)
        rows.append({
            "area": "0001",
            "camera": cam_name,
            "FileName": fname,
            "Lat": f"{lat:.8f}",
            "Lon": f"{lon:.8f}",
            "AbsAlt": "22.0",
            "Yaw": str(yaw),
            "Pitch": str(pitch),
            "Roll": "0.0",
            "ImageWidth": "1600",
            "ImageHeight": "1200",
            "DewarpData": "2025-01-01;1800.0,1800.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0",
        })

    with meta_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    return meta_csv, plots_csv, img_root, lon0


def test_end_to_end_crop_four_views(tmp_path):
    meta_csv, plots_csv, img_root, lon0 = _write_synthetic_dataset(tmp_path)
    idx = FrameIndex(str(meta_csv), str(img_root), lon0_deg=lon0)
    plots = load_plots(str(plots_csv))
    assert len(plots) == 1

    cfg = dict(
        max_dist=20.0,
        min_visible=3,
        min_crop_px=150,
        edge_margin=20,
        n_az_bins=8,
        margin_px=40,
    )
    sel = Selector(idx, cfg)
    selections = _best_per_camera(sel.select_plot(plots[0]))
    assert len(selections) == 4
    assert {s["camera"] for s in selections} == {"h", "q", "y", "z"}

    out_dir = tmp_path / "crops"
    summary = run_crop(
        idx,
        plots,
        selections,
        str(out_dir),
        margin=40,
        flat=True,
        mask=True,
        fill=0,
        inset_px=1,
        min_crop_px=150,
    )
    assert summary["ok"] == 4
    assert summary["fail"] == 0

    meta_dir = tmp_path / "crops_meta"
    assert len(list(out_dir.glob("*.JPG"))) == 4
    meta_files = sorted(meta_dir.glob("*.json"))
    assert len(meta_files) == 4

    sample_meta = json.loads(meta_files[0].read_text(encoding="utf-8"))
    assert sample_meta["status"] == "ok"
    assert sample_meta["mask"] == "quad"
    assert len(sample_meta["uv_local_corners"]) == 4


def test_build_rotation_nadir_no_nan():
    from plot_crop.camera import build_rotation

    for yaw in (0.0, 45.0, 90.0, 180.0, 270.0):
        rot = build_rotation(yaw, -90.0, 0.0)
        assert np.isfinite(rot).all()
        assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-6)
        assert abs(np.linalg.det(rot) - 1.0) < 1e-6

