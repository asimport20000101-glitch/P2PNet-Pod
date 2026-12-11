"""Frame undistortion, bounding-box cropping, optional polygon masking, and sidecar JSON."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def order_ccw(uv: np.ndarray) -> np.ndarray:
    """Sort 2D polygon vertices counter-clockwise around their centroid."""
    c = uv.mean(axis=0)
    ang = np.arctan2(uv[:, 1] - c[1], uv[:, 0] - c[0])
    return uv[np.argsort(ang)]


def crop_frame(
    cam,
    img_path: str,
    plot,
    margin: int = 120,
    mask: bool = True,
    fill: int = 0,
    inset_px: int = 0,
    min_crop_px: int = 400,
    min_visible: int = 3,
):
    """Undistort frame, project plot corners, crop bounding box, and apply optional mask."""
    img = cv2.imread(img_path)
    if img is None:
        return None, {"status": "read_fail", "path": img_path}

    h, w = img.shape[:2]
    und = cam.undistort(img)
    uv = cam.project(plot.corners_gk())
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    n_vis = int(inside.sum())
    if n_vis < min_visible:
        return None, {"status": "corners_insufficient", "n_visible": n_vis}

    umin = max(0, int(uv[inside, 0].min()) - margin)
    vmin = max(0, int(uv[inside, 1].min()) - margin)
    umax = min(w, int(uv[inside, 0].max()) + margin)
    vmax = min(h, int(uv[inside, 1].max()) + margin)
    if umax - umin < min_crop_px or vmax - vmin < min_crop_px:
        return None, {"status": "crop_too_small", "bbox": [umin, vmin, umax, vmax]}

    crop = und[vmin:vmax, umin:umax]
    info = dict(
        status="ok",
        n_visible=n_vis,
        bbox=[umin, vmin, umax, vmax],
        crop_size=[crop.shape[1], crop.shape[0]],
        uv_corners=uv.tolist(),
        uv_local_corners=np.round(uv - np.array([umin, vmin]), 2).tolist(),
    )

    if mask:
        uv_local = uv - np.array([umin, vmin])
        poly = order_ccw(uv_local).astype(np.int32).reshape(-1, 1, 2)
        m = np.zeros((vmax - vmin, umax - umin), dtype=np.uint8)
        cv2.fillPoly(m, [poly], 255)
        if inset_px > 0:
            kernel = np.ones((2 * inset_px + 1, 2 * inset_px + 1), np.uint8)
            m = cv2.erode(m, kernel)
        out = np.full_like(crop, fill)
        out[m > 0] = crop[m > 0]
        crop = out
        info["mask"] = "quad"
        info["fill"] = fill
        info["inset_px"] = inset_px
        info["mask_area_ratio"] = round(float(m.mean() / 255.0), 4)

    return crop, info


def run_crop(
    index,
    plots,
    selections: list[dict],
    out_dir: str,
    margin: int = 120,
    flat: bool = False,
    mask: bool = True,
    fill: int = 0,
    inset_px: int = 0,
    min_crop_px: int = 400,
    min_visible: int = 3,
) -> dict:
    """Batch-crop selected frames and write sidecar metadata JSON files."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    meta_root = out_root.parent / f"{out_root.name}_meta" if flat else (out_root / "meta")
    meta_root.mkdir(parents=True, exist_ok=True)

    plot_map = {p.plot_id: p for p in plots}
    ok = fail = 0
    fail_reasons: dict[str, int] = {}
    map_cache: dict[str, tuple] = {}

    for sel in selections:
        pid = sel["plot_id"]
        plot = plot_map[pid]
        row = index.rows[sel["idx"]]
        cam = index.model(sel["idx"])
        cam_key = row["camera"]
        if cam_key not in map_cache:
            map_cache[cam_key] = cam.undistort_maps()
        cam._mapxy = map_cache[cam_key]

        img_path = index.frame_img_path(row)
        crop, info = crop_frame(
            cam,
            img_path,
            plot,
            margin=margin,
            mask=mask,
            fill=fill,
            inset_px=inset_px,
            min_crop_px=min_crop_px,
            min_visible=min_visible,
        )
        if crop is None:
            fail += 1
            reason = info.get("status", "unknown")
            fail_reasons[reason] = fail_reasons.get(reason, 0) + 1
            continue

        fname = f"{pid}_{sel['camera']}_{sel['area']}_{sel['file']}"
        if flat:
            out_path = out_root / fname
        else:
            sub = out_root / pid
            sub.mkdir(parents=True, exist_ok=True)
            out_path = sub / fname

        cv2.imwrite(str(out_path), crop)
        info["plot_id"] = pid
        info["area"] = row["area"]
        info["camera"] = row["camera"]
        info["file"] = row["FileName"]
        info["out_path"] = str(out_path)
        info["horiz_m"] = sel["horiz_m"]
        info["slant_m"] = sel["slant_m"]
        info["gsd_mmpx"] = sel["gsd_mmpx"]
        info["score"] = sel["score"]

        meta_path = meta_root / f"{fname}.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=1)
        ok += 1

    return dict(total=len(selections), ok=ok, fail=fail, fail_reasons=fail_reasons)
