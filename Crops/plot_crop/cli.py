"""Unified CLI entry point for coverage analysis, plot cropping, and QA overlay."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from plot_crop.geo import DEFAULT_LON0_DEG
from plot_crop.plot import load_plots


def _default_config(args) -> dict:
    return dict(
        max_dist=args.max_dist,
        min_visible=args.min_visible,
        min_crop_px=args.min_crop_px,
        edge_margin=args.edge_margin,
        n_az_bins=args.n_az_bins,
        margin_px=getattr(args, "margin", 120),
        score_weights=dict(vis=1.0, area=0.5, gsd=0.3, slant=0.2, edge=0.5),
    )


def _select_all_views(index, plots, cfg):
    from plot_crop.select import Selector

    sel = Selector(index, cfg)
    rows = []
    for plot in plots:
        rows.extend(sel.select_plot(plot))
    return rows


def _best_per_camera(selections: list[dict]) -> list[dict]:
    """Keep only the highest-scoring frame per (plot_id, camera)."""
    best: dict[tuple, dict] = {}
    for ev in selections:
        key = (ev["plot_id"], ev["camera"])
        if key not in best or ev["score"] > best[key]["score"]:
            best[key] = ev
    return sorted(best.values(), key=lambda x: (x["plot_id"], x["camera"]))


def _filter_plots(plots, plot_ids: str):
    if not plot_ids:
        return plots
    want = {s.strip() for s in plot_ids.split(",") if s.strip()}
    return [p for p in plots if p.plot_id in want]


def cmd_coverage(args) -> None:
    from plot_crop.index import FrameIndex

    cfg = _default_config(args)
    idx = FrameIndex(args.meta, args.img_root, lon0_deg=args.lon0)
    plots = _filter_plots(load_plots(args.plots), args.plot_ids)
    rows = _select_all_views(idx, plots, cfg)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "plot_id", "area", "camera", "file", "n_visible", "wpx", "hpx",
        "margin_px", "horiz_m", "slant_m", "gsd_mmpx", "az_bin", "score", "idx",
    ]
    with open(out / "per_plot_view_selection.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    n_plot = max(len(plots), 1)
    cam_plots: dict[str, set[str]] = defaultdict(set)
    cam_full_plots: dict[str, set[str]] = defaultdict(set)
    plot_cam = defaultdict(dict)
    cameras = sorted({r["camera"] for r in rows}) or ["h", "q", "y", "z"]
    for r in rows:
        cam_plots[r["camera"]].add(r["plot_id"])
        if r["n_visible"] == 4:
            cam_full_plots[r["camera"]].add(r["plot_id"])
        plot_cam[r["plot_id"]][r["camera"]] = r

    lines = [
        "# Coverage Report",
        "",
        f"plots: {len(plots)} | selected frames: {len(rows)} | avg/plot: {len(rows) / n_plot:.2f}",
        "",
        "| camera | covered plots | full 4-corner plots |",
        "|---|---|---|",
    ]
    for cm in cameras:
        lines.append(f"| {cm} | {len(cam_plots[cm])} | {len(cam_full_plots[cm])} |")

    lines += ["", "## Plots missing cameras", ""]
    for pid in sorted(p.plot_id for p in plots):
        missing = [c for c in cameras if c not in plot_cam[pid]]
        if missing:
            lines.append(f"- {pid}: missing {missing}")
    (out / "coverage_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"plots={len(plots)} selected={len(rows)} report={out / 'coverage_report.md'}")


def cmd_crop(args) -> None:
    from plot_crop.crop import run_crop
    from plot_crop.index import FrameIndex

    cfg = _default_config(args)
    idx = FrameIndex(args.meta, args.img_root, lon0_deg=args.lon0)
    plots = _filter_plots(load_plots(args.plots), args.plot_ids)
    selections = _select_all_views(idx, plots, cfg)
    if not args.all_views:
        selections = _best_per_camera(selections)

    summary = run_crop(
        idx,
        plots,
        selections,
        args.out,
        margin=args.margin,
        flat=args.flat,
        mask=not args.no_mask,
        fill=args.fill,
        inset_px=args.inset,
        min_crop_px=args.min_crop_px,
        min_visible=args.min_visible,
    )
    summary["n_selected"] = len(selections)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def cmd_qa(args) -> None:
    """Generate full-frame QA overlays with projected plot corners and polygon outlines."""
    import cv2

    from plot_crop.crop import order_ccw
    from plot_crop.index import FrameIndex

    cfg = _default_config(args)
    idx = FrameIndex(args.meta, args.img_root, lon0_deg=args.lon0)
    plots = _filter_plots(load_plots(args.plots), args.plot_ids)
    selections = _best_per_camera(_select_all_views(idx, plots, cfg))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plot_map = {p.plot_id: p for p in plots}
    count = 0

    for ev in selections:
        pid = ev["plot_id"]
        plot = plot_map[pid]
        row = idx.rows[ev["idx"]]
        cam_model = idx.model(ev["idx"])
        img = cv2.imread(idx.frame_img_path(row))
        if img is None:
            continue
        und = cam_model.undistort(img)
        uv = cam_model.project(plot.corners_gk())
        pts = order_ccw(uv).astype(int)
        for x, y in uv:
            cv2.circle(und, (int(x), int(y)), 25, (0, 0, 255), 8)
        cv2.polylines(und, [pts.reshape(-1, 1, 2)], True, (0, 0, 255), 6)
        fn = f"{pid}_{ev['camera']}_{ev['area']}_{ev['file']}.qa.jpg"
        cv2.imwrite(str(out / fn), und)
        count += 1

    print(f"QA overlays: {count} -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="plot_crop",
        description="Multi-view UAV oblique imagery plot selection and cropping pipeline",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--meta", required=True, help="frame metadata CSV path")
        p.add_argument("--plots", required=True, help="plot boundary CSV path")
        p.add_argument("--img-root", required=True, help="raw image root ({area}/{camera}/{FileName})")
        p.add_argument("--out", required=True, help="output directory")
        p.add_argument("--plot-ids", default="", help="comma-separated plot IDs (default: all)")
        p.add_argument("--lon0", type=float, default=DEFAULT_LON0_DEG,
                       help="Gauss-Kruger central meridian in degrees")
        p.add_argument("--max-dist", type=float, default=20.0, help="spatial search radius (m)")
        p.add_argument("--min-visible", type=int, default=3, help="minimum visible plot corners")
        p.add_argument("--min-crop-px", type=int, default=400, help="minimum crop side length (px)")
        p.add_argument("--edge-margin", type=int, default=60, help="minimum distance to frame border (px)")
        p.add_argument("--n-az-bins", type=int, default=8, help="number of azimuth bins")

    p_cov = sub.add_parser("coverage", help="analyze plot coverage and view scores")
    add_common(p_cov)
    p_cov.set_defaults(fn=cmd_coverage)

    p_crop = sub.add_parser("crop", help="undistort and crop plot views")
    add_common(p_crop)
    p_crop.add_argument("--margin", type=int, default=120, help="crop bounding box margin (px)")
    p_crop.add_argument("--all-views", action="store_true", help="keep all azimuth-bin views per camera")
    p_crop.add_argument("--flat", action="store_true", help="save crops flat under output directory")
    p_crop.add_argument("--no-mask", action="store_true", help="disable polygon masking outside plot")
    p_crop.add_argument("--fill", type=int, default=0, help="outside-mask fill value (0-255)")
    p_crop.add_argument("--inset", type=int, default=2, help="mask erosion inset in pixels")
    p_crop.set_defaults(fn=cmd_crop)

    p_qa = sub.add_parser("qa", help="render full-frame corner overlay images")
    add_common(p_qa)
    p_qa.set_defaults(fn=cmd_qa)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
