"""Single-image inference script for P2PNet-Pod."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as standard_transforms
from PIL import Image

from eval_batch import dedup_keep_indices
from models import load_model_from_ckpt

LOGGER = logging.getLogger("p2pnet_pod.inference")


def get_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Single-image inference for P2PNet-Pod")
    parser.add_argument("--img_path", type=Path, required=True, help="Input image path")
    parser.add_argument("--weight_path", type=Path, required=True, help="Trained model checkpoint path")
    parser.add_argument("--output_dir", type=Path, default=Path("./infer_out"), help="Directory to save outputs")
    parser.add_argument("--threshold", type=float, default=0.5, help="Foreground confidence threshold")
    parser.add_argument("--dedup_radius", type=float, default=5.0, help="Greedy NMS radius in pixels (0 disables)")
    parser.add_argument("--block", type=int, default=32, help="Padding alignment block size")
    parser.add_argument(
        "--pad_mode",
        type=str,
        default="zero",
        choices=("zero", "reflect"),
        help="Border padding mode for block alignment (default: zero)",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Inference device ('cuda' or 'cpu')")
    return parser


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    model, _, region_scale, fpn_levels = load_model_from_ckpt(str(args.weight_path), device)
    LOGGER.info("Loaded checkpoint (fpn_levels=%d, region_scale=%s) on %s", fpn_levels, region_scale, device)

    img_raw = Image.open(args.img_path).convert("RGB")
    orig_w, orig_h = img_raw.size

    transform = standard_transforms.Compose([
        standard_transforms.ToTensor(),
        standard_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tensor = transform(img_raw).unsqueeze(0).to(device)

    pad_h = (args.block - orig_h % args.block) % args.block
    pad_w = (args.block - orig_w % args.block) % args.block
    if pad_h > 0 or pad_w > 0:
        if args.pad_mode == "reflect" and pad_h < orig_h and pad_w < orig_w:
            tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")
        elif args.pad_mode == "reflect":
            tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="replicate")
        else:
            tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="constant", value=0.0)

    with torch.no_grad():
        outputs = model(tensor)
        scores = torch.softmax(outputs["pred_logits"], dim=-1)[0, :, 1].cpu().numpy()
        points = outputs["pred_points"][0].cpu().numpy()

    in_bounds = (
        (scores > args.threshold)
        & (points[:, 0] >= 0.0)
        & (points[:, 0] < float(orig_w))
        & (points[:, 1] >= 0.0)
        & (points[:, 1] < float(orig_h))
    )
    pts = points[in_bounds]
    sc = scores[in_bounds]

    if args.dedup_radius > 0 and len(pts) > 0:
        keep = dedup_keep_indices(pts, sc, radius=args.dedup_radius)
        pts = pts[keep]
        sc = sc[keep]

    pred_cnt = len(pts)
    LOGGER.info("Image %s (%dx%d): predicted %d visible pods", args.img_path.name, orig_w, orig_h, pred_cnt)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    canvas = cv2.cvtColor(np.array(img_raw), cv2.COLOR_RGB2BGR)
    for x, y in pts:
        cv2.circle(canvas, (int(round(x)), int(round(y))), 3, (0, 0, 255), -1)

    out_path = args.output_dir / f"{args.img_path.stem}_pred{pred_cnt}.jpg"
    cv2.imwrite(str(out_path), canvas)
    LOGGER.info("Saved visualization to %s", out_path)


if __name__ == "__main__":
    main(get_args_parser().parse_args())
