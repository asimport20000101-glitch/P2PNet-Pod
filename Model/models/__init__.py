import argparse
import torch

from .p2pnet import build
from .region_scaling import detect_region_scale, remap_legacy_state_dict


def build_model(args, training=False):
    return build(args, training)


def detect_fpn_levels(ckpt) -> int:
    """Detect FPN fusion levels (2 or 3) from checkpoint state dict."""
    sd = ckpt.get('model', ckpt)
    return 3 if any(k.startswith('fpn.P3_') for k in sd) else 2


def make_model_args(backbone='vgg16_bn', fpn_channels=256, fpn_fusion_levels=2,
                    row=2, line=2, region_scale=False):
    return argparse.Namespace(
        backbone=backbone,
        fpn_channels=fpn_channels,
        fpn_fusion_levels=fpn_fusion_levels,
        row=row,
        line=line,
        region_scale=region_scale,
    )


def load_model_from_ckpt(weight_path, device, fpn_fusion_levels=None, region_scale=None):
    """Load P2PNet weights from checkpoint with automatic structure detection."""
    ckpt = torch.load(weight_path, map_location='cpu', weights_only=False)
    if fpn_fusion_levels is None:
        fpn_fusion_levels = detect_fpn_levels(ckpt)
    if region_scale is None:
        region_scale = detect_region_scale(ckpt)
    args = make_model_args(
        fpn_fusion_levels=fpn_fusion_levels,
        region_scale=region_scale,
    )
    model = build_model(args, training=False)
    state_dict = remap_legacy_state_dict(ckpt['model'])
    model.load_state_dict(state_dict, strict=True)
    model.eval().to(device)
    return model, ckpt, region_scale, fpn_fusion_levels
