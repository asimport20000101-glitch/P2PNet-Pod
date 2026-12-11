"""Unit tests for RegionWiseScaling and legacy checkpoint compatibility."""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import build_model, detect_region_scale, remap_legacy_state_dict
from models.region_scaling import RegionWiseScaling

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
A = 4


def make_args(**kw):
    base = dict(
        backbone='vgg16_bn',
        pretrained=False,
        fpn_channels=256,
        fpn_fusion_levels=2,
        row=2,
        line=2,
        region_scale=False,
        point_loss_coef=0.0002,
        eos_coef=0.5,
        set_cost_class=1.0,
        set_cost_point=0.05,
        point_loss='mse',
        context_matching=False,
    )
    base.update(kw)
    return argparse.Namespace(**base)


def test_identity_init():
    m = RegionWiseScaling(256).to(DEVICE).eval()
    x = torch.randn(2, 256, 32, 32, device=DEVICE)
    logits = torch.randn(2, 32 * 32 * A, 2, device=DEVICE)
    with torch.no_grad():
        out = m(x, logits, A)
    ratio = (out / logits).clamp(0, 10)
    assert (ratio > 0.99).all() and (ratio < 1.01).all()


def test_gradient():
    m = RegionWiseScaling(256).to(DEVICE).train()
    x = torch.randn(2, 256, 32, 32, device=DEVICE, requires_grad=True)
    logits = torch.randn(2, 32 * 32 * A, 2, device=DEVICE)
    out = m(x, logits, A)
    out.mean().backward()
    assert m.conv.weight.grad is not None and m.conv.bias.grad is not None
    assert x.grad is not None


def test_anchor_alignment():
    m = RegionWiseScaling(256).to(DEVICE).eval()
    x = torch.ones(1, 256, 16, 16, device=DEVICE)
    logits = torch.randn(1, 16 * 16 * A, 2, device=DEVICE)
    with torch.no_grad():
        out = m(x, logits, A)
    ratios = (out / logits).view(1, 16, 16, A, 2)
    r0 = ratios[0, 0, 0, 0, 0]
    assert (ratios - r0).abs().max() < 1e-5
    assert r0 <= 1.0 + 1e-5


def test_spatial_distinction():
    m = RegionWiseScaling(256).to(DEVICE).eval()
    with torch.no_grad():
        m.conv.weight.fill_(1.0)
        m.conv.bias.zero_()
    x = torch.randn(1, 256, 32, 32, device=DEVICE)
    x[:, :, :, :16] += 3.0
    logits = torch.randn(1, 32 * 32 * A, 2, device=DEVICE)
    with torch.no_grad():
        out = m(x, logits, A)
    ratios = (out / logits).view(1, 32, 32, A, 2)
    tau_left = 1.0 / ratios[0, :, :16, 0, 0].mean()
    tau_right = 1.0 / ratios[0, :, 16:, 0, 0].mean()
    assert tau_left > tau_right + 0.01


def test_params():
    m = RegionWiseScaling(256)
    assert sum(p.numel() for p in m.parameters()) == 257


def test_end2end_and_legacy_compat():
    m, _ = build_model(make_args(region_scale=True), training=True)
    m = m.to(DEVICE).eval()
    x = torch.randn(1, 3, 128, 128, device=DEVICE)
    with torch.no_grad():
        out = m(x)
    assert out['pred_logits'].shape[1] == 16 * 16 * A

    # Legacy checkpoint compatibility check
    sd = m.state_dict()
    legacy_sd = {
        ('logit_calib_spatial.' + k[len('region_scale.'):]) if k.startswith('region_scale.') else k: v
        for k, v in sd.items()
    }
    legacy_ckpt = {'model': legacy_sd, 'logit_calib_spatial': True}
    assert detect_region_scale(legacy_ckpt) is True

    m_reload = build_model(make_args(region_scale=True), training=False).to(DEVICE)
    m_reload.load_state_dict(remap_legacy_state_dict(legacy_ckpt['model']), strict=True)
