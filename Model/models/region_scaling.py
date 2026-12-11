from torch import nn
import torch.nn.functional as F


class RegionWiseScaling(nn.Module):
    """Region-wise logit scaling module.

    Pools head features onto a G x G spatial grid, predicts per-region
    temperature factors tau >= 1, upsamples to feature resolution, and scales
    classification logits per anchor position.
    """

    def __init__(self, channels: int = 256, grid: int = 4):
        super().__init__()
        self.grid = grid
        self.pool = nn.AdaptiveAvgPool2d((grid, grid))
        self.conv = nn.Conv2d(channels, 1, kernel_size=1)
        nn.init.normal_(self.conv.weight, 0.0, 0.01)
        nn.init.constant_(self.conv.bias, -8.0)

    def forward(self, x, logits, num_anchor_points):
        B = x.shape[0]
        g = self.pool(x)
        tau_grid = 1.0 + F.softplus(self.conv(g))
        tau_map = F.interpolate(
            tau_grid, size=x.shape[2:], mode='bilinear', align_corners=False
        )
        tau_flat = tau_map.reshape(B, x.shape[2] * x.shape[3])
        tau_flat = tau_flat.repeat_interleave(num_anchor_points, dim=1)
        return logits / tau_flat.unsqueeze(-1)


def detect_region_scale(ckpt) -> bool:
    """Detect whether a checkpoint enables region-wise scaling (supports legacy marker)."""
    if 'region_scale' in ckpt:
        return bool(ckpt['region_scale'])
    if 'logit_calib_spatial' in ckpt:
        return bool(ckpt['logit_calib_spatial'])
    sd = ckpt.get('model', ckpt)
    return any(
        k.startswith('region_scale.') or k.startswith('logit_calib_spatial.')
        for k in sd
    )


def remap_legacy_state_dict(state_dict: dict) -> dict:
    """Remap legacy `logit_calib_spatial.*` keys to `region_scale.*`."""
    remapped = {}
    for k, v in state_dict.items():
        if k.startswith('logit_calib_spatial.'):
            remapped['region_scale.' + k[len('logit_calib_spatial.'):]] = v
        else:
            remapped[k] = v
    return remapped
