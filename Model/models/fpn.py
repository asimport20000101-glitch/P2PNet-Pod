"""Feature Pyramid Network module for P2PNet."""

from torch import nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class FPN(nn.Module):
    """Feature Pyramid Network with 2-level (C4+C5) or 3-level (C3+C4+C5) fusion."""

    def __init__(self, C3_size, C4_size, C5_size, feature_size=256,
                 fusion_levels=2, **kwargs):
        super().__init__()
        assert fusion_levels in (2, 3), f'fusion_levels must be 2 or 3, got {fusion_levels}'
        self.fusion_levels = fusion_levels
        self.P5_1 = nn.Conv2d(C5_size, feature_size, kernel_size=1)
        self.P5_2 = ConvBNReLU(feature_size, feature_size)
        self.P4_1 = nn.Conv2d(C4_size, feature_size, kernel_size=1)
        self.P4_2 = ConvBNReLU(feature_size, feature_size)
        if fusion_levels == 3:
            self.P3_1 = nn.Conv2d(C3_size, feature_size, kernel_size=1)
            self.P3_2 = ConvBNReLU(feature_size, feature_size)

    def forward(self, inputs):
        if self.fusion_levels == 3:
            C3, C4, C5 = inputs
        else:
            assert len(inputs) == 2, (
                f'fusion_levels=2 expects 2 inputs (C4, C5), got {len(inputs)}'
            )
            C4, C5 = inputs

        P5 = self.P5_1(C5)
        P5_up = F.interpolate(P5, scale_factor=2, mode='nearest')
        P5 = self.P5_2(P5)

        P4 = self.P4_1(C4) + P5_up
        P4 = self.P4_2(P4)

        if self.fusion_levels == 2:
            return [P4, P5]

        P4_up = F.interpolate(P4, scale_factor=2, mode='nearest')
        P3 = self.P3_1(C3) + P4_up
        P3 = self.P3_2(P3)
        return [P3, P4, P5]


def build_fpn(args):
    C3_size, C4_size, C5_size = 256, 512, 512
    fpn_channels = getattr(args, 'fpn_channels', 256)
    fusion_levels = getattr(args, 'fpn_fusion_levels', 2)
    fpn = FPN(C3_size, C4_size, C5_size, feature_size=fpn_channels,
              fusion_levels=fusion_levels)
    return fpn, fpn_channels
