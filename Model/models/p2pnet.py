# Based on P2PNet (Copyright (C) 2021 THL A29 Limited, a Tencent company)
# and DETR (Copyright (c) Facebook, Inc. and its affiliates).
# Modified by P2PNet-Pod Authors (2026): 2-level FPN integration, region-wise
# logit scaling (RLS), confidence-weighted localization loss, and cached anchors.
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from util.misc import NestedTensor, get_world_size, is_dist_avail_and_initialized
from .backbone import build_backbone
from .fpn import build_fpn
from .matcher import build_matcher_crowd
from .region_scaling import RegionWiseScaling


class RegressionModel(nn.Module):
    def __init__(self, num_features_in, num_anchor_points=4, feature_size=256):
        super().__init__()
        self.conv1 = nn.Conv2d(num_features_in, feature_size, kernel_size=3, padding=1)
        self.act1 = nn.ReLU()
        self.conv2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.act2 = nn.ReLU()
        self.conv3 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.act3 = nn.ReLU()
        self.conv4 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.act4 = nn.ReLU()
        self.output = nn.Conv2d(feature_size, num_anchor_points * 2, kernel_size=3, padding=1)

    def forward(self, x):
        out = self.act1(self.conv1(x))
        out = self.act2(self.conv2(out))
        out = self.output(out)
        out = out.permute(0, 2, 3, 1)
        return out.contiguous().view(out.shape[0], -1, 2)


class ClassificationModel(nn.Module):
    def __init__(self, num_features_in, num_anchor_points=4, num_classes=80, prior=0.01, feature_size=256):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchor_points = num_anchor_points
        self.conv1 = nn.Conv2d(num_features_in, feature_size, kernel_size=3, padding=1)
        self.act1 = nn.ReLU()
        self.conv2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.act2 = nn.ReLU()
        self.conv3 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.act3 = nn.ReLU()
        self.conv4 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.act4 = nn.ReLU()
        self.output = nn.Conv2d(feature_size, num_anchor_points * num_classes, kernel_size=3, padding=1)
        self.output_act = nn.Sigmoid()

    def forward(self, x):
        out = self.act1(self.conv1(x))
        out = self.act2(self.conv2(out))
        out = self.output(out)
        out1 = out.permute(0, 2, 3, 1)
        batch_size, width, height, _ = out1.shape
        out2 = out1.view(batch_size, width, height, self.num_anchor_points, self.num_classes)
        return out2.contiguous().view(x.shape[0], -1, self.num_classes)


def generate_anchor_points(stride=16, row=3, line=3):
    row_step = stride / row
    line_step = stride / line
    shift_x = (np.arange(1, line + 1) - 0.5) * line_step - stride / 2
    shift_y = (np.arange(1, row + 1) - 0.5) * row_step - stride / 2
    shift_x, shift_y = np.meshgrid(shift_x, shift_y)
    return np.vstack((shift_x.ravel(), shift_y.ravel())).transpose()


def shift(shape, stride, anchor_points):
    shift_x = (np.arange(0, shape[1]) + 0.5) * stride
    shift_y = (np.arange(0, shape[0]) + 0.5) * stride
    shift_x, shift_y = np.meshgrid(shift_x, shift_y)
    shifts = np.vstack((shift_x.ravel(), shift_y.ravel())).transpose()
    A = anchor_points.shape[0]
    K = shifts.shape[0]
    all_anchor_points = anchor_points.reshape((1, A, 2)) + shifts.reshape((1, K, 2)).transpose((1, 0, 2))
    return all_anchor_points.reshape((K * A, 2))


MAX_ANCHOR_CACHE = 1024
_ANCHOR_CACHE = OrderedDict()


def _gen_anchor_points(image_shape, pyramid_levels, row, line):
    """Vectorized anchor grid generation cached on CPU in float32."""
    dtype = torch.float64
    H, W = image_shape
    parts = []
    for p in pyramid_levels:
        stride = 2 ** p
        Hp = (H + stride - 1) // stride
        Wp = (W + stride - 1) // stride

        row_step = stride / row
        line_step = stride / line
        sx = (torch.arange(1, line + 1, dtype=dtype) - 0.5) * line_step - stride / 2
        sy = (torch.arange(1, row + 1, dtype=dtype) - 0.5) * row_step - stride / 2
        gx_m, gy_m = torch.meshgrid(sx, sy, indexing='xy')
        meta = torch.stack([gx_m.ravel(), gy_m.ravel()], dim=-1)

        gx = (torch.arange(0, Wp, dtype=dtype) + 0.5) * stride
        gy = (torch.arange(0, Hp, dtype=dtype) + 0.5) * stride
        gxx, gyy = torch.meshgrid(gx, gy, indexing='xy')
        shifts = torch.stack([gxx.ravel(), gyy.ravel()], dim=-1)

        A = meta.shape[0]
        K = shifts.shape[0]
        all_pts = meta.reshape(1, A, 2) + shifts.reshape(1, K, 2).transpose(0, 1)
        parts.append(all_pts.reshape(K * A, 2))

    return torch.cat(parts, dim=0).unsqueeze(0).to(torch.float32)


class AnchorPoints(nn.Module):
    def __init__(self, pyramid_levels=None, strides=None, row=3, line=3):
        super().__init__()
        self.pyramid_levels = [3, 4, 5, 6, 7] if pyramid_levels is None else pyramid_levels
        if strides is None:
            self.strides = [2 ** x for x in self.pyramid_levels]
        self.row = row
        self.line = line

    def forward(self, image):
        image_shape = (int(image.shape[2]), int(image.shape[3]))
        key = (image_shape, tuple(self.pyramid_levels), self.row, self.line)
        cached = _ANCHOR_CACHE.get(key)
        if cached is not None:
            _ANCHOR_CACHE.move_to_end(key)
            return cached.to(image.device)

        all_anchor_points = _gen_anchor_points(
            image_shape, self.pyramid_levels, self.row, self.line
        )
        _ANCHOR_CACHE[key] = all_anchor_points
        _ANCHOR_CACHE.move_to_end(key)
        if len(_ANCHOR_CACHE) > MAX_ANCHOR_CACHE:
            _ANCHOR_CACHE.popitem(last=False)
        return all_anchor_points.to(image.device)


class P2PNet(nn.Module):
    def __init__(self, backbone, row=2, line=2, fpn_module=None, fpn_channels=256,
                 region_scale=False):
        super().__init__()
        self.backbone = backbone
        self.num_classes = 2
        num_anchor_points = row * line
        self.num_anchor_points = num_anchor_points

        self.regression = RegressionModel(
            num_features_in=fpn_channels, num_anchor_points=num_anchor_points,
            feature_size=fpn_channels,
        )
        self.classification = ClassificationModel(
            num_features_in=fpn_channels, num_classes=self.num_classes,
            num_anchor_points=num_anchor_points, feature_size=fpn_channels,
        )
        self.anchor_points = AnchorPoints(pyramid_levels=[3], row=row, line=line)

        if fpn_module is not None:
            self.fpn = fpn_module
        else:
            from .fpn import FPN
            self.fpn = FPN(256, 512, 512, feature_size=fpn_channels, fusion_levels=2)

        self.region_scale = RegionWiseScaling(channels=fpn_channels) if region_scale else None

    def forward(self, samples: NestedTensor):
        features = self.backbone(samples)
        feats = features[1:4]
        features_fpn = self.fpn(feats[-self.fpn.fusion_levels:])

        batch_size = features[0].shape[0]
        head_feat = features_fpn[-2]
        regression = self.regression(head_feat) * 100
        classification = self.classification(head_feat)

        if self.region_scale is not None:
            classification = self.region_scale(
                head_feat, classification, self.num_anchor_points
            )

        anchor_points = self.anchor_points(samples).repeat(batch_size, 1, 1)
        output_coord = regression + anchor_points
        return {'pred_logits': classification, 'pred_points': output_coord}


class SetCriterion_Crowd(nn.Module):
    def __init__(self, num_classes, matcher, weight_dict, eos_coef, losses,
                 point_loss='mse'):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        self.point_loss = point_loss
        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[0] = self.eos_coef
        self.register_buffer('empty_weight', empty_weight)

    def loss_labels(self, outputs, targets, indices, num_points):
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(
            src_logits.shape[:2], 0, dtype=torch.int64, device=src_logits.device
        )
        target_classes[idx] = target_classes_o
        loss_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, self.empty_weight)
        return {'loss_ce': loss_ce}

    def loss_points(self, outputs, targets, indices, num_points):
        assert 'pred_points' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_points = outputs['pred_points'][idx]
        target_points = torch.cat([t['point'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        loss_bbox = F.mse_loss(src_points, target_points, reduction='none')

        if self.point_loss == 'conf_weighted':
            # Weight per-point squared error by matched foreground confidence
            assert 'pred_logits' in outputs
            conf = F.softmax(outputs['pred_logits'][idx], dim=-1)[:, 1]
            per_point = loss_bbox.sum(dim=-1)
            loss_point = (per_point * conf).sum() / (conf.sum() + 1e-6)
        else:
            loss_point = loss_bbox.sum() / num_points

        return {'loss_point': loss_point}

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_points, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'points': self.loss_points,
        }
        assert loss in loss_map, f'Unsupported loss: {loss}'
        return loss_map[loss](outputs, targets, indices, num_points, **kwargs)

    def forward(self, outputs, targets):
        output1 = {'pred_logits': outputs['pred_logits'], 'pred_points': outputs['pred_points']}
        indices1 = self.matcher(output1, targets)

        num_points = sum(len(t["labels"]) for t in targets)
        num_points = torch.as_tensor(
            [num_points], dtype=torch.float, device=next(iter(output1.values())).device
        )
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_points)
        num_boxes = torch.clamp(num_points / get_world_size(), min=1).item()

        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, output1, targets, indices1, num_boxes))
        return losses


def build(args, training):
    num_classes = 1
    default_pretrained = training and not getattr(args, 'pretrained_backbone', None)
    pretrained = getattr(args, 'pretrained', default_pretrained)
    backbone = build_backbone(args, pretrained=pretrained)
    fpn_module, fpn_channels = build_fpn(args)
    region_scale = bool(
        getattr(args, 'region_scale', False)
        or getattr(args, 'logit_calib_spatial', False)
    )
    model = P2PNet(
        backbone,
        getattr(args, 'row', 2),
        getattr(args, 'line', 2),
        fpn_module=fpn_module,
        fpn_channels=fpn_channels,
        region_scale=region_scale,
    )
    if not training:
        return model

    weight_dict = {'loss_ce': 1, 'loss_point': args.point_loss_coef}
    losses = ['labels', 'points']
    matcher = build_matcher_crowd(args)
    criterion = SetCriterion_Crowd(
        num_classes,
        matcher=matcher,
        weight_dict=weight_dict,
        eos_coef=args.eos_coef,
        losses=losses,
        point_loss=getattr(args, 'point_loss', 'mse'),
    )
    return model, criterion
