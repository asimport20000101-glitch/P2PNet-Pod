"""Unit tests for confidence-weighted point localization loss."""

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.matcher import HungarianMatcher_Crowd
from models.p2pnet import SetCriterion_Crowd


def _crit(point_loss='mse'):
    matcher = HungarianMatcher_Crowd(cost_class=1.0, cost_point=0.05)
    return SetCriterion_Crowd(
        num_classes=1,
        matcher=matcher,
        weight_dict={'loss_ce': 1, 'loss_point': 0.0002},
        eos_coef=0.5,
        losses=['labels', 'points'],
        point_loss=point_loss,
    )


def _make_batch(logits, points, targets_points):
    outputs = {'pred_logits': logits, 'pred_points': points}
    targets = [{'point': targets_points}]
    indices = [(torch.tensor([0, 1]), torch.tensor([0, 1]))]
    return outputs, targets, indices


def test_weighted_conf_all1_equals_mse():
    torch.manual_seed(0)
    pts = torch.rand(1, 2, 2) * 50
    tgt = torch.zeros(2, 2)
    logits = torch.tensor([[[-100., 100.], [-100., 100.]]])
    outputs, targets, indices = _make_batch(logits, pts, tgt)

    mse = _crit('mse').loss_points(outputs, targets, indices, 2)['loss_point']
    weighted = _crit('conf_weighted').loss_points(outputs, targets, indices, 2)['loss_point']
    assert torch.allclose(mse, weighted, atol=1e-3)


def test_weighted_reduces_low_conf_penalty():
    logits = torch.tensor([[[-100., 100.], [0., -2.1972]]])
    pts = torch.tensor([[[10., 10.], [100., 0.]]])
    tgt = torch.zeros(2, 2)
    outputs, targets, indices = _make_batch(logits, pts, tgt)

    mse = _crit('mse').loss_points(outputs, targets, indices, 2)['loss_point'].item()
    weighted = _crit('conf_weighted').loss_points(outputs, targets, indices, 2)['loss_point'].item()

    assert abs(mse - 5100.0) < 1e-3
    c1 = F.softmax(logits[0, 1], dim=-1)[1].item()
    exp_weighted = (1.0 * 200 + c1 * 10000) / (1.0 + c1)
    assert abs(weighted - exp_weighted) < 1e-3
    assert weighted < mse


def test_weighted_equal_errors_gives_mse():
    logits = torch.tensor([[[-100., 100.], [0., 0.]]])
    pts = torch.tensor([[[30., 40.], [0., 50.]]])
    tgt = torch.zeros(2, 2)
    outputs, targets, indices = _make_batch(logits, pts, tgt)

    mse = _crit('mse').loss_points(outputs, targets, indices, 2)['loss_point'].item()
    weighted = _crit('conf_weighted').loss_points(outputs, targets, indices, 2)['loss_point'].item()
    assert abs(mse - 2500.0) < 1e-3
    assert abs(weighted - mse) < 1e-2


def test_weighted_train_step():
    torch.manual_seed(0)
    logits = (torch.rand(1, 4, 2) * 2 - 1).requires_grad_()
    pts = (torch.rand(1, 4, 2) * 100).requires_grad_()
    targets = [{'labels': torch.ones(2, dtype=torch.int64), 'point': torch.rand(2, 2) * 100}]
    outputs = {'pred_logits': logits, 'pred_points': pts}

    crit = _crit('conf_weighted')
    losses = crit(outputs, targets)
    assert 'loss_point' in losses and losses['loss_point'] > 0
    (losses['loss_ce'] + losses['loss_point']).backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0
    assert pts.grad is not None and pts.grad.abs().sum() > 0


def test_weighted_empty_gt_no_nan():
    logits = torch.randn(1, 4, 2, requires_grad=True)
    pts = (torch.rand(1, 4, 2) * 100).requires_grad_()
    targets = [{'labels': torch.zeros(0, dtype=torch.int64), 'point': torch.zeros(0, 2)}]
    outputs = {'pred_logits': logits, 'pred_points': pts}

    losses = _crit('conf_weighted')(outputs, targets)
    assert torch.isfinite(losses['loss_point'])
    assert losses['loss_point'].item() == 0.0
    (losses['loss_ce'] + losses['loss_point']).backward()
    assert torch.isfinite(logits.grad).all()

