"""Unit tests for context-aware multi-factor Hungarian matching."""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.matcher import HungarianMatcher_Crowd, build_matcher_crowd


def _mk(context, **kw):
    defaults = dict(
        cost_class=1.0,
        cost_point=0.05,
        context_matching=context,
        unc_phi=1.0,
        dens_gamma=0.1,
        dens_lambda=0.5,
        knn_k=5,
    )
    defaults.update(kw)
    return HungarianMatcher_Crowd(**defaults)


def _tgt(points):
    pts = torch.tensor(points, dtype=torch.float32)
    return {'labels': torch.ones(len(pts), dtype=torch.int64), 'point': pts}


def _outputs(points, probs):
    pts = torch.tensor(points, dtype=torch.float32).unsqueeze(0)
    p = torch.tensor(probs, dtype=torch.float32)
    bg = torch.log((1 - p) / p).unsqueeze(-1)
    fg = torch.zeros_like(bg)
    logits = torch.cat([bg, fg], dim=-1).unsqueeze(0)
    return {'pred_logits': logits, 'pred_points': pts}


def test_baseline_matching_unchanged():
    torch.manual_seed(0)
    pts = torch.rand(5, 2) * 50
    probs = torch.rand(5)
    outputs = _outputs(pts.tolist(), probs.tolist())
    targets = [_tgt([[10., 10.], [30., 20.], [40., 45.]])]

    idx_a = _mk(False)(outputs, targets)
    idx_b = _mk(False)(outputs, targets)
    assert len(idx_a) == len(idx_b) == 1
    assert torch.equal(idx_a[0][0], idx_b[0][0])
    assert torch.equal(idx_a[0][1], idx_b[0][1])


def test_low_conf_query_penalized():
    matcher = _mk(True)
    outputs = _outputs([(10., 0.), (10., 0.)], [0.999, 0.5])
    targets = [_tgt([[0., 0.]])]
    out_prob = outputs['pred_logits'].flatten(0, 1).softmax(-1)
    cost_point = torch.cdist(outputs['pred_points'].flatten(0, 1), targets[0]['point'], p=2)
    C = matcher._context_cost(out_prob, cost_point, targets, 1)

    assert C[0, 0] < C[1, 0]
    assert abs(C[0, 0] - (-0.999 + 0.05 * 10 * (1 + 0.001))) < 1e-3
    assert abs(C[1, 0] - (-0.5 + 0.05 * 10 * 1.5)) < 1e-3


def test_cross_density_penalized():
    matcher = _mk(True, knn_k=2)
    gts = [[0., 0.], [2., 0.], [0., 2.], [100., 100.]]
    outputs = _outputs([(1., 1.), (99., 99.)], [0.9, 0.9])
    targets = [_tgt(gts)]
    out_prob = outputs['pred_logits'].flatten(0, 1).softmax(-1)
    cost_point = torch.cdist(outputs['pred_points'].flatten(0, 1), targets[0]['point'], p=2)
    C = matcher._context_cost(out_prob, cost_point, targets, 1)

    rho_t = matcher._knn_density(targets[0]['point'])
    dens_same = 1.0 - torch.exp(-matcher.dens_lambda * abs(rho_t[0] - rho_t[0]))
    dens_cross = 1.0 - torch.exp(-matcher.dens_lambda * abs(rho_t[0] - rho_t[3]))
    assert dens_same < 1e-6
    assert dens_cross > 0.3
    assert C[0, 0] < C[0, 3]
    assert C[1, 3] < C[1, 0]


def test_forward_valid():
    torch.manual_seed(0)
    matcher = _mk(True)
    outputs = _outputs(
        [[x, y] for x, y in torch.rand(8, 2).mul(100).tolist()],
        torch.rand(8).tolist(),
    )
    targets = [_tgt([[10., 10.], [50., 50.], [90., 10.], [30., 80.]])]
    indices = matcher(outputs, targets)
    src, tgt = indices[0]
    assert len(src) == len(tgt) == 4
    assert len(set(src.tolist())) == 4 and len(set(tgt.tolist())) == 4
    assert tgt.min() >= 0 and tgt.max() <= 3


def test_low_conf_cost_increases_rel_baseline():
    outputs = _outputs([(1., 0.), (10., 0.)], [0.99, 0.5])
    targets = [_tgt([[0., 0.]])]
    out_prob = outputs['pred_logits'].flatten(0, 1).softmax(-1)
    cost_point = torch.cdist(outputs['pred_points'].flatten(0, 1), targets[0]['point'], p=2)

    cost_ctx = _mk(True)._context_cost(out_prob, cost_point, targets, 1)
    base = 0.05 * cost_point.squeeze(1) - out_prob[:, 1]
    assert cost_ctx[1, 0] > base[1] + 1e-3
    assert abs(cost_ctx[0, 0] - base[0]) < 1e-3


def test_empty_gt_batch_ok():
    matcher = _mk(True)
    out1 = _outputs([(1., 1.), (2., 2.)], [0.9, 0.8])
    outputs = {
        'pred_logits': out1['pred_logits'].repeat(2, 1, 1),
        'pred_points': out1['pred_points'].repeat(2, 1, 1),
    }
    targets = [_tgt([]), _tgt([[10., 10.]])]
    indices = matcher(outputs, targets)
    assert len(indices) == 2
    assert len(indices[0][0]) == 0
    assert len(indices[1][0]) == 1


def test_config_parses_and_builds():
    args = argparse.Namespace(
        set_cost_class=1.0,
        set_cost_point=0.05,
        context_matching=True,
        match_unc_phi=1.0,
        match_dens_gamma=0.1,
        match_dens_lambda=0.5,
        match_knn_k=5,
    )
    m = build_matcher_crowd(args)
    assert m.context_matching is True
