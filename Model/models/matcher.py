# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# Modified by P2PNet-Pod Authors (2026): context-aware multi-factor Hungarian matching.
"""Hungarian matcher for point-based counting."""

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn


class HungarianMatcher_Crowd(nn.Module):
    """Computes a 1-to-1 assignment between target points and predicted queries."""

    def __init__(self, cost_class: float = 1, cost_point: float = 1,
                 context_matching: bool = False, unc_phi: float = 1.0,
                 dens_gamma: float = 0.1, dens_lambda: float = 0.5,
                 knn_k: int = 5, eps: float = 1e-6):
        """Initialize the matcher.

        Args:
            cost_class: Relative weight of the classification term.
            cost_point: Relative weight of the point distance term.
            context_matching: Enable context-aware multi-factor matching cost.
            unc_phi: Uncertainty weighting coefficient in distance cost.
            dens_gamma: Weight of the adaptive density penalty term.
            dens_lambda: Exponential decay rate for local density difference.
            knn_k: Number of nearest neighbors for local density estimation.
            eps: Small constant for numerical stability.
        """
        super().__init__()
        self.cost_class = cost_class
        self.cost_point = cost_point
        self.context_matching = context_matching
        self.unc_phi = unc_phi
        self.dens_gamma = dens_gamma
        self.dens_lambda = dens_lambda
        self.knn_k = knn_k
        self.eps = eps
        assert cost_class != 0 or cost_point != 0, "all costs cant be 0"

    @torch.no_grad()
    def _context_cost(self, out_prob, cost_point, targets, bs):
        """Compute context-aware cost: classification + uncertainty-weighted distance + density penalty."""
        N = out_prob.shape[0] // bs
        prob_fg = out_prob[:, 1]
        uncertainty = 1.0 - prob_fg
        M_total = cost_point.shape[1]
        C = torch.zeros(bs * N, M_total, device=cost_point.device, dtype=cost_point.dtype)

        off_q, off_t = 0, 0
        for b in range(bs):
            pt_t = targets[b]['point']
            Mb = pt_t.shape[0]
            Dp = cost_point[off_q:off_q + N, off_t:off_t + Mb]
            if Mb > 0:
                rho_t = self._knn_density(pt_t)
                nearest = Dp.argmin(dim=1)
                rho_q = rho_t[nearest]

                c_cls = -prob_fg[off_q:off_q + N].unsqueeze(1).expand(N, Mb)
                c_dist = Dp * (1.0 + self.unc_phi * uncertainty[off_q:off_q + N].unsqueeze(1))
                d_rho = (rho_q.unsqueeze(1) - rho_t.unsqueeze(0)).abs()
                c_dens = 1.0 - torch.exp(-self.dens_lambda * d_rho)

                C[off_q:off_q + N, off_t:off_t + Mb] = (
                    self.cost_class * c_cls
                    + self.cost_point * c_dist
                    + self.dens_gamma * c_dens
                )
            off_q += N
            off_t += Mb
        return C

    @torch.no_grad()
    def _knn_density(self, pt):
        """Estimate normalized KNN local density for target points."""
        Mb = pt.shape[0]
        if Mb < 2:
            return torch.ones(Mb, dtype=pt.dtype, device=pt.device)
        K = min(self.knn_k, Mb - 1)
        d = torch.cdist(pt, pt, p=2)
        d = d + torch.eye(Mb, dtype=pt.dtype, device=pt.device) * 1e10
        knn_d, _ = torch.topk(d, k=K, dim=1, largest=False)
        rho = K / (knn_d.mean(dim=1) + self.eps)
        return rho / (rho.max() + self.eps)

    @torch.no_grad()
    def forward(self, outputs, targets):
        bs, num_queries = outputs["pred_logits"].shape[:2]

        out_prob = outputs["pred_logits"].flatten(0, 1).softmax(-1)
        out_points = outputs["pred_points"].flatten(0, 1)

        tgt_ids = torch.cat([v["labels"] for v in targets])
        tgt_points = torch.cat([v["point"] for v in targets])

        cost_class = -out_prob[:, tgt_ids]
        cost_point = torch.cdist(out_points, tgt_points, p=2)

        if self.context_matching:
            C = self._context_cost(out_prob, cost_point, targets, bs)
        else:
            C = self.cost_point * cost_point + self.cost_class * cost_class
        C = C.view(bs, num_queries, -1).cpu()

        sizes = [len(v["point"]) for v in targets]
        indices = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]
        return [
            (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
            for i, j in indices
        ]


def build_matcher_crowd(args):
    return HungarianMatcher_Crowd(
        cost_class=args.set_cost_class,
        cost_point=args.set_cost_point,
        context_matching=getattr(args, 'context_matching', False),
        unc_phi=getattr(args, 'match_unc_phi', 1.0),
        dens_gamma=getattr(args, 'match_dens_gamma', 0.1),
        dens_lambda=getattr(args, 'match_dens_lambda', 0.5),
        knn_k=getattr(args, 'match_knn_k', 5),
    )
