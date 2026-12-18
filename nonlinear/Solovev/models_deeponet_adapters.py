"""
Adapters that let the paper's MIONet (models_mionet.py) and NOMAD
(models_nomad.py) run through campaign_core's backbone -> head pipeline with
the same (n, s, s, 11) inputs every other architecture takes.

Faithful to the originals except for one thing: `branch_net_a` took the old
scalar A (branch_dim=1); it now takes the 6 profile parameters
[amp_p, alpha_p, beta_p, amp_f, alpha_f, beta_f] (branch_dim=6). The three
geometry branches (epsilon, kappa, delta) and the coordinate trunk are unchanged.

Input layout (see load_nonlinear_gs.py): channels 0-5 profile params, 6-8
geometry, 9-10 (R, Z). The per-sample scalars are constant over the grid, so
they are read from the first point; the trunk sees every point. Inputs may be
(B, s, s, 11) grids or (B, P, 11) scattered points -- the DeepONet family is
coordinate-based, so both work, and the output has the input's spatial shape.

Heads reproduce the originals' SingleDownstreamTask combinations:
  MIONet  trunk_layer(trunk) . prod_b branch_layer_b(branch_b)   (einsum over hidden dim)
  NOMAD   mlp_comb(relu(backbone.comb_layer_init(cat[mlp_trunk(relu(trunk)), branch])))
NOMAD's comb_layer_init belongs to the backbone in the original code (it is
constructed there and shared by every head), so it is frozen/fine-tuned with
the backbone, never duplicated into the head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models_mionet import BaseMIONet  # noqa: E402
from models_nomad import BaseNOMAD  # noqa: E402

N_PROFILE = 6


def _split(x):
    """(B, ..., 11) -> coords (B, N, 2), a (B, 6), e/k/d (B, 1), spatial shape."""
    shape = x.shape[1:-1]
    flat = x.reshape(x.shape[0], -1, x.shape[-1]).float()
    coords = flat[..., 9:11]
    first = flat[:, 0, :]
    return coords, first[:, 0:6], first[:, 6:7], first[:, 7:8], first[:, 8:9], shape


class MIONetBackbone(nn.Module):
    def __init__(self, hidden_dim=128, num_trunk_layers=4, num_branch_layers=4):
        super().__init__()
        self.base = BaseMIONet(coord_dim=2, branch_dim=1, hidden_dim=hidden_dim, output_dim=1,
                               num_trunk_layers=num_trunk_layers, num_branch_layers=num_branch_layers)
        self.base.branch_net_a = self.base.build_mlp(N_PROFILE, hidden_dim, hidden_dim, num_branch_layers - 1)
        self.hidden_dim = hidden_dim

    def forward(self, x):
        coords, a, e, k, d, shape = _split(x)
        trunk, fa, fe, fk, fd = self.base(coords, a, e, k, d)
        return trunk, fa, fe, fk, fd, shape

    def last_block_params(self):
        return [p for net in (self.base.trunk_net, self.base.branch_net_a, self.base.branch_net_e,
                              self.base.branch_net_k, self.base.branch_net_d)
                for p in [m for m in net if isinstance(m, nn.Linear)][-1].parameters()]


class MIONetHead(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.trunk_layer = nn.Linear(hidden_dim, hidden_dim)
        self.branch_layer_a = nn.Linear(hidden_dim, hidden_dim)
        self.branch_layer_e = nn.Linear(hidden_dim, hidden_dim)
        self.branch_layer_k = nn.Linear(hidden_dim, hidden_dim)
        self.branch_layer_d = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, feats, backbone=None):
        trunk, fa, fe, fk, fd, shape = feats
        branch = self.branch_layer_a(fa) * self.branch_layer_e(fe) * self.branch_layer_k(fk) * self.branch_layer_d(fd)
        out = torch.einsum("bi,bpi->bp", branch, self.trunk_layer(trunk))
        return out.reshape(out.shape[0], *shape, 1)


class NOMADBackbone(nn.Module):
    def __init__(self, hidden_dim=128, num_trunk_layers=3, num_branch_layers=3, comb_init_layers=3):
        super().__init__()
        self.base = BaseNOMAD(coord_dim=2, branch_dim=1, hidden_dim=hidden_dim, output_dim=1,
                              num_trunk_layers=num_trunk_layers, num_branch_layers=num_branch_layers,
                              comb_init_layers=comb_init_layers)
        self.base.branch_net_a = self.base.build_mlp(N_PROFILE, hidden_dim, hidden_dim, num_branch_layers)
        self.hidden_dim = hidden_dim

    def forward(self, x):
        coords, a, e, k, d, shape = _split(x)
        trunk, branch = self.base(coords, a, e, k, d)
        return trunk, branch, shape

    def last_block_params(self):
        return list(self.base.comb_layer_init.parameters())


class NOMADHead(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.mlp_trunk = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.mlp_comb = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, feats, backbone):
        trunk, branch, shape = feats
        x = torch.cat([self.mlp_trunk(F.relu(trunk)), branch], dim=-1)
        out = self.mlp_comb(F.relu(backbone.base.comb_layer_init(x)))
        return out.reshape(out.shape[0], *shape, 1)


class DeepONetNet(nn.Module):
    """backbone -> head(feats, backbone). Same interface as campaign_core.Net."""
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head, self.operator = backbone, head, False

    def forward(self, x):
        return self.head(self.backbone(x), self.backbone)
