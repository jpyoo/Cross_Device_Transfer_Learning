"""
A physics-informed neural network (PINN) baseline for ONE fixed-boundary GS
equilibrium instance, used only to measure per-instance solve time against
our neural operator's (near-instant, amortized) inference -- the concrete
evidence for the "amortized inference capability" distinction from the
referenced PINN transfer-learning work (Bai et al. 2025; see row 6,
docs/notes/2026-09-07-reviewer-response-plan.md).

A PINN represents a single scalar field psi(R,Z) for one specific equilibrium
(one geometry + one profile). It has no mechanism to condition on a new,
unseen geometry/profile without further gradient-based optimization -- even
"transfer learning" for a PINN means warm-starting the same per-instance
optimization from a previously-solved instance's weights, not a forward pass
through an operator that was trained across many instances. That is the
structural point this script exists to demonstrate, not just assert.

Simplification, disclosed rather than hidden: the magnetic-axis normalization
value psi_axis (needed to evaluate the psi_N-dependent profile shape in the GS
source term) is taken as the KNOWN value from the already-solved dataset
sample, instead of estimated self-consistently during training (which is what
Solovev/gs_solver.py's Picard iteration does for the numerical solver). This
mildly advantages the PINN baseline -- it does not have to solve the
self-consistent normalization sub-problem our own numerical solver does -- so
if anything the PINN timings below are an optimistic (fast) estimate for a
real from-scratch PINN GS solve.
"""

import time

import numpy as np
import torch
import torch.nn as nn
from matplotlib.path import Path

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from gs_solver import miller_boundary, build_grid  # noqa: E402


def profile_shape_torch(psi_n, alpha, beta):
    """Same EFIT-style double-power form as gs_solver.profile_shape, written
    to work on torch tensors (autograd needs to flow through it)."""
    if beta == 0:
        return torch.ones_like(psi_n)
    return (1.0 - (1.0 - psi_n) ** alpha) ** beta


class CoordMLP(nn.Module):
    """Standard PINN coordinate network: (R, Z) -> psi. Tanh activations
    (smooth, well-behaved second derivatives under autograd)."""
    def __init__(self, width=64, depth=5):
        super().__init__()
        layers = [nn.Linear(2, width), nn.Tanh()]
        for _ in range(depth - 2):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def gs_residual(model, xy, amp_p, alpha_p, beta_p, amp_f, alpha_f, beta_f, psi_axis):
    """Delta*psi - source, at collocation points xy=(N,2)=[R,Z], via autograd."""
    xy = xy.clone().requires_grad_(True)
    psi = model(xy)
    grad1 = torch.autograd.grad(psi.sum(), xy, create_graph=True)[0]  # (N,2) = [psi_R, psi_Z]
    psi_R, psi_Z = grad1[:, 0], grad1[:, 1]
    grad2_R = torch.autograd.grad(psi_R.sum(), xy, create_graph=True)[0]
    grad2_Z = torch.autograd.grad(psi_Z.sum(), xy, create_graph=True)[0]
    psi_RR, psi_ZZ = grad2_R[:, 0], grad2_Z[:, 1]

    R = xy[:, 0]
    laplace_star = psi_RR - psi_R / R + psi_ZZ

    psi_n = torch.clamp(psi / psi_axis, 0.0, 1.0)
    A_p = amp_p * profile_shape_torch(psi_n, alpha_p, beta_p)
    A_f = amp_f * profile_shape_torch(psi_n, alpha_f, beta_f)
    source = A_p * R**2 + A_f
    return laplace_star - source


def sample_interior_points(epsilon, kappa, delta, n, rng, pad=1.35):
    """Rejection-sample n interior (R,Z) points inside the Miller boundary."""
    Rb, Zb = miller_boundary(epsilon, kappa, delta)
    poly = Path(np.column_stack([Rb, Zb]))
    r_half, z_half = pad * epsilon, pad * epsilon * kappa
    pts = np.zeros((0, 2))
    while pts.shape[0] < n:
        cand = rng.uniform([1 - r_half, -z_half], [1 + r_half, z_half], size=(n, 2))
        inside = poly.contains_points(cand)
        pts = np.vstack([pts, cand[inside]])
    return pts[:n].astype(np.float32)


def sample_boundary_points(epsilon, kappa, delta, n, rng):
    tau = rng.uniform(0, 2 * np.pi, n)
    R = 1.0 + epsilon * np.cos(tau + np.arcsin(delta) * np.sin(tau))
    Z = epsilon * kappa * np.sin(tau)
    return np.stack([R, Z], axis=1).astype(np.float32)


def train_pinn(model, epsilon, kappa, delta, profile, psi_axis, device,
                n_interior=1024, n_boundary=256, boundary_weight=10.0,
                lr=1e-3, max_time_s=None, max_epochs=5000, seed=0,
                target_rel_l2=None, ground_truth=None):
    """Train (or fine-tune, if `model` already has weights) a PINN for one GS
    instance. Stops at max_time_s wall-clock, max_epochs, or (if given) as
    soon as `target_rel_l2` against `ground_truth` (dict with R,Z,mask,psi) is
    reached -- whichever comes first.

    Tracks the BEST checkpoint seen by rel_l2 (mirroring jay_mlp_baseline.py's
    train_loop, which also reports the best validation state, not the last
    one) and restores it into `model` before returning -- important here
    specifically because create_graph=True second-derivative PINN training is
    prone to late-training NaN divergence (observed in practice on this
    problem; see docs/notes), which would otherwise erase a genuinely good
    earlier fit.

    Returns (elapsed_to_best_s, best_rel_l2, time_to_diverge_s_or_None, history).
    """
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=500, gamma=0.7)
    history = []
    best_rel_l2, best_elapsed, best_state = float("inf"), None, None
    diverged_at = None

    t0 = time.time()
    for epoch in range(max_epochs):
        xy_int = torch.tensor(sample_interior_points(epsilon, kappa, delta, n_interior, rng), device=device)
        xy_bnd = torch.tensor(sample_boundary_points(epsilon, kappa, delta, n_boundary, rng), device=device)

        res = gs_residual(model, xy_int, profile["amp_p"], profile["alpha_p"], profile["beta_p"],
                           profile["amp_f"], profile["alpha_f"], profile["beta_f"], psi_axis)
        psi_bnd = model(xy_bnd.clone().requires_grad_(True))

        loss_res = (res**2).mean()
        loss_bnd = (psi_bnd**2).mean()
        loss = loss_res + boundary_weight * loss_bnd

        opt.zero_grad()
        loss.backward()
        # PINN training with create_graph=True second derivatives is prone to
        # occasional large steps that blow the whole optimization to NaN once
        # the residual gets small (the loss landscape becomes ill-conditioned
        # near a good fit); clip, as is standard practice for PINNs.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        scheduler.step()

        elapsed = time.time() - t0

        if not torch.isfinite(loss):
            diverged_at = elapsed
            break

        if ground_truth is not None and (epoch % 50 == 0 or epoch == max_epochs - 1):
            rel_l2 = evaluate_pinn(model, ground_truth, device)
            history.append((epoch, elapsed, loss_res.item(), rel_l2))
            if np.isfinite(rel_l2) and rel_l2 < best_rel_l2:
                best_rel_l2, best_elapsed = rel_l2, elapsed
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if target_rel_l2 is not None and rel_l2 <= target_rel_l2:
                break
        if max_time_s is not None and elapsed >= max_time_s:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return best_elapsed, best_rel_l2, diverged_at, history


@torch.no_grad()
def evaluate_pinn(model, ground_truth, device):
    """Relative L2 of the PINN's current prediction against the known
    (dataset) ground-truth field, over the interior mask."""
    R, Z, mask, psi_true = ground_truth["R"], ground_truth["Z"], ground_truth["mask"], ground_truth["psi"]
    RR, ZZ = np.meshgrid(R, Z, indexing="ij")
    pts = np.stack([RR[mask], ZZ[mask]], axis=1).astype(np.float32)
    pred = model(torch.tensor(pts, device=device)).cpu().numpy()
    true = psi_true[mask]
    return float(np.linalg.norm(pred - true) / np.linalg.norm(true))
