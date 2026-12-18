"""
Pilot for the reviewer-response item "restricted Solov'ev physics": can the new
`gs_solver.solve_fixed_boundary_gs` (i) reproduce the existing exact analytic
Solov'ev solution as a special case, and (ii) converge to a genuinely
nonlinear equilibrium when p'(psi) and FF'(psi) vary independently and
nonlinearly?

Must run under an interpreter with jax (Device's coefficient fit uses
autodiff), e.g.:
    python Solovev/pilot_nonlinear_gs.py

Writes:
    results/figures/pilot_gs_validation.png   -- numeric vs. analytic contours + error map
    results/figures/pilot_gs_nonlinear.png    -- linear reference vs. a nonlinear pilot case
    Solovev/pilot_nonlinear_dataset.npz       -- small swept-parameter pilot dataset
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from gs_solver import solve_fixed_boundary_gs, build_grid, interior_mask  # noqa: E402
from utils import Device  # noqa: E402  (needs jax)

os.makedirs("results/figures", exist_ok=True)

# DIII-D_0 shape, taken directly from the existing dataset filename
# (Solovev/solovev_data_DIII_D_0a0.370...k1.55051_d0.427296_R1.0_s64.mat) so the
# validation case is directly comparable to what's already in the manuscript.
EPS, KAPPA, DELTA, S = 0.3701607453924407, 1.55051, 0.427296, 64

# --------------------------------------------------------------------------
# 1. Validation: gamma_p = gamma_f = 0 must recover the analytic Solov'ev field.
# --------------------------------------------------------------------------
A_TEST = 0.5
print(f"[1/2] Validating against analytic Solov'ev solution (A={A_TEST}, "
      f"eps={EPS:.4f}, kappa={KAPPA:.4f}, delta={DELTA:.4f}, s={S})")

dev = Device(pressure=A_TEST, epsilon=EPS, kappa=KAPPA, delta=DELTA, device_name="DIIID0_pilot")

result_lin = solve_fixed_boundary_gs(
    EPS, KAPPA, DELTA, S, amp_p=A_TEST, amp_f=1.0 - A_TEST, gamma_p=0.0, gamma_f=0.0,
)
R, Z, mask, psi_num = result_lin["R"], result_lin["Z"], result_lin["mask"], result_lin["psi"]

psi_analytic = np.zeros_like(psi_num)
for i, r in enumerate(R):
    for j, z in enumerate(Z):
        if mask[i, j]:
            psi_analytic[i, j] = float(dev.calculate_analytical_psi(r, z))

diff = psi_num - psi_analytic
rel_l2 = np.linalg.norm(diff[mask]) / np.linalg.norm(psi_analytic[mask])
print(f"  Picard iterations: {result_lin['iterations']} (converged={result_lin['converged']}, "
      f"expected 1 since the source is psi-independent at gamma=0)")
print(f"  relative L2 error vs. analytic solution over the interior mask: {rel_l2:.4e}")
print("  (nonzero is expected: the immersed-boundary grid enforces psi=0 on the exact Miller "
      "curve at all angles, while the analytic Cerfon construction only matches that curve at "
      "3 points + curvature conditions -- the two boundaries are close but not identical, on "
      "top of ordinary O(grid-spacing^2) discretization error.)")

fig, axes = plt.subplots(1, 3, figsize=(15, 6))
for ax, data, title in zip(
    axes, [psi_analytic, psi_num, diff], ["analytic (Device)", "numerical (gs_solver)", "difference"]
):
    # data is indexed [R, Z]; contourf(x, y, C) wants C shaped (len(y), len(x))
    im = ax.contourf(R, Z, data.T, levels=30, cmap="viridis")
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(title)
    ax.set_xlabel("R"); ax.set_ylabel("Z")
    ax.set_aspect("equal")
plt.suptitle(f"gs_solver validation vs. analytic Solov'ev (A={A_TEST}), rel. L2 = {rel_l2:.3e}")
plt.tight_layout()
plt.savefig("results/figures/pilot_gs_validation.png", dpi=150)
plt.close()
print("  wrote results/figures/pilot_gs_validation.png")

# --------------------------------------------------------------------------
# 2. Nonlinear pilots: independently vary gamma_p, gamma_f (profile shape) at
#    fixed amplitudes, and check Picard convergence.
# --------------------------------------------------------------------------
print("\n[2/2] Nonlinear pilots (amp_p=amp_f=0.5, independent gamma_p / gamma_f):")
AMP_P, AMP_F = 0.5, 0.5
pilot_configs = [
    dict(gamma_p=0.0, gamma_f=0.0),   # == linear reference, sanity re-check
    dict(gamma_p=1.0, gamma_f=0.0),
    dict(gamma_p=0.0, gamma_f=1.0),
    dict(gamma_p=1.0, gamma_f=1.0),
    dict(gamma_p=2.0, gamma_f=1.0),
    dict(gamma_p=1.0, gamma_f=2.0),
    dict(gamma_p=4.0, gamma_f=4.0),
]

records = []
for cfg in pilot_configs:
    res = solve_fixed_boundary_gs(
        EPS, KAPPA, DELTA, S, amp_p=AMP_P, amp_f=AMP_F,
        gamma_p=cfg["gamma_p"], gamma_f=cfg["gamma_f"],
    )
    print(f"  gamma_p={cfg['gamma_p']:.1f} gamma_f={cfg['gamma_f']:.1f} -> "
          f"{'converged' if res['converged'] else 'DID NOT CONVERGE'} in {res['iterations']} iters, "
          f"final_rel_change={res['final_rel_change']:.2e}, rel_residual={res['rel_residual']:.2e}")
    records.append(dict(
        epsilon=EPS, kappa=KAPPA, delta=DELTA, amp_p=AMP_P, amp_f=AMP_F,
        gamma_p=cfg["gamma_p"], gamma_f=cfg["gamma_f"],
        psi=res["psi"], mask=res["mask"], R=res["R"], Z=res["Z"],
        converged=res["converged"], iterations=res["iterations"],
        rel_residual=res["rel_residual"],
    ))

np.savez("Solovev/pilot_nonlinear_dataset.npz", records=np.array(records, dtype=object))
print("  wrote Solovev/pilot_nonlinear_dataset.npz")

fig, axes = plt.subplots(1, len(pilot_configs), figsize=(3.2 * len(pilot_configs), 4))
for ax, rec in zip(axes, records):
    im = ax.contourf(rec["R"], rec["Z"], rec["psi"].T, levels=30, cmap="viridis")
    ax.set_title(f"$\\gamma_p$={rec['gamma_p']:.0f}, $\\gamma_f$={rec['gamma_f']:.0f}", fontsize=10)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
plt.suptitle("Fixed-boundary GS equilibria, independent nonlinear p'/FF' shape exponents "
             f"(DIII-D_0 shape, amp_p={AMP_P}, amp_f={AMP_F})")
plt.tight_layout()
plt.savefig("results/figures/pilot_gs_nonlinear.png", dpi=150)
plt.close()
print("  wrote results/figures/pilot_gs_nonlinear.png")
