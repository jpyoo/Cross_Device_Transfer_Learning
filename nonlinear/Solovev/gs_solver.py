"""
Numerical fixed-boundary Grad-Shafranov (GS) solver for equilibria with
independently varying, possibly nonlinear p'(psi) and FF'(psi).

Pure numpy/scipy (no jax) so it runs in the base env, unlike Solovev/utils.py's
`Device`, whose exact-coefficient fit needs jax for autodiff.

Convention (matches Solovev/utils.py's Device / the Cerfon-Freidberg Solov'ev
ansatz, verified in pilot_nonlinear_gs.py against Device's exact solution):
    Delta*psi = R^2 * A_p(psi_N) + A_F(psi_N)          on the plasma interior
    psi = 0                                             on/outside the boundary
where Delta*psi = psi_RR - psi_R/R + psi_ZZ, and psi_N = psi / psi_axis in
[0, 1] (0 at the boundary, 1 at the magnetic axis; psi < 0 inside by this
sign convention, same as the existing analytic contour plots).

A_p(psi_N) = amp_p * shape(psi_N; alpha_p, beta_p)
A_F(psi_N) = amp_f * shape(psi_N; alpha_f, beta_f)

using the standard EFIT/CHEASE-style double-power profile shape,
    shape(psi_N; alpha, beta) = (1 - (1 - psi_N)**alpha) ** beta,
adapted to this module's psi_N convention (1 at the axis, 0 at the boundary --
the reverse of EFIT's own psi_N, which is 0 at the axis and 1 at the edge; the
(1 - psi_N) inside the shape function is exactly that convention flip). This
shape is 1 at the axis and 0 at the boundary for any alpha, beta > 0: alpha
controls how flat the profile stays across the core, beta controls how
sharply it falls off approaching the edge.

beta_p = beta_f = 0 reduces this exactly to the one-parameter Solov'ev family
(A_p = amp_p = A, A_F = amp_f = 1 - A, both psi-independent, shape(...)=1
identically), since a psi-independent source makes the whole PDE linear and
non-iterative (see `profile_shape`). Any beta > 0 makes p'(psi) and/or FF'(psi)
genuinely nonlinear, peaked at the axis and vanishing at the edge, and the two
profiles vary independently of one another. This double-power form was chosen
over a bare power law (psi_N**gamma, the form used in the first pilot) because
the bare power law's only knob is how peaked the profile is; at large gamma the
plasma visibly detached from the prescribed boundary (see
docs/notes/2026-09-07-reviewer-response-plan.md). The two-parameter form keeps
the edge behavior (p', FF' -> 0 at the boundary, as in a real tokamak profile)
decoupled from the core peakedness.

Boundary shape: the same Miller-style (epsilon, kappa, delta) parametrization
already used for the analytic devices in utils.py's Device class.

Known limitation (by design, for a pilot): the boundary is enforced by a
staircase immersed-boundary mask (psi=0 at the nearest exterior grid nodes),
not a boundary-fitted mesh, so near-boundary accuracy is first-order in grid
spacing. That is a separate, already-planned axis of investigation
(discretization independence) and should not be conflated with whether the
nonlinear solve itself converges.

Current-density normalization: solve_fixed_boundary_gs by itself leaves the
total plasma current Ip = integral(J_phi) wherever amp_p/amp_f happen to put
it -- unlike a real reconstruction code (EFIT et al.), which rescales its
p'/FF' coefficients so Ip matches a measured/prescribed value, because Ip is
set by the device's own transformer and precisely measured, not free. Use
solve_with_target_current to add that constraint: it solves once, then
rescales the whole solution exactly (see that function's docstring for why
this is exact, not approximate) to hit a chosen Ip.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from matplotlib.path import Path


def miller_boundary(epsilon, kappa, delta, n=400):
    """Closed (R, Z) boundary polygon from the Miller-style parametrization
    used throughout this project (see Device.get_parametric_boundary_RZ_values)."""
    tau = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    R = 1.0 + epsilon * np.cos(tau + np.arcsin(delta) * np.sin(tau))
    Z = epsilon * kappa * np.sin(tau)
    return R, Z


def build_grid(epsilon, kappa, s, pad=1.35):
    """Rectangular (R, Z) grid enclosing the boundary with `pad` margin."""
    r_half = pad * epsilon
    z_half = pad * epsilon * kappa
    R = np.linspace(1.0 - r_half, 1.0 + r_half, s)
    Z = np.linspace(-z_half, z_half, s)
    return R, Z


def interior_mask(R, Z, epsilon, kappa, delta):
    """Boolean (len(R), len(Z)) mask of grid nodes inside the plasma boundary."""
    Rb, Zb = miller_boundary(epsilon, kappa, delta)
    poly = Path(np.column_stack([Rb, Zb]))
    RR, ZZ = np.meshgrid(R, Z, indexing="ij")
    pts = np.column_stack([RR.ravel(), ZZ.ravel()])
    inside = poly.contains_points(pts).reshape(RR.shape)
    return inside, RR, ZZ


def build_laplacian_star(R, Z, mask):
    """Sparse discretization of Delta* on interior nodes, with a Dirichlet
    psi=0 immersed boundary (any neighbor outside `mask` contributes 0)."""
    s_r, s_z = len(R), len(Z)
    dR = R[1] - R[0]
    dZ = Z[1] - Z[0]

    idx = -np.ones((s_r, s_z), dtype=int)
    interior_ij = np.argwhere(mask)
    n = len(interior_ij)
    idx[mask] = np.arange(n)

    rows, cols, vals = [], [], []
    for k, (i, j) in enumerate(interior_ij):
        Ri = R[i]
        c_center = -2.0 / dR**2 - 2.0 / dZ**2
        c_rp = 1.0 / dR**2 - 1.0 / (2.0 * Ri * dR)
        c_rm = 1.0 / dR**2 + 1.0 / (2.0 * Ri * dR)
        c_zp = 1.0 / dZ**2
        c_zm = 1.0 / dZ**2

        rows.append(k); cols.append(k); vals.append(c_center)
        for di, dj, c in ((1, 0, c_rp), (-1, 0, c_rm), (0, 1, c_zp), (0, -1, c_zm)):
            ni, nj = i + di, j + dj
            if 0 <= ni < s_r and 0 <= nj < s_z and mask[ni, nj]:
                rows.append(k); cols.append(idx[ni, nj]); vals.append(c)
            # else: neighbor is the psi=0 immersed boundary -- contributes 0.

    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    return A, idx, interior_ij


def profile_shape(psi_n, alpha, beta):
    """EFIT/CHEASE-style double-power profile shape, in this module's psi_N
    convention (1 at axis, 0 at boundary). beta=0 gives the psi-independent
    (exact Solov'ev) special case regardless of alpha."""
    if beta == 0:
        return np.ones_like(psi_n)
    return (1.0 - (1.0 - psi_n) ** alpha) ** beta


def _axis_value(psi_int):
    """The magnetic-axis psi value: the interior extremum of largest magnitude,
    whichever sign it has. Do not assume psi < 0 inside -- with amp_p, amp_f
    sampled independently and allowed to be negative, the natural solution can
    flip sign; forcing a fixed sign (as an earlier version of this function
    did) corrupts psi_N for any sample whose true solution is psi > 0 inside,
    which silently reproduces the same psi==0 trivial-fixed-point trap that
    the linear warm start was meant to avoid."""
    idx = np.argmax(np.abs(psi_int))
    axis = psi_int[idx]
    return axis if abs(axis) > 1e-12 else -1e-12


def _source_term(psi_n, R_int, amp_p, amp_f, alpha_p, beta_p, alpha_f, beta_f):
    A_p = amp_p * profile_shape(psi_n, alpha_p, beta_p)
    A_f = amp_f * profile_shape(psi_n, alpha_f, beta_f)
    return A_p * R_int**2 + A_f


def total_current(R_int, psi_n, amp_p, amp_f, alpha_p, beta_p, alpha_f, beta_f, dR, dZ):
    """Ip = integral of J_phi over the plasma cross-section (this project's
    nondimensional units, mu0=1), J_phi = R*p'(psi) + FF'(psi)/R -- the same
    relation used throughout (see the gs-manuscript skill / 'Shaping the
    Plasma Current' note). This is the quantity a real reconstruction code
    (EFIT et al.) constrains to a measured value; solve_fixed_boundary_gs does
    not do that itself -- see normalize_to_target_current below."""
    A_p = amp_p * profile_shape(psi_n, alpha_p, beta_p)
    A_f = amp_f * profile_shape(psi_n, alpha_f, beta_f)
    J_phi = R_int * A_p + A_f / R_int
    return np.sum(J_phi) * dR * dZ


def geometric_current_moments(epsilon, kappa, delta, s, pad=1.35):
    """M1 = integral of R, M2 = integral of 1/R, over the plasma interior mask.
    Depends only on device shape, not on any profile -- for the beta=0 (exact
    Solov'ev) family, Ip(A) = A*M1 + (1-A)*M2 exactly, no solve needed, since
    J_phi = R*A + (1-A)/R identically there. Used to calibrate a physically
    consistent target-current range for the nonlinear samples from the same
    A-range the linear reference family already uses."""
    R, Z = build_grid(epsilon, kappa, s, pad=pad)
    mask, RR, ZZ = interior_mask(R, Z, epsilon, kappa, delta)
    dR, dZ = R[1] - R[0], Z[1] - Z[0]
    R_int = RR[mask]
    M1 = np.sum(R_int) * dR * dZ
    M2 = np.sum(1.0 / R_int) * dR * dZ
    return M1, M2


def solve_with_target_current(
    epsilon, kappa, delta, s,
    amp_p_dir, amp_f_dir, alpha_p, beta_p, alpha_f, beta_f, ip_target,
    min_ip_ref_frac=0.05, **solve_kwargs,
):
    """Solve at the given (amp_p_dir, amp_f_dir) direction and shape, then
    rescale the WHOLE solution (exactly, no re-solve) so its total current
    matches ip_target -- the EFIT-style current-normalization step forward GS
    solvers apply, which the raw sampler in generate_nonlinear_dataset.py did
    not do until this function existed.

    Exact because Delta*psi is linear and psi_N = psi/psi_axis is invariant
    under uniformly rescaling (amp_p, amp_f) by any nonzero constant c: the
    rescaled field c*psi solves the equation at (c*amp_p, c*amp_f) exactly
    (verified to float64 precision, both signs of c -- see the commit that
    added this). So Ip scales by exactly c too, and c = ip_target / ip_ref
    hits the target current with no additional Picard iteration and no new
    non-convergence risk.

    Returns None if |ip_ref| is too small relative to ip_target (the sampled
    direction is too close to a current-cancelling mix to rescale sanely;
    caller should redraw the direction and retry) or if the base solve did
    not converge well; otherwise the same dict solve_fixed_boundary_gs
    returns, with 'psi', 'psi_axis', 'amp_p', 'amp_f' rescaled and 'ip'
    (the achieved current, should equal ip_target to float precision) added.
    """
    res = solve_fixed_boundary_gs(epsilon, kappa, delta, s, amp_p_dir, amp_f_dir,
                                   alpha_p, beta_p, alpha_f, beta_f, **solve_kwargs)
    if not res["converged"] or not np.isfinite(res["rel_residual"]):
        return None

    R, Z, mask = res["R"], res["Z"], res["mask"]
    dR, dZ = R[1] - R[0], Z[1] - Z[0]
    RR, ZZ = np.meshgrid(R, Z, indexing="ij")
    R_int = RR[mask]
    psi_int = res["psi"][mask]
    psi_n = np.clip(psi_int / res["psi_axis"], 0.0, 1.0)
    ip_ref = total_current(R_int, psi_n, amp_p_dir, amp_f_dir, alpha_p, beta_p, alpha_f, beta_f, dR, dZ)

    if abs(ip_target) < 1e-300:
        return None  # a target of exactly zero current isn't a sensible ask here
    if abs(ip_ref) < min_ip_ref_frac * abs(ip_target):
        return None  # direction too close to current-cancelling; caller should redraw

    c = ip_target / ip_ref
    res["psi"] = c * res["psi"]
    res["psi_axis"] = c * res["psi_axis"]
    res["amp_p"] = c * amp_p_dir
    res["amp_f"] = c * amp_f_dir
    res["ip"] = ip_target
    return res


class DeviceOperator:
    """Everything about a (device shape, grid) pair that does not depend on
    the profile: grid, interior mask, sparse Delta* operator and its LU
    factorization. Build once per device and pass to solve_fixed_boundary_gs
    via `op=` -- at s=128 the factorization is the dominant cost and is
    identical for every one of the ~1,400 samples generated per device."""

    def __init__(self, epsilon, kappa, delta, s, pad=1.35):
        self.epsilon, self.kappa, self.delta, self.s, self.pad = epsilon, kappa, delta, s, pad
        self.R, self.Z = build_grid(epsilon, kappa, s, pad=pad)
        self.mask, self.RR, self.ZZ = interior_mask(self.R, self.Z, epsilon, kappa, delta)
        self.A_lap, self.idx, self.interior_ij = build_laplacian_star(self.R, self.Z, self.mask)
        self.lu = spla.splu(self.A_lap.tocsc())
        self.R_int = self.RR[self.mask]
        self.dR = self.R[1] - self.R[0]
        self.dZ = self.Z[1] - self.Z[0]


def solve_fixed_boundary_gs(
    epsilon, kappa, delta, s,
    amp_p, amp_f, alpha_p=1.0, beta_p=0.0, alpha_f=1.0, beta_f=0.0,
    max_iter=200, tol=1e-8, omega=0.6, pad=1.35, op=None,
):
    """Picard-iterate the fixed-boundary GS equation to convergence.

    Returns a dict with the grid, mask, converged psi (full (s,s) array, 0
    outside the plasma), iteration count, and the final relative residual of
    Delta*psi - source, so a caller can judge convergence quality directly
    rather than trusting the iteration count alone.

    Pass a prebuilt DeviceOperator as `op` to skip rebuilding the grid and
    refactorizing Delta* on every call (it must match epsilon/kappa/delta/s/pad).
    """
    if op is None:
        op = DeviceOperator(epsilon, kappa, delta, s, pad=pad)
    else:
        assert (op.epsilon, op.kappa, op.delta, op.s, op.pad) == (epsilon, kappa, delta, s, pad), \
            "DeviceOperator does not match the requested device/grid"
    R, Z, mask, RR, ZZ = op.R, op.Z, op.mask, op.RR, op.ZZ
    A_lap, lu = op.A_lap, op.lu

    R_int = op.R_int
    # Warm-start from the linear (beta=0) solve, not psi=0: at psi=0 every psi_N is
    # exactly 0, so any profile with beta>0 gives shape=0 and the trivial psi=0
    # state is a spurious fixed point the iteration can never leave.
    psi_int = lu.solve(amp_p * R_int**2 + amp_f)

    converged_at = None
    rel_change = np.nan
    for it in range(1, max_iter + 1):
        psi_axis = _axis_value(psi_int)
        psi_n = np.clip(psi_int / psi_axis, 0.0, 1.0)
        source = _source_term(psi_n, R_int, amp_p, amp_f, alpha_p, beta_p, alpha_f, beta_f)

        psi_trial = lu.solve(source)
        psi_new = omega * psi_trial + (1.0 - omega) * psi_int

        denom = np.linalg.norm(psi_new)
        rel_change = np.linalg.norm(psi_new - psi_int) / denom if denom > 0 else np.inf
        psi_int = psi_new

        if rel_change < tol:
            converged_at = it
            break

    # final residual of the discretized equation at the converged (or last) iterate
    psi_axis = _axis_value(psi_int)
    psi_n = np.clip(psi_int / psi_axis, 0.0, 1.0)
    source = _source_term(psi_n, R_int, amp_p, amp_f, alpha_p, beta_p, alpha_f, beta_f)
    residual = A_lap @ psi_int - source
    rel_residual = np.linalg.norm(residual) / max(np.linalg.norm(source), 1e-300)

    psi_full = np.zeros_like(RR)
    psi_full[mask] = psi_int

    return {
        "R": R, "Z": Z, "mask": mask, "psi": psi_full,
        "iterations": converged_at if converged_at is not None else max_iter,
        "converged": converged_at is not None,
        "final_rel_change": rel_change,
        "rel_residual": rel_residual,
        "psi_axis": psi_axis,
    }
