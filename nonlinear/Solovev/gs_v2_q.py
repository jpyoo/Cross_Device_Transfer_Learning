"""
Safety factor q on interior closed flux surfaces of a (predicted or true) gs_v2 psi field.

    q(x) = F(x) * G(x),          x = 1 - psi/psi_a  (0 at the axis, 1 at the boundary)
    G(x) = (1/2pi) * closed-contour-integral dl / (R |grad psi|)      on the surface psi = psi_a (1 - x)
    F(x)^2 = F0^2 + H(x),        H(x) = -2 c_f psi_a Q_f(x),   Q_f(x) = int_x^1 (1 - t^alpha_f)^beta_f dt

This is the same factorisation as gs_solver_v2.diagnostics / q_geometric_factor, which produced the
stored `q_profile` (x_q = 0.1 ... 0.9, 0.95); here it is applied to a GIVEN psi field instead of the
solver's.  Units are the dataset's code units (R0 = 1, mu0 = 1, Ip = 1); c_f and F0 are the sample's
stored `params/c_f`, `params/F0`, so psi and F are dimensionally consistent: psi enters F^2 only
through c_f * psi_a, and G scales as 1/psi, so q is invariant under a joint rescaling and a prediction
with the wrong amplitude gets the wrong q (as it should).  psi_a is the axis value OF THE FIELD BEING
EVALUATED (refined by a local quadratic fit), never the stored one.

Only surfaces x <= 0.9 are meaningful on a 33 x 33 grid: x = 0.95 is within ~1 cell of the boundary
and is excluded by default (as in the task statement).  A surface whose contour is not a closed
loop (a failed prediction) gives NaN; nothing is imputed.

VALIDATED 2026-10-09 (Kazuma; scripts/validate_gs_v2_q.py, true gs_v2 fields vs the stored solver
`q_profile`, x = 0.1..0.9; 200 id_test + 100 of each <target>_test):
  - 129x129: median relative error 0.00% on every set, p95 <= 0.02%: reproduces the solver.
  - 33x33 (the training grid): median 0.2-1.1% for x <= 0.7, 1.4-1.9% at x = 0.8, 4-9% at x = 0.9
    (p95 up to 24%). q at x = 0.9 on 33x33 is NOT reliable; compare a prediction's q with the q of the
    TRUE field on the same grid (this cancels the discretization error), and treat x <= 0.8 as usable.
Ported unchanged (apart from this note) from wip/driver-extensions-unfinished (5b334ec).
"""
import numpy as np

X_Q_DEFAULT = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])


def _shape_integral(x, alpha, beta):
    # Q(x) = int_x^1 (1 - t^alpha)^beta dt, closed form through the regularized incomplete beta
    # function (identical to gs_solver_v2.shape_integral; duplicated to keep this module standalone).
    from scipy.special import betainc, beta as beta_fn
    x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)     # numpy post-processing, nothing differentiable
    a, b = 1.0 / alpha, beta + 1.0
    return (beta_fn(a, b) / alpha) * (1.0 - betainc(a, b, x ** alpha))


def refined_axis_value(psi, mask):
    """psi at the magnetic axis: the node of largest |psi| inside the mask, refined by a
    least-squares quadratic on its 3x3 patch (same idea as gs_solver_v2.find_axis).  On a 33 x 33
    grid the raw node value underestimates |psi_a| by O(1e-2); that would shift every x level."""
    v = np.where(mask, psi, 0.0)
    i, j = np.unravel_index(np.argmax(np.abs(v)), v.shape)
    if i < 1 or j < 1 or i > psi.shape[0] - 2 or j > psi.shape[1] - 2:
        return float(psi[i, j]), (i, j)
    d = np.array([-1.0, 0.0, 1.0])
    di, dj = np.meshgrid(d, d, indexing="ij")
    patch = psi[i - 1:i + 2, j - 1:j + 2].ravel()
    A = np.stack([np.ones(9), di.ravel(), dj.ravel(), di.ravel() ** 2, dj.ravel() ** 2, (di * dj).ravel()], 1)
    c = np.linalg.lstsq(A, patch, rcond=None)[0]
    H = np.array([[2 * c[3], c[5]], [c[5], 2 * c[4]]])
    try:
        d0 = -np.linalg.solve(H, c[1:3])
    except np.linalg.LinAlgError:
        return float(psi[i, j]), (i, j)
    if np.max(np.abs(d0)) > 1.0:        # stationary point outside the patch: refinement not trustworthy
        return float(psi[i, j]), (i, j)
    return float(c[0] + c[1:3] @ d0 + 0.5 * d0 @ H @ d0), (i, j)


def q_profile_field(psi, R, Z, mask, c_f, alpha_f, beta_f, F0, x_q=X_Q_DEFAULT):
    """q at the surfaces x_q of ONE field.  psi, mask indexed [i_R, j_Z]; R, Z 1-D increasing.
    Returns float64 array (len(x_q),), NaN where the surface is not a closed contour."""
    import contourpy
    from scipy.interpolate import RegularGridInterpolator
    x_q = np.asarray(x_q, dtype=float)
    out = np.full(len(x_q), np.nan)
    psi = np.asarray(psi, dtype=np.float64)
    if not np.all(np.isfinite(psi)) or not mask.any():
        return out
    psi_a, _ = refined_axis_value(psi, mask)
    if not psi_a < 0:                    # the dataset convention is psi_a < 0; anything else is not an equilibrium
        return out
    gR, gZ = np.gradient(psi, R, Z, edge_order=2)
    gmag = RegularGridInterpolator((R, Z), np.hypot(gR, gZ))
    gen = contourpy.contour_generator(R, Z, psi.T, name="serial")      # contourpy wants z[ny, nx]
    H = -2.0 * c_f * psi_a * _shape_integral(x_q, alpha_f, beta_f)
    F = np.sqrt(np.maximum(F0 ** 2 + H, 0.0))
    for k, xl in enumerate(x_q):
        lines = gen.lines(psi_a * (1.0 - xl))
        closed = [l for l in lines if len(l) > 8 and np.allclose(l[0], l[-1])]
        if not closed:
            continue
        l = max(closed, key=lambda c: np.ptp(c[:, 0]) + np.ptp(c[:, 1]))   # the surface around the axis
        mid = 0.5 * (l[1:] + l[:-1])
        dl = np.hypot(*np.diff(l, axis=0).T)
        G = np.sum(dl / (mid[:, 0] * gmag(mid))) / (2 * np.pi)
        out[k] = F[k] * G
    return out
