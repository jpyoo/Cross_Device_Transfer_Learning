"""
Second-order fixed-boundary Grad-Shafranov solver for the appeal-round dataset
(NCOMMS-26-049166 appeal, item 1 and item 3). Supersedes gs_solver.py for NEW data
only; gs_solver.py is left untouched because the campaign results on
data/nonlinear_gs/ were produced with it.

What changed relative to gs_solver.py, and why
----------------------------------------------
1. Boundary treatment. gs_solver.py imposes psi=0 at the nearest exterior grid
   node (staircase), which is first order and makes "numerical convergence" of a
   reference solution impossible to demonstrate cleanly. Here the Miller boundary
   crossing of every grid line is computed in closed form (rows) or by a scalar
   Newton solve (columns), and the Shortley-Weller nonuniform 3-point stencil is
   used at every node next to the boundary. Global error is O(h^2) for sources that
   are smooth up to the edge; for edge exponent beta < 1 the source ~ dist^beta limits
   the solution's regularity and the observed order is ~min(2, 1 + beta).
2. Arbitrary tensor-product grids. R and Z are any strictly increasing vectors, so
   uniform, shifted and stretched (e.g. Chebyshev-like) grids are all solved
   directly -- no interpolation is needed to produce a non-nested reference.
3. Constrained sources. The source is parametrized by a prescribed total current
   Ip and a current BALANCE f_p = (current carried by the R p' term) / Ip. Given
   the current iterate, both constraints are linear in the two profile amplitudes
   (c_p, c_f), so they are re-imposed exactly at every Picard iteration (the same
   idea as FreeGS's Ip/beta_p constraints, Jeon 2015).
4. Physical diagnostics: magnetic axis by local quadratic fit, Shafranov shift,
   beta_p, li(1), li(3), pressure peaking, q(psi) by contour integration, q0 from
   the axis Hessian, and a closed-form vacuum-field choice F0 that hits a target q95.

Equation and sign convention (identical to gs_solver.py, kept for continuity)
-----------------------------------------------------------------------------
Nondimensional: lengths in units of R0 (geometric centre at R=1), mu0 = 1.

    Delta* psi = R^2 A_p(x) + A_F(x)      inside the plasma
    psi = g (default 0)                   on the boundary
    Delta* psi = psi_RR - psi_R / R + psi_ZZ

with A_p = -mu0 dp/dpsi and A_F = -F dF/dpsi. With a positive source psi < 0
inside (axis value psi_a < 0). The normalized flux is the EFIT convention
    x = 1 - psi / psi_a   in [0, 1]   (0 at the axis, 1 at the boundary)
and the profiles are the double-power form used by EFIT/CHEASE/FreeGS:
    A_p(x) = c_p * (1 - x^alpha_p)^beta_p,   A_F(x) = c_f * (1 - x^alpha_f)^beta_f.
beta = 0 gives a flat (psi-independent) source: the analytic Solov'ev family.

"Current" in code units is I = integral (source / R) dA, i.e. the magnitude of
the physical toroidal current (the physical J_phi = -source / (mu0 R) in this
sign convention). Ip is always normalized to 1 here; the field for any other
current is exactly Ip * psi (the equation is linear in psi at fixed x-profile,
see gs_solver.solve_with_target_current), and dimensional scales are applied as
metadata by the dataset generator:
    psi_phys [Wb/rad] = mu0 * R0[m] * Ip[A] * psi_hat
Pressure and F follow from the profiles with p = 0 at the edge:
    p(x)   = -c_p * psi_a * Q_p(x)
    F^2(x) = F0^2 - 2 c_f * psi_a * Q_f(x)
    Q(x)   = int_x^1 (1 - t^alpha)^beta dt  (closed form via the incomplete beta fn)

Arrays are indexed [i_R, j_Z] throughout.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import betainc, beta as beta_fn


# --------------------------------------------------------------------------- geometry

class MillerShape:
    """Miller boundary R = 1 + eps cos(tau + arcsin(delta) sin tau), Z = eps kappa sin tau.

    Every horizontal and every vertical line crosses this curve at most twice
    when |arcsin(delta)| < 1 (then tau + d sin tau is monotone), i.e. |delta| <
    sin(1) = 0.841, so the plasma is a union of row intervals [R_in(Z), R_out(Z)]
    and of column intervals [-Z_up(R), Z_up(R)]. Both are evaluated exactly.
    """

    DELTA_MAX = 0.84

    def __init__(self, epsilon, kappa, delta):
        if not abs(delta) < self.DELTA_MAX:
            raise ValueError(f"|delta|={abs(delta)} >= {self.DELTA_MAX}: Miller curve not monotone")
        self.epsilon, self.kappa, self.delta = float(epsilon), float(kappa), float(delta)
        self.d = np.arcsin(delta)
        self.zmax = epsilon * kappa

    def row_crossings(self, Z):
        """(R_in, R_out) where the line Z=const crosses the boundary (NaN if |Z| >= zmax)."""
        s = np.asarray(Z, float) / self.zmax
        ok = np.abs(s) < 1.0
        s = np.where(ok, s, 0.0)
        t1 = np.arcsin(s)
        R_out = 1.0 + self.epsilon * np.cos(t1 + self.d * s)
        R_in = 1.0 - self.epsilon * np.cos(t1 - self.d * s)
        return np.where(ok, R_in, np.nan), np.where(ok, R_out, np.nan)

    def column_halfheight(self, R):
        """Z_up(R) > 0 such that the line R=const crosses at Z = +-Z_up (NaN outside)."""
        c = (np.asarray(R, float) - 1.0) / self.epsilon
        ok = np.abs(c) < 1.0
        theta = np.arccos(np.where(ok, c, 0.0))       # in (0, pi)
        # solve tau + d sin tau = theta on [0, pi]: f is monotone (|d| < 1) but its slope
        # 1 + d cos tau can fall to ~3e-3 near |delta| = 0.84, where plain Newton from
        # tau = theta diverges silently. Newton safeguarded by a shrinking bracket.
        lo, hi = np.zeros_like(theta), np.full_like(theta, np.pi)
        tau = theta.copy()
        for _ in range(200):
            f = tau + self.d * np.sin(tau) - theta
            done = np.abs(f) < 1e-14
            if np.all(done):
                break
            lo = np.where(f < 0, tau, lo)
            hi = np.where(f > 0, tau, hi)
            step = tau - f / (1.0 + self.d * np.cos(tau))
            bad = ~((step > lo) & (step < hi))
            tau = np.where(done, tau, np.where(bad, 0.5 * (lo + hi), step))
        resid = np.abs(tau + self.d * np.sin(tau) - theta)
        if np.any(resid[ok] > 1e-10):
            raise RuntimeError(f"column crossing solve failed (max residual {resid[ok].max():.2e})")
        return np.where(ok, self.zmax * np.sin(tau), np.nan)

    def polygon(self, n=4096):
        tau = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
        return (1.0 + self.epsilon * np.cos(tau + self.d * np.sin(tau)),
                self.zmax * np.sin(tau))

    def perimeter(self, n=8192):
        R, Z = self.polygon(n)
        return float(np.sum(np.hypot(np.diff(np.append(R, R[0])), np.diff(np.append(Z, Z[0])))))

    def area(self, n=8192):
        R, Z = self.polygon(n)
        return float(0.5 * abs(np.dot(R, np.roll(Z, -1)) - np.dot(Z, np.roll(R, -1))))


def uniform_grid(shape, s, pad=1.35, shift=(0.0, 0.0)):
    """The project's standard s x s box: [1 -+ pad*eps] x [-+ pad*eps*kappa].
    `shift` = (fR, fZ) offsets the whole grid by that fraction of one spacing
    (the 'shifted grid' test: same spacing, nodes at different locations)."""
    rh, zh = pad * shape.epsilon, pad * shape.zmax
    R = np.linspace(1.0 - rh, 1.0 + rh, s)
    Z = np.linspace(-zh, zh, s)
    return R + shift[0] * (R[1] - R[0]), Z + shift[1] * (Z[1] - Z[0])


def stretched_grid(shape, s, pad=1.35, strength=0.5):
    """Nonuniform grid on the same box, nodes clustered towards the box edges:
    u -> u + strength * (sin(pi u / 2) - u) on u in [-1, 1] (strength=1 is the
    Chebyshev-Gauss-Lobatto-like map sin(pi u/2); 0 is uniform). Monotone for
    strength in [0, 1]. Symmetric, so an odd s keeps a node on Z=0."""
    u = np.linspace(-1.0, 1.0, s)
    m = u + strength * (np.sin(0.5 * np.pi * u) - u)
    return 1.0 + pad * shape.epsilon * m, pad * shape.zmax * m


# --------------------------------------------------------------------------- operator

class GSOperator:
    """Grid + interior mask + Shortley-Weller Delta* matrix + LU + quadrature
    weights for one (shape, grid) pair. Independent of the profile."""

    def __init__(self, shape, R, Z, boundary_tol=1e-9):
        self.shape = shape
        self.R, self.Z = np.asarray(R, float), np.asarray(Z, float)
        R, Z = self.R, self.Z
        nr, nz = len(R), len(Z)
        assert np.all(np.diff(R) > 0) and np.all(np.diff(Z) > 0)
        if not (R[0] < 1 - shape.epsilon and R[-1] > 1 + shape.epsilon
                and Z[0] < -shape.zmax and Z[-1] > shape.zmax):
            raise ValueError("grid box does not strictly contain the plasma boundary")
        RR, ZZ = np.meshgrid(R, Z, indexing="ij")
        self.RR, self.ZZ = RR, ZZ

        R_in, R_out = shape.row_crossings(Z)                # (nz,)
        Z_up = shape.column_halfheight(R)                   # (nr,)
        self.R_in, self.R_out, self.Z_up = R_in, R_out, Z_up
        hmin = min(np.min(np.diff(R)), np.min(np.diff(Z)))
        tol = boundary_tol * hmin
        with np.errstate(invalid="ignore"):
            mask = ((RR - R_in[None, :] > tol) & (R_out[None, :] - RR > tol)
                    & (Z_up[:, None] - np.abs(ZZ) > tol))
        mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = False
        self.mask = mask
        ii, jj = np.nonzero(mask)
        self.ii, self.jj = ii, jj
        n = len(ii)
        idx = -np.ones((nr, nz), dtype=np.int64)
        idx[ii, jj] = np.arange(n)
        self.idx = idx

        Ri, Zj = R[ii], Z[jj]
        # full spacings
        dRp, dRm = R[ii + 1] - Ri, Ri - R[ii - 1]
        dZp, dZm = Z[jj + 1] - Zj, Zj - Z[jj - 1]
        # neighbor interior flags
        e_in, w_in = mask[ii + 1, jj], mask[ii - 1, jj]
        n_in, s_in = mask[ii, jj + 1], mask[ii, jj - 1]
        # distance to boundary along each blocked direction (Shortley-Weller arms)
        floor = 1e-12 * hmin
        he = np.where(e_in, dRp, np.clip(R_out[jj] - Ri, floor, dRp))
        hw = np.where(w_in, dRm, np.clip(Ri - R_in[jj], floor, dRm))
        hn = np.where(n_in, dZp, np.clip(Z_up[ii] - Zj, floor, dZp))
        hs = np.where(s_in, dZm, np.clip(Z_up[ii] + Zj, floor, dZm))
        self.arms = (he, hw, hn, hs)

        # psi_RR: 2/(he+hw) [(pe-p0)/he - (p0-pw)/hw]
        # psi_R : [hw^2 (pe-p0) + he^2 (p0-pw)] / (he hw (he+hw))
        ce = 2.0 / (he * (he + hw)) - (hw / (he * (he + hw))) / Ri
        cw = 2.0 / (hw * (he + hw)) + (he / (hw * (he + hw))) / Ri
        cn = 2.0 / (hn * (hn + hs))
        cs = 2.0 / (hs * (hn + hs))
        c0 = -2.0 / (he * hw) - ((he - hw) / (he * hw)) / Ri - 2.0 / (hn * hs)
        self.coef = (c0, ce, cw, cn, cs)

        k = np.arange(n)
        rows, cols, vals = [k], [k], [c0]
        for flag, ni, nj, c in ((e_in, ii + 1, jj, ce), (w_in, ii - 1, jj, cw),
                                (n_in, ii, jj + 1, cn), (s_in, ii, jj - 1, cs)):
            rows.append(k[flag]); cols.append(idx[ni[flag], nj[flag]]); vals.append(c[flag])
        self.A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                               shape=(n, n))
        self.lu = spla.splu(self.A)
        self.flags = (e_in, w_in, n_in, s_in)
        self.R_int, self.Z_int = Ri, Zj
        self._build_quadrature()

    # boundary contribution of Dirichlet data g(R, Z) to the right-hand side
    def boundary_rhs(self, g):
        if g is None:
            return 0.0
        c0, ce, cw, cn, cs = self.coef
        he, hw, hn, hs = self.arms
        e_in, w_in, n_in, s_in = self.flags
        Ri, Zj = self.R_int, self.Z_int
        b = np.zeros_like(Ri)
        b -= np.where(e_in, 0.0, ce * g(Ri + he, Zj))
        b -= np.where(w_in, 0.0, cw * g(Ri - hw, Zj))
        b -= np.where(n_in, 0.0, cn * g(Ri, Zj + hn))
        b -= np.where(s_in, 0.0, cs * g(Ri, Zj - hs))
        return b

    def _build_quadrature(self):
        """Linear quadrature: integral f dA ~= w . f_interior + wb . f(boundary pts).
        Rows: trapezoid over [R_in, interior nodes..., R_out] (exact end points).
        Z: substitute Z = zmax sin(tau). At a smooth tip the row integral I(Z)
        behaves like sqrt(zmax - |Z|), which degrades a trapezoid rule in Z to
        O(h^1.5) on every interval near the tip (seen as poor convergence of
        flat-profile Solov'ev samples, whose current does not vanish at the edge).
        g(tau) = I(Z(tau)) zmax cos(tau) is smooth with g(+-pi/2) = 0, so a cubic
        spline through the rows' tau_j plus the two tips is integrated exactly.
        The spline is linear in the data, so its weights are precomputed here."""
        from scipy.interpolate import CubicSpline
        R, Z, mask = self.R, self.Z, self.mask
        zmax = self.shape.zmax
        rows = np.nonzero(np.abs(Z) < zmax)[0]
        tau = np.concatenate([[-0.5 * np.pi], np.arcsin(Z[rows] / zmax), [0.5 * np.pi]])
        basis = np.zeros((len(tau), len(rows)))
        basis[1:-1] = np.eye(len(rows))
        w_tau = CubicSpline(tau, basis, bc_type="not-a-knot").integrate(-0.5 * np.pi, 0.5 * np.pi)
        wz = w_tau * zmax * np.cos(tau[1:-1])
        w = np.zeros(mask.shape)
        bR, bZ, bw = [], [], []
        for wzj, j in zip(wz, rows):
            ri, ro = self.R_in[j], self.R_out[j]
            inside = np.nonzero(mask[:, j])[0]
            x = np.concatenate([[ri], R[inside], [ro]])
            wr = np.empty_like(x)
            wr[1:-1] = 0.5 * (x[2:] - x[:-2])
            wr[0] = 0.5 * (x[1] - x[0])
            wr[-1] = 0.5 * (x[-1] - x[-2])
            w[inside, j] = wzj * wr[1:-1]
            bR += [ri, ro]; bZ += [Z[j], Z[j]]; bw += [wzj * wr[0], wzj * wr[-1]]
        self.w_int = w[self.ii, self.jj]
        self.bR, self.bZ, self.bw = np.array(bR), np.array(bZ), np.array(bw)

    def integrate(self, f_int, f_bnd=0.0):
        """integral over the plasma of f dA; f_bnd = f on the boundary (scalar or
        array over self.bR/self.bZ)."""
        return float(self.w_int @ f_int + np.sum(self.bw * f_bnd))

    def ghost_filled(self, v_int):
        """Full-grid field with each exterior neighbour of a boundary-adjacent node set
        by linear extrapolation through the boundary crossing (where psi = 0):
        v_ghost = v0 (1 - h_full / arm), averaged over contributing directions.
        Used only for gradients near the boundary (q diagnostics); the zero fill of
        `full` would make |grad psi| wrong within ~1 cell of the edge."""
        out = self.full(v_int)
        acc = np.zeros_like(out)
        cnt = np.zeros_like(out)
        R, Z, ii, jj = self.R, self.Z, self.ii, self.jj
        he, hw, hn, hs = self.arms
        for flag, di, dj, arm in ((self.flags[0], 1, 0, he), (self.flags[1], -1, 0, hw),
                                  (self.flags[2], 0, 1, hn), (self.flags[3], 0, -1, hs)):
            b = ~flag
            gi, gj = ii[b] + di, jj[b] + dj
            hfull = np.abs(R[gi] - R[ii[b]]) if di else np.abs(Z[gj] - Z[jj[b]])
            np.add.at(acc, (gi, gj), v_int[b] * (1.0 - hfull / arm[b]))
            np.add.at(cnt, (gi, gj), 1.0)
        g = cnt > 0
        out[g] = acc[g] / cnt[g]
        return out

    def full(self, v_int, fill=0.0):
        out = np.full(self.mask.shape, fill, dtype=float)
        out[self.ii, self.jj] = v_int
        return out


# --------------------------------------------------------------------------- profiles

def shape_fn(x, alpha, beta):
    """(1 - x^alpha)^beta, x in [0,1] EFIT convention; beta=0 -> 1."""
    x = np.clip(x, 0.0, 1.0)
    if beta == 0:
        return np.ones_like(x)
    return (1.0 - x ** alpha) ** beta


def shape_integral(x, alpha, beta):
    """Q(x) = int_x^1 (1 - t^alpha)^beta dt, exact (t = u^(1/alpha) maps it onto
    the regularized incomplete beta function I_u(1/alpha, beta + 1))."""
    x = np.clip(x, 0.0, 1.0)
    a, b = 1.0 / alpha, beta + 1.0
    return (beta_fn(a, b) / alpha) * (1.0 - betainc(a, b, x ** alpha))


# --------------------------------------------------------------------------- axis

def find_axis(op, psi_int):
    """Magnetic axis = extremum of largest |psi|, refined by a least-squares
    quadratic on the 3x3 node patch; Hessian from a cubic on the 5x5 patch at the axis. Returns (psi_a, R_a, Z_a, psi_RR, psi_ZZ, psi_RZ)."""
    k = int(np.argmax(np.abs(psi_int)))
    i, j = op.ii[k], op.jj[k]
    full = op.full(psi_int)
    di, dj = np.meshgrid([-1, 0, 1], [-1, 0, 1], indexing="ij")
    I, J = i + di.ravel(), j + dj.ravel()
    if not np.all(op.mask[I, J]):
        return psi_int[k], op.R[i], op.Z[j], np.nan, np.nan, np.nan
    x = op.R[I] - op.R[i]
    y = op.Z[J] - op.Z[j]
    M = np.column_stack([np.ones(9), x, y, x * x, x * y, y * y])
    a = np.linalg.lstsq(M, full[I, J], rcond=None)[0]
    H = np.array([[2 * a[3], a[4]], [a[4], 2 * a[5]]])
    try:
        d = np.linalg.solve(H, -a[1:3])
    except np.linalg.LinAlgError:
        d = np.zeros(2)
    hx = max(op.R[i + 1] - op.R[i], op.R[i] - op.R[i - 1])
    hy = max(op.Z[j + 1] - op.Z[j], op.Z[j] - op.Z[j - 1])
    if abs(d[0]) > hx or abs(d[1]) > hy:      # stationary point left the patch: keep node
        d = np.zeros(2)
    val = a[0] + a[1] * d[0] + a[2] * d[1] + a[3] * d[0] ** 2 + a[4] * d[0] * d[1] + a[5] * d[1] ** 2
    # Hessian: the 3x3 quadratic gives it at the NODE (O(h) off the axis, and the error
    # does not shrink on nested grids). Fit a full cubic on the 5x5 patch and evaluate
    # its Hessian at the axis offset d instead (needed for q0).
    HRR, HZZ, HRZ = H[0, 0], H[1, 1], H[0, 1]
    di5, dj5 = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3), indexing="ij")
    I5, J5 = i + di5.ravel(), j + dj5.ravel()
    if (I5.min() >= 0 and J5.min() >= 0 and I5.max() < op.mask.shape[0] and J5.max() < op.mask.shape[1]
            and np.all(op.mask[I5, J5])):
        X, Y = op.R[I5] - op.R[i], op.Z[J5] - op.Z[j]
        M3 = np.column_stack([np.ones(25), X, Y, X * X, X * Y, Y * Y, X ** 3, X * X * Y, X * Y * Y, Y ** 3])
        b = np.linalg.lstsq(M3, full[I5, J5], rcond=None)[0]
        x0, y0 = d
        HRR = 2 * b[3] + 6 * b[6] * x0 + 2 * b[7] * y0
        HZZ = 2 * b[5] + 2 * b[8] * x0 + 6 * b[9] * y0
        HRZ = b[4] + 2 * b[7] * x0 + 2 * b[8] * y0
    return float(val), float(op.R[i] + d[0]), float(op.Z[j] + d[1]), HRR, HZZ, HRZ


# --------------------------------------------------------------------------- solve

def solve(op, prof, ip=1.0, f_p=None, c_p=None, c_f=None, g=None,
          omega=0.5, tol=1e-11, max_iter=500):
    """Picard iteration for Delta* psi = R^2 c_p s_p(x) + c_f s_f(x).

    prof = dict(alpha_p, beta_p, alpha_f, beta_f).
    Constrained mode (default): give ip and f_p; (c_p, c_f) are recomputed every
    iteration from the current x so that int R c_p s_p dA = f_p ip and
    int c_f s_f / R dA = (1 - f_p) ip hold exactly.
    Fixed mode: give c_p and c_f (used for verification with Dirichlet data g).
    """
    ap, bp, af, bf = prof["alpha_p"], prof["beta_p"], prof["alpha_f"], prof["beta_f"]
    Ri = op.R_int
    bRin = op.bR
    constrained = c_p is None
    rhs_b = op.boundary_rhs(g)

    def amplitudes(x):
        if not constrained:
            return c_p, c_f
        sp_, sf_ = shape_fn(x, ap, bp), shape_fn(x, af, bf)
        Ip_p = op.integrate(Ri * sp_, bRin * shape_fn(np.ones(1), ap, bp))
        Ip_f = op.integrate(sf_ / Ri, shape_fn(np.ones(1), af, bf) / bRin)
        return f_p * ip / Ip_p, (1.0 - f_p) * ip / Ip_f

    # warm start: flat profiles, same constraint (never psi=0: x is undefined there)
    x = np.zeros_like(Ri)
    if constrained:
        Mp, Mf = op.integrate(Ri, bRin), op.integrate(1.0 / Ri, 1.0 / bRin)
        cp0, cf0 = f_p * ip / Mp, (1.0 - f_p) * ip / Mf
    else:
        cp0, cf0 = c_p, c_f
    psi = op.lu.solve(cp0 * Ri ** 2 + cf0 + rhs_b)

    rel = np.inf
    it = 0
    for it in range(1, max_iter + 1):
        psi_a = find_axis(op, psi)[0]
        x = 1.0 - psi / psi_a
        cp, cf = amplitudes(x)
        src = cp * Ri ** 2 * shape_fn(x, ap, bp) + cf * shape_fn(x, af, bf)
        new = op.lu.solve(src + rhs_b)
        new = omega * new + (1.0 - omega) * psi
        rel = np.linalg.norm(new - psi) / max(np.linalg.norm(new), 1e-300)
        psi = new
        if rel < tol:
            break
    axis = find_axis(op, psi)
    psi_a = axis[0]
    x = 1.0 - psi / psi_a
    cp, cf = amplitudes(x)
    src = cp * Ri ** 2 * shape_fn(x, ap, bp) + cf * shape_fn(x, af, bf)
    res = op.A @ psi - (src + rhs_b)
    rel_res = np.linalg.norm(res) / max(np.linalg.norm(src), 1e-300)
    return dict(psi_int=psi, psi=op.full(psi), x=x, c_p=cp, c_f=cf, source=src,
                psi_a=psi_a, R_a=axis[1], Z_a=axis[2], psi_RR=axis[3], psi_ZZ=axis[4], psi_RZ=axis[5],
                iterations=it, converged=bool(rel < tol), rel_change=rel, rel_residual=rel_res)


# --------------------------------------------------------------------------- diagnostics

def q_geometric_factor(op, sol, x_levels):
    """G(x) = (1/2pi) contour-integral dl / (R |grad psi|) on the surface x, so that
    q(x) = F(x) G(x). Contours by marching squares (contourpy) on the solved grid,
    |grad psi| by second-order differences interpolated bilinearly. Surfaces are
    restricted to closed interior contours (x <= 0.95 recommended)."""
    import contourpy
    from scipy.interpolate import RegularGridInterpolator
    psi = sol["psi"]
    gR, gZ = np.gradient(op.ghost_filled(sol["psi_int"]), op.R, op.Z, edge_order=2)
    gmag = RegularGridInterpolator((op.R, op.Z), np.hypot(gR, gZ))
    # contourpy wants z[ny, nx]
    gen = contourpy.contour_generator(op.R, op.Z, psi.T, name="serial")
    G = np.full(len(x_levels), np.nan)
    for k, xl in enumerate(x_levels):
        level = sol["psi_a"] * (1.0 - xl)
        lines = gen.lines(level)
        closed = [l for l in lines if len(l) > 8 and np.allclose(l[0], l[-1])]
        if not closed:
            continue
        # the flux surface around the axis: closed contour with the largest extent
        l = max(closed, key=lambda c: np.ptp(c[:, 0]) + np.ptp(c[:, 1]))
        mid = 0.5 * (l[1:] + l[:-1])
        dl = np.hypot(*np.diff(l, axis=0).T)
        G[k] = np.sum(dl / (mid[:, 0] * gmag(mid))) / (2 * np.pi)
    return G


def diagnostics(op, sol, prof, q95_target=None, x_q=None):
    """Global equilibrium quantities in code units (mu0 = 1, R0 = 1, Ip = 1).

    beta_p = 2 <p>_V / Bpa^2,  li1 = <Bp^2>_V / Bpa^2,  li3 = 2 int Bp^2 dV / (Ip^2 R0),
    Bpa = Ip / L (L = boundary perimeter). int Bp^2 dV uses the exact identity
    int |grad psi|^2 / R^2 dV = -2 pi int psi Delta*psi / R dA (psi = 0 on the
    boundary), which avoids differentiating psi at the boundary.
    If q95_target is given, F0 is chosen in closed form so that q(x=0.95) hits
    it: q95 = sqrt(F0^2 + H95) G95, H = -2 c_f psi_a Q_f. Returns F0 = NaN when
    no real F0 exists (the target is below what the FF' profile alone gives).
    """
    ap, bp, af, bf = prof["alpha_p"], prof["beta_p"], prof["alpha_f"], prof["beta_f"]
    Ri, x, psi_a = op.R_int, sol["x"], sol["psi_a"]
    cp, cf = sol["c_p"], sol["c_f"]
    ip = op.integrate(sol["source"] / Ri, cp * op.bR * shape_fn(np.ones(1), ap, bp)
                      + cf * shape_fn(np.ones(1), af, bf) / op.bR)
    L = op.shape.perimeter()
    area = op.integrate(np.ones_like(Ri), 1.0)
    vol = 2 * np.pi * op.integrate(Ri, op.bR)
    p = -cp * psi_a * shape_integral(x, ap, bp)
    p_axis = float(-cp * psi_a * shape_integral(np.zeros(1), ap, bp)[0])
    p_vol = 2 * np.pi * op.integrate(Ri * p, 0.0) / vol
    Wp = -2 * np.pi * op.integrate(sol["psi_int"] * sol["source"] / Ri, 0.0)   # int Bp^2 dV
    Bpa = ip / L
    out = dict(ip_check=ip, perimeter=L, area=area, volume=vol,
               beta_p=2 * p_vol / Bpa ** 2, li1=(Wp / vol) / Bpa ** 2, li3=2 * Wp / ip ** 2,
               p_axis=p_axis, p_peaking=p_axis / p_vol if p_vol > 0 else np.nan,
               R_axis=sol["R_a"], Z_axis=sol["Z_a"], shafranov_shift=sol["R_a"] - 1.0,
               min_source=float(sol["source"].min()))
    if x_q is None:
        x_q = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    G = q_geometric_factor(op, sol, x_q)
    H = -2 * cf * psi_a * shape_integral(x_q, af, bf)
    H0 = float(-2 * cf * psi_a * shape_integral(np.zeros(1), af, bf)[0])
    k95 = int(np.argmin(np.abs(x_q - 0.95)))
    F0 = np.nan
    if q95_target is not None and np.isfinite(G[k95]):
        F0sq = (q95_target / G[k95]) ** 2 - H[k95]
        F0 = float(np.sqrt(F0sq)) if F0sq > 0 else np.nan
    q = np.sqrt(np.maximum(F0 ** 2 + H, 0.0)) * G
    curv = sol["psi_RR"] * sol["psi_ZZ"] - sol["psi_RZ"] ** 2
    F_axis_sq = F0 ** 2 + H0
    q0 = (np.sqrt(F_axis_sq) / (sol["R_a"] * np.sqrt(curv))
          if (curv > 0 and F_axis_sq > 0) else np.nan)
    # F^2 must stay positive everywhere: its minimum over x in [0,1] is at an end
    H1 = 0.0
    out.update(F0=F0, q0=float(q0), q95=float(q[k95]), x_q=x_q, q_profile=q, G_profile=G,
               F2_min=float(min(F0 ** 2 + H0, F0 ** 2 + H1)) if np.isfinite(F0) else np.nan)
    return out
