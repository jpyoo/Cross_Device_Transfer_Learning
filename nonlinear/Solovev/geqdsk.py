"""
G-EQDSK reader and conversion to the gs_v2 code units (R0 = 1, mu0 = 1, Ip = 1).

Format: https://freeqdsk.readthedocs.io/en/stable/geqdsk.html (fixed 16-character
Fortran fields, 5 per line; psirz is written row-major over Z then R, so the array
read in file order has shape (nh, nw) = [j_Z, i_R]).

Code-unit mapping (see data/gs_v2/README.md, "Physics"):
    Rhat = R / R0_geo,  Zhat = (Z - Z0_geo) / R0_geo        (R0_geo, Z0_geo: boundary box centre)
    psihat = s (psi - psi_bry) / (mu0 R0_geo |Ip|),  s = +-1 so that psihat < 0 inside
    x = psi_N = (psi - psi_axis) / (psi_bry - psi_axis)        (0 at the axis, 1 at the edge)
    Delta*hat psihat = Rhat^2 A_p(x) + A_F(x),
    A_p = -s R0_geo^3 p'(x) / |Ip|,   A_F = -s R0_geo FF'(x) / (mu0 |Ip|)
The sign s and the direction of psi are checked numerically against the file's own
psirz (``check_consistency``): the GS operator applied to psirz must equal the source
built from the file's p' and FF' profiles, which fixes the COCOS-dependent sign.
"""
import numpy as np
from scipy.interpolate import RectBivariateSpline, interp1d
from scipy.optimize import least_squares

MU0 = 4e-7 * np.pi


def _fields(line, width=16):
    out = []
    for i in range(0, len(line.rstrip("\n")), width):
        s = line[i:i + width].strip()
        if s:
            out.append(float(s))
    return out


def read_geqdsk(path):
    """Parse a G-EQDSK file into a dict (SI, file conventions, nothing re-signed)."""
    lines = open(path).read().splitlines()
    hdr = lines[0]
    toks = hdr.split()
    nw, nh = int(toks[-2]), int(toks[-1])
    li = 1
    vals = []
    for _ in range(4):
        vals += _fields(lines[li]); li += 1
    if len(vals) != 20:
        raise ValueError(f"{path}: header block has {len(vals)} values, expected 20")

    def block(n):
        nonlocal li
        out = []
        while len(out) < n:
            out += _fields(lines[li]); li += 1
        if len(out) != n:
            raise ValueError(f"{path}: block of {len(out)} values, expected {n}")
        return np.array(out)

    g = dict(description=hdr[:48].rstrip(), nw=nw, nh=nh)
    (g["rdim"], g["zdim"], g["rcentr"], g["rleft"], g["zmid"], g["rmaxis"], g["zmaxis"], g["simag"],
     g["sibry"], g["bcentr"], g["current"]) = vals[:11]
    g["fpol"], g["pres"], g["ffprim"], g["pprime"] = block(nw), block(nw), block(nw), block(nw)
    g["psirz"] = block(nw * nh).reshape(nh, nw).T          # -> [i_R, j_Z]
    g["qpsi"] = block(nw)
    ints = lines[li].split(); li += 1
    nbbbs, limitr = int(ints[0]), int(ints[1])
    bb = block(2 * nbbbs)
    g["rbbbs"], g["zbbbs"] = bb[0::2], bb[1::2]
    if limitr > 0:
        lm = block(2 * limitr)
        g["rlim"], g["zlim"] = lm[0::2], lm[1::2]
    g["R"] = g["rleft"] + np.linspace(0.0, g["rdim"], nw)
    g["Z"] = g["zmid"] - 0.5 * g["zdim"] + np.linspace(0.0, g["zdim"], nh)
    g["psi_N_grid"] = np.linspace(0.0, 1.0, nw)              # abscissa of the 1-D profiles
    return g


# --------------------------------------------------------------------------- boundary geometry

def boundary_shape(rb, zb):
    """Geometric centre, minor radius and the Miller parameters (eps, kappa, delta_up, delta_low)
    of a closed boundary, by the standard extremal-point definitions."""
    Rmax, Rmin, Zmax, Zmin = rb.max(), rb.min(), zb.max(), zb.min()
    R0, a = 0.5 * (Rmax + Rmin), 0.5 * (Rmax - Rmin)
    Z0 = 0.5 * (Zmax + Zmin)
    d_up = (R0 - rb[np.argmax(zb)]) / a
    d_lo = (R0 - rb[np.argmin(zb)]) / a
    return dict(R0=R0, Z0=Z0, a=a, epsilon=a / R0, kappa=(Zmax - Zmin) / (2 * a),
                delta_up=d_up, delta_low=d_lo, delta=0.5 * (d_up + d_lo))


def miller_boundary(epsilon, kappa, delta, n=720, R0=1.0, Z0=0.0, a=None):
    """Miller curve in the units of (R0, a); code units when R0 = 1, a = epsilon."""
    a = epsilon * R0 if a is None else a
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return R0 + a * np.cos(t + np.arcsin(delta) * np.sin(t)), Z0 + a * kappa * np.sin(t)


def boundary_mismatch(rb, zb, shp):
    """Hausdorff-type distance (in units of a) between the file boundary and the symmetric
    Miller fit, plus the fraction of the plasma area that the two regions do not share."""
    from matplotlib.path import Path
    Rm, Zm = miller_boundary(shp["epsilon"], shp["kappa"], shp["delta"], 4096, shp["R0"], shp["Z0"], shp["a"])
    d1 = np.sqrt(((rb[:, None] - Rm[None]) ** 2 + (zb[:, None] - Zm[None]) ** 2).min(1))
    d2 = np.sqrt(((Rm[:, None] - rb[None]) ** 2 + (Zm[:, None] - zb[None]) ** 2).min(1))
    # symmetric-difference area on a fine raster
    r = np.linspace(rb.min() - 0.1 * shp["a"], rb.max() + 0.1 * shp["a"], 600)
    z = np.linspace(min(zb.min(), Zm.min()) - 0.1 * shp["a"], max(zb.max(), Zm.max()) + 0.1 * shp["a"], 900)
    RR, ZZ = np.meshgrid(r, z, indexing="ij")
    pts = np.c_[RR.ravel(), ZZ.ravel()]
    inA = Path(np.c_[rb, zb]).contains_points(pts)
    inB = Path(np.c_[Rm, Zm]).contains_points(pts)
    return dict(hausdorff_a=float(max(d1.max(), d2.max()) / shp["a"]),
                mean_dist_a=float(0.5 * (d1.mean() + d2.mean()) / shp["a"]),
                sym_diff_area_frac=float((inA ^ inB).sum() / max(inA.sum(), 1)))


def fit_miller(rb, zb, init=None, n=2000):
    """Least-squares symmetric Miller fit (R0, Z0, a, kappa, delta) to the boundary points:
    minimizes the distance of every file boundary point to the Miller curve. Unlike the
    extremal-point definitions this trades the X-point tail against the rest of the boundary."""
    shp0 = boundary_shape(rb, zb) if init is None else init
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)

    def resid(p):
        R0, Z0, a, k, d = p
        Rm = R0 + a * np.cos(t + np.arcsin(d) * np.sin(t))
        Zm = Z0 + a * k * np.sin(t)
        return np.sqrt(((rb[:, None] - Rm[None]) ** 2 + (zb[:, None] - Zm[None]) ** 2).min(1))
    p0 = [shp0["R0"], shp0["Z0"], shp0["a"], shp0["kappa"], shp0["delta"]]
    r = least_squares(resid, p0, bounds=([0.5 * p0[0], p0[1] - p0[2], 0.5 * p0[2], 0.8, -0.8],
                                         [1.5 * p0[0], p0[1] + p0[2], 1.5 * p0[2], 3.5, 0.8]))
    R0, Z0, a, k, d = r.x
    return dict(R0=float(R0), Z0=float(Z0), a=float(a), epsilon=float(a / R0), kappa=float(k), delta=float(d),
                delta_up=float(d), delta_low=float(d), rms_dist_a=float(np.sqrt(np.mean(r.fun ** 2)) / a),
                method="lsq", rms_dist_a_extremal=float(np.sqrt(np.mean(resid(p0) ** 2)) / p0[2]))


def solve_tabulated(op, A_p_of_x, A_F_of_x, omega=0.5, tol=1e-11, max_iter=2000):
    """Picard iteration of gs_solver_v2.solve with FIXED tabulated profiles A_p(x), A_F(x)
    (callables on x in [0,1]) instead of the double-power form: the forward solve of the
    file's own profiles on the Miller boundary. Same operator, axis finder and relaxation as
    gs_solver_v2.solve in fixed-amplitude mode (regression-checked against it in
    scripts/validate_geqdsk.py)."""
    import gs_solver_v2 as G
    Ri = op.R_int
    psi = op.lu.solve(Ri ** 2 * A_p_of_x(np.full(1, 0.5))[0] + A_F_of_x(np.full(1, 0.5))[0] + np.zeros_like(Ri))
    rel, it = np.inf, 0
    for it in range(1, max_iter + 1):
        psi_a = G.find_axis(op, psi)[0]
        x = np.clip(1.0 - psi / psi_a, 0.0, 1.0)
        src = Ri ** 2 * A_p_of_x(x) + A_F_of_x(x)
        new = omega * op.lu.solve(src) + (1.0 - omega) * psi
        rel = np.linalg.norm(new - psi) / max(np.linalg.norm(new), 1e-300)
        psi = new
        if rel < tol:
            break
    axis = G.find_axis(op, psi)
    x = np.clip(1.0 - psi / axis[0], 0.0, 1.0)
    src = Ri ** 2 * A_p_of_x(x) + A_F_of_x(x)
    res = op.A @ psi - src
    return dict(psi_int=psi, psi=op.full(psi), x=x, source=src, psi_a=axis[0], R_a=axis[1], Z_a=axis[2],
                iterations=it, converged=bool(rel < tol), rel_change=rel,
                rel_residual=float(np.linalg.norm(res) / max(np.linalg.norm(src), 1e-300)),
                ip_hat=op.integrate(src / Ri, 0.0), min_source=float(src.min()))


# --------------------------------------------------------------------------- conversion

def to_code_units(g, sign=None, shape=None):
    """Nondimensionalize: returns dict with Rhat, Zhat (1-D), psihat [i_R, j_Z], boundary, shape,
    profiles A_p(x), A_F(x) on x = psi_N, and the scale factors. `sign` = +-1 overrides the
    automatic choice (psihat < 0 inside). `shape`: a dict from boundary_shape or fit_miller
    whose (R0, Z0) become the code-unit origin (default: the extremal-point shape)."""
    shp = boundary_shape(g["rbbbs"], g["zbbbs"]) if shape is None else shape
    R0, Z0, Ip = shp["R0"], shp["Z0"], abs(g["current"])
    s = (-1.0 if g["simag"] > g["sibry"] else 1.0) if sign is None else float(sign)
    scale = MU0 * R0 * Ip
    out = dict(shape=shp, sign=s, psi_scale=scale, R0=R0, Z0=Z0, Ip=Ip, B0=g["bcentr"],
               Rhat=g["R"] / R0, Zhat=(g["Z"] - Z0) / R0,
               psihat=s * (g["psirz"] - g["sibry"]) / scale,
               psihat_axis=s * (g["simag"] - g["sibry"]) / scale,
               rb_hat=g["rbbbs"] / R0, zb_hat=(g["zbbbs"] - Z0) / R0,
               R_axis_hat=g["rmaxis"] / R0, Z_axis_hat=(g["zmaxis"] - Z0) / R0,
               x=g["psi_N_grid"],
               A_p=-s * R0 ** 3 * g["pprime"] / Ip,
               A_F=-s * R0 * g["ffprim"] / (MU0 * Ip),
               pressure_hat=MU0 * g["pres"] * R0 ** 2 / (MU0 * Ip) ** 2,   # mu0 p / (mu0 Ip / R0)^2: code p with mu0 = 1
               q=g["qpsi"])
    return out


def laplace_star(psi, R, Z):
    """Delta* psi = psi_RR - psi_R / R + psi_ZZ on a tensor grid, arrays [i_R, j_Z]; NaN on the rim."""
    out = np.full(psi.shape, np.nan)
    dR, dZ = R[1] - R[0], Z[1] - Z[0]
    pRR = (psi[2:, 1:-1] - 2 * psi[1:-1, 1:-1] + psi[:-2, 1:-1]) / dR ** 2
    pR = (psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2 * dR)
    pZZ = (psi[1:-1, 2:] - 2 * psi[1:-1, 1:-1] + psi[1:-1, :-2]) / dZ ** 2
    out[1:-1, 1:-1] = pRR - pR / R[1:-1, None] + pZZ
    return out


def inside_boundary(rb, zb, R, Z):
    from matplotlib.path import Path
    RR, ZZ = np.meshgrid(R, Z, indexing="ij")
    return Path(np.c_[rb, zb]).contains_points(np.c_[RR.ravel(), ZZ.ravel()]).reshape(RR.shape)


def check_consistency(c, x_max=0.9):
    """Apply Delta* to the file's own psihat and compare with the source Rhat^2 A_p(x) + A_F(x)
    evaluated from the file's profiles at x = psi_N(R,Z). Returns the relative residual for
    both signs of the source, the one the file obeys, and the current check int source/R dA."""
    R, Z, psi = c["Rhat"], c["Zhat"], c["psihat"]
    mask = inside_boundary(c["rb_hat"], c["zb_hat"], R, Z)
    x = np.clip(1.0 - psi / c["psihat_axis"], 0.0, 1.0)
    Ap = interp1d(c["x"], c["A_p"], kind="cubic")(x)
    Af = interp1d(c["x"], c["A_F"], kind="cubic")(x)
    src = R[:, None] ** 2 * Ap + Af
    lap = laplace_star(psi, R, Z)
    m = mask & np.isfinite(lap) & (x < x_max)       # keep away from the separatrix / X-point
    res = {f"rel_residual_sign{sg:+d}": float(np.linalg.norm((lap - sg * src)[m]) / np.linalg.norm(src[m]))
           for sg in (+1, -1)}
    dA = (R[1] - R[0]) * (Z[1] - Z[0])
    res["ip_hat"] = float(np.sum((src / R[:, None])[mask]) * dA)          # should be ~1 (within the boundary)
    res["source_sign"] = +1 if res["rel_residual_sign+1"] < res["rel_residual_sign-1"] else -1
    res["n_points"] = int(m.sum())
    return res


# --------------------------------------------------------------------------- profile fit

def _shape(x, alpha, beta):
    return (1.0 - np.clip(x, 0, 1) ** alpha) ** beta


def fit_double_power(x, A, w=None, bounds=((1.0, 0.5), (4.0, 3.0))):
    """Least-squares fit of A(x) ~ c (1 - x^alpha)^beta on x in [0,1] with the training ranges
    of the dataset as bounds (alpha in [1,4], beta in [0.5,3]); c is free. Returns dict."""
    w = np.ones_like(x) if w is None else w
    c0 = A[0] if abs(A[0]) > 0 else A[np.argmax(np.abs(A))]

    def resid(p):
        return np.sqrt(w) * (p[0] * _shape(x, p[1], p[2]) - A)
    best = None
    for a0 in (1.0, 1.5, 2.0, 3.0):
        for b0 in (0.5, 1.0, 2.0):
            r = least_squares(resid, [c0, a0, b0], bounds=([-np.inf, bounds[0][0], bounds[0][1]],
                                                            [np.inf, bounds[1][0], bounds[1][1]]))
            if best is None or r.cost < best.cost:
                best = r
    c, al, be = best.x
    fit = c * _shape(x, al, be)
    return dict(c=float(c), alpha=float(al), beta=float(be),
                rel_rms=float(np.sqrt(np.sum(w * (fit - A) ** 2) / np.sum(w * A ** 2))),
                at_bound=bool(np.any(np.isclose(best.x[1:], [bounds[0][0], bounds[0][1]]) |
                                     np.isclose(best.x[1:], [bounds[1][0], bounds[1][1]]))))


def current_fractions(c):
    """f_p = (int Rhat A_p dA) / (int source / Rhat dA) from the file's own psi map and profiles."""
    R, Z, psi = c["Rhat"], c["Zhat"], c["psihat"]
    mask = inside_boundary(c["rb_hat"], c["zb_hat"], R, Z)
    x = np.clip(1.0 - psi / c["psihat_axis"], 0.0, 1.0)
    Ap = interp1d(c["x"], c["A_p"], kind="cubic")(x)
    Af = interp1d(c["x"], c["A_F"], kind="cubic")(x)
    dA = (R[1] - R[0]) * (Z[1] - Z[0])
    Ipp = np.sum((R[:, None] * Ap)[mask]) * dA
    Ipf = np.sum((Af / R[:, None])[mask]) * dA
    return dict(I_p_term=float(Ipp), I_f_term=float(Ipf), f_p=float(Ipp / (Ipp + Ipf)))


def psihat_on_grid(c, R, Z):
    """Bicubic interpolation of the file's psihat onto a code-unit tensor grid, [i_R, j_Z]."""
    sp = RectBivariateSpline(c["Rhat"], c["Zhat"], c["psihat"], kx=3, ky=3)
    return sp(R, Z)


if __name__ == "__main__":
    import sys, json
    g = read_geqdsk(sys.argv[1])
    c = to_code_units(g)
    print(json.dumps(dict(description=g["description"], shape=c["shape"], sign=c["sign"], Ip=c["Ip"], B0=c["B0"],
                          psihat_axis=c["psihat_axis"], consistency=check_consistency(c),
                          fractions=current_fractions(c),
                          fit_p=fit_double_power(c["x"], c["A_p"]), fit_f=fit_double_power(c["x"], c["A_F"]),
                          mismatch=boundary_mismatch(g["rbbbs"], g["zbbbs"], c["shape"])), indent=1, default=float))
