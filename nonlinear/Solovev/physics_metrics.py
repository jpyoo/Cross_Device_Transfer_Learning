"""
Physics-validation metrics for predicted flux fields (row 9 of the reviewer
plan; the list committed to in the appeal letter):

    gs_residual     ||Delta*psi_hat - S(psi_hat)|| / ||S(psi_hat)||  over interior nodes,
                    same 5-point stencil as the solver, source evaluated with the
                    PREDICTION's own axis normalization (a self-consistency check of
                    the prediction; no ground truth enters)
    bc_error        RMS of psi_hat on the Dirichlet ring (exterior nodes adjacent to
                    the interior, where the solver imposes psi=0) / RMS of psi_hat inside
    B_R_rel_l2, B_Z_rel_l2   relative L2 error of B_R = -(1/R) dpsi/dZ, B_Z = (1/R) dpsi/dR
    axis_err_a      |(R,Z)_axis_hat - (R,Z)_axis| / epsilon  (in minor radii)
    shafranov_err_a |Delta_hat - Delta| / epsilon, Delta = R_axis - R_geo, R_geo = 1
    asymmetry       ||psi_hat(R,Z) - psi_hat(R,-Z)|| / ||psi_hat||  (row 8)
    div_B_rel       ||div B|| * L / ||B||, L = epsilon -- reported ONLY to show it is at
                    the finite-difference truncation floor for reference and prediction
                    alike, i.e. non-discriminative (the argument for demoting it)
    rel_l2          ||psi_hat - psi|| / ||psi||  over the whole grid (the paper's metric)

Every metric is also evaluated on the reference field itself (`reference_floor`):
the residual, BC error and div B of the *solution* at a given resolution are the
floor a prediction can meaningfully be compared against, and they are NOT zero
away from the native 128x128 grid because subsampling changes the stencil.

Arrays are indexed [R, Z]; R, Z are the coordinate vectors actually carried with
the field (after any subsampling), never re-derived.
"""

import numpy as np

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gs_solver import profile_shape  # noqa: E402

PARAM_KEYS = ("amp_p", "alpha_p", "beta_p", "amp_f", "alpha_f", "beta_f")


def _axis_value(psi, mask):
    vals = np.where(mask, psi, 0.0)
    flat = np.argmax(np.abs(vals))
    v = vals.flat[flat]
    return (v if abs(v) > 1e-12 else -1e-12), np.unravel_index(flat, psi.shape)


def laplace_star(psi, R, Z):
    """Delta*psi = psi_RR - psi_R/R + psi_ZZ, central differences; NaN on the array edge."""
    dR, dZ = R[1] - R[0], Z[1] - Z[0]
    out = np.full_like(psi, np.nan, dtype=np.float64)
    p = psi.astype(np.float64)
    psi_RR = (p[2:, 1:-1] - 2 * p[1:-1, 1:-1] + p[:-2, 1:-1]) / dR**2
    psi_R = (p[2:, 1:-1] - p[:-2, 1:-1]) / (2 * dR)
    psi_ZZ = (p[1:-1, 2:] - 2 * p[1:-1, 1:-1] + p[1:-1, :-2]) / dZ**2
    out[1:-1, 1:-1] = psi_RR - psi_R / R[1:-1, None] + psi_ZZ
    return out


def source_term(psi, R, Z, mask, params):
    psi_axis, _ = _axis_value(psi, mask)
    psi_n = np.clip(psi / psi_axis, 0.0, 1.0)
    A_p = params["amp_p"] * profile_shape(psi_n, params["alpha_p"], params["beta_p"])
    A_f = params["amp_f"] * profile_shape(psi_n, params["alpha_f"], params["beta_f"])
    return R[:, None] ** 2 * A_p + A_f


def bulk_mask(mask):
    """Interior nodes whose whole 5-point stencil is interior. On a coarse grid
    the ring nodes see the psi=0 Dirichlet condition one coarse cell too far
    out, so even the exact field has an O(1) local residual there; the bulk
    excludes that staircase artifact and measures the field itself."""
    b = mask.copy()
    b[1:, :] &= mask[:-1, :]; b[:-1, :] &= mask[1:, :]
    b[:, 1:] &= mask[:, :-1]; b[:, :-1] &= mask[:, 1:]
    return b


def gs_residual(psi, R, Z, mask, params, bulk=False):
    lap = laplace_star(psi, R, Z)
    src = source_term(psi, R, Z, mask, params)
    m = (bulk_mask(mask) if bulk else mask) & np.isfinite(lap)
    return float(np.linalg.norm((lap - src)[m]) / max(np.linalg.norm(src[m]), 1e-300))


def dirichlet_ring(mask):
    """Exterior nodes with at least one interior 4-neighbour: where psi=0 is imposed."""
    ext = ~mask
    nb = np.zeros_like(mask)
    nb[1:, :] |= mask[:-1, :]; nb[:-1, :] |= mask[1:, :]
    nb[:, 1:] |= mask[:, :-1]; nb[:, :-1] |= mask[:, 1:]
    return ext & nb


def bc_error(psi, mask):
    ring = dirichlet_ring(mask)
    inside = np.sqrt(np.mean(psi[mask] ** 2))
    return float(np.sqrt(np.mean(psi[ring] ** 2)) / max(inside, 1e-300))


def B_fields(psi, R, Z):
    dpsi_dR, dpsi_dZ = np.gradient(psi.astype(np.float64), R, Z, edge_order=2)
    B_R = -dpsi_dZ / R[:, None]
    B_Z = dpsi_dR / R[:, None]
    return B_R, B_Z


def div_B(B_R, B_Z, R, Z):
    d_RBR_dR = np.gradient(R[:, None] * B_R, R, axis=0, edge_order=2)
    dBZ_dZ = np.gradient(B_Z, Z, axis=1, edge_order=2)
    return d_RBR_dR / R[:, None] + dBZ_dZ


def rel_l2(pred, true, mask=None):
    if mask is not None:
        pred, true = pred[mask], true[mask]
    return float(np.linalg.norm(pred - true) / max(np.linalg.norm(true), 1e-300))


def axis_location(psi, R, Z, mask):
    """(R, Z) of max |psi| inside the mask, refined by a parabolic fit in each direction."""
    _, (i, j) = _axis_value(psi, mask)
    a = np.abs(psi)
    def refine(coord, idx, line):
        if 0 < idx < len(coord) - 1:
            y0, y1, y2 = line[idx - 1], line[idx], line[idx + 1]
            den = y0 - 2 * y1 + y2
            if den < 0:  # a genuine local maximum
                off = 0.5 * (y0 - y2) / den
                return coord[idx] + off * (coord[1] - coord[0])
        return coord[idx]
    return refine(R, i, a[:, j]), refine(Z, j, a[i, :])


def asymmetry(psi):
    """||psi(R,Z) - psi(R,-Z)|| / ||psi||. The Z grid is symmetric about 0, so
    flipping the Z axis is exactly Z -> -Z."""
    return float(np.linalg.norm(psi - psi[:, ::-1]) / max(np.linalg.norm(psi), 1e-300))


def all_metrics(pred, true, R, Z, mask, params, epsilon):
    """One prediction vs one reference field, both (s, s) indexed [R, Z]."""
    BR_p, BZ_p = B_fields(pred, R, Z)
    BR_t, BZ_t = B_fields(true, R, Z)
    ax_p = axis_location(pred, R, Z, mask)
    ax_t = axis_location(true, R, Z, mask)
    Bnorm = np.sqrt(np.mean(BR_p[mask] ** 2 + BZ_p[mask] ** 2))
    divb = div_B(BR_p, BZ_p, R, Z)
    return dict(
        rel_l2=rel_l2(pred, true),
        rel_l2_interior=rel_l2(pred, true, mask),
        gs_residual=gs_residual(pred, R, Z, mask, params),
        gs_residual_bulk=gs_residual(pred, R, Z, mask, params, bulk=True),
        bc_error=bc_error(pred, mask),
        B_R_rel_l2=rel_l2(BR_p, BR_t, mask),
        B_Z_rel_l2=rel_l2(BZ_p, BZ_t, mask),
        axis_err_a=float(np.hypot(ax_p[0] - ax_t[0], ax_p[1] - ax_t[1]) / epsilon),
        shafranov_err_a=float(abs((ax_p[0] - 1.0) - (ax_t[0] - 1.0)) / epsilon),
        shafranov_true_a=float((ax_t[0] - 1.0) / epsilon),
        asymmetry=asymmetry(pred),
        div_B_rel=float(np.sqrt(np.mean(divb[mask] ** 2)) * epsilon / max(Bnorm, 1e-300)),
    )


def reference_floor(true, R, Z, mask, params, epsilon):
    """The same metrics evaluated on the reference field against itself -- the
    floor for residual / BC / div B at this resolution."""
    m = all_metrics(true, true, R, Z, mask, params, epsilon)
    return {k: m[k] for k in ("gs_residual", "gs_residual_bulk", "bc_error", "asymmetry", "div_B_rel")}


def batch_metrics(preds, trues, R, Z, mask, params_list, epsilon):
    """preds, trues: (n, s, s); params_list: list of dicts. Returns dict of arrays."""
    rows = [all_metrics(p, t, R, Z, mask, prm, epsilon) for p, t, prm in zip(preds, trues, params_list)]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def params_from_file(d, idx):
    return [{k: float(d[k][i]) for k in PARAM_KEYS} for i in idx]


def subsampled_mask(d, subsample):
    from gs_solver import interior_mask
    R, Z = d["R"][::subsample], d["Z"][::subsample]
    mask, _, _ = interior_mask(R, Z, float(d["epsilon"]), float(d["kappa"]), float(d["delta"]))
    return mask, R, Z


if __name__ == "__main__":
    # Self-test on the generated reference data: the solution field must sit at
    # the floor (residual ~ solver tolerance at native resolution, BC error 0,
    # asymmetry ~ 0), and a deliberately corrupted field must not.
    import glob
    files = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "nonlinear_gs", "*.npz")))
    assert files, "no data files -- run generate_nonlinear_dataset.py first"
    d = np.load(files[0])
    eps = float(d["epsilon"])
    idx = np.where(~d["is_reference"])[0][:5]
    for sub in (1, 2, 4):
        mask, R, Z = subsampled_mask(d, sub)
        floors = [reference_floor(d["sol"][i][::sub, ::sub].astype(np.float64), R, Z, mask,
                                  params_from_file(d, [i])[0], eps) for i in idx]
        print(f"{os.path.basename(files[0])} subsample={sub} ({len(R)}x{len(Z)}) reference floors over 5 samples:")
        for k in floors[0]:
            v = np.array([f[k] for f in floors])
            print(f"   {k:12s} mean={v.mean():.3e} max={v.max():.3e}")
    # native resolution: residual must be ~ the solver's own (~1e-8), BC exactly 0, asymmetry ~ 0
    mask, R, Z = subsampled_mask(d, 1)
    f0 = reference_floor(d["sol"][idx[0]].astype(np.float64), R, Z, mask, params_from_file(d, [idx[0]])[0], eps)
    assert f0["bc_error"] == 0.0, f0
    assert f0["asymmetry"] < 1e-5, f0
    assert f0["gs_residual"] < 1e-4, f0  # float32 storage limits this below the solver's 1e-8
    # subsampled grids must stay exactly symmetric (odd native grid) and the bulk
    # residual of the exact field must be small there (O(h^2)), unlike the ring-inclusive one
    for sub in (2, 4):
        mask_s, R_s, Z_s = subsampled_mask(d, sub)
        fs = reference_floor(d["sol"][idx[0]][::sub, ::sub].astype(np.float64), R_s, Z_s, mask_s,
                             params_from_file(d, [idx[0]])[0], eps)
        assert fs["asymmetry"] < 1e-5, (sub, fs)
        assert fs["gs_residual_bulk"] < 0.1, (sub, fs)
    # a corrupted field must be flagged by residual and B errors while rel_l2 stays moderate
    true = d["sol"][idx[0]].astype(np.float64)
    bad = true * (1 + 0.05 * np.sin(20 * np.pi * R)[:, None] * np.cos(20 * np.pi * Z)[None, :])
    m = all_metrics(bad, true, R, Z, mask, params_from_file(d, [idx[0]])[0], eps)
    print("corrupted field:", {k: f"{v:.3e}" for k, v in m.items()})
    assert m["gs_residual"] > 10 * f0["gs_residual"] and m["B_R_rel_l2"] > m["rel_l2"]
    print("PHYSICS METRICS SELF-TEST PASSED")
