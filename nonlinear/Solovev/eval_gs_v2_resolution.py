#!/usr/bin/env python3
"""
Provenance: ported unchanged from the owner's branch wip/driver-extensions-unfinished (5b334ec). On
kazuma-validation it was CPU-smoke-tested (2026-10-08) on the seed-0 MIONet and FNO pretraining
checkpoints (--max_samples 6 --phys_n 3 --points 200): every family/level runs, mask_check 0/4
mismatches, the native 33x33 level reproduces the driver's id_test level, and grid models are
recorded "not applicable" for scattered points. The WNO (fixed input size) path is untested.

Discretization transfer on gs_v2 (run plan P4, appeal item 3).  NO RETRAINING: a pretrain
checkpoint written by train_gs_v2.py is evaluated on the multi-resolution reference set
data/gs_v2/resolution.h5.

    python Solovev/eval_gs_v2_resolution.py --ckpt checkpoints/gs_v2/FNO_seed0/pretrain.pt
    python Solovev/eval_gs_v2_resolution.py --ckpt checkpoints/gs_v2/MIONet_seed1_sub2/pretrain.pt   # trained @65
    python Solovev/eval_gs_v2_resolution.py --ckpt ... --max_samples 20 --phys_n 10                   # quick look

Output (atomic): results/raw/gs_v2_resolution/<arch>_seed<seed>[_tag].json  (name = checkpoint dir name)

WHAT IS EVALUATED (two SEPARATE capabilities -- never mix their numbers)
  1. cross_resolution -- the model sees the same input channels as in training (8 scalars, R, Z, mask),
     built on the new grid, and predicts psi at the grid nodes.  Every (family, level) of resolution.h5:
        uniform 65/129/257/513 (nested) . uniform_nonnested 97/193/385 . shifted 129/257/513 (offset
        (0.37, 0.21) cells) . stretched 129/257/513 (edge-clustered, nonuniform)
     plus `uniform_subsampled_129`: the exact strides ::1, ::2, ::4 of the uniform 129 solve (129/65/33),
     which contains the TRAINING grid (33 for --subsample 4, 65 for --subsample 2) = the native reference
     point, and gives the 33/129 pair for a model trained at 65.
     The reference at every level is that level's OWN direct solve (no interpolation).  The FLOOR is the
     reference's own convergence error: rel L2 between the level's solve and the family's finest solve on
     the shared nodes (nested levels only; the finest level has no floor).  rel_l2_*_vs_finest additionally
     scores the surrogate against the finest solve, the best available proxy for the continuum solution.
     Grid models (FNO, WNO, MLP) use the same code path as MIONet/NOMAD (the (B,s,s,11) input tensor of
     train_gs_v2.build_input).  WNO has a fixed input size: a failure is recorded as "not applicable
     (fixed input size)" and NOT worked around.  FNO/MLP on shifted/stretched grids see the index grid as
     if uniform (the R, Z channels carry the true coordinates) -- that is the test.
  2. arbitrary_points -- coordinate models only (MLP, MIONet, NOMAD): queried at P seeded random interior
     points per sample; grid operators are recorded as not applicable (they need a regular grid).
     Reference = cubic tensor-product spline (scipy RectBivariateSpline, kx=ky=3) of the uniform-513 solve
     evaluated at the points.  Points keep >= 4 fine (513) cells from the plasma boundary: psi has a kink
     at the boundary (psi=0 outside), which makes the global spline ring locally.  The INTERPOLATION error
     is reported separately from the SURROGATE error:  spline(129)->points and spline(257)->points are
     compared with spline(513)->points (same points), and spline(257) is compared with the 513 solve on
     513 nodes.  The ratio of the 129 and 257 numbers gives the observed interpolation order, from which
     the 513 interpolant's own error is expected to be well below the 257 number (not measured directly).
     The 513 solve's own discretization error is reported next to it (257 vs 513 convergence).
     The mask channel of the MLP is 1 at these points (they are interior by construction, so it is exact).

POD_MLP (RUN_PLAN P3/P4): the model decodes psi at the 129x129 nodes of the uniform 129 solve (its POD
  basis). A level whose nodes all lie on that grid (uniform 65/129, the ::1/::2/::4 strides) takes the
  decoded values at those nodes: no interpolation. Every other level, and the arbitrary points, gets a
  cubic tensor-product spline (RectBivariateSpline kx=ky=3, the same as the points reference) of the
  decoded 129 field. Nodes outside the 129 box (the shifted grids reach 0.37 cell beyond it) are outside
  the plasma and are set to 0, as in the solves. The INTERPOLATION error is reported separately as
  `pod_decode.floor`: the same map applied to the TRUE uniform-129 solve, scored against the level's own
  solve. It is the best POD_MLP can do on that level even with a perfect 129 prediction. For the points,
  the floor is interpolation_error_separately.spline129_vs_spline513_at_points.

PHYSICS METRICS use train_gs_v2.physics_one (GS residual with the v2 source term, BC error, B_R/B_Z,
axis, Shafranov, asymmetry).  Its stencil assumes uniform spacing; on the stretched grids a general
nonuniform Laplacian is swapped in and the axis/Shafranov metrics are NOT reported (their parabolic
refinement uses a single spacing).  c_p, c_f are the stored values of the 129^2 solve of the same
equilibrium (resolution.h5 does not store them; they change by O(h^2) between grids).  The same metrics
on the reference itself are stored as physics_floor.  Physics is computed on --phys_n samples spread
evenly over the 300 (default 100), rel L2 on all.

NaN entries (solve failed at that level: ok=False) are skipped and counted (n_skipped).
The plasma mask is rebuilt from the Miller shape with the solver's own rule (gs_solver_v2.GSOperator);
it is checked against the stored mask of the source equilibrium (mask_check in the JSON).
"""
import argparse
import contextlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from scipy.interpolate import RectBivariateSpline

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import train_gs_v2 as T  # noqa: E402  (build_net, Norm, predict, build_input, physics_one, ... -- imported, never edited)
from gs_solver_v2 import MillerShape  # noqa: E402
from campaign_core import COORDINATE_BASED  # noqa: E402

SCHEMA = "eval_gs_v2_resolution/1"
FAMILIES = {"uniform": [65, 129, 257, 513], "uniform_nonnested": [97, 193, 385],
            "shifted": [129, 257, 513], "stretched": [129, 257, 513]}
STRIDES = [(1, 129), (2, 65), (4, 33)]                 # exact subsamples of the uniform 129 solve
SCALARS = T.SCALAR_KEYS
log = T.log


# =============================================================================== geometry
def plasma_mask(eps, kap, dl, R, Z):
    """Interior mask with the solver's rule (GSOperator): strictly inside the Miller curve by more than
    1e-9 * h_min, array-edge rows/columns forced False."""
    sh = MillerShape(eps, kap, dl)
    RR, ZZ = np.meshgrid(R, Z, indexing="ij")
    R_in, R_out = sh.row_crossings(Z)
    Z_up = sh.column_halfheight(R)
    tol = 1e-9 * min(np.min(np.diff(R)), np.min(np.diff(Z)))
    with np.errstate(invalid="ignore"):
        m = ((RR - R_in[None, :] > tol) & (R_out[None, :] - RR > tol) & (Z_up[:, None] - np.abs(ZZ) > tol))
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = False
    return m


def laplace_star_general(psi, R, Z):
    """Delta* = psi_RR - psi_R/R + psi_ZZ on a TENSOR grid with arbitrary spacing (3-point nonuniform
    stencils; identical to physics_metrics.laplace_star when the spacing is uniform).  NaN on the array edge."""
    p = psi.astype(np.float64)
    hp, hm = (R[2:] - R[1:-1])[:, None], (R[1:-1] - R[:-2])[:, None]
    kp, km = (Z[2:] - Z[1:-1])[None, :], (Z[1:-1] - Z[:-2])[None, :]
    c, e, w = p[1:-1, 1:-1], p[2:, 1:-1], p[:-2, 1:-1]
    n, s = p[1:-1, 2:], p[1:-1, :-2]
    psi_RR = 2.0 / (hp + hm) * ((e - c) / hp - (c - w) / hm)
    psi_R = (hm ** 2 * (e - c) + hp ** 2 * (c - w)) / (hp * hm * (hp + hm))
    psi_ZZ = 2.0 / (kp + km) * ((n - c) / kp - (c - s) / km)
    out = np.full(p.shape, np.nan)
    out[1:-1, 1:-1] = psi_RR - psi_R / R[1:-1, None] + psi_ZZ
    return out


def is_uniform(R, Z):
    return bool(np.ptp(np.diff(R)) < 1e-9 * (R[1] - R[0]) and np.ptp(np.diff(Z)) < 1e-9 * (Z[1] - Z[0]))


@contextlib.contextmanager
def laplacian(uniform):
    """Swap physics_metrics.laplace_star for the nonuniform version while physics_one runs (process-local)."""
    if uniform:
        yield
        return
    old = T.pm.laplace_star
    T.pm.laplace_star = laplace_star_general
    try:
        yield
    finally:
        T.pm.laplace_star = old


# =============================================================================== data
def file_record(D, path, verify):
    """Path, size and SHA-256 (from the dataset's SHA256SUMS unless --verify_sha / absent).  Own helper:
    train_gs_v2.data_file_record assumes a top-level `psi` dataset, which resolution.h5 does not have."""
    key = os.path.relpath(path, T.ROOT)
    if key in D["data_files"]:
        return
    name, sha, how = os.path.basename(path), None, "computed"
    sums = os.path.join(os.path.dirname(path), "SHA256SUMS")
    if os.path.exists(sums) and not verify:
        for line in open(sums):
            parts = line.split()
            if len(parts) == 2 and parts[1].lstrip("*") == name:
                sha, how = parts[0], "SHA256SUMS"
    if sha is None:
        sha = T.sha256_file(path)
    with h5py.File(path, "r") as fh:
        attrs = {k: (v.item() if hasattr(v, "item") else v) for k, v in fh.attrs.items()
                 if k in ("version", "split", "git_sha", "config_hash", "scale")}
    D["data_files"][key] = dict(path=key, size_bytes=os.path.getsize(path), sha256=sha, sha256_source=how, attrs=attrs)


class Ref:
    """One resolution level read from resolution.h5 (optionally strided)."""
    def __init__(self, f, group, stride=1, cap=None):
        g = f[group]
        sl = slice(0, cap)
        self.ok = g["ok"][sl].astype(bool)
        self.psi = g["psi"][sl, ::stride, ::stride].astype(np.float32)
        self.R, self.Z = g["R"][sl, ::stride], g["Z"][sl, ::stride]
        self.valid = self.ok & np.isfinite(self.psi).all(axis=(1, 2)) & np.isfinite(self.R).all(1) & np.isfinite(self.Z).all(1)
        self.s = self.psi.shape[1]
        self.group, self.stride = group, stride


def split_summaries(err, groups):
    return {g: T.summ(err[groups == g]) for g in sorted(set(groups))}


def make_S(P, Rr, valid_rows, device):
    """Namespace with exactly the attributes train_gs_v2.build_input / predict use."""
    rows = valid_rows
    S = SimpleNamespace()
    S.s = Rr.s
    S.scal = torch.tensor(np.stack([P[k][rows] for k in SCALARS], 1), dtype=torch.float32, device=device)
    S.R_t = torch.tensor(Rr.R[rows], dtype=torch.float32, device=device)
    S.Z_t = torch.tensor(Rr.Z[rows], dtype=torch.float32, device=device)
    S.mask = torch.tensor(np.stack([P["_mask"][r] for r in range(len(rows))]), device=device)
    S.on = device
    return S


def build_masks(P, Rr, rows, mask_stride_from=None):
    out = []
    for r in rows:
        out.append(plasma_mask(P["epsilon"][r], P["kappa"][r], P["delta"][r], Rr.R[r], Rr.Z[r]))
    return out


# =============================================================================== POD_MLP decode
@torch.no_grad()
def pod_decode129(net, P, rows, norm, device):
    """POD_MLP: the decoded psi at the 129x129 basis nodes, (len(rows), 129, 129) float64, de-normalized."""
    nt = norm.tensors(device)
    sc = torch.tensor(np.stack([P[k][rows] for k in SCALARS], 1), dtype=torch.float32, device=device)
    x = torch.zeros(len(rows), 1, 1, T.N_CH, device=device)
    x[:, 0, 0, :len(SCALARS)] = (sc - nt["sm"]) / nt["ss"]   # the backbone reads only the 8 scalars
    net.eval()
    z = net.head(net.backbone(x))
    field = net.mean + (z * net.sigma) @ net.V.T
    return field.double().cpu().numpy().reshape(len(rows), 129, 129) * norm.d["psi_scale"]


def map_from_129(F, R129, Z129, R, Z):
    """Values of the 129-node field F (129, 129) at the tensor grid (R, Z): exact node pick when every
    node is a 129 node, else a cubic spline; nodes outside the 129 box -> 0 (outside the plasma).
    Returns (field, method)."""
    tol = 1e-9 * (R129[1] - R129[0])
    iR, iZ = np.searchsorted(R129, R - tol), np.searchsorted(Z129, Z - tol)
    okR = (iR < len(R129)) & (np.abs(R129[np.minimum(iR, len(R129) - 1)] - R) < tol)
    okZ = (iZ < len(Z129)) & (np.abs(Z129[np.minimum(iZ, len(Z129) - 1)] - Z) < tol)
    if okR.all() and okZ.all():
        return F[np.ix_(iR, iZ)], "exact 129 nodes"
    inR = (R >= R129[0] - tol) & (R <= R129[-1] + tol)
    inZ = (Z >= Z129[0] - tol) & (Z <= Z129[-1] + tol)
    out = np.zeros((len(R), len(Z)))
    sp = RectBivariateSpline(R129, Z129, F, kx=3, ky=3)
    out[np.ix_(inR, inZ)] = sp(np.clip(R[inR], R129[0], R129[-1]), np.clip(Z[inZ], Z129[0], Z129[-1]))
    return out, "cubic spline of the decoded 129 field"


def pod_predict_level(net, P, Rr, rows, norm, device, r129):
    """POD_MLP prediction on a level + the decode floor (same map applied to the true 129 solve)."""
    dec = pod_decode129(net, P, rows, norm, device)
    pred, floor, methods = [], [], set()
    for j, r in enumerate(rows):
        R129, Z129 = r129.R[r].astype(np.float64), r129.Z[r].astype(np.float64)
        R, Z = Rr.R[r].astype(np.float64), Rr.Z[r].astype(np.float64)
        f, m = map_from_129(dec[j], R129, Z129, R, Z)
        t, _ = map_from_129(r129.psi[r].astype(np.float64), R129, Z129, R, Z)
        pred.append(f); floor.append(t); methods.add(m)
    return np.stack(pred), np.stack(floor), sorted(methods)


# =============================================================================== cross-resolution
def rel(a, b, m=None):
    if m is not None:
        a, b = np.where(m, a, 0.0), np.where(m, b, 0.0)
    return np.linalg.norm((a - b).reshape(len(a), -1), axis=1) / np.linalg.norm(b.reshape(len(b), -1), axis=1)


def eval_level(net, arch, device, norm, P, Rr, fine, phys_rows_global, g_phys, args, r129=None):
    """One (family, level): returns the JSON dict."""
    n_all = len(Rr.ok)
    res = dict(s=Rr.s, group=Rr.group, stride=Rr.stride, n_total=int(n_all), n_valid=int(Rr.valid.sum()),
               n_skipped=int((~Rr.valid).sum()), skipped_reason="solve failed (NaN) at this level" if (~Rr.valid).any() else None)
    rows = np.nonzero(Rr.valid)[0]
    if len(rows) == 0:
        res["status"] = "no valid samples"
        return res
    uniform = is_uniform(Rr.R[rows[0]], Rr.Z[rows[0]])
    res["uniform_spacing"] = uniform
    P2 = dict(P)
    P2["_mask"] = build_masks(P, Rr, rows)
    S = make_S(P2, Rr, rows, device)
    mask = np.stack(P2["_mask"])
    true = Rr.psi[rows].astype(np.float64)
    t0 = time.time()
    try:
        if arch == "POD_MLP":
            pred, pod_floor, methods = pod_predict_level(net, P, Rr, rows, norm, device, r129)
        else:
            bs = max(1, (1 << 20) // (Rr.s ** 2))
            pred = T.predict(net, S, np.arange(len(rows)), norm, device, bs=bs)
    except Exception as e:       # noqa: BLE001  (WNO fixed size; or OOM -- recorded, never worked around)
        torch.cuda.empty_cache() if device.type == "cuda" else None
        msg = f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
        if arch in ("WNO", "WNO_DWT"):   # per-position wavelet weights: fixed input size
            res["status"] = "not applicable (fixed input size)"
        else:
            res["status"] = "FAILED"
        res["error"] = msg
        log(f"  {Rr.group}[::{Rr.stride}] s={Rr.s}: {res['status']} ({msg})")
        return res
    res["status"] = "ok"
    res["infer_s"] = time.time() - t0
    if not np.all(np.isfinite(pred)):
        res["n_nonfinite_pred"] = int((~np.isfinite(pred).all(axis=(1, 2))).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        e_full, e_mask = rel(pred, true), rel(pred, true, mask)
    grp = P["source_split"][rows]
    res["rel_l2_full"], res["rel_l2_mask"] = T.summ(e_full), T.summ(e_mask)
    res["rel_l2_mask_by_source_split"] = split_summaries(e_mask, grp)
    if arch == "POD_MLP":
        with np.errstate(invalid="ignore", divide="ignore"):
            res["pod_decode"] = dict(method=methods[0] if len(methods) == 1 else methods,
                                     floor=dict(note="the same map applied to the TRUE uniform-129 solve vs this level's solve",
                                                rel_l2_full=T.summ(rel(pod_floor, true)),
                                                rel_l2_mask=T.summ(rel(pod_floor, true, mask))))
    # ---- floor: the reference's own convergence error (nested levels only)
    if fine is not None and fine is not Rr:
        k = (fine.s - 1) // (Rr.s - 1) if (fine.s - 1) % (Rr.s - 1) == 0 else None
        fsub = None
        if k is not None:
            fr = fine.psi[:, ::k, ::k]
            if fr.shape[1] == Rr.s and np.nanmax(np.abs(fine.R[rows, ::k] - Rr.R[rows])) < 1e-9 \
                    and np.nanmax(np.abs(fine.Z[rows, ::k] - Rr.Z[rows])) < 1e-9:
                fsub = fr
        if fsub is not None:
            vv = fine.valid[rows]
            tf = fsub[rows].astype(np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                cf, cm = rel(true, tf), rel(true, tf, mask)
                cf[~vv], cm[~vv] = np.nan, np.nan
                vf, vm = rel(pred, tf), rel(pred, tf, mask)
                vf[~vv], vm[~vv] = np.nan, np.nan
            res["reference_convergence"] = dict(vs=f"{fine.group} (finest of family), stride {k}", rel_l2_full=T.summ(cf),
                                                rel_l2_mask=T.summ(cm), n_missing_finest=int((~vv).sum()))
            res["rel_l2_full_vs_finest"], res["rel_l2_mask_vs_finest"] = T.summ(vf), T.summ(vm)
        else:
            res["reference_convergence"] = dict(available=False, reason="finest level does not nest this level")
    else:
        res["reference_convergence"] = dict(available=False, reason="this is the finest level of its family")
    res["per_sample"] = dict(row=rows.tolist(), rel_l2_full=np.round(e_full, 7), rel_l2_mask=np.round(e_mask, 7))
    # ---- physics (subset)
    if not args.no_physics:
        sel = [j for j, r in enumerate(rows) if r in phys_rows_global]
        ph, fl = [], []
        with laplacian(uniform):
            for j in sel:
                r = rows[j]
                g = {k: float(g_phys[k][r]) for k in T.PHYS_KEYS}
                eps = float(P["epsilon"][r])
                ph.append(T.physics_one(pred[j], true[j], Rr.R[r], Rr.Z[r], mask[j], g, eps))
                fl.append(T.physics_one(true[j], true[j], Rr.R[r], Rr.Z[r], mask[j], g, eps))
        if ph:
            if not uniform:
                for d in ph + fl:
                    d["axis_err_a"] = d["shafranov_err_a"] = np.nan
            keys = list(ph[0])
            res["physics"] = {k: T.summ([d[k] for d in ph]) for k in keys}
            res["physics_floor"] = {k: T.summ([d[k] for d in fl]) for k in ("gs_residual", "gs_residual_bulk", "bc_error", "asymmetry")}
            res["physics_n"] = len(ph)
            res["physics_note"] = ("nonuniform Laplacian used; axis/Shafranov not reported" if not uniform
                                   else "uniform spacing: train_gs_v2.physics_one as is")
    return res


# =============================================================================== arbitrary points
def seeded_points(eps, kap, dl, R, Z, margin, P_pts, rng):
    """P_pts uniform random points inside the plasma, >= margin from the boundary (rejection sampling)."""
    sh = MillerShape(eps, kap, dl)
    out = np.empty((0, 2))
    while len(out) < P_pts:
        pr = rng.uniform(R[0], R[-1], 4 * P_pts)
        pz = rng.uniform(Z[0], Z[-1], 4 * P_pts)
        R_in, R_out = sh.row_crossings(pz)
        Z_up = sh.column_halfheight(pr)
        with np.errstate(invalid="ignore"):
            ok = (pr - R_in > margin) & (R_out - pr > margin) & (Z_up - np.abs(pz) > margin)
        out = np.vstack([out, np.stack([pr[ok], pz[ok]], 1)])
    return out[:P_pts]


def eval_points(net, arch, device, norm, P, f, args):
    if arch not in COORDINATE_BASED and arch != "POD_MLP":
        return dict(status="not applicable (grid operator: needs a regular grid, cannot be queried at scattered points)")
    cap = args.max_samples
    r513, r257, r129 = Ref(f, "uniform/513", 1, cap), Ref(f, "uniform/257", 1, cap), Ref(f, "uniform/129", 1, cap)
    valid = r513.valid & r257.valid & r129.valid
    rows = np.nonzero(valid)[0]
    res = dict(status="ok", n_total=int(len(valid)), n_valid=int(len(rows)), n_skipped=int((~valid).sum()),
               points_per_sample=args.points, points_seed=args.points_seed, reference="uniform/513 solve + cubic spline",
               interpolation="scipy RectBivariateSpline kx=ky=3 (global bicubic interpolating spline)",
               margin="4 cells of the 513 grid from the plasma boundary")
    nt = norm.tensors(device)
    d = norm.d
    sur, i129, i257, i257n, conv, srcs = [], [], [], [], [], []
    if arch == "POD_MLP":
        res["pod_decode"] = ("cubic spline (kx=ky=3) of the decoded 129 field; its interpolation floor is "
                             "interpolation_error_separately.spline129_vs_spline513_at_points")
        dec = dict(zip(rows.tolist(), pod_decode129(net, P, rows, norm, device)))
    for r in rows:
        rng = np.random.default_rng([args.points_seed, int(r)])
        R5, Z5 = r513.R[r], r513.Z[r]
        pts = seeded_points(P["epsilon"][r], P["kappa"][r], P["delta"][r], R5, Z5,
                            4 * max(R5[1] - R5[0], Z5[1] - Z5[0]), args.points, rng)
        sp = lambda rf: RectBivariateSpline(rf.R[r], rf.Z[r], rf.psi[r].astype(np.float64), kx=3, ky=3)
        s513, s257, s129 = sp(r513), sp(r257), sp(r129)
        ref = s513.ev(pts[:, 0], pts[:, 1])
        i257.append(np.linalg.norm(s257.ev(pts[:, 0], pts[:, 1]) - ref) / np.linalg.norm(ref))
        i129.append(np.linalg.norm(s129.ev(pts[:, 0], pts[:, 1]) - ref) / np.linalg.norm(ref))
        # nodes check: spline(257) on the 513 nodes vs the 513 solve, restricted to >= margin interior nodes
        m = plasma_mask(P["epsilon"][r], P["kappa"][r], P["delta"][r], R5, Z5)
        interior = m.copy()
        for _ in range(4):                       # erode by 4 cells -> same margin as the points
            e = interior.copy()
            e[1:, :] &= interior[:-1, :]; e[:-1, :] &= interior[1:, :]
            e[:, 1:] &= interior[:, :-1]; e[:, :-1] &= interior[:, 1:]
            interior = e
        n257 = s257(R5, Z5)
        i257n.append(np.linalg.norm((n257 - r513.psi[r])[interior]) / np.linalg.norm(r513.psi[r].astype(np.float64)[interior]))
        # 513 solve's own discretization error (257 vs 513 on the shared nodes), same interior
        c = r513.psi[r][::2, ::2].astype(np.float64)
        m2 = interior[::2, ::2]
        conv.append(np.linalg.norm((r257.psi[r] - c)[m2]) / np.linalg.norm(c[m2]))
        # surrogate at the points
        if arch == "POD_MLP":
            pr = RectBivariateSpline(r129.R[r], r129.Z[r], dec[int(r)], kx=3, ky=3).ev(pts[:, 0], pts[:, 1])
            sur.append(np.linalg.norm(pr - ref) / np.linalg.norm(ref))
            srcs.append(P["source_split"][r])
            continue
        sc = (torch.tensor([[P[k][r] for k in SCALARS]], dtype=torch.float32, device=device) - nt["sm"]) / nt["ss"]
        x = torch.empty(1, len(pts), T.N_CH, device=device)
        x[..., :8] = sc[:, None, :]
        x[..., T.CH_R] = (torch.tensor(pts[:, 0], dtype=torch.float32, device=device) - d["R_mean"]) / d["R_std"]
        x[..., T.CH_Z] = (torch.tensor(pts[:, 1], dtype=torch.float32, device=device) - d["Z_mean"]) / d["Z_std"]
        x[..., T.CH_MASK] = 1.0
        with torch.no_grad():
            net.eval()
            pr = net(x)[..., 0].double().cpu().numpy()[0] * d["psi_scale"]
        sur.append(np.linalg.norm(pr - ref) / np.linalg.norm(ref))
        srcs.append(P["source_split"][r])
    sur, srcs = np.array(sur), np.array(srcs)
    res["surrogate_rel_l2"] = T.summ(sur)
    res["surrogate_rel_l2_by_source_split"] = split_summaries(sur, srcs)
    res["interpolation_error_separately"] = dict(
        spline257_vs_spline513_at_points=T.summ(i257), spline129_vs_spline513_at_points=T.summ(i129),
        spline257_vs_513_solve_on_513_nodes=T.summ(i257n),
        observed_order_129_to_257=float(np.log2(np.mean(i129) / np.mean(i257))) if np.mean(i257) > 0 else None,
        note=("interpolation error of the REFERENCE is upper-bounded by the 257 numbers (the 513 spline interpolates a grid 2x "
              "finer); surrogate error and interpolation error are separate numbers and must not be added blindly"))
    res["reference_solve_convergence_257_vs_513_interior"] = T.summ(conv)
    res["per_sample"] = dict(row=rows.tolist(), surrogate_rel_l2=np.round(sur, 7))
    return res


# =============================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True, help="checkpoints/gs_v2/<arch>_seed<seed>[_tag]/pretrain.pt")
    ap.add_argument("--data", default="data/gs_v2/resolution.h5")
    ap.add_argument("--out_dir", default="results/raw/gs_v2_resolution")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max_samples", type=int, default=None, help="first n of the 300 (debug)")
    ap.add_argument("--phys_n", type=int, default=100, help="physics metrics on this many samples spread over the set (0 = all)")
    ap.add_argument("--no_physics", action="store_true")
    ap.add_argument("--points", type=int, default=2000, help="random interior query points per sample")
    ap.add_argument("--points_seed", type=int, default=20261008)
    ap.add_argument("--verify_sha", action="store_true", help="hash the data files instead of trusting SHA256SUMS")
    ap.add_argument("--out_tag", default="", help="extra suffix for the output name (default: none)")
    args = ap.parse_args(argv)

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    ckpt = T.abs_path(args.ckpt)
    data = T.abs_path(args.data)
    name = os.path.basename(os.path.dirname(ckpt)) + (f"_{args.out_tag}" if args.out_tag else "")
    out_path = os.path.join(T.abs_path(args.out_dir), name + ".json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    arch, seed, sub = ck["arch"], ck["seed"], ck["subsample"]
    norm = T.Norm(ck["norm"])
    s_train = (128 // sub) + 1
    if arch == "POD_MLP":                                # the basis (POD_STATE) must exist before build_net
        T.POD_STATE["pod"] = torch.load(os.path.join(os.path.dirname(ckpt), "pod.pt"), map_location="cpu", weights_only=False)
    width = (ck.get("identity") or {}).get("width")      # --width runs (P3 capacity sweep)
    if width is not None:
        T.ARCH_WIDTH[arch] = width
    T.SYMMETRY["mode"] = (ck.get("identity") or {}).get("symmetry") or "none"   # P5 arms (sym_out assumes a Z-symmetric grid)
    net = T.build_net(arch, s_train).to(device)
    net.load_state_dict(ck["model"])
    net.eval()
    log(f"{name}: arch={arch} seed={seed} trained at {s_train}x{s_train} (subsample {sub}), n_train={ck.get('n_train')}, device={device}")

    D = dict(schema=SCHEMA, name=name, arch=arch, seed=seed, subsample=sub, trained_grid=s_train, n_train=ck.get("n_train"),
             checkpoint=dict(path=os.path.relpath(ckpt, T.ROOT), sha256=T.sha256_file(ckpt)),
             args=vars(args), started=datetime.now(timezone.utc).isoformat(timespec="seconds"), **T.git_info(), data_files={})
    if D["git_dirty"]:
        log("WARNING: git working tree has uncommitted tracked changes; git_sha does not fully describe the code")
    file_record(D, data, args.verify_sha)

    with h5py.File(data, "r") as f:
        cap = args.max_samples
        sl = slice(0, cap)
        fam_attr = json.loads(f.attrs["families"])
        assert {k: list(v) for k, v in fam_attr.items()} == FAMILIES, f"unexpected families {fam_attr}"
        P = {k: f["params/" + k][sl] for k in SCALARS}
        P["source_split"] = f["source_split"][sl].astype(str)
        P["source_index"] = f["source_index"][sl]
        n = len(P["epsilon"])
        # c_p, c_f of the equilibrium (not stored in resolution.h5): from the source split file
        g_phys = {k: np.full(n, np.nan) for k in T.PHYS_KEYS}
        mask_check = dict(n_checked=0, n_mismatch=0, max_abs_psi_diff=0.0)
        r129 = Ref(f, "uniform/129", 1, cap)
        ddir = os.path.dirname(data)
        for sp in sorted(set(P["source_split"])):
            src = os.path.join(ddir, sp + ".h5")
            file_record(D, src, args.verify_sha)
            sel = np.nonzero(P["source_split"] == sp)[0]
            idx = P["source_index"][sel]
            with h5py.File(src, "r") as fs:
                for k in T.PHYS_KEYS:
                    g_phys[k][sel] = fs["params/" + k][:][idx]
                chk = sel[:4]
                for j, r in zip(chk, idx[:4]):
                    pm_ = fs["mask"][r][::1, ::1].astype(bool)
                    mine = plasma_mask(P["epsilon"][j], P["kappa"][j], P["delta"][j], r129.R[j], r129.Z[j])
                    mask_check["n_checked"] += 1
                    mask_check["n_mismatch"] += int((pm_ != mine).sum() > 0)
                    mask_check["max_abs_psi_diff"] = max(mask_check["max_abs_psi_diff"],
                                                         float(np.nanmax(np.abs(fs["psi"][r].astype(np.float64) - r129.psi[j]))))
                    assert abs(fs["params/epsilon"][r] - P["epsilon"][j]) < 1e-12, "source_index does not match resolution.h5 params"
        D["mask_check"] = mask_check
        assert mask_check["n_mismatch"] == 0, f"rebuilt plasma mask differs from the stored mask: {mask_check}"
        if args.no_physics:
            phys_rows = set()
        else:
            idx_all = np.arange(n)
            phys_rows = set(idx_all.tolist() if args.phys_n in (0, None) or args.phys_n >= n
                            else np.unique(np.linspace(0, n - 1, args.phys_n).round().astype(int)).tolist())
        D["n_samples"] = int(n)
        D["samples_by_source_split"] = {s_: int((P["source_split"] == s_).sum()) for s_ in sorted(set(P["source_split"]))}

        # ---------- 1. cross-resolution
        cross = {}
        D["cross_resolution"] = cross
        D["notes"] = [
            "cross_resolution and arbitrary_points are SEPARATE capabilities; do not average or rank across them.",
            "floor = reference_convergence: the level's own solve vs the family's finest solve on shared nodes.",
            "uniform_subsampled_129 = exact strides of the uniform 129 solve; its floor is 129 vs 513 on the strided nodes.",
        ]
        specs = [(fam, lv, f"{fam}/{lv}", 1, f"{fam}/{max(lvs)}") for fam, lvs in FAMILIES.items() for lv in lvs]
        specs += [("uniform_subsampled_129", lv, "uniform/129", st, "uniform/513") for st, lv in STRIDES]
        finest_cache = {}

        def get_fine(group, stride):
            key = (group, stride)
            if key not in finest_cache:
                finest_cache.clear()
                finest_cache[key] = Ref(f, group, stride, cap)
            return finest_cache[key]

        for fam, lv, grp, st, fgrp in specs:
            t0 = time.time()
            Rr = Ref(f, grp, st, cap)
            fine = Rr if grp == fgrp and st == 1 else get_fine(fgrp, 1)
            cross.setdefault(fam, {})
            log(f"{fam} level {lv} ({grp}[::{st}]) ...")
            ent = eval_level(net, arch, device, norm, P, Rr, fine, phys_rows, g_phys, args, r129=r129)
            ent["is_native_training_resolution"] = bool(fam == "uniform_subsampled_129" and lv == s_train) or \
                bool(fam == "uniform" and lv == s_train)
            ent["wall_s"] = time.time() - t0
            cross[fam][str(lv)] = ent
            if ent.get("status") == "ok":
                log(f"  rel_l2_mask mean {ent['rel_l2_mask']['mean']:.4g} (floor "
                    f"{(ent['reference_convergence'].get('rel_l2_mask') or {}).get('mean')}) n={ent['rel_l2_mask']['n']} skipped={ent['n_skipped']}")
            del Rr
        nat = cross.get("uniform_subsampled_129", {}).get(str(s_train))
        D["native_reference"] = dict(note=f"training grid {s_train}x{s_train}, same 300 equilibria (exact stride of the uniform 129 solve)",
                                     result=nat)
        D["cross_resolution_summary_rel_l2_mask_mean"] = {
            fam: {lv: (e["rel_l2_mask"]["mean"] if e.get("status") == "ok" else e.get("status")) for lv, e in lvl.items()}
            for fam, lvl in cross.items()}

        # ---------- 2. arbitrary points
        log("arbitrary points ...")
        D["arbitrary_points"] = eval_points(net, arch, device, norm, P, f, args)
        if D["arbitrary_points"].get("status") == "ok":
            ap_ = D["arbitrary_points"]
            log(f"  surrogate {ap_['surrogate_rel_l2']['mean']:.4g}  interp(257) {ap_['interpolation_error_separately']['spline257_vs_spline513_at_points']['mean']:.3g}")

    D["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    blob = json.dumps(T.clean(D), indent=1, allow_nan=False).encode()
    T.atomic_write(out_path, lambda fh: fh.write(blob))
    log(f"DONE -> {out_path}")


if __name__ == "__main__":
    main()
