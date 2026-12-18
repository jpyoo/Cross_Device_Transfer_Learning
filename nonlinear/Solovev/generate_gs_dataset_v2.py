"""
Appeal-round GS dataset ("gs_v2"): nonlinear independent p'(psi) / FF'(psi), prescribed
current, continuously sampled (eps, kappa, delta) with a contiguous held-out
interpolation box and single-factor extrapolation regions, the eight named devices as
anchors, and a multi-resolution reference set. Implements items 1 and 3 of the
NCOMMS-26-049166 appeal letter (21 Sep 2026); solver = gs_solver_v2 (Shortley-Weller,
O(h^2), verified by verify_gs_solver_v2.py).

Design (ranges: docs/notes/2026-10-06-gs-dataset-range-provenance.md)
------
Geometry (Miller; R0 = 1):
  in-distribution (ID)   eps [0.25, 0.50]  kappa [1.0, 2.0]  delta [0.0, 0.55]
  interpolation box      eps [0.33, 0.42]  kappa [1.35, 1.65] delta [0.20, 0.35]  (excluded from ID)
  extrapolation, each a SINGLE-factor shift with the other two in the ID ranges:
    neg_delta   delta [-0.60, -0.05]
    low_aspect  eps   [0.55, 0.75]   (aspect ratio 1.33-1.82)
    high_kappa  kappa [2.10, 2.80]
    high_delta  delta [0.60, 0.75]
  anchors: the 8 shapes of the submitted paper (fixed geometry).
Profiles (identical distribution in every split, so geometry is the only shift):
  p' and FF' shapes (1 - x^alpha)^beta, independent: alpha in [1, 4], beta in [0.5, 3]
  (a design choice -- no documented exponent range exists; see the provenance note)
  current balance f_p = (current in the R p' term)/Ip in [0, 1.2]  (f_p > 1: FF' < 0)
  Ip = 1 (code units); q95 target in [2.8, 8] fixes the vacuum field F0 (does not affect psi)
  REF_FRAC of every split are flat-profile (beta = 0) analytic Solov'ev control samples.
Acceptance:
  hard (sample redrawn): Picard converged, rel. residual < 1e-8, current density
  >= 0 everywhere (no reversal; checked on the nodes AND analytically at the edge, see
  edge_reversal), F0 exists (F^2 > 0), axis inside.
  soft flag `in_operating_range` (stored, NOT used to reject, so the geometry shift
  is not confounded by geometry-dependent truncation of the profile distribution):
  beta_p [0.05, 2.0], li3 [0.4, 1.5], q0 [0.6, 3.0], p_peaking [1.2, 8].
Resolution set (item 3): subset of test samples re-solved directly on
  uniform  65, 129, 257, 513   (nested: ::2^k of 513 samples the same reference)
  uniform  97, 193, 385        (non-nested w.r.t. the 129 family; nested among themselves)
  shifted  129, 257, 513       (grid offset by (0.37, 0.21) x the 129 spacing; nested)
  stretched 129, 257, 513      (strength 0.6)
  Each family carries its own finer levels, so numerical convergence of every
  non-nested reference is checked without interpolation.

Output: data/gs_v2/<split>.h5 (+ manifest.json, README.md), results/tables/gs_v2_summary.csv.
Run:  python Solovev/generate_gs_dataset_v2.py [--scale 0.01] [--workers 22]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import h5py  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import qmc  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gs_solver_v2 import (MillerShape, GSOperator, uniform_grid, stretched_grid,  # noqa: E402
                          solve, diagnostics, shape_fn, shape_integral)

VERSION = "gs_v2.0"
S = 129
NX = 64                                   # x-points for the stored profile tables
X_TAB = np.linspace(0.0, 1.0, NX)
X_Q = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])

ID = dict(eps=(0.25, 0.50), kappa=(1.0, 2.0), delta=(0.0, 0.55))
INTERP = dict(eps=(0.33, 0.42), kappa=(1.35, 1.65), delta=(0.20, 0.35))
REGIONS = {
    "id": ID,
    "interp": INTERP,
    "neg_delta": dict(ID, delta=(-0.60, -0.05)),
    "low_aspect": dict(ID, eps=(0.55, 0.75)),
    "high_kappa": dict(ID, kappa=(2.10, 2.80)),
    "high_delta": dict(ID, delta=(0.60, 0.75)),
    "fp_shift": ID,   # ID geometry, PROFILE shift: f_p in FP_SHIFT (FF' < 0) vs FP_TRAIN
}
ANCHORS = [  # the submitted paper's shapes (gs_solver / generate_nonlinear_dataset.py)
    ("DIII_D_0", 0.3701607453924407, 1.55051, 0.427296),
    ("DIII_D_1", 0.370283489656626, 1.59757, 0.360779),
    ("DIII_D_ITER_Like_0", 0.3523952802359882, 1.1679, 0.08),
    ("ITER", 0.32, 1.7, 0.33),
    ("ITER_reactor", 0.428524156187955, 1.98, 0.216),
    ("KSTAR", 0.250642829184523, 1.81202744, 0.76286881),
    ("NSTX", 0.78, 2.0, 0.35),
    ("Spheromak", 0.95, 1.0, 0.2),
]
ALPHA, BETA, Q95 = (1.0, 4.0), (0.5, 3.0), (2.8, 8.0)
FP_TRAIN = (0.0, 1.0)     # every region except fp_shift: FF' >= 0 (paramagnetic)
FP_SHIFT = (1.0, 1.3)     # fp_shift region only: FF' < 0 (diamagnetic) -- a profile-family shift
REF_FRAC = 0.05
RESID_MAX = 1e-8
OPRANGE = dict(beta_p=(0.05, 2.0), li3=(0.4, 1.5), q0=(0.6, 3.0), p_peaking=(1.2, 8.0))

# split name -> (region or anchor, n) ; multiplied by --scale
# split name -> (region, n); multiplied by --scale. Every TARGET region has an adaptation
# pool (few-shot / from-scratch training, with fixed nested subsets stored in-file) and a
# disjoint test set, so "target samples needed to reach a threshold" is measurable there.
TARGETS = ("interp", "neg_delta", "low_aspect", "high_kappa", "high_delta", "fp_shift")
N_ADAPT, N_TARGET_TEST = 2500, 500
SPLITS = {"id_train": ("id", 20000), "id_test": ("id", 2000)}
for _t in TARGETS:
    SPLITS[f"{_t}_adapt"] = (_t, N_ADAPT)
    SPLITS[f"{_t}_test"] = (_t, N_TARGET_TEST)
SUBSET_N = (10, 100, 1000)    # nested within each draw: N10 c N100 c N1000
SUBSET_DRAWS = 5
N_ANCHOR = 1200        # per device: first 1000 train / last 200 test (stored as is_test)
N_ANCHOR_TEST = 200
RES_PER_SPLIT = {"id_test": 100, "interp_test": 75, "neg_delta_test": 25, "low_aspect_test": 25,
                 "high_kappa_test": 25, "high_delta_test": 25, "fp_shift_test": 25}
RES_FAMILIES = {
    "uniform": [65, 129, 257, 513],
    "uniform_nonnested": [97, 193, 385],
    "shifted": [129, 257, 513],
    "stretched": [129, 257, 513],
}
SEED = 20261006


def in_box(e, k, d, box):
    return (box["eps"][0] <= e <= box["eps"][1] and box["kappa"][0] <= k <= box["kappa"][1]
            and box["delta"][0] <= d <= box["delta"][1])


def interp_box_distance(e, k, d):
    """Signed distance from (e, k, d) to the interpolation box, each axis scaled by the
    ID range width: < 0 inside (depth below the nearest face), > 0 outside. Lets
    interpolation error be reported against distance to training data."""
    q = [(e, "eps"), (k, "kappa"), (d, "delta")]
    o = [max(INTERP[a][0] - v, v - INTERP[a][1]) / (ID[a][1] - ID[a][0]) for v, a in q]
    out = np.sqrt(sum(max(x, 0.0) ** 2 for x in o))
    return float(out if out > 0 else max(o))


def region_membership(e, k, d):
    """Names of the region boxes containing a shape (anchors: role documentation)."""
    return [name for name, box in REGIONS.items() if name != "fp_shift" and in_box(e, k, d, box)]


def lerp(u, r):
    return r[0] + u * (r[1] - r[0])


def candidate_stream(region, seed, fixed_geom=None):
    """Infinite stream of candidate parameter dicts (scrambled Sobol, 10-D)."""
    sob = qmc.Sobol(d=10, scramble=True, seed=seed)
    rng = np.random.default_rng([seed, 7])   # distinct from every chunk's Sobol seed
    while True:
        for u in sob.random(1024):
            if fixed_geom is None:
                box = REGIONS[region]
                e, k, d = lerp(u[0], box["eps"]), lerp(u[1], box["kappa"]), lerp(u[2], box["delta"])
                if region in ("id", "fp_shift") and in_box(e, k, d, INTERP):
                    continue
            else:
                e, k, d = fixed_geom
            ref = rng.random() < REF_FRAC
            yield dict(epsilon=e, kappa=k, delta=d, is_reference=ref,
                       alpha_p=lerp(u[3], ALPHA), beta_p=0.0 if ref else lerp(u[4], BETA),
                       alpha_f=lerp(u[5], ALPHA), beta_f=0.0 if ref else lerp(u[6], BETA),
                       f_p=lerp(u[7], FP_SHIFT if region == "fp_shift" else FP_TRAIN),
                       q95_target=lerp(u[8], Q95))


def edge_reversal(p, c_p, c_f):
    """Grid-independent current-reversal test. With c_f < 0 (f_p > 1) the source
    c_p R^2 s_p(x) + c_f s_f(x) can go negative in a layer at the edge thinner than one
    grid cell (e.g. whenever beta_p > beta_f, since s ~ (alpha (1-x))^beta as x -> 1),
    which a node-based check at 129^2 misses (found when finer grids rejected such
    samples). Check analytically at the plasma's smallest R (worst case, c_p >= 0)
    on a dense x grid clustered at the edge, plus the x -> 1 asymptote."""
    if c_f >= 0:
        return False
    Rmin2 = (1.0 - p["epsilon"]) ** 2
    ap, bp, af, bf = p["alpha_p"], p["beta_p"], p["alpha_f"], p["beta_f"]
    x = np.concatenate([np.linspace(0.0, 0.99, 2000), 1.0 - np.logspace(-2, -12, 400)])
    if np.min(c_p * Rmin2 * shape_fn(x, ap, bp) + c_f * shape_fn(x, af, bf)) < 0:
        return True
    if bp > bf:                                    # edge limit: the negative term decays slower
        return True
    if bp == bf and c_p * Rmin2 * ap ** bp + c_f * af ** bf < 0:
        return True
    return False


def run_one(p, grid_kind="uniform", s=S, keep_full=True):
    """Solve + diagnose one candidate. Returns (record, None) or (None, reason)."""
    try:
        shape = MillerShape(p["epsilon"], p["kappa"], p["delta"])
        if grid_kind in ("uniform", "uniform_nonnested"):
            R, Z = uniform_grid(shape, s)
        elif grid_kind == "shifted":
            # offset fixed in ABSOLUTE terms (0.37, 0.21 of the 129-grid spacing) so the
            # shifted family is nested across levels: 257 and 513 contain every 129 node
            fac = (s - 1) / (S - 1)
            R, Z = uniform_grid(shape, s, shift=(0.37 * fac, 0.21 * fac))
        else:
            R, Z = stretched_grid(shape, s, strength=0.6)
        op = GSOperator(shape, R, Z)
        prof = {k: p[k] for k in ("alpha_p", "beta_p", "alpha_f", "beta_f")}
        sol = solve(op, prof, ip=1.0, f_p=p["f_p"])
    except Exception as ex:  # noqa: BLE001
        return None, f"exception:{type(ex).__name__}"
    if not sol["converged"]:
        return None, "not_converged"
    if not sol["rel_residual"] < RESID_MAX:
        return None, "residual"
    if sol["source"].min() < 0 or edge_reversal(p, sol["c_p"], sol["c_f"]):
        return None, "current_reversal"
    if not (sol["psi_a"] < 0 and np.isfinite(sol["psi_RR"])):
        return None, "axis"
    dg = diagnostics(op, sol, prof, q95_target=p["q95_target"], x_q=X_Q)
    if not np.isfinite(dg["F0"]) or not dg["F2_min"] > 0:
        return None, "no_F0"
    if not keep_full:
        return dict(psi=sol["psi"].astype(np.float32), R=op.R, Z=op.Z,
                    psi_a=sol["psi_a"], iterations=sol["iterations"],
                    rel_residual=sol["rel_residual"], beta_p=dg["beta_p"], li3=dg["li3"],
                    q0=dg["q0"], q95=dg["q95"], F0=dg["F0"], R_axis=sol["R_a"]), None
    cp, cf, psi_a = sol["c_p"], sol["c_f"], sol["psi_a"]
    ap, bp, af, bf = prof["alpha_p"], prof["beta_p"], prof["alpha_f"], prof["beta_f"]
    in_range = all(lo <= dg[k] <= hi for k, (lo, hi) in OPRANGE.items())
    rec = dict(
        p, psi=sol["psi"].astype(np.float32), mask=op.mask, R=op.R, Z=op.Z,
        c_p=cp, c_f=cf, psi_axis=psi_a, R_axis=sol["R_a"], Z_axis=sol["Z_a"],
        shafranov_shift=sol["R_a"] - 1.0, iterations=sol["iterations"],
        rel_residual=sol["rel_residual"],
        dpdpsi=(-cp * shape_fn(X_TAB, ap, bp)).astype(np.float32),        # mu0 dp/dpsi (code units)
        ffprime=(-cf * shape_fn(X_TAB, af, bf)).astype(np.float32),       # F dF/dpsi
        A_p=(cp * shape_fn(X_TAB, ap, bp)).astype(np.float32),            # source tables, Delta*psi = R^2 A_p + A_F
        A_F=(cf * shape_fn(X_TAB, af, bf)).astype(np.float32),
        pressure=(-cp * psi_a * shape_integral(X_TAB, ap, bp)).astype(np.float32),
        F2=(dg["F0"] ** 2 - 2 * cf * psi_a * shape_integral(X_TAB, af, bf)).astype(np.float32),
        q_profile=dg["q_profile"].astype(np.float32),
        in_operating_range=in_range, beta_p_exp=p["beta_p"], poloidal_beta=dg["beta_p"],
        interp_box_distance=interp_box_distance(p["epsilon"], p["kappa"], p["delta"]),
        **{k: dg[k] for k in ("li1", "li3", "q0", "q95", "F0", "p_axis", "p_peaking",
                              "area", "volume", "perimeter", "ip_check")},
    )
    return rec, None


def _work(args):
    """Worker: consume candidates (in order) until `n` are accepted."""
    region, seed, n, fixed_geom = args
    out, reasons, tried = [], {}, 0
    for p in candidate_stream(region, seed, fixed_geom):
        tried += 1
        rec, why = run_one(p)
        if rec is None:
            reasons[why] = reasons.get(why, 0) + 1
            if tried > 20 * n + 100:
                raise RuntimeError(f"{region}: acceptance collapsed {reasons}")
            continue
        out.append(rec)
        if len(out) == n:
            return out, reasons, tried


SCALAR_KEYS = ("epsilon", "kappa", "delta", "alpha_p", "alpha_f", "beta_f", "f_p",
               "q95_target", "is_reference", "c_p", "c_f", "psi_axis", "R_axis", "Z_axis",
               "shafranov_shift", "iterations", "rel_residual", "li1", "li3", "q0",
               "q95", "F0", "p_axis", "p_peaking", "area", "volume", "perimeter", "ip_check",
               "in_operating_range")
ARRAY_KEYS = ("psi", "mask", "R", "Z", "dpdpsi", "ffprime", "A_p", "A_F", "pressure", "F2", "q_profile")


def write_h5(path, recs, attrs, extra=None):
    with h5py.File(path, "w") as f:
        for k, v in attrs.items():
            f.attrs[k] = json.dumps(v) if isinstance(v, (dict, list, tuple)) else v
        comp = dict(compression="gzip", compression_opts=4, shuffle=True)
        for k in ARRAY_KEYS:
            arr = np.stack([r[k] for r in recs])
            f.create_dataset(k, data=arr, chunks=(1,) + arr.shape[1:] if arr.ndim == 3 else True, **comp)
        g = f.create_group("params")
        for k in SCALAR_KEYS:
            g.create_dataset(k, data=np.array([r[k] for r in recs]))
        g.create_dataset("beta_p_exponent", data=np.array([r["beta_p_exp"] for r in recs]))
        g.create_dataset("poloidal_beta", data=np.array([r["poloidal_beta"] for r in recs]))
        g.create_dataset("interp_box_distance", data=np.array([r["interp_box_distance"] for r in recs]))
        f.create_dataset("x_table", data=X_TAB)
        f.create_dataset("x_q", data=X_Q)
        if extra:
            for k, v in extra.items():
                f.create_dataset(k, data=v)


def parallel_generate(pool, region, n, seed, workers, fixed_geom=None):
    chunk = 50  # fixed (not worker-dependent) so the sample set is reproducible for any --workers
    jobs, left, k = [], n, 0
    while left > 0:
        m = min(chunk, left)
        jobs.append((region, seed * 1000 + k, m, fixed_geom))
        left -= m; k += 1
    recs, reasons, tried = [], {}, 0
    for out, rs, t in pool.imap(_work, jobs):
        recs += out; tried += t
        for a, b in rs.items():
            reasons[a] = reasons.get(a, 0) + b
    return recs, reasons, tried


def git_info():
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "Solovev/gs_solver_v2.py",
                                         "Solovev/generate_gs_dataset_v2.py"], text=True).strip()
        return sha, bool(dirty)
    except Exception:  # noqa: BLE001
        return "unknown", True


def config_dict():
    return dict(version=VERSION, S=S, NX=NX, X_Q=X_Q.tolist(), REGIONS=REGIONS, ANCHORS=ANCHORS,
                ALPHA=ALPHA, BETA=BETA, FP_TRAIN=FP_TRAIN, FP_SHIFT=FP_SHIFT, Q95=Q95,
                TARGETS=TARGETS, N_ADAPT=N_ADAPT, N_TARGET_TEST=N_TARGET_TEST, SUBSET_N=SUBSET_N,
                SUBSET_DRAWS=SUBSET_DRAWS, REF_FRAC=REF_FRAC, RESID_MAX=RESID_MAX,
                OPRANGE=OPRANGE, SPLITS=SPLITS, N_ANCHOR=N_ANCHOR, N_ANCHOR_TEST=N_ANCHOR_TEST,
                RES_PER_SPLIT=RES_PER_SPLIT, RES_FAMILIES=RES_FAMILIES, SEED=SEED)


def _res_work(args):
    p, families = args
    out = {}
    for fam, levels in families.items():
        for s in levels:
            rec, why = run_one(p, grid_kind=fam, s=s, keep_full=False)
            out[(fam, s)] = rec if rec is not None else why
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--out", default="data/gs_v2")
    ap.add_argument("--skip-resolution", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = config_dict()
    cfg_hash = "sha256:" + hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    sha, dirty = git_info()
    base_attrs = dict(version=VERSION, git_sha=sha, git_dirty=dirty, config_hash=cfg_hash, scale=a.scale)
    summary, t0 = [], time.time()

    with Pool(a.workers) as pool:
        test_params = {}
        for i, (split, (region, n)) in enumerate(SPLITS.items()):
            n = max(4, int(round(n * a.scale)))
            recs, reasons, tried = parallel_generate(pool, region, n, SEED + 17 * (i + 1), a.workers)
            extra = None
            if split.endswith("_adapt"):
                extra = {}
                for draw in range(SUBSET_DRAWS):
                    perm = np.random.default_rng([SEED, i, draw]).permutation(len(recs))
                    for nsub in SUBSET_N:
                        if nsub <= len(recs):
                            extra[f"subsets/draw{draw}/N{nsub}"] = np.sort(perm[:nsub])
            write_h5(os.path.join(a.out, f"{split}.h5"), recs,
                     dict(base_attrs, split=split, region=region, box=REGIONS[region],
                          f_p_range=FP_SHIFT if region == "fp_shift" else FP_TRAIN,
                          attempts=tried, rejections=reasons), extra=extra)
            test_params[split] = recs
            summary.append(_summ(split, region, recs, tried, reasons))
            print(f"[{time.time()-t0:7.1f}s] {split:16s} n={len(recs):6d} tried={tried:6d} "
                  f"rej={reasons} in_op_range={np.mean([r['in_operating_range'] for r in recs]):.2f}",
                  flush=True)

        anchor_recs = []
        n_anchor = max(4, int(round(N_ANCHOR * a.scale)))
        n_atest = max(2, int(round(N_ANCHOR_TEST * a.scale)))
        for j, (name, e, k, d) in enumerate(ANCHORS):
            recs, reasons, tried = parallel_generate(pool, name, n_anchor, SEED + 1000 + j, a.workers,
                                                     fixed_geom=(e, k, d))
            for m, r in enumerate(recs):
                r["device"] = name
                r["is_test"] = m >= n_anchor - n_atest
            anchor_recs += recs
            summary.append(_summ(f"anchor:{name}", "anchor", recs, tried, reasons))
            print(f"[{time.time()-t0:7.1f}s] anchor {name:18s} n={len(recs)} tried={tried} rej={reasons}",
                  flush=True)
        write_h5(os.path.join(a.out, "anchors.h5"), anchor_recs,
                 dict(base_attrs, split="anchors", anchors=ANCHORS,
                      anchor_regions={n: region_membership(e, k, d) for n, e, k, d in ANCHORS}),
                 extra=dict(device=np.array([r["device"] for r in anchor_recs], dtype="S24"),
                            is_test=np.array([r["is_test"] for r in anchor_recs])))

        if not a.skip_resolution:
            sel, src = [], []
            for split, m in RES_PER_SPLIT.items():
                m = max(1, int(round(m * a.scale)))
                for idx in range(min(m, len(test_params[split]))):
                    r = test_params[split][idx]
                    p = {k: r[k] for k in ("epsilon", "kappa", "delta", "alpha_p", "alpha_f", "beta_f",
                                           "f_p", "q95_target", "is_reference")}
                    p["beta_p"] = r["beta_p_exp"]
                    sel.append(p); src.append((split, idx))
            results = pool.map(_res_work, [(p, RES_FAMILIES) for p in sel], chunksize=1)
            with h5py.File(os.path.join(a.out, "resolution.h5"), "w") as f:
                for k, v in dict(base_attrs, split="resolution", families=RES_FAMILIES).items():
                    f.attrs[k] = json.dumps(v) if isinstance(v, (dict, list, tuple)) else v
                f.create_dataset("source_split", data=np.array([s for s, _ in src], dtype="S24"))
                f.create_dataset("source_index", data=np.array([i for _, i in src]))
                g = f.create_group("params")
                for k in sel[0]:
                    g.create_dataset(k if k != "beta_p" else "beta_p_exponent", data=np.array([p[k] for p in sel]))
                n_fail = 0
                for fam, levels in RES_FAMILIES.items():
                    for s in levels:
                        recs = [r[(fam, s)] for r in results]
                        ok = np.array([isinstance(r, dict) for r in recs])
                        n_fail += int((~ok).sum())
                        h = f.create_group(f"{fam}/{s}")
                        h.create_dataset("ok", data=ok)
                        h.create_dataset("fail_reason", data=np.array(["" if o else str(r) for r, o in zip(recs, ok)], dtype="S32"))
                        nan_field = np.full((s, s), np.nan, np.float32)
                        h.create_dataset("psi", data=np.stack([r["psi"] if o else nan_field for r, o in zip(recs, ok)]),
                                         chunks=(1, s, s), compression="gzip", compression_opts=4, shuffle=True)
                        h.create_dataset("R", data=np.stack([r["R"] if o else np.full(s, np.nan) for r, o in zip(recs, ok)]))
                        h.create_dataset("Z", data=np.stack([r["Z"] if o else np.full(s, np.nan) for r, o in zip(recs, ok)]))
                        for k in ("psi_a", "iterations", "rel_residual", "beta_p", "li3", "q0", "q95", "F0", "R_axis"):
                            h.create_dataset(k, data=np.array([r[k] if o else np.nan for r, o in zip(recs, ok)]))
            print(f"[{time.time()-t0:7.1f}s] resolution set: {len(sel)} samples x "
                  f"{sum(len(v) for v in RES_FAMILIES.values())} grids, failures={n_fail}", flush=True)

    manifest = dict(base_attrs, config=cfg, generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                    wall_seconds=time.time() - t0, splits=summary)
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    import csv
    os.makedirs("results/tables", exist_ok=True)
    if a.scale == 1.0:
        with open("results/tables/gs_v2_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader(); w.writerows(summary)
    print(f"done in {time.time()-t0:.0f}s -> {a.out}")


def _summ(split, region, recs, tried, reasons):
    col = lambda k: np.array([r[k] for r in recs], float)  # noqa: E731
    q = lambda k: f"{np.percentile(col(k), 5):.3g}..{np.percentile(col(k), 95):.3g}"  # noqa: E731
    return dict(split=split, region=region, n=len(recs), attempts=tried,
                accept_rate=round(len(recs) / tried, 4), rejections=json.dumps(reasons),
                n_reference=int(col("is_reference").sum()),
                in_operating_range=round(float(col("in_operating_range").mean()), 4),
                poloidal_beta_p5_p95=q("poloidal_beta"), li3_p5_p95=q("li3"), q0_p5_p95=q("q0"),
                shafranov_p5_p95=q("shafranov_shift"), max_rel_residual=float(col("rel_residual").max()))


if __name__ == "__main__":
    main()
