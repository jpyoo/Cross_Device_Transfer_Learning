"""
Generate the revision's nonlinear-profile GS dataset (row 2 of
docs/notes/2026-09-07-reviewer-response-plan.md), at the protocol fixed in
docs/notes/2026-09-12-campaign-plan.md:

  * 8 device shapes (the same ones the submitted paper uses)
  * per device: N_NONLINEAR current-normalized samples with independently
    varying EFIT-style nonlinear p'(psi) and FF'(psi), plus N_LINEAR_REF exact
    Solov'ev samples kept as a separate, evaluation-only "exact controlled
    reference case"
  * every sample solved ONCE at S x S (128 x 128); coarser training grids are
    exact subsamples (::2 -> 64, ::4 -> 32) so a model trained coarse and
    evaluated fine is compared against the same underlying equilibrium
  * the train/test split is decided HERE and stored (`is_test`), so every
    downstream script uses one split -- nothing re-splits

Run (base env is fine, pure numpy/scipy):
    python Solovev/generate_nonlinear_dataset.py

Output: data/nonlinear_gs/<device>.npz (git-ignored; ~90 MB each as float32)
        results/tables/nonlinear_gs_dataset_summary.csv
        data/nonlinear_gs/manifest.json  (seed, sizes, ranges, git SHA)

Per-device file contents
    sol          (N, S, S) float32   full psi(R,Z), 0 outside the plasma
    R, Z         (S,)                grid coordinates (carry these; do not
                                     re-derive with linspace after subsampling)
    epsilon, kappa, delta, M1, M2    device shape and its geometric current moments
    is_reference (N,) bool           True = exact Solov'ev (beta=0) sample
    is_test      (N,) bool           True = held out from training. All reference
                                     samples are test (evaluation-only); of the
                                     nonlinear samples, N_TEST are test.
    coeff        (N, 2*NPSI)         p'(psi_N), FF'(psi_N) on NPSI points of
                                     psi_N in [0,1] (0=edge, 1=axis), concatenated
    amp_p, amp_f, alpha_p, beta_p, alpha_f, beta_f  (N,)  achieved profile
                                     parameters (amp_* AFTER current normalization)
    ip           (N,)                total current, integral(J_phi) (mu0=1)
    iterations, rel_residual (N,)    solver diagnostics

Current normalization (why amp_p/amp_f are "achieved", not "sampled"): a real
reconstruction code rescales p'/FF' so integral(J_phi) matches the measured
plasma current. Here a direction (amp_p_dir, amp_f_dir) and shape exponents
are sampled, the equation solved once, and the whole solution rescaled --
exactly, see gs_solver.solve_with_target_current -- to a target Ip drawn from
the same A ~ Uniform(A_RANGE) law the reference family obeys
(Ip = A*M1 + (1-A)*M2). Nonlinear and reference samples therefore share one
physically consistent current scale per device.
"""

import csv
import json
import os
import subprocess

import numpy as np

from gs_solver import (DeviceOperator, solve_with_target_current,
                       geometric_current_moments, profile_shape)

DEVICES = [
    ("DIII_D_0", 0.3701607453924407, 1.55051, 0.427296),
    ("DIII_D_1", 0.370283489656626, 1.59757, 0.360779),
    ("DIII_D_ITER_Like_0", 0.3523952802359882, 1.1679, 0.08),
    ("ITER", 0.32, 1.7, 0.33),
    ("ITER_reactor", 0.428524156187955, 1.98, 0.216),
    ("KSTAR", 0.250642829184523, 1.81202744, 0.76286881),
    ("NSTX", 0.78, 2.0, 0.35),
    ("Spheromak", 0.95, 1.0, 0.2),
]

# Native solve resolution. ODD on purpose: linspace(-z, z, 129) contains Z=0 and
# index i mirrors to 128-i, so ::2 (65 points) and ::4 (33 points) are exact,
# symmetric sub-grids. With an even count (128 -> 64 -> 32, the submitted paper's
# convention) no point sits at Z=0 and the subsampled grid is NOT mirror-symmetric --
# a subsampled reference field then shows a spurious 4-12% up-down asymmetry, which
# would have contaminated the row-8 symmetry and row-4 resolution experiments.
S = 129
NPSI = 64                 # points for the discretized p'(psi_N), FF'(psi_N) inputs
N_NONLINEAR = 1200        # 1000 train + N_TEST test, the paper's budget
N_TEST = 200
N_LINEAR_REF = 200        # exact Solov'ev, evaluation-only
A_RANGE = (-0.2, 1.0)     # the original generate_solov_data 'A' range; also sets target Ip
AMP_RANGE = (-1.0, 1.0)   # direction only -- magnitude is set by current normalization
ALPHA_RANGE = (0.5, 3.0)
BETA_RANGE = (0.5, 4.0)
REL_RESIDUAL_REJECT = 1e-4
MAX_DIRECTION_RETRIES = 4
SAMPLE_SEED = 0
SPLIT_SEED = 100          # the paper's data_random_state
OUT_DIR = "data/nonlinear_gs"


def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def sample_linear(rng):
    A = rng.uniform(*A_RANGE)
    return dict(amp_p=A, amp_f=1.0 - A, alpha_p=1.0, beta_p=0.0, alpha_f=1.0, beta_f=0.0)


def sample_nonlinear_direction(rng):
    return dict(
        amp_p_dir=rng.uniform(*AMP_RANGE), amp_f_dir=rng.uniform(*AMP_RANGE),
        alpha_p=rng.uniform(*ALPHA_RANGE), beta_p=rng.uniform(*BETA_RANGE),
        alpha_f=rng.uniform(*ALPHA_RANGE), beta_f=rng.uniform(*BETA_RANGE),
    )


def accept(res):
    return (res is not None and np.isfinite(res["rel_residual"])
            and res["rel_residual"] <= REL_RESIDUAL_REJECT)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs("results/tables", exist_ok=True)
    rng = np.random.default_rng(SAMPLE_SEED)
    psi_n_grid = np.linspace(0.0, 1.0, NPSI)
    summary_rows = []

    for name, epsilon, kappa, delta in DEVICES:
        print(f"\n=== {name} (eps={epsilon:.4f}, kappa={kappa:.4f}, delta={delta:.4f}) ===", flush=True)
        op = DeviceOperator(epsilon, kappa, delta, S)
        M1, M2 = geometric_current_moments(epsilon, kappa, delta, S)

        records = []  # dicts with psi + params
        n_attempts = {"linear": 0, "nonlinear": 0}
        n_rejected = {"linear": 0, "nonlinear": 0}

        def solve_one(kind):
            if kind == "linear":
                p = sample_linear(rng)
                res = solve_with_target_current(
                    epsilon, kappa, delta, S, p["amp_p"], p["amp_f"],
                    p["alpha_p"], p["beta_p"], p["alpha_f"], p["beta_f"],
                    ip_target=p["amp_p"] * M1 + p["amp_f"] * M2, op=op)
                return res, p
            for _ in range(MAX_DIRECTION_RETRIES):
                d = sample_nonlinear_direction(rng)
                a_like = rng.uniform(*A_RANGE)
                res = solve_with_target_current(
                    epsilon, kappa, delta, S, d["amp_p_dir"], d["amp_f_dir"],
                    d["alpha_p"], d["beta_p"], d["alpha_f"], d["beta_f"],
                    ip_target=a_like * M1 + (1.0 - a_like) * M2, op=op)
                if res is not None:
                    p = dict(amp_p=res["amp_p"], amp_f=res["amp_f"], alpha_p=d["alpha_p"],
                             beta_p=d["beta_p"], alpha_f=d["alpha_f"], beta_f=d["beta_f"])
                    return res, p
            return None, None

        for kind, n_target in (("linear", N_LINEAR_REF), ("nonlinear", N_NONLINEAR)):
            kept = 0
            while kept < n_target:
                n_attempts[kind] += 1
                if n_attempts[kind] > int(1.5 * n_target) + 50:
                    raise RuntimeError(f"{name}/{kind}: too many rejections ({n_rejected[kind]})")
                res, p = solve_one(kind)
                if not accept(res):
                    n_rejected[kind] += 1
                    continue
                records.append(dict(kind=kind, psi=res["psi"].astype(np.float32), ip=res["ip"],
                                    iterations=res["iterations"], rel_residual=res["rel_residual"], **p))
                kept += 1
            print(f"  {kind}: kept {kept}, rejected {n_rejected[kind]} of {n_attempts[kind]} attempts", flush=True)

        n = len(records)
        is_ref = np.array([r["kind"] == "linear" for r in records])
        is_test = is_ref.copy()  # every reference sample is evaluation-only
        nl_idx = np.where(~is_ref)[0]
        perm = np.random.default_rng(SPLIT_SEED).permutation(nl_idx)
        is_test[perm[:N_TEST]] = True

        coeff = np.stack([
            np.concatenate([r["amp_p"] * profile_shape(psi_n_grid, r["alpha_p"], r["beta_p"]),
                            r["amp_f"] * profile_shape(psi_n_grid, r["alpha_f"], r["beta_f"])])
            for r in records]).astype(np.float32)

        out = dict(
            sol=np.stack([r["psi"] for r in records]), R=op.R, Z=op.Z,
            epsilon=epsilon, kappa=kappa, delta=delta, M1=M1, M2=M2,
            is_reference=is_ref, is_test=is_test, coeff=coeff,
            **{k: np.array([r[k] for r in records]) for k in
               ("amp_p", "amp_f", "alpha_p", "beta_p", "alpha_f", "beta_f", "ip", "iterations", "rel_residual")},
        )
        path = os.path.join(OUT_DIR, f"{name}.npz")
        np.savez(path, **out)
        print(f"  wrote {path}: sol{out['sol'].shape}  train={int((~is_test).sum())} "
              f"test(nonlinear)={int((is_test & ~is_ref).sum())} reference={int(is_ref.sum())}", flush=True)
        summary_rows.append(dict(device=name, epsilon=epsilon, kappa=kappa, delta=delta, S=S,
                                 dR=float(op.dR), dZ=float(op.dZ), n_interior_nodes=int(op.mask.sum()),
                                 n_train=int((~is_test).sum()), n_test_nonlinear=int((is_test & ~is_ref).sum()),
                                 n_reference=int(is_ref.sum()),
                                 rejected_nonlinear=n_rejected["nonlinear"], rejected_linear=n_rejected["linear"],
                                 ip_min=float(out["ip"].min()), ip_max=float(out["ip"].max()),
                                 max_rel_residual=float(out["rel_residual"].max())))

    with open("results/tables/nonlinear_gs_dataset_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader(); w.writerows(summary_rows)
    manifest = dict(git_sha=git_sha(), S=S, NPSI=NPSI, N_NONLINEAR=N_NONLINEAR, N_TEST=N_TEST,
                    N_LINEAR_REF=N_LINEAR_REF, A_RANGE=A_RANGE, AMP_RANGE=AMP_RANGE, ALPHA_RANGE=ALPHA_RANGE,
                    BETA_RANGE=BETA_RANGE, REL_RESIDUAL_REJECT=REL_RESIDUAL_REJECT,
                    SAMPLE_SEED=SAMPLE_SEED, SPLIT_SEED=SPLIT_SEED, devices=[d[0] for d in DEVICES])
    with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("\nWrote results/tables/nonlinear_gs_dataset_summary.csv and data/nonlinear_gs/manifest.json")


if __name__ == "__main__":
    main()
