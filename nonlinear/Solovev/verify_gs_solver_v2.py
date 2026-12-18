"""
Verification of gs_solver_v2 (must pass before any dataset is trusted; CLAUDE.md rule 6).

Test 1 -- exact analytic solutions (linear operator + boundary treatment).
  psi_e = c1 R^4/8 + c2 Z^2/2 + c3 (R^4 - 4 R^2 Z^2) + c4 R^2 + c5 (R^2 ln R - Z^2) + c6
  satisfies Delta* psi_e = c1 R^2 + c2 exactly (Solov'ev particular + homogeneous
  solutions). Solved with Dirichlet data g = psi_e on the exact Miller boundary, so
  the only error is discretization. Expect observed order ~2 on uniform, shifted
  and stretched grids, for conventional, negative-delta, high-delta and low-aspect shapes.

Test 2 -- nonlinear self-convergence (psi = 0 boundary, constrained Ip and f_p).
  Nested odd grids 65 < 129 < 257 < 513 share nodes; compare on the 65 nodes
  against 513, and the scalar diagnostics (psi_a, beta_p, li3, q95, axis).

Test 3 -- diagnostic convergence against s=1025 (added after the math-auditor pass):
  q0, q95-derived F0, beta_p, li3, psi_a, R_axis on uniform and shifted grids, for a
  smooth-edge profile (beta=1.8), an edge-singular profile (beta=0.5; expected order
  ~1 + beta) and a flat profile in constrained (Ip, f_p) mode (exercises the quadrature).

Test 4 -- Miller column solve near |delta| -> sin(1): boundary residual must stay tiny.

Run: python Solovev/verify_gs_solver_v2.py  -> results/tables/gs_solver_v2_verification.csv
"""
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gs_solver_v2 import (MillerShape, GSOperator, uniform_grid, stretched_grid,  # noqa: E402
                          solve, diagnostics)

SHAPES = {
    "conventional": (0.32, 1.7, 0.33),
    "neg_delta": (0.33, 1.5, -0.6),
    "high_delta": (0.30, 1.8, 0.80),
    "low_aspect": (0.78, 2.1, 0.45),
    "high_kappa": (0.35, 2.6, 0.3),
}
C = dict(c1=0.7, c2=0.4, c3=0.05, c4=-0.3, c5=0.2, c6=0.1)


def psi_exact(R, Z):
    return (C["c1"] * R ** 4 / 8 + C["c2"] * Z ** 2 / 2 + C["c3"] * (R ** 4 - 4 * R ** 2 * Z ** 2)
            + C["c4"] * R ** 2 + C["c5"] * (R ** 2 * np.log(R) - Z ** 2) + C["c6"])


FLAT = dict(alpha_p=1.0, beta_p=0.0, alpha_f=1.0, beta_f=0.0)
PROF = dict(alpha_p=1.6, beta_p=1.8, alpha_f=2.5, beta_f=1.2)


def grid(kind, shape, s):
    if kind == "uniform":
        return uniform_grid(shape, s)
    if kind == "shifted":
        return uniform_grid(shape, s, shift=(0.37, 0.21))
    return stretched_grid(shape, s, strength=0.6)


def main():
    rows = []
    print("Test 1: exact solutions, max-norm error / max|psi_e|")
    for name, (e, k, d) in SHAPES.items():
        shape = MillerShape(e, k, d)
        for kind in ("uniform", "shifted", "stretched"):
            errs = []
            for s in (33, 65, 129, 257, 513):
                op = GSOperator(shape, *grid(kind, shape, s))
                sol = solve(op, FLAT, c_p=C["c1"], c_f=C["c2"], g=psi_exact)
                ex = psi_exact(op.R_int, op.Z_int)
                err = np.max(np.abs(sol["psi_int"] - ex)) / np.max(np.abs(ex))
                errs.append(err)
            orders = [np.log2(errs[i] / errs[i + 1]) for i in range(len(errs) - 1)]
            print(f"  {name:13s} {kind:9s} err@33..513 = " + " ".join(f"{x:.2e}" for x in errs)
                  + "  orders = " + " ".join(f"{o:.2f}" for o in orders))
            rows.append(dict(test="exact", shape=name, grid=kind, **{f"err_{s}": v for s, v in
                             zip((33, 65, 129, 257, 513), errs)}, order_last=orders[-1]))

    print("\nTest 2: nonlinear self-convergence (Ip=1, f_p=0.4)")
    for name, (e, k, d) in SHAPES.items():
        shape = MillerShape(e, k, d)
        sols, diags, ops = {}, {}, {}
        for s in (65, 129, 257, 513):
            t = time.time()
            op = GSOperator(shape, *uniform_grid(shape, s))
            sol = solve(op, PROF, ip=1.0, f_p=0.4)
            dg = diagnostics(op, sol, PROF, q95_target=4.0)
            sols[s], diags[s], ops[s] = sol, dg, op
            print(f"  {name:13s} s={s:3d} it={sol['iterations']:3d} conv={sol['converged']} "
                  f"res={sol['rel_residual']:.1e} psi_a={sol['psi_a']:.6e} bp={dg['beta_p']:.5f} "
                  f"li3={dg['li3']:.5f} q95={dg['q95']:.4f} q0={dg['q0']:.4f} F0={dg['F0']:.5f} "
                  f"Ra={sol['R_a']:.5f} Ip={dg['ip_check']:.6f} ({time.time()-t:.1f}s)")
        ref = sols[513]["psi"][::8, ::8]
        errs = [np.max(np.abs(sols[s]["psi"][::(s - 1) // 64, ::(s - 1) // 64] - ref)) / np.max(np.abs(ref))
                for s in (65, 129, 257)]
        print(f"     field err vs 513 on 65-nodes: " + " ".join(f"{x:.2e}" for x in errs)
              + f"  order(65/129)={np.log2(errs[0]/errs[1]):.2f}")
        row = dict(test="nonlinear_self", shape=name, grid="uniform",
                   err_65=errs[0], err_129=errs[1], err_257=errs[2],
                   order_last=np.log2(errs[0] / errs[1]))
        for key in ("beta_p", "li3", "q0", "F0"):
            row[f"{key}_129"] = diags[129][key]
            row[f"{key}_513"] = diags[513][key]
        row["psi_a_129"], row["psi_a_513"] = sols[129]["psi_a"], sols[513]["psi_a"]
        rows.append(row)

    print("\nTest 3: diagnostics vs s=1025 (relative error)")
    profiles = {"smooth_b1.8": PROF, "edge_b0.5": dict(alpha_p=1.6, beta_p=0.5, alpha_f=2.5, beta_f=0.5),
                "flat_constrained": FLAT}
    keys = ("psi_a", "R_a", "beta_p", "li3", "F0", "q0")
    for pname, prof in profiles.items():
        for shape_name in ("conventional", "low_aspect"):
            shape = MillerShape(*SHAPES[shape_name])
            for kind in ("uniform", "shifted"):
                vals = {}
                for s_ in (65, 129, 257, 513, 1025):
                    R, Z = (uniform_grid(shape, s_) if kind == "uniform" else
                            uniform_grid(shape, s_, shift=(0.37 * (s_ - 1) / 128, 0.21 * (s_ - 1) / 128)))
                    op = GSOperator(shape, R, Z)
                    sol = solve(op, prof, ip=1.0, f_p=0.4)
                    dg = diagnostics(op, sol, prof, q95_target=4.0)
                    vals[s_] = dict(psi_a=sol["psi_a"], R_a=sol["R_a"], beta_p=dg["beta_p"], li3=dg["li3"],
                                    F0=dg["F0"], q0=dg["q0"])
                if kind == "uniform":
                    ref513, ref1025 = vals[513]["psi_a"], vals[1025]["psi_a"]
                errs = {k: [abs(vals[s_][k] / vals[1025][k] - 1) for s_ in (65, 129, 257, 513)] for k in keys}
                print(f"  {pname:16s} {shape_name:12s} {kind:8s} " + "  ".join(
                    f"{k}:" + "/".join(f"{e:.0e}" for e in errs[k]) for k in keys))
                rows.append(dict(test="diag_vs_1025", shape=shape_name, grid=kind, profile=pname,
                                 **{f"{k}_err_{s_}": errs[k][m] for k in keys for m, s_ in enumerate((65, 129, 257, 513))}))

    print("\nTest 4: column crossings near |delta| = sin(1)")
    for dlt in (0.80, 0.82, 0.83, 0.835, 0.839, -0.839):
        sh = MillerShape(0.33, 1.7, dlt)
        tau = np.linspace(0.01, np.pi - 0.01, 2001)
        Rb = 1 + sh.epsilon * np.cos(tau + sh.d * np.sin(tau))
        err = np.max(np.abs(sh.column_halfheight(Rb) - sh.zmax * np.sin(tau)))
        print(f"  delta={dlt:+.3f}  max |Z_up - Z_boundary| = {err:.1e}")
        rows.append(dict(test="column_solve", shape=f"delta={dlt}", grid="-", err_max=err))

    os.makedirs("results/tables", exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("test", "shape", "grid"), k))
    with open("results/tables/gs_solver_v2_verification.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    print("\nwrote results/tables/gs_solver_v2_verification.csv")


if __name__ == "__main__":
    main()
