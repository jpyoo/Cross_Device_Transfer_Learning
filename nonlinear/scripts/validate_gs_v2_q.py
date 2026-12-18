"""Validate Solovev/gs_v2_q.q_profile_field on TRUE gs_v2 fields against the stored solver q_profile.
CPU, multiprocessing. Reports relative error |q - q_stored| / q_stored per surface x = 0.1..0.9."""
import os, sys, json, h5py, numpy as np
from multiprocessing import Pool
OUT = sys.argv[1] if len(sys.argv) > 1 else "results/tables/gs_v2_q_validation.json"
QDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Solovev")
sys.path.insert(0, QDIR)
from gs_v2_q import q_profile_field
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data/gs_v2") + "/"
SETS = {"id_test": 200, "interp_test": 100, "neg_delta_test": 100, "low_aspect_test": 100, "high_kappa_test": 100,
        "high_delta_test": 100, "fp_shift_test": 100}

def one(args):
    name, i, sub = args
    with h5py.File(DATA + name + ".h5", "r") as f:
        psi = f["psi"][i, ::sub, ::sub].astype(np.float64); mask = f["mask"][i, ::sub, ::sub].astype(bool)
        R = f["R"][i, ::sub].astype(np.float64); Z = f["Z"][i, ::sub].astype(np.float64)
        p = {k: float(f["params/" + k][i]) for k in ("c_f", "alpha_f", "beta_f", "F0")}
        qs = f["q_profile"][i, :9].astype(np.float64)
    q = q_profile_field(psi, R, Z, mask, p["c_f"], p["alpha_f"], p["beta_f"], p["F0"])
    return name, sub, i, q, qs

if __name__ == "__main__":
    jobs = [(n, i, sub) for n, k in SETS.items() for i in range(k) for sub in (1, 4)]
    with Pool(16) as pool:
        res = pool.map(one, jobs, chunksize=4)
    summary = {}
    for sub in (1, 4):
        for n in SETS:
            rel = np.array([np.abs(q - qs) / qs for (nm, sb, i, q, qs) in res if nm == n and sb == sub])
            nan = int(np.isnan(rel).any(axis=1).sum())
            med = np.nanmedian(rel, axis=0); p95 = np.nanpercentile(rel, 95, axis=0)
            summary[f"{n}@{129 if sub == 1 else 33}"] = dict(n=len(rel), n_with_nan=nan, median_rel_err=med.tolist(), p95_rel_err=p95.tolist())
            print(f"{n:16s} s={129 if sub == 1 else 33:3d} n={len(rel)} nan_rows={nan}  median rel err x=0.1..0.9: "
                  + " ".join(f"{100*m:5.2f}" for m in med) + "  | p95 max " + f"{100*np.nanmax(p95):.2f}%")
    json.dump(summary, open(OUT, "w"), indent=1)
