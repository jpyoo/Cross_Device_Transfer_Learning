"""
QA report for data/gs_v2 (regenerable; rule 5). Produces
  results/figures/gs_v2_shape_space.png        (eps, kappa, delta) coverage by split
  results/figures/gs_v2_diagnostics.png        beta_p / li3 / q0 / Shafranov shift by split
  results/figures/gs_v2_samples.png            example equilibria per split
  results/tables/gs_v2_resolution_convergence.csv   per resolution-set sample: error of each
      grid level against its own family's finest level, and the observed order
  results/tables/gs_v2_qa.csv                  integrity checks per split
Run: python Solovev/qa_gs_dataset_v2.py [data/gs_v2]
"""
import csv
import glob
import os
import sys

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = sys.argv[1] if len(sys.argv) > 1 else "data/gs_v2"
TARGETS = ["interp", "neg_delta", "low_aspect", "high_kappa", "high_delta", "fp_shift"]
SPLITS = ["id_train", "id_test"] + [f"{t}_{k}" for t in TARGETS for k in ("adapt", "test")] + ["anchors"]
_TC = dict(interp="#d1495b", neg_delta="#edae49", low_aspect="#00798c", high_kappa="#6a4c93",
           high_delta="#30638e", fp_shift="#66a182")
COLORS = dict(id_train="#9aa5b1", id_test="#3b6ea5", anchors="#000000",
              **{f"{t}_{k}": c for t, c in _TC.items() for k in ("adapt", "test")})


def p(f, k):
    return f["params"][k][:]


def main():
    os.makedirs("results/figures", exist_ok=True)
    os.makedirs("results/tables", exist_ok=True)
    qa_rows = []
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    fig2, axs2 = plt.subplots(1, 4, figsize=(18, 4))
    for split in SPLITS:
        path = f"{D}/{split}.h5"
        if not os.path.exists(path):
            continue
        with h5py.File(path) as f:
            e, k, d = p(f, "epsilon"), p(f, "kappa"), p(f, "delta")
            psi = f["psi"]
            n = psi.shape[0]
            # integrity: finite, zero outside the mask, negative inside, symmetric
            bad_finite = bad_out = bad_sign = 0
            asym = []
            for i in range(0, n, max(1, n // 500)):
                ps, m = psi[i], f["mask"][i].astype(bool)
                bad_finite += int(not np.all(np.isfinite(ps)))
                bad_out += int(np.any(ps[~m] != 0))
                bad_sign += int(np.any(ps[m] >= 0))
                asym.append(np.linalg.norm(ps - ps[:, ::-1]) / np.linalg.norm(ps))
            ip_err = np.max(np.abs(p(f, "ip_check") - 1.0))
            qa_rows.append(dict(split=split, n=n, n_reference=int(p(f, "is_reference").sum()),
                                in_operating_range=float(p(f, "in_operating_range").mean()),
                                checked=len(asym), nonfinite=bad_finite, nonzero_outside=bad_out,
                                nonnegative_inside=bad_sign, max_updown_asym=float(np.max(asym)),
                                max_ip_error=float(ip_err), max_rel_residual=float(p(f, "rel_residual").max()),
                                max_iterations=int(p(f, "iterations").max()),
                                git_sha=f.attrs.get("git_sha", ""), config_hash=f.attrs.get("config_hash", "")))
            kw = dict(s=2 if split == "id_train" else 4, alpha=0.5 if split == "id_train" else 0.8,
                      c=COLORS[split], label=split)
            if split == "anchors":
                kw.update(s=60, marker="*", alpha=1.0, zorder=5)
            if split.startswith("interp"):
                kw.update(zorder=4)
            if not split.startswith("fp_shift"):   # same geometry as ID: its shift is in the profiles
                axs[0].scatter(e, k, **kw); axs[1].scatter(e, d, **kw); axs[2].scatter(k, d, **kw)
            for ax, key in zip(axs2, ("poloidal_beta", "li3", "q0", "shafranov_shift")):
                v = p(f, key)
                ax.hist(v / (e if key == "shafranov_shift" else 1.0), bins=60, histtype="step",
                        density=True, color=COLORS[split], label=split)
    box = dict(epsilon=(0.33, 0.42), kappa=(1.35, 1.65), delta=(0.20, 0.35))
    for ax, (a, b) in zip(axs, (("epsilon", "kappa"), ("epsilon", "delta"), ("kappa", "delta"))):
        ax.set_xlabel(a); ax.set_ylabel(b)
        ax.add_patch(plt.Rectangle((box[a][0], box[b][0]), box[a][1] - box[a][0], box[b][1] - box[b][0],
                                   fill=False, ec="#d1495b", lw=1.5, zorder=6))
    leg = axs[0].legend(fontsize=7, loc="upper right")
    for h in leg.legend_handles:
        h.set_sizes([30])
    fig.suptitle("gs_v2 shape-space coverage: red box = held-out interpolation region; "
                 "fp_shift (ID geometry, FF'<0) not shown")
    fig.tight_layout(); fig.savefig("results/figures/gs_v2_shape_space.png", dpi=130)
    for ax, t in zip(axs2, ("beta_p", "li(3)", "q0", "Shafranov shift / a")):
        ax.set_title(t)
    axs2[0].legend(fontsize=7)
    fig2.tight_layout(); fig2.savefig("results/figures/gs_v2_diagnostics.png", dpi=130)

    with open("results/tables/gs_v2_qa.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(qa_rows[0].keys()))
        w.writeheader(); w.writerows(qa_rows)
    for r in qa_rows:
        print(r)

    # example equilibria
    show = ["id_train", "interp_test", "neg_delta_test", "low_aspect_test", "high_kappa_test",
            "high_delta_test", "fp_shift_test", "anchors"]
    fig3, axs3 = plt.subplots(2, 4, figsize=(16, 8))
    for ax, split in zip(axs3.ravel(), show):
        with h5py.File(f"{D}/{split}.h5") as f:
            i = 0
            ax.contour(f["R"][i], f["Z"][i], f["psi"][i].T, 16)
            ax.set_aspect("equal")
            ax.set_title(f"{split}\neps={p(f,'epsilon')[i]:.2f} kappa={p(f,'kappa')[i]:.2f} "
                         f"delta={p(f,'delta')[i]:.2f}\nbeta_p={p(f,'poloidal_beta')[i]:.2f} li3={p(f,'li3')[i]:.2f}",
                         fontsize=8)
    fig3.tight_layout(); fig3.savefig("results/figures/gs_v2_samples.png", dpi=110)

    # resolution convergence: each family against its own finest level, nested nodes only
    rpath = f"{D}/resolution.h5"
    if os.path.exists(rpath):
        rows = []
        with h5py.File(rpath) as f:
            src = f["source_split"][:].astype(str)
            # edge exponent: the source ~ dist^beta at the boundary, expected order ~min(2, 1+beta)
            bmin = np.minimum(f["params/beta_p_exponent"][:], f["params/beta_f"][:])
            isref = f["params/is_reference"][:].astype(bool)
            bmin = np.where(isref, np.inf, bmin)   # flat (Solov'ev) source: smooth, beta irrelevant
            for fam in ("uniform", "uniform_nonnested", "shifted", "stretched"):
                levels = sorted(int(s) for s in f[fam])
                fine = levels[-1]
                ref = f[fam][str(fine)]["psi"][:]
                errs = {}
                for s in levels[:-1]:
                    st = (fine - 1) // (s - 1)
                    errs[s] = (np.nanmax(np.abs(f[fam][str(s)]["psi"][:] - ref[:, ::st, ::st]), axis=(1, 2))
                               / np.nanmax(np.abs(ref), axis=(1, 2)))
                # observed order from three successive levels s1 < s2 < s3 (each a 2x refinement),
                # compared on the s1 nodes: p = log2(|u1 - u2| / |u2 - u3|), no reference needed
                s1, s2, s3 = levels[-3:]
                u1 = f[fam][str(s1)]["psi"][:]
                u2 = f[fam][str(s2)]["psi"][:][:, ::(s2 - 1) // (s1 - 1), ::(s2 - 1) // (s1 - 1)]
                u3 = ref[:, ::(s3 - 1) // (s1 - 1), ::(s3 - 1) // (s1 - 1)]
                order = np.log2(np.nanmax(np.abs(u1 - u2), axis=(1, 2)) / np.nanmax(np.abs(u2 - u3), axis=(1, 2)))
                for i in range(len(src)):
                    row = dict(sample=i, source_split=src[i], family=fam, finest=fine,
                               edge_beta_min=float(bmin[i]), is_reference=bool(isref[i]))
                    for s, v in errs.items():
                        row[f"err_{s}"] = float(v[i])
                    row["observed_order"] = float(order[i])
                    rows.append(row)
        keys = sorted({k for r in rows for k in r}, key=lambda k: (not k.startswith(("sample", "source", "family", "finest", "edge", "is_ref")), k))
        with open("results/tables/gs_v2_resolution_convergence.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader(); w.writerows(rows)
        for fam in ("uniform", "uniform_nonnested", "shifted", "stretched"):
            fr = [r for r in rows if r["family"] == fam]
            for lo, hi in ((0, 1.0), (1.0, np.inf), (np.inf, np.inf)):
                o = [r["observed_order"] for r in fr if (lo <= r["edge_beta_min"] < hi) or (lo == hi == r["edge_beta_min"])]
                if o:
                    print(f"  {fam} edge beta in [{lo},{hi}{']' if lo == hi else ')'}: n={len(o)} order median {np.nanmedian(o):.2f}")
            cols = [k for k in fr[0] if k.startswith("err_")]
            print(fam, {c: f"median {np.median([r[c] for r in fr]):.2e} max {np.max([r[c] for r in fr]):.2e}" for c in cols},
                  "order median", round(float(np.nanmedian([r["observed_order"] for r in fr])), 2),
                  "p5", round(float(np.nanpercentile([r["observed_order"] for r in fr], 5)), 2))


if __name__ == "__main__":
    main()
