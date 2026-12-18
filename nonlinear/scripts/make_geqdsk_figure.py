"""Figure of the G-EQDSK validation (fig:geqdsk): boundary and flux of the file, its profiles against the
dataset's double-power family, the error decomposition by pretraining set, and the 33^2 fields and error maps.
Primary inputs (owner, 2026-11-13): the profile fit (f_p from the file; an extrapolation); the ID-box projection is
shown as the control (error-map row f; numbers in the tables).

Inputs : results/raw/gs_v2_geqdsk/<tag>.json, results/figures_data/geqdsk_<tag>.npz (scripts/validate_geqdsk.py)
Output : manuscript/Figures/fig_geqdsk.pdf
    python scripts/make_geqdsk_figure.py [--tag ITER_g131041.2403] [--seed 0]
    python scripts/make_geqdsk_figure.py --tag DIIID_g178631.01570 --title "DIII-D 178631, 0.9 MA (G-EQDSK)" \
        --out manuscript/Figures/fig_geqdsk_DIIID.pdf          (Supplementary Fig., fig:geqdsk_diiid)
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_paper_figures as F  # noqa: E402

ARMS = [("1k_ITER", "1k\nITER"), ("1k_random", "1k\nrandom"), ("20k", "20k"), ("50k", "50k"), ("100k", "100k")]
ARCHS = ["FNO", "WNO_DWT", "POD_MLP", "NOMAD", "MIONet"]
ERR_VMAX = 10.0


def tile(ax, R, Z, field, mask, cmap, norm, rb, zb, Rm, Zm):
    f = np.where(mask, field, np.nan)
    ax.pcolormesh(R, Z, f.T, cmap=cmap, norm=norm, shading="nearest", rasterized=True)
    ax.plot(rb, zb, color="k", lw=0.45)
    ax.plot(Rm, Zm, color="w", lw=0.45, ls=(0, (2, 1.5)))
    ax.set_aspect("equal")
    ax.set_xlim(R.min(), R.max()); ax.set_ylim(Z.min(), Z.max())
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="ITER_g131041.2403")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(F.OUT / "fig_geqdsk.pdf"))
    ap.add_argument("--title", default=None, help="title of panel (a); default: ITER wording for ITER tags, else the tag")
    a = ap.parse_args()
    d = json.load(open(F.ROOT / "results/raw/gs_v2_geqdsk" / f"{a.tag}.json"))
    z = dict(np.load(F.ROOT / "results/figures_data" / f"geqdsk_{a.tag}.npz"))
    R33, Z33, m33, gt33 = z["R33"], z["Z33"], z["mask33"].astype(bool), z["gt33"]
    rb, zb, Rm, Zm = z["rb_hat"], z["zb_hat"], z["miller_R"], z["miller_Z"]
    Rm = np.r_[Rm, Rm[0]]; Zm = np.r_[Zm, Zm[0]]
    psi_a = d["geqdsk"]["psihat_axis"]

    fig = plt.figure(figsize=(F.W2, 158 * F.MM))
    top = GridSpec(1, 3, figure=fig, left=0.05, right=0.985, top=0.955, bottom=0.69, wspace=0.38, width_ratios=[1.0, 1.0, 1.35])

    # (a) file flux, boundary, Miller fit, evaluation box
    ax = fig.add_subplot(top[0, 0])
    R129, Z129, gt129 = z["R129"], z["Z129"], z["gt129"]
    lv = np.linspace(psi_a, 0.0, 11)
    sys.path.insert(0, str(F.ROOT / "Solovev"))
    from geqdsk import inside_boundary
    plasma = np.where(inside_boundary(rb, zb, R129, Z129), gt129, np.nan)   # inside the file's separatrix; vacuum and private flux left white
    ax.contourf(R129, Z129, plasma.T, levels=lv, cmap="plasma", vmin=psi_a, vmax=0.0)
    ax.contour(R129, Z129, plasma.T, levels=lv[1:-1], colors="w", linewidths=0.3)
    ax.plot(rb, zb, "k-", lw=0.9, label="file boundary")
    ax.plot(Rm, Zm, color="#d62728", lw=0.9, ls="--", label="Miller fit")
    ax.plot([R129[0], R129[-1], R129[-1], R129[0], R129[0]], [Z129[0], Z129[0], Z129[-1], Z129[-1], Z129[0]], color="k", lw=0.5, ls=":")
    ax.plot(d["geqdsk"]["Rhat_axis"], d["geqdsk"]["Zhat_axis"], "w+", ms=5, mew=0.8)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$R/R_0$", labelpad=1); ax.set_ylabel(r"$Z/R_0$", labelpad=1)
    ax.legend(loc="upper left", fontsize=6, handlelength=1.6, borderaxespad=0.2)
    sh = d["shape"]["lsq"]
    ax.text(0.98, 0.02, rf"$\varepsilon={sh['epsilon']:.3f}$, $\kappa={sh['kappa']:.2f}$, $\delta={sh['delta']:.2f}$", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6, color="k", bbox=dict(fc="w", ec="none", alpha=0.8, pad=1))
    title = a.title or (f"ITER scenario, {d['geqdsk']['Ip_A']/1e6:.0f} MA (G-EQDSK)" if a.tag.startswith("ITER")
                        else f"{a.tag}, {d['geqdsk']['Ip_A']/1e6:.1f} MA (G-EQDSK)")
    ax.set_title(title, fontsize=F.TITLE_FS)
    fig.text(0.005, 0.968, "a)", fontsize=10, fontweight="bold")

    # (b) profiles
    sub = top[0, 1].subgridspec(2, 1, hspace=0.12)
    x = z["x"]
    for i, (key, lab) in enumerate((("A_p", r"$A_p = -\mu_0\, p'$"), ("A_F", r"$A_F = -FF'$"))):
        ax = fig.add_subplot(sub[i, 0])
        ax.axhline(0, color="#BDBDBD", lw=0.5)
        ax.plot(x, z[key], "k-", lw=1.1, label="file")
        ax.plot(x, z[key + "_fit"], color="#1f77b4", lw=1.0, ls="--", label="double-power fit")
        ax.plot(x, z[key + "_best"], color="#d62728", lw=1.0, ls=":", label="ID-box projection")
        ax.set_ylabel(lab, labelpad=1)
        ax.set_xlim(0, 1)
        ax.grid(**F.DOT_GRID)
        if i == 0:
            ax.set_xticklabels([])
            ax.set_title("Source profiles (code units)", fontsize=F.TITLE_FS)
            ax.legend(loc="upper right", fontsize=6, handlelength=1.8, borderaxespad=0.2)
        else:
            ax.text(0.03, 0.06, rf"$f_p = {d['profiles']['f_p']:.2f}$", transform=ax.transAxes, ha="left", va="bottom", fontsize=6.5)
            ax.set_xlabel(r"normalized flux $x$", labelpad=1)
    fig.text(0.335, 0.968, "b)", fontsize=10, fontweight="bold")

    # (c) operator error by pretraining set: bars = profile-fit inputs (primary), open markers = ID-box control
    ax = fig.add_subplot(top[0, 2])
    S = d["solver"]
    floors = [(S["tabulated"]["rel_l2_mask_33"], "boundary floor", "-"),
              (S["fit"]["rel_l2_mask_33"], "profile-family floor", "--")]
    for v, lab, ls in floors:
        ax.axhline(100 * v, color="#444444", lw=0.8, ls=ls, label=lab)
    width = 0.15
    for j, arch in enumerate(ARCHS):
        xs = np.arange(len(ARMS)) + (j - 2) * width
        mean, std = [], []
        for arm, _ in ARMS:
            v = [m["inputs"]["fit"]["rel_l2_mask_vs_solver"] for m in d["models"] if m["arm"] == arm and m["arch"] == arch]
            mean.append(100 * np.mean(v)); std.append(100 * np.std(v))
        ax.bar(xs, mean, width, yerr=std, color=F.model_color(arch), label=F.base_model(arch), error_kw=dict(lw=0.5, capsize=1.2),
               edgecolor="none")
    ax.set_yscale("log")
    ax.set_ylim(0.2, 150)
    ax.set_xticks(np.arange(len(ARMS)))
    ax.set_xticklabels([l for _, l in ARMS])
    ax.set_xlabel("pretraining set", labelpad=1)
    ax.set_ylabel("operator error vs solver, same inputs (%)", labelpad=1)
    ax.grid(axis="y", **F.DOT_GRID)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.33), fontsize=5.8, columnspacing=0.8, handlelength=1.3, handletextpad=0.35, borderaxespad=0.0, labelspacing=0.3, frameon=False)
    ax.set_title("Zero-shot operator error, profile-fit inputs", fontsize=F.TITLE_FS)
    fig.text(0.60, 0.968, "c)", fontsize=10, fontweight="bold")

    # (d, e, f) fields and error maps at 33^2: d, e with the profile-fit inputs; f the ID-box control
    cols = [("GEQDSK", gt33, None, "file"), ("solver/tabulated", z["solver/tabulated/33"], None, "solver,\nfile profiles"),
            ("solver/fit", z["solver/fit/33"], z["solver/best_id/33"], "solver,\nprofile fit / ID-box")]
    for arch in ARCHS:
        cols.append((arch, z[f"pred/20k/{arch}/seed{a.seed}/fit"], z[f"pred/20k/{arch}/seed{a.seed}/best_id"], F.base_model(arch)))
    n = len(cols)
    bot = GridSpec(3, n + 1, figure=fig, left=0.05, right=0.985, top=0.545, bottom=0.025, wspace=0.08, hspace=0.28,
                   width_ratios=[1] * n + [0.09])
    norm_f, norm_e = Normalize(psi_a, 0.0), Normalize(0.0, ERR_VMAX)
    row_ax = {}
    for j, (key, fld, fld_ctrl, lab) in enumerate(cols):
        ax = fig.add_subplot(bot[0, j]); row_ax.setdefault(0, ax)
        tile(ax, R33, Z33, fld, m33, "plasma", norm_f, rb, zb, Rm, Zm)
        ax.set_title(lab, fontsize=6.5, pad=2, linespacing=0.95)
        if j == 0:
            ax.set_ylabel(r"$\psi$", fontsize=7, labelpad=2)
        for row, f_ in ((1, fld), (2, fld_ctrl)):
            ax2 = fig.add_subplot(bot[row, j]); row_ax.setdefault(row, ax2)
            if j == 0 or f_ is None:
                ax2.set_xticks([]); ax2.set_yticks([])
                for sp in ax2.spines.values():
                    sp.set_visible(False)
                if j == 0:
                    ax2.text(0.5, 0.5, "profile-fit\ninputs" if row == 1 else "ID-box\ncontrol", ha="center", va="center",
                             fontsize=8, linespacing=1.1, transform=ax2.transAxes)
                continue
            err = 100 * np.abs(f_ - gt33) / abs(psi_a)
            tile(ax2, R33, Z33, err, m33, "viridis", norm_e, rb, zb, Rm, Zm)
            e = np.linalg.norm((f_ - gt33)[m33]) / np.linalg.norm(gt33[m33])
            ax2.text(0.5, -0.06, f"{100*e:.1f}%", ha="center", va="top", fontsize=6.5, transform=ax2.transAxes)
    for row, (norm, cmap, lab) in enumerate(((norm_f, "plasma", r"$\psi$ (code units)"), (norm_e, "viridis", r"$|\hat\psi-\psi|/|\psi_{\rm axis}|$ (%)"),
                                             (norm_e, "viridis", r"$|\hat\psi-\psi|/|\psi_{\rm axis}|$ (%)"))):
        cax = fig.add_subplot(bot[row, -1])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        cb.ax.tick_params(labelsize=5.5, length=1.5, pad=1)
        cb.set_label(lab, fontsize=6, labelpad=2)
    for row, letter in ((0, "d)"), (1, "e)"), (2, "f)")):
        pos = row_ax[row].get_position()
        fig.text(0.005, pos.y1 + 0.004, letter, fontsize=10, fontweight="bold")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, bbox_inches="tight", pad_inches=0.02)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
