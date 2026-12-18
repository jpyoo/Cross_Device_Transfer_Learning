"""Qualitative discretization-transfer figure (main text): one equilibrium, several discretizations.

Reads results/figures_data/resolution_predictions.npz (scripts/dump_resolution_predictions.py; no inference
here). Rows = discretizations, columns = the reference field with the grid drawn, then the pointwise error
of each model. Writes manuscript/Figures/fig_resolution_fields.pdf.

    python scripts/make_resolution_figure.py [--rows u33,u513,st129,points]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_paper_figures as F  # noqa: E402

NPZ = F.ROOT / "results" / "figures_data" / "resolution_predictions.npz"
MODELS = ["FNO", "WNO_DWT", "POD_MLP", "NOMAD+bc_mask", "MIONet+bc_mask"]
MODEL_SHORT = {"FNO": "FNO", "WNO_DWT": "WNO", "POD_MLP": "POD-MLP", "NOMAD+bc_mask": "NOMAD", "MIONet+bc_mask": "MIONet"}
ROW_LABEL = {"u33": "33² uniform\n(training grid)", "u129": "129² uniform", "u513": "513² uniform",
             "st129": "129² stretched\n(edge-clustered)", "sh129": "129² shifted", "points": "2,000 scattered\npoints"}
GRID_STRIDE = {"u33": 2, "u129": 8, "u513": 32, "st129": 8, "sh129": 8}   # grid lines drawn every k-th node
PSI_CMAP, ERR_CMAP = "plasma", "viridis"
ERR_LO, ERR_HI = 0.1, 100.0      # log colour scale of the pointwise error (% of max |psi|)
VIEW_R, VIEW_Z = (0.57, 1.43), (-0.70, 0.70)


def ordinal(k):
    suffix = "th" if 10 <= k % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")
    return f"{k}{suffix}"


def tile_axes(ax):
    ax.set_aspect("equal")
    ax.set_xlim(*VIEW_R)
    ax.set_ylim(*VIEW_Z)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)


def rel_l2(pred, true, mask=None):
    if mask is not None:
        pred, true = np.where(mask, pred, 0.0), np.where(mask, true, 0.0)
    return np.linalg.norm(pred - true) / np.linalg.norm(true)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="u33,u513,st129,points")
    ap.add_argument("--name", default="fig_resolution_fields.pdf")
    a = ap.parse_args()
    rows = a.rows.split(",")
    d = dict(np.load(NPZ))
    ncol = 1 + len(MODELS)
    fig = plt.figure(figsize=(F.W2, (26.5 * len(rows) + 22) * F.MM))
    gs = fig.add_gridspec(len(rows) + 1, ncol, wspace=0.05, hspace=0.07, left=0.075, right=0.985, top=0.945,
                          bottom=0.02, height_ratios=[1] * len(rows) + [0.08])
    psi_norm = Normalize(min(np.nanmin(np.where(d[f"{r}/mask"], d[f"{r}/gt"], np.nan)) for r in rows if r != "points"), 0.0)
    err_norm = LogNorm(ERR_LO, ERR_HI)
    first_ax = {}
    for i, lv in enumerate(rows):
        pts = lv == "points"
        if pts:
            P, ref = d["points/pts"], d["points/ref"]
            scale = np.abs(ref).max()
        else:
            R, Z, mask, gt = d[f"{lv}/R"], d[f"{lv}/Z"], d[f"{lv}/mask"].astype(bool), d[f"{lv}/gt"]
            scale = np.abs(np.where(mask, gt, 0.0)).max()
        # ---- reference column: the field on this discretization, with the grid drawn
        ax = fig.add_subplot(gs[i, 0])
        first_ax[i] = ax
        if pts:
            ax.scatter(P[:, 0], P[:, 1], c=ref, s=1.0, cmap=PSI_CMAP, norm=psi_norm, lw=0, rasterized=True)
        else:
            ax.pcolormesh(R, Z, np.where(mask, gt, np.nan).T, cmap=PSI_CMAP, norm=psi_norm, shading="nearest", rasterized=True)
            k = GRID_STRIDE[lv]
            for x in R[::k]:
                ax.axvline(x, color="#999999", lw=0.25, alpha=0.8)
            for z in Z[::k]:
                ax.axhline(z, color="#999999", lw=0.25, alpha=0.8)
            if k > 1:
                ax.text(0.98, 0.02, f"every {ordinal(k)} line", transform=ax.transAxes, ha="right", va="bottom", fontsize=5.2, color="#555555")
        tile_axes(ax)
        ax.set_ylabel(ROW_LABEL[lv], fontsize=7, labelpad=3)
        if i == 0:
            ax.set_title("Reference ψ", fontsize=F.TITLE_FS, pad=3)
        # ---- model columns: pointwise error (% of max |psi|), log scale
        for j, m in enumerate(MODELS):
            ax = fig.add_subplot(gs[i, j + 1])
            tile_axes(ax)
            key = f"{lv}/{m}"
            if key not in d:
                ax.set_facecolor("#F3F3F3")
                ax.text(0.5, 0.5, "not applicable\n(grid operator)", ha="center", va="center", fontsize=6, color="#777777",
                        transform=ax.transAxes)
            elif pts:
                e = 100 * np.abs(d[key] - ref) / scale
                ax.scatter(P[:, 0], P[:, 1], c=np.clip(e, ERR_LO, ERR_HI), s=1.0, cmap=ERR_CMAP, norm=err_norm, lw=0, rasterized=True)
                ax.text(0.5, 0.03, f"{100 * rel_l2(d[key], ref):.1f}%", transform=ax.transAxes, ha="center", va="bottom", fontsize=6.5)
            else:
                e = 100 * np.abs(d[key] - gt) / scale
                ax.pcolormesh(R, Z, np.where(mask, np.clip(e, ERR_LO, ERR_HI), np.nan).T, cmap=ERR_CMAP, norm=err_norm,
                              shading="nearest", rasterized=True)
                ax.text(0.5, 0.03, f"{100 * rel_l2(d[key], gt, mask):.1f}%", transform=ax.transAxes, ha="center", va="bottom", fontsize=6.5)
            if i == 0:
                ax.set_title(MODEL_SHORT[m], fontsize=F.TITLE_FS, pad=3)
                ax.plot([0.1, 0.9], [1.0, 1.0], transform=ax.transAxes, color=F.model_color(m), lw=2.0, clip_on=False,
                        solid_capstyle="butt")
    # ---- colour bars (bottom row)
    cax1 = fig.add_subplot(gs[-1, 0])
    cb1 = fig.colorbar(plt.cm.ScalarMappable(norm=psi_norm, cmap=PSI_CMAP), cax=cax1, orientation="horizontal")
    cb1.set_label("ψ", fontsize=6.5, labelpad=1)
    cb1.ax.tick_params(labelsize=5.5, length=1.5, pad=1)
    cax2 = fig.add_subplot(gs[-1, 2:5])
    cb2 = fig.colorbar(plt.cm.ScalarMappable(norm=err_norm, cmap=ERR_CMAP), cax=cax2, orientation="horizontal")
    cb2.set_ticks([0.1, 1, 10, 100]); cb2.set_ticklabels(["≤0.1", "1", "10", "≥100"])
    cb2.set_label(r"Pointwise error $|\hat\psi-\psi| \,/\, \max|\psi|$ (%)", fontsize=6.5, labelpad=1)
    cb2.ax.tick_params(labelsize=5.5, length=1.5, pad=1)
    fig.canvas.draw()
    for i, lv in enumerate(rows):
        F.panel_letter(fig, first_ax[i], "abcdef"[i], dx=-0.068, dy=-0.012)
    out = F.OUT / a.name
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02, dpi=600)
    print("wrote", out)


if __name__ == "__main__":
    main()
