"""Predicted flux fields and error maps on the nonlinear target families: the counterpart of the
Solov'ev figure (fig:comparative_vis) for the nonlinear study.

No inference is run here. The script reads prediction dumps written by the team:

    results/figures_data/nonlinear_predictions.npz

with one block of keys per target family <fam> in {interp, neg_delta, low_aspect, high_kappa,
high_delta, fp_shift} (test row 0 of data/gs_v2/<fam>_test.h5, on the 33 x 33 training grid):

    <fam>/R        (33,)      <fam>/Z   (33,)      <fam>/mask  (33, 33) bool
    <fam>/gt       (33, 33)   ground-truth psi (psi[i_R, j_Z], as in the HDF5 files)
    <fam>/<model>/zero_shot              (33, 33)
    <fam>/<model>/full_finetune/<N>      (33, 33)   N in {10, 100, 1000}; seed 0, draw 0 (the
                                                    stored subset of the P1 JSON)

for <model> in {FNO, WNO_DWT, POD_MLP, NOMAD+bc_mask, MIONet+bc_mask}. Missing keys leave the
tile empty, so partial dumps can be previewed.

    python scripts/make_prediction_figure.py                       # neg_delta, low_aspect, fp_shift
    python scripts/make_prediction_figure.py --families interp,high_kappa,high_delta \
                                             --name fig_predictions_appendix.pdf
    python scripts/make_prediction_figure.py --npz other.npz --out /tmp/preview
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_paper_figures as F  # noqa: E402  (style, labels, OUT)

NPZ = F.ROOT / "results" / "figures_data" / "nonlinear_predictions.npz"
MODELS = ["FNO", "WNO_DWT", "POD_MLP", "NOMAD+bc_mask", "MIONet+bc_mask"]
MODEL_SHORT = {"FNO": "FNO", "WNO_DWT": "WNO", "POD_MLP": "POD-MLP", "NOMAD+bc_mask": "NOMAD",
               "MIONet+bc_mask": "MIONet"}
COLS = [("gt", "GT"), ("zero_shot", "ZS"), ("full_finetune/10", "10"),
        ("full_finetune/100", "100"), ("full_finetune/1000", "1000")]   # column labels: ZS = zero-shot, then N
PSI_CMAP, ERR_CMAP = "plasma", "viridis"
ERR_VMAX_PCT = 5.0   # error-map scale (% of max |psi|); saturates above


def load(npz, fam):
    d = dict(np.load(npz))
    blk = {k[len(fam) + 1:]: v for k, v in d.items() if k.startswith(fam + "/")}
    if "gt" not in blk:
        raise KeyError(f"no '{fam}/gt' in {npz}")
    return blk


def tile(ax, R, Z, field, mask, cmap, norm):
    f = np.where(mask, field, np.nan)
    ax.pcolormesh(R, Z, f.T, cmap=cmap, norm=norm, shading="nearest", rasterized=True)
    ax.set_aspect("equal")
    ax.set_xlim(R.min(), R.max())
    ax.set_ylim(Z.min(), Z.max())
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)


def block(fig, sub, blk, kind, title, letter):
    """One family: rows = models, columns = GT / zero-shot / N; kind = 'field' or 'error'."""
    R, Z, mask, gt = blk["R"], blk["Z"], blk["mask"].astype(bool), blk["gt"]
    cols = COLS if kind == "field" else COLS[1:]
    gs = sub.subgridspec(len(MODELS), len(cols) + 1, wspace=0.06, hspace=0.06,
                         width_ratios=[1] * len(cols) + [0.08])
    if kind == "field":
        norm = Normalize(np.nanmin(np.where(mask, gt, np.nan)), 0.0)
        cmap = PSI_CMAP
    else:
        norm = Normalize(0.0, ERR_VMAX_PCT)
        cmap = ERR_CMAP
    scale = np.nanmax(np.abs(np.where(mask, gt, np.nan)))
    first = None
    for i, m in enumerate(MODELS):
        for j, (key, clab) in enumerate(cols):
            ax = fig.add_subplot(gs[i, j])
            first = first or ax
            k = key if key == "gt" else f"{m}/{key}"
            if k in blk:
                field = blk[k] if kind == "field" else 100 * np.abs(blk[k] - gt) / scale
                tile(ax, R, Z, field, mask, cmap, norm)
            else:
                ax.set_xticks([]); ax.set_yticks([])
                ax.text(0.5, 0.5, "–", ha="center", va="center", color="#999999", transform=ax.transAxes)
            if i == 0:
                ax.set_title(clab, fontsize=6.5, pad=2)
            if j == 0:
                ax.set_ylabel(MODEL_SHORT[m], fontsize=6.5, labelpad=2)
            if i == len(MODELS) - 1 and j == len(cols) // 2:
                ax.set_xlabel(r"$R/R_0$", fontsize=6, labelpad=1)
    cax = fig.add_subplot(gs[:, -1])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax)
    cb.ax.tick_params(labelsize=5.5, length=1.5, pad=1)
    cb.set_label(r"$\psi$" if kind == "field" else r"$|\hat\psi-\psi| / \max|\psi|$ (%)", fontsize=6, labelpad=2)
    fig.text(first.get_position().x0 - 0.045, first.get_position().y1 + 0.004, f"{letter})", fontsize=10,
             fontweight="bold", ha="left", va="bottom")
    fig.text(0.5 * (first.get_position().x0 + cax.get_position().x0), first.get_position().y1 + 0.022,
             title, ha="center", va="bottom", fontsize=F.TITLE_FS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=str(NPZ))
    ap.add_argument("--out", default=str(F.OUT))
    ap.add_argument("--families", default="neg_delta,low_aspect,fp_shift")
    ap.add_argument("--name", default="fig_predictions.pdf")
    a = ap.parse_args()
    fams = a.families.split(",")
    blocks = [load(a.npz, f) for f in fams]
    fig = plt.figure(figsize=(F.W2, 235 * F.MM))
    outer = fig.add_gridspec(2, len(fams), wspace=0.32, hspace=0.16, left=0.07, right=0.97, top=0.95, bottom=0.03)
    letters = "abcdef"
    for j, (fam, blk) in enumerate(zip(fams, blocks)):
        block(fig, outer[0, j], blk, "field", F.TARGET_LABEL[fam], letters[j])
        block(fig, outer[1, j], blk, "error", F.TARGET_LABEL[fam] + ": relative error", letters[j + len(fams)])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(a.out) / a.name, bbox_inches="tight", pad_inches=0.02, dpi=600)
    print("wrote", Path(a.out) / a.name)


if __name__ == "__main__":
    main()
