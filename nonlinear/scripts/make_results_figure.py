#!/usr/bin/env python
"""Regenerate manuscript/Figures/result_figures.pdf (main-text Fig. 3, Solov'ev study).

The submitted figure was an Illustrator composite whose panels (b) and (c) were 300-dpi rasters
made by figures_working_original/figures-working/table_to_figures.ipynb with the submission's
target names (SPHER, D3D-ITER) and, in panel (c), the best of four adaptation strategies at each N.
This script draws the same three panels as vector graphics from the Supplementary tables of the
revision (manuscript/parts/06_si_solovev.tex: tab:unconstrained_full for (a), tab:transfer_combined
for (b) and (c)), so the figure carries the names used in the text (SPH, KSTAR, HYB; ITER-R) and
panel (c) shows the recycled-head strategy that the caption, the main text and the SI table describe.

    python scripts/make_results_figure.py            # writes manuscript/Figures/result_figures.pdf
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
SI = ROOT / "manuscript" / "parts" / "06_si_solovev.tex"
OUT = ROOT / "manuscript" / "Figures" / "result_figures.pdf"

# Style matched to scripts/make_paper_figures.py (Times-like serif, STIX math, boxed axes).
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.dpi": 600,
})

MODELS = ["FNO", "MIONet", "NOMAD", "Sp2GNO", "WNO"]
MODEL_TEX = {"FNO": "FNO", "MIONet": "MIONet", "NOMAD": "NOMAD", "Sp2GNO": r"Sp$^2$GNO", "WNO": "WNO"}
COLOR = {"FNO": "#1f77b4", "MIONet": "#ff7f0e", "NOMAD": "#2ca02c", "Sp2GNO": "#d62728", "WNO": "#9467bd"}
MARKER = {"FNO": "o", "MIONet": "s", "NOMAD": "^", "Sp2GNO": "D", "WNO": "P"}
SOURCES = ["NSTX", "ITER", "D3D0", "D3D1", "ITER-R"]
TARGETS = ["SPH", "KSTAR", "HYB"]
METHODS = ["Individual", "Shared Multi-Head", "Shared Single-Head"]
METHOD_COLOR = {"Individual": "#1f77b4", "Shared Multi-Head": "#ff7f0e", "Shared Single-Head": "#2ca02c"}
N_FT = [0, 10, 100, 1000]
DOT_GRID = dict(linestyle=":", linewidth=0.55, color="#9A9A9A", alpha=0.9)


def _clean(cell):
    cell = re.sub(r"\\(cmidrule|cline)(\([^)]*\))?\{[^}]*\}", "", cell)
    cell = re.sub(r"\\(toprule|midrule|bottomrule|hline)", "", cell)
    cell = re.sub(r"\\multirow\{[^}]*\}\{[^}]*\}\{(.*)\}", r"\1", cell)
    cell = re.sub(r"\\textbf\{([^}]*)\}", r"\1", cell)
    return cell.replace("$^2$", "2").replace("{,}", "").strip()


def table_rows(label, n_key=2):
    """Data rows of the SI tabular labelled `label`: (model, key, [floats]); the model is carried
    down the \\multirow cells."""
    tex = SI.read_text()
    end = re.search(r"\\end\{tabular\}\s*\\label\{" + re.escape(label) + r"\}", tex)
    if not end:
        raise SystemExit(f"table {label} not found in {SI}")
    start = tex.rfind("\\begin{tabular}", 0, end.start())
    body = tex[start:end.start()]
    rows, model = [], None
    for raw in body.split("\\\\"):
        cells = [_clean(c) for c in raw.split("&")]
        if len(cells) <= n_key:
            continue
        try:
            vals = [float(c) for c in cells[n_key:]]
        except ValueError:
            continue
        if cells[0]:
            model = cells[0]
        rows.append((model, cells[1], vals))
    return rows


def load():
    a = {(mo, me): v for mo, me, v in table_rows("tab:unconstrained_full")}
    t = {(mo, tg): v for mo, tg, v in table_rows("tab:transfer_combined")}
    missing = [k for k in [(m, me) for m in MODELS for me in METHODS] if k not in a]
    missing += [k for k in [(m, tg) for m in MODELS for tg in TARGETS] if k not in t]
    if missing:
        raise SystemExit(f"rows missing from the SI tables: {missing}")
    assert all(len(v) == 5 for v in a.values()) and all(len(v) == 9 for v in t.values())
    zs = {k: np.array(v[:5]) for k, v in t.items()}
    ft = {k: np.array(v[5:]) for k, v in t.items()}
    return a, zs, ft


def hollow(ax, x, y):
    ax.plot([x], [y], marker="o", ms=7.0, mfc="none", mec="black", mew=1.1, ls="none", zorder=7)


def main():
    a, zs, ft = load()
    # Manual layout: three rows, each with its own legend line above the panels (figure fractions).
    fig = plt.figure(figsize=(5.6, 6.4))
    L, R = 0.105, 0.995
    rows = {  # (axes top, axes bottom, legend y)
        "a": (0.925, 0.735, 0.968),
        "b": (0.610, 0.430, 0.653),
        "c": (0.285, 0.090, 0.328),
    }
    axa = fig.add_gridspec(1, 5, left=L, right=R, top=rows["a"][0], bottom=rows["a"][1], wspace=0.10).subplots(sharey=True)
    axb = fig.add_gridspec(1, 3, left=L, right=R, top=rows["b"][0], bottom=rows["b"][1], wspace=0.07).subplots(sharey=True)
    axc = fig.add_gridspec(1, 3, left=L, right=R, top=rows["c"][0], bottom=rows["c"][1], wspace=0.07).subplots(sharey=True)

    # (a) source geometries, three pretraining designs
    x = np.arange(len(MODELS))
    w = 0.26
    for j, (ax, src) in enumerate(zip(axa, SOURCES)):
        for k, meth in enumerate(METHODS):
            y = [a[(m, meth)][j] for m in MODELS]
            ax.bar(x + (k - 1) * w, y, width=w, color=METHOD_COLOR[meth], edgecolor="black",
                   linewidth=0.35, label=meth, zorder=3)
        ax.set_title(src, pad=3)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_TEX[m] for m in MODELS], rotation=50, ha="right", rotation_mode="anchor", fontsize=6.5)
        ax.set_yscale("log")
        ax.grid(True, which="both", axis="y", **DOT_GRID)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    axa[0].set_ylabel("Relative $L_2$ error (%)")
    h, l = axa[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="center", bbox_to_anchor=((L + R) / 2, rows["a"][2]), columnspacing=1.4,
               handlelength=1.6, handletextpad=0.5)

    # (b) zero-shot from individual pretraining: sources on x, dodged models, best hollow
    xs = np.arange(len(SOURCES), dtype=float)
    off = np.linspace(-0.24, 0.24, len(MODELS))
    allv = np.concatenate(list(zs.values()))
    for ax, tg in zip(axb, TARGETS):
        Y = np.vstack([zs[(m, tg)] for m in MODELS])
        for i, m in enumerate(MODELS):
            ax.scatter(xs + off[i], Y[i], s=20, marker=MARKER[m], facecolor=COLOR[m], edgecolor="white",
                       linewidth=0.4, zorder=4, label=MODEL_TEX[m])
        for j in range(len(SOURCES)):
            i = int(np.argmin(Y[:, j]))
            hollow(ax, xs[j] + off[i], Y[i, j])
        ax.set_title(tg, pad=3)
        ax.set_yscale("log")
        ax.set_ylim(allv.min() * 0.7, allv.max() * 1.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(SOURCES, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.6, len(SOURCES) - 0.4)
        ax.grid(True, which="both", **DOT_GRID)
        ax.set_axisbelow(True)
    axb[0].set_ylabel("Relative $L_2$ error (%)")
    axb[1].set_xlabel("Source geometry of individual pretraining")
    hb = [Line2D([], [], marker=MARKER[m], color=COLOR[m], ls="none", ms=4.2, label=MODEL_TEX[m]) for m in MODELS]
    hb.append(Line2D([], [], marker="o", mfc="none", mec="black", mew=1.0, color="none", ls="none", ms=6.5,
                     label="Best model"))
    fig.legend(handles=hb, ncol=6, loc="center", bbox_to_anchor=((L + R) / 2, rows["b"][2]), columnspacing=1.0,
               handlelength=1.0, handletextpad=0.4)

    # (c) single-head pretraining on five sources, recycled head fine-tuned with the body frozen
    xp = np.array([1, 10, 100, 1000], dtype=float)
    for ax, tg in zip(axc, TARGETS):
        Y = np.vstack([ft[(m, tg)] for m in MODELS])
        for i, m in enumerate(MODELS):
            ax.plot(xp, Y[i], color=COLOR[m], marker=MARKER[m], lw=1.4, ms=4.0, mec="white", mew=0.3,
                    label=MODEL_TEX[m], zorder=4)
        for j in range(len(N_FT)):
            i = int(np.argmin(Y[:, j]))
            hollow(ax, xp[j], Y[i, j])
        ax.set_title(tg, pad=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(xp)
        ax.set_xticklabels([str(n) for n in N_FT])
        ax.set_xlim(0.6, 1700)
        ax.grid(True, which="both", **DOT_GRID)
        ax.set_axisbelow(True)
    axc[0].set_ylabel("Relative $L_2$ error (%)")
    axc[1].set_xlabel("Target equilibria $N$ for recycled-head fine-tuning (zero-shot at 0)")
    hc = [Line2D([], [], marker=MARKER[m], color=COLOR[m], lw=1.4, ms=4.0, label=MODEL_TEX[m]) for m in MODELS]
    hc.append(Line2D([], [], marker="o", mfc="none", mec="black", mew=1.0, color="none", ls="none", ms=6.5,
                     label="Best model"))
    fig.legend(handles=hc, ncol=6, loc="center", bbox_to_anchor=((L + R) / 2, rows["c"][2]), columnspacing=1.0,
               handlelength=1.6, handletextpad=0.4)

    for letter, (_, _, ly) in rows.items():
        fig.text(0.012, ly, f"{letter})", fontsize=10, fontweight="bold", ha="left", va="center")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", OUT)
    # Provenance check printed for the log: a few cells that must match the SI tables.
    print("FNO individual sources:", a[("FNO", "Individual")])
    print("FNO zero-shot on SPH:", zs[("FNO", "SPH")], " WNO recycled head on KSTAR:", ft[("WNO", "KSTAR")])


if __name__ == "__main__":
    main()
