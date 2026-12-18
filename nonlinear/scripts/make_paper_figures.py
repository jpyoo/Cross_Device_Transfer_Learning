"""Publication figures for the revised manuscript (vector PDF, Nature Communications style).

Reads only compiled result tables (results/tables/...) and the gs_v2 dataset (data/gs_v2/*.h5);
no training or inference. Writes manuscript/Figures/fig_*.pdf.

    python scripts/make_paper_figures.py            # all figures
    python scripts/make_paper_figures.py transfer   # only fig_transfer.pdf (any subset of names)

Main text (revision of 2026-11-06): fig_nl_transfer.pdf (a: transfer curves, b: strategies, c: pretraining
set) replaces the three separate figures, which remain available; fig_heads.pdf (per-device heads) and
fig_resolution.pdf go to the appendix. The qualitative discretization figure is scripts/make_resolution_figure.py.
"""
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
DATA = ROOT / "data" / "gs_v2"
OUT = ROOT / "manuscript" / "Figures"

MM = 1 / 25.4
W2 = 180 * MM   # double column
W1 = 88 * MM    # single column

# Style matched to the original submission figures (result_figures.pdf / target_vis.pdf):
# Times-like serif text, STIX math, boxed axes, dotted grid on log error axes, tab10 model colours.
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
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "lines.linewidth": 1.2,
    "lines.markersize": 3.5,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
})

INK = "#222222"
GRID_GREY = "#CFCFCF"
DOT_GRID = dict(ls=":", lw=0.4, color="#BDBDBD")
TITLE_FS = 8.5     # panel titles (model / group names above axes)

# ---- fixed model colours (matplotlib tab10, same palette as the original submission figures) ----
MODEL_COLOR = {
    "FNO": "#1f77b4",      # blue
    "MIONet": "#ff7f0e",   # orange
    "NOMAD": "#2ca02c",    # green
    "WNO": "#9467bd",      # purple
    "POD-MLP": "#8c564b",  # brown (new model, not in the original study)
}
ARCH_LABEL = {
    "FNO": "FNO", "WNO_DWT": "WNO", "POD_MLP": "POD-MLP",
    "NOMAD": "NOMAD", "MIONet": "MIONet",
    "NOMAD+bc_mask": "NOMAD (BC enforced)", "MIONet+bc_mask": "MIONet (BC enforced)",
}


def base_model(arch):
    return ARCH_LABEL[arch.replace("+bc_mask", "")]


def model_color(arch):
    return MODEL_COLOR[base_model(arch)]


TARGETS = ["interp", "neg_delta", "low_aspect", "high_kappa", "high_delta", "fp_shift"]
TARGET_LABEL = {
    "interp": "Interpolation", "neg_delta": "Negative δ", "low_aspect": "Low aspect ratio",
    "high_kappa": "High κ", "high_delta": "High δ", "fp_shift": "Profile shift (FF′<0)",
    "id": "In-distribution (ID)",
}
# target-family colours (Paul Tol 'muted'), used only for the dataset figure
TARGET_COLOR = {
    "id": "#9A9A9A", "interp": "#000000", "neg_delta": "#332288", "low_aspect": "#44AA99",
    "high_kappa": "#117733", "high_delta": "#882255", "fp_shift": "#AA8800",
}

# strategies: a grey ramp ordered by how much of the network is trained (distinct from model hues)
STRATEGIES = ["new_head", "head_only", "partial_backbone", "full_finetune", "scratch"]
STRAT_LABEL = {
    "zero_shot": "Zero-shot", "scratch": "From scratch", "new_head": "New head",
    "head_only": "Head only (frozen body)", "partial_backbone": "Partial backbone",
    "full_finetune": "Full fine-tune",
}
STRAT_STYLE = {
    "new_head": dict(color="#B0B0B0", ls="-", marker="v", mfc="#B0B0B0"),
    "head_only": dict(color="#808080", ls="-", marker="s", mfc="#808080"),
    "partial_backbone": dict(color="#505050", ls="-", marker="D", mfc="#505050"),
    "full_finetune": dict(color="#000000", ls="-", marker="o", mfc="#000000"),
    "scratch": dict(color="#000000", ls=(0, (4, 2)), marker="o", mfc="white"),
}

NS = [10, 30, 100, 300, 1000, 2500]
X0 = 4.0   # x position used for N = 0 (zero-shot) on log-N axes


def panel_letter(fig, ax, letter, dx=-0.045, dy=0.0, transform_fig=False):
    """Bold 'a)', 'b)', ... at the top-left outside the axes (original-submission convention)."""
    bb = ax.get_position()
    fig.text(bb.x0 + dx, bb.y1 + dy, f"{letter})", fontsize=10, fontweight="bold", va="bottom", ha="left")


def log_n_axis(ax, xmax=3500):
    ax.set_xscale("log")
    ax.set_xlim(X0 / 1.35, xmax)
    ax.xaxis.set_major_locator(FixedLocator([X0, 10, 100, 1000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if abs(v - X0) < 1e-6 else f"{v:g}"))
    ax.xaxis.set_minor_locator(FixedLocator([n for d in (10, 100, 1000) for n in np.arange(2, 10) * d if n < xmax]))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def pct_axis(ax, ticks=(0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)):
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    ax.yaxis.set_major_locator(FixedLocator([t for t in ticks]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(lo, hi)
    ax.grid(True, which="both", axis="y", **DOT_GRID)
    ax.set_axisbelow(True)


def thresholds(ax, levels=(1, 2, 5)):
    for t in levels:
        ax.axhline(t, color=GRID_GREY, lw=0.5, zorder=0)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", OUT / name)


# ================================================================================================
# data helpers
# ================================================================================================
def p1_long():
    d = pd.read_csv(TAB / "p1" / "p1_long.csv")
    d["err"] = 100 * d["rel_l2_full"]
    return d


def p1_summary():
    d = pd.read_csv(TAB / "p1" / "p1_summary.csv")
    d["m"] = 100 * d["rel_l2_full_mean"]
    d["s"] = 100 * d["rel_l2_full_std"].fillna(0)
    return d


def p1_threshold_agg():
    """The aggregated (second) block of p1_threshold.csv."""
    txt = (TAB / "p1" / "p1_threshold.csv").read_text().splitlines()
    start = [i for i, l in enumerate(txt) if l.startswith("arch,target,strategy,threshold_pct")][0]
    return pd.read_csv(io.StringIO("\n".join(txt[start:])))


def parse_md_table(lines):
    rows = [l for l in lines if l.startswith("|") and not set(l.replace("|", "").strip()) <= set("-: ")]
    head = [c.strip() for c in rows[0].strip("|").split("|")]
    body = [[c.strip() for c in r.strip("|").split("|")] for r in rows[1:]]
    return pd.DataFrame(body, columns=head)


def pod_ridge_table():
    lines = (TAB / "p3" / "pod_ridge.md").read_text().splitlines()
    i0 = [i for i, l in enumerate(lines) if l.startswith("| model | arm |")][0]
    blk = []
    for l in lines[i0:]:
        if not l.startswith("|"):
            break
        blk.append(l)
    df = parse_md_table(blk)
    out = {}
    for _, r in df.iterrows():
        vals = {}
        for c in df.columns[2:]:
            n = int(c.split("=")[1])
            v = r[c]
            vals[n] = float(v) if re.match(r"^[\d.]+$", v) else np.nan
        out[(r["model"], r["arm"])] = vals
    return out


# ================================================================================================
# Figure 1: dataset
# ================================================================================================
def miller(eps, kap, dlt, n=200):
    t = np.linspace(0, 2 * np.pi, n)
    return 1 + eps * np.cos(t + np.arcsin(dlt) * np.sin(t)), eps * kap * np.sin(t)


def fig_dataset():
    import h5py
    if not DATA.exists():
        print("data/gs_v2 missing: skipping fig_dataset")
        return
    rng = np.random.default_rng(0)

    def params(fname, n=None):
        with h5py.File(DATA / fname, "r") as f:
            p = {k: f["params"][k][:] for k in ("epsilon", "kappa", "delta", "f_p")}
        m = len(p["epsilon"])
        idx = np.sort(rng.choice(m, n, replace=False)) if (n and n < m) else np.arange(m)
        return {k: v[idx] for k, v in p.items()}

    pts = {"id": params("id_train.h5", 2500)}
    for t in TARGETS:
        pts[t] = params(f"{t}_test.h5", 400)
    with h5py.File(DATA / "anchors.h5", "r") as f:
        anchors = json.loads(f.attrs["anchors"])
        regions = json.loads(f.attrs["anchor_regions"])
        box = None
    with h5py.File(DATA / "interp_test.h5", "r") as f:
        box = json.loads(f.attrs["box"])

    fig = plt.figure(figsize=(W2, 118 * MM))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.82], hspace=0.28)
    top = gs[0].subgridspec(1, 3, width_ratios=[1, 1, 0.62], wspace=0.32)
    axk = fig.add_subplot(top[0])
    axd = fig.add_subplot(top[1])
    axl = fig.add_subplot(top[2]); axl.axis("off")

    ID_BOX = {"eps": (0.25, 0.5), "kappa": (1.0, 2.0), "delta": (0.0, 0.55)}
    shown = {"kappa": ["id", "low_aspect", "high_kappa", "interp"],
             "delta": ["id", "neg_delta", "low_aspect", "high_delta", "interp"]}
    for ax, ykey in ((axk, "kappa"), (axd, "delta")):
        for fam in shown[ykey]:
            p = pts[fam]
            c = TARGET_COLOR[fam]
            if fam == "id":
                ax.add_patch(Rectangle((ID_BOX["eps"][0], ID_BOX[ykey][0]), ID_BOX["eps"][1] - ID_BOX["eps"][0],
                                       ID_BOX[ykey][1] - ID_BOX[ykey][0], fc="#E4E4E4", ec="#9A9A9A", lw=0.5,
                                       zorder=0))
            ax.scatter(p["epsilon"], p[ykey], s=1.2, c=c, alpha=0.3 if fam == "id" else 0.55,
                       lw=0, rasterized=True, zorder=1 if fam == "id" else 2)
        b = box
        ax.add_patch(Rectangle((b["eps"][0], b[ykey][0]), b["eps"][1] - b["eps"][0], b[ykey][1] - b[ykey][0],
                               fill=False, ec="black", lw=0.8, zorder=4))
        for name, e, k, dl in anchors:
            y = k if ykey == "kappa" else dl
            out_box = len(regions[name]) == 0
            ax.plot(e, y, marker="*", ms=6 if out_box else 4.5, mfc="black" if out_box else "white",
                    mec="black", mew=0.5, ls="none", zorder=6)
            if out_box or name == "ITER":
                lab = {"KSTAR": "KSTAR", "NSTX": "NSTX", "Spheromak": "Spheromak", "ITER": "ITER"}[name]
                off, ha, va = {("KSTAR", "kappa"): ((0, 5), "center", "bottom"),
                               ("KSTAR", "delta"): ((5, 0), "left", "center"),
                               ("NSTX", "kappa"): ((0, 5), "center", "bottom"),
                               ("NSTX", "delta"): ((0, 5), "center", "bottom"),
                               ("Spheromak", "kappa"): ((0, 5), "center", "bottom"),
                               ("Spheromak", "delta"): ((0, -5), "center", "top"),
                               ("ITER", "kappa"): ((5, 0), "left", "center"),
                               ("ITER", "delta"): ((-4, 0), "right", "center")}[(name, ykey)]
                ax.annotate(lab, (e, y), xytext=off, textcoords="offset points", fontsize=6.5,
                            ha=ha, va=va, zorder=7)
        ax.set_xlabel("Inverse aspect ratio ε")
        ax.set_xlim(0.2, 1.0)
    axk.set_ylabel("Elongation κ")
    axk.set_ylim(0.9, 2.9)
    axd.set_ylabel("Triangularity δ")
    axd.set_ylim(-0.7, 0.85)
    axd.axhline(0, color=GRID_GREY, lw=0.5, zorder=0)
    axk.text(0.98, 0.98, "Negative δ, high δ and\nprofile shift lie in the\nID (ε, κ) range", ha="right",
             va="top", fontsize=6.3, color="#555555", transform=axk.transAxes)
    axd.text(0.98, 0.04, "High κ and profile shift\nlie in the ID (ε, δ) range", ha="right", va="bottom",
             fontsize=6.3, color="#555555", transform=axd.transAxes)

    handles = [Line2D([], [], marker="o", ls="none", ms=3.5, mfc=TARGET_COLOR[f], mec="none",
                      label="In-distribution (ID, shaded box)" if f == "id" else TARGET_LABEL[f]) for f in ["id", "neg_delta", "low_aspect", "high_kappa", "high_delta"]]
    handles.insert(1, Patch(fc="none", ec="black", lw=0.8, label="Interpolation box\n(held out from ID)"))
    handles.append(Line2D([], [], marker="o", ls="none", ms=3.5, mfc=TARGET_COLOR["fp_shift"], mec="none",
                          label="Profile shift (FF′<0):\nID shapes, f$_p$ 1.0–1.3"))
    handles.append(Line2D([], [], marker="*", ls="none", ms=6, mfc="black", mec="black",
                          label="Out-of-box device"))
    handles.append(Line2D([], [], marker="*", ls="none", ms=4.5, mfc="white", mec="black", mew=0.5,
                          label="In-box device\n(DIII-D ×3, ITER, ITER reactor)"))
    axl.legend(handles=handles, loc="center left", bbox_to_anchor=(-0.05, 0.5), handlelength=1.2,
               labelspacing=0.75, borderaxespad=0)

    # ---- (b) example equilibria, common physical scale ---------------------------------------
    fams = ["id"] + TARGETS
    files = {"id": "id_test.h5", **{t: f"{t}_test.h5" for t in TARGETS}}
    centre = {"id": (0.37, 1.5, 0.27), "interp": (0.375, 1.5, 0.275), "neg_delta": (0.37, 1.5, -0.35),
              "low_aspect": (0.68, 1.5, 0.3), "high_kappa": (0.37, 2.6, 0.3), "high_delta": (0.37, 1.5, 0.72),
              "fp_shift": (0.37, 1.5, 0.3)}
    bot = gs[1].subgridspec(1, 7, wspace=0.08)
    axes_b = []
    for j, fam in enumerate(fams):
        ax = fig.add_subplot(bot[j])
        axes_b.append(ax)
        with h5py.File(DATA / files[fam], "r") as f:
            P = f["params"]
            e, k, d = P["epsilon"][:], P["kappa"][:], P["delta"][:]
            fp = P["f_p"][:]
            ref = P["is_reference"][:].astype(bool)
            ce, ck, cd = centre[fam]
            dist = ((e - ce) / 0.25) ** 2 + ((k - ck) / 1.0) ** 2 + ((d - cd) / 0.55) ** 2
            dist[ref] = np.inf
            if fam == "fp_shift":
                dist += ((fp - 1.2) / 0.3) ** 2
            else:
                dist += ((fp - 0.5) / 1.0) ** 2
            i = int(np.argmin(dist))
            psi, R, Z = f["psi"][i], f["R"][i], f["Z"][i]
            e, k, d = float(e[i]), float(k[i]), float(d[i])
        x = psi / psi.min()          # 1 at axis, 0 at boundary
        c = TARGET_COLOR[fam] if fam != "id" else "#555555"
        ax.contour(R, Z, x.T, levels=np.linspace(0.1, 0.9, 7), colors=c, linewidths=0.5)
        rb, zb = miller(e, k, d)
        ax.plot(rb, zb, color="black", lw=0.9)
        ax.set_aspect("equal")
        ax.set_xlim(0.2, 1.8)
        ax.set_ylim(-1.3, 1.3)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        lab = {"fp_shift": "Profile shift\n(FF′<0)", "low_aspect": "Low aspect\nratio",
               "id": "In-distribution\n(ID)"}.get(fam, TARGET_LABEL[fam])
        ax.text(0.5, 1.0, lab, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5)
    # scale bar on the first panel (code units, R0 = 1)
    a0 = axes_b[0]
    a0.plot([0.3, 0.8], [-1.2, -1.2], color=INK, lw=0.8)
    a0.text(0.55, -1.17, "0.5 R$_0$", ha="center", va="bottom", fontsize=6)

    fig.canvas.draw()
    panel_letter(fig, axk, "a", dx=-0.06, dy=0.01)
    panel_letter(fig, axes_b[0], "b", dx=-0.055, dy=0.05)
    save(fig, "fig_dataset.pdf")


# ================================================================================================
# Figure 2: transfer curves per target
# ================================================================================================
TRANSFER_ARCHS = ["FNO", "WNO_DWT", "POD_MLP", "NOMAD+bc_mask", "MIONet+bc_mask"]


def _draw_transfer(fig, sub, shape=(2, 3)):
    """Error-versus-N panels, one per target family, into subgridspec `sub` (2 x 3 or 1 x 6).
    Returns (axes array, legend handles)."""
    s = p1_summary()
    nr, nc = shape
    g = sub.subgridspec(nr, nc, wspace=0.08, hspace=0.22)
    axs = np.empty((nr, nc), dtype=object)
    jit = dict(zip(TRANSFER_ARCHS, [0.84, 0.92, 1.0, 1.08, 1.17]))
    for k, t in enumerate(TARGETS):
        i, j = divmod(k, nc)
        ax = fig.add_subplot(g[i, j], sharex=axs[0, 0] if k else None, sharey=axs[0, 0] if k else None)
        axs[i, j] = ax
        thresholds(ax)
        for a in TRANSFER_ARCHS:
            c = model_color(a)
            for strat, ls in (("full_finetune", "-"), ("scratch", (0, (3.5, 1.8)))):
                d = s[(s.arch == a) & (s.target == t) & (s.strategy == strat)].sort_values("N")
                ax.fill_between(d.N, (d.m - d.s).clip(lower=1e-3), d.m + d.s, color=c, alpha=0.18, lw=0)
                ax.plot(d.N, d.m, color=c, ls=ls, lw=1.0 if strat == "full_finetune" else 0.8)
            z = s[(s.arch == a) & (s.target == t) & (s.strategy == "zero_shot")]
            ax.plot(X0 * jit[a], z.m.values[0], marker="o", ms=3.2, color=c, mec="white", mew=0.3, ls="none",
                    zorder=5)
        ax.text(0.97, 0.97, TARGET_LABEL[t], transform=ax.transAxes, ha="right", va="top", fontsize=8)
        log_n_axis(ax)
        ax.axvline(X0 * 1.6, color=GRID_GREY, lw=0.4, ls=":", zorder=0)
        if i < nr - 1:
            plt.setp(ax.get_xticklabels(), visible=False)
    axs[0, 0].set_ylim(0.04, 100)
    for ax in axs.flat:
        pct_axis(ax, ticks=(0.1, 1, 10, 100))
        ax.yaxis.set_minor_locator(FixedLocator([0.05, 0.2, 0.5, 2, 5, 20, 50]))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if v in (2, 5) else ""))
    for ax in axs[:, 1:].flat:
        plt.setp(ax.get_yticklabels(), visible=False)
        plt.setp(ax.get_yticklabels(minor=True), visible=False)
    for ax in axs[:, 0]:
        ax.set_ylabel("Relative L$_2$ error of ψ (%)")
    for ax in axs[-1]:
        ax.set_xlabel("Target samples N")
    mh = [Line2D([], [], color=model_color(a), lw=1.5, label=ARCH_LABEL[a]) for a in TRANSFER_ARCHS]
    sh = [Line2D([], [], color=INK, lw=1.0, label="Full fine-tune"),
          Line2D([], [], color=INK, lw=0.8, ls=(0, (3.5, 1.8)), label="From scratch"),
          Line2D([], [], color=INK, marker="o", ms=3.2, ls="none", label="Zero-shot (N = 0)"),
          Patch(fc=INK, alpha=0.18, label="± s.d. over 3 seeds")]
    return axs, mh + sh


def fig_transfer():
    fig = plt.figure(figsize=(W2, 112 * MM))
    gs = fig.add_gridspec(1, 1, bottom=0.17)
    axs, h = _draw_transfer(fig, gs[0])
    fig.canvas.draw()
    for ax, l in zip(axs.flat, "abcdef"):
        panel_letter(fig, ax, l, dx=-0.035 if ax in axs[:, 0] else -0.015, dy=0.005)
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0), columnspacing=1.6,
               handlelength=2.2)
    save(fig, "fig_transfer.pdf")


# ================================================================================================
# Figure 3: strategies per model (mean over 6 targets)
# ================================================================================================
STRAT_ARCHS = ["FNO", "WNO_DWT", "POD_MLP", "NOMAD+bc_mask", "MIONet+bc_mask"]


def target_mean(long, arch, strat):
    # the six controlled families only (p1_long.csv also carries the anchor-device targets since 2026-10)
    d = long[(long.arch == arch) & (long.strategy == strat) & long.target.isin(TARGETS)]
    per_seed = d.groupby(["N", "seed"]).err.mean().reset_index()   # mean over the 6 targets per seed
    ntar = d.groupby(["N", "seed"]).target.nunique()
    assert (ntar == 6).all(), (arch, strat)
    g = per_seed.groupby("N").err
    return g.mean(), g.std(ddof=1).fillna(0)


def _draw_strategies(fig, sub):
    """One panel per model: mean error over the six targets versus N for every adaptation strategy.
    Returns (axes list, legend handles)."""
    long = p1_long()
    g = sub.subgridspec(1, len(STRAT_ARCHS), wspace=0.1)
    axs = []
    for j, a in enumerate(STRAT_ARCHS):
        ax = fig.add_subplot(g[j], sharey=axs[0] if axs else None)
        axs.append(ax)
        thresholds(ax)
        zm, _ = target_mean(long, a, "zero_shot")
        ax.axhline(zm.values[0], color="#000000", lw=0.7, ls=":", zorder=1)
        ax.plot(X0, zm.values[0], marker="*", ms=5, color="black", ls="none", zorder=5)
        for st in STRATEGIES:
            m, sd = target_mean(long, a, st)
            sty = STRAT_STYLE[st]
            ax.fill_between(m.index, (m - sd).clip(lower=1e-3), m + sd, color=sty["color"], alpha=0.15, lw=0)
            ax.plot(m.index, m.values, color=sty["color"], ls=sty["ls"], marker=sty["marker"], mfc=sty["mfc"],
                    mec=sty["color"], mew=0.6, ms=2.6, lw=0.9)
        log_n_axis(ax)
        ax.set_xlabel("Target samples N")
        # model name with its colour swatch
        ax.text(0.5, 1.03, ARCH_LABEL[a].replace(" (BC", "\n(BC"), transform=ax.transAxes, ha="center",
                va="bottom", fontsize=TITLE_FS, linespacing=1.0)
        ax.plot([0.08, 0.92], [1.0, 1.0], transform=ax.transAxes, color=model_color(a), lw=2.0, clip_on=False,
                solid_capstyle="butt")
        if j:
            plt.setp(ax.get_yticklabels(), visible=False)
    axs[0].set_ylim(0.08, 60)
    for ax in axs:
        pct_axis(ax, ticks=(0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50))
    axs[0].set_ylabel("Relative L$_2$ error of ψ (%)\nmean over 6 target families")
    h = [Line2D([], [], color="black", ls=":", lw=0.7, marker="*", ms=5, label="Zero-shot")]
    for st in ["scratch", "new_head", "head_only", "partial_backbone", "full_finetune"]:
        sty = STRAT_STYLE[st]
        h.append(Line2D([], [], color=sty["color"], ls=sty["ls"], marker=sty["marker"], mfc=sty["mfc"],
                        mec=sty["color"], mew=0.6, ms=3, lw=0.9, label=STRAT_LABEL[st]))
    return axs, h


def fig_strategies():
    fig = plt.figure(figsize=(W2, 56 * MM))
    gs = fig.add_gridspec(1, 1, bottom=0.3)
    axs, h = _draw_strategies(fig, gs[0])
    fig.canvas.draw()
    for ax, l in zip(axs, "abcde"):
        panel_letter(fig, ax, l, dx=-0.03 if l == "a" else -0.012, dy=0.06)
    fig.legend(handles=h, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.0), columnspacing=1.5,
               handlelength=2.4)
    save(fig, "fig_strategies.pdf")


# ================================================================================================
# Figure 4: samples needed to reach 1% / 2%
# ================================================================================================
def fig_threshold():
    th = p1_threshold_agg()
    archs = ["FNO", "WNO_DWT", "POD_MLP"]
    strats = ["scratch", "head_only", "full_finetune"]
    cap = {"scratch": 2500, "head_only": 1000, "full_finetune": 1000}
    FLOOR = 2.0
    fig, axs = plt.subplots(1, 3, figsize=(W2, 72 * MM), sharey=True)
    fig.subplots_adjust(wspace=0.08, bottom=0.27, left=0.13)
    off = {"scratch": -0.24, "head_only": 0.0, "full_finetune": 0.24}
    TSTY = {"scratch": dict(color="#000000", marker="^", ls=(0, (2.5, 1.5))),
            "head_only": dict(color="#808080", marker="s", ls="-"),
            "full_finetune": dict(color="#000000", marker="o", ls="-")}
    for ax, a in zip(axs, archs):
        for i, t in enumerate(TARGETS):
            y0 = i
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#F3F3F3", lw=0, zorder=0)
            for st in strats:
                y = y0 + off[st]
                sty = TSTY[st]
                xs = {}
                for thr in (1, 2):
                    r = th[(th.arch == a) & (th.target == t) & (th.strategy == st) & (th.threshold_pct == thr)].iloc[0]
                    if r.n_reached < r.n_seeds:
                        xs[thr] = ("cap", cap[st])
                    elif r["mean"] == 0:
                        xs[thr] = ("zero", FLOOR)
                    else:
                        xs[thr] = ("val", max(r["mean"], FLOOR * 1.25))
                # connector between the 2 % and 1 % markers
                ax.plot([xs[2][1], xs[1][1]], [y, y], color=sty["color"], lw=0.6, ls=sty["ls"], zorder=2)
                for thr in (2, 1):
                    kind, x = xs[thr]
                    filled = thr == 1
                    if kind == "cap":
                        ax.plot(x, y, marker=">", ms=4, color=sty["color"],
                                mfc=sty["color"] if filled else "white", mec=sty["color"], mew=0.6, zorder=4)
                    else:
                        ax.plot(x, y, marker=sty["marker"], ms=3.6 if st == "scratch" else 3.4,
                                mfc=sty["color"] if filled else "white",
                                mec=sty["color"], mew=0.6, ls="none", zorder=4)
        ax.axvline(FLOOR * 1.12, color=GRID_GREY, lw=0.5, zorder=1)
        for c in (1000, 2500):
            ax.axvline(c, color=GRID_GREY, lw=0.5, ls=":", zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(FLOOR / 1.5, 4200)
        ax.xaxis.set_major_locator(FixedLocator([FLOOR, 10, 100, 1000]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if abs(v - FLOOR) < 1e-6 else f"{v:g}"))
        ax.xaxis.set_minor_locator(FixedLocator([n for d in (10, 100, 1000) for n in np.arange(2, 10) * d]))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("Target samples needed")
        ax.text(0.5, 1.03, ARCH_LABEL[a], transform=ax.transAxes, ha="center", va="bottom", fontsize=TITLE_FS)
        ax.plot([0.08, 0.92], [1.0, 1.0], transform=ax.transAxes, color=model_color(a), lw=2.0, clip_on=False,
                solid_capstyle="butt")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(range(len(TARGETS)))
    axs[0].set_yticklabels([TARGET_LABEL[t] for t in TARGETS])
    axs[0].set_ylim(len(TARGETS) - 0.5, -0.5)
    fig.canvas.draw()
    for ax, l in zip(axs, "abc"):
        panel_letter(fig, ax, l, dx=-0.012 if l != "a" else -0.11, dy=0.035)
    h = []
    for st in strats:
        sty = TSTY[st]
        h.append(Line2D([], [], color=sty["color"], marker=sty["marker"], ms=3.4, ls=sty["ls"],
                        mfc=sty["color"], mec=sty["color"], lw=0.6, label=STRAT_LABEL[st]))
    h += [Line2D([], [], color=INK, marker="o", ms=3.4, mfc=INK, ls="none", label="1 % threshold (filled)"),
          Line2D([], [], color=INK, marker="o", ms=3.4, mfc="white", ls="none", label="2 % threshold (open)"),
          Line2D([], [], color=INK, marker=">", ms=4, ls="none", label="Not reached by the largest N"),
          Line2D([], [], color="none", label="0 = zero-shot already below threshold")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.55, 0.0), columnspacing=1.4,
               handlelength=2.0)
    save(fig, "fig_threshold.pdf")


# ================================================================================================
# Figure 5: pretraining set (P2) and multi-head (P2c)
# ================================================================================================
def _p1_as_p2(arch):
    """P1 (20k pretraining) and scratch values of an arch in the layout of p2_summary.csv (fractions)."""
    long = p1_long()
    long = long[(long.arch == arch) & long.target.isin(TARGETS)]
    rows = []
    for seed, g in long.groupby("seed"):
        m = lambda s, n: g[(g.strategy == s) & (g.N == n)].err.mean() / 100  # noqa: E731
        rows.append({"arch": arch, "arm": "20k random (P1)", "seed": seed, "zero_shot": m("zero_shot", 0),
                     "full_finetune/100": m("full_finetune", 100), "full_finetune/1000": m("full_finetune", 1000),
                     "scratch/1000": m("scratch", 1000)})
    return pd.DataFrame(rows)


P2_ARCHS = ["WNO_DWT", "FNO", "POD_MLP", "NOMAD", "MIONet"]


def _draw_pretraining(fig, sub):
    """One panel per model: zero-shot and fine-tuned error versus the pretraining set (P2).
    Returns (axes list, legend handles for the markers)."""
    p2 = pd.read_csv(TAB / "p2" / "p2_summary.csv")
    # owner (2026-10-27): all models in the pretraining-set panel; archs without a P2 sweep show their
    # 20k (P1) and scratch values only, until the sweep is run for them
    have20k = set(p2[p2.arm == "20k random (P1)"].arch)
    p2 = pd.concat([p2] + [_p1_as_p2(a) for a in P2_ARCHS if a not in have20k], ignore_index=True)
    arm_order = ["1000 ITER only", "1000 random", "20k random (P1)", "50k random", "100k random"]
    arm_lab = ["1k\nITER", "1k", "20k", "50k", "100k"]
    g = sub.subgridspec(1, len(P2_ARCHS), wspace=0.1)
    metrics = [("zero_shot", "Zero-shot", "o", "open"), ("full_finetune/100", "Full fine-tune N = 100", "s", "fill"),
               ("full_finetune/1000", "Full fine-tune N = 1000", "D", "fill")]
    axs = []
    for j, a in enumerate(P2_ARCHS):
        ax = fig.add_subplot(g[j], sharey=axs[0] if axs else None)
        axs.append(ax)
        thresholds(ax)
        c = model_color(a)
        d = p2[p2.arch == a]
        xoff = {"zero_shot": -0.2, "full_finetune/100": 0.0, "full_finetune/1000": 0.2}
        for col, lab, mk, fill in metrics:
            gg = d.groupby("arm")[col]
            m = 100 * gg.mean().reindex(arm_order)
            sd = 100 * gg.std(ddof=1).reindex(arm_order)
            x = np.arange(len(arm_order)) + xoff[col]
            ax.errorbar(x, m, yerr=sd, fmt=mk, ms=3.2, color=c, mfc="white" if fill == "open" else c,
                        mec=c, mew=0.7, elinewidth=0.6, capsize=0, ls="none", zorder=4)
            ax.plot(x, m, color=c, lw=0.4, alpha=0.6, zorder=3)
        scr = 100 * d["scratch/1000"].mean()
        ax.axhline(scr, color=c, ls=(0, (4, 2)), lw=0.8, zorder=2)
        ax.text(len(arm_order) - 0.5, scr, "scratch N = 1000", color=INK, fontsize=6.5, ha="right", va="bottom")
        ax.set_xticks(range(len(arm_order)))
        ax.set_xticklabels(arm_lab)
        ax.set_xlim(-0.5, len(arm_order) - 0.5)
        ax.set_yscale("log")
        ax.text(0.5, 1.03, ARCH_LABEL[a], transform=ax.transAxes, ha="center", va="bottom", fontsize=TITLE_FS)
        ax.plot([0.08, 0.92], [1.0, 1.0], transform=ax.transAxes, color=c, lw=2.0, clip_on=False,
                solid_capstyle="butt")
        if j:
            plt.setp(ax.get_yticklabels(), visible=False)
    axs[0].set_ylim(0.08, 100)
    for ax in axs:
        pct_axis(ax, ticks=(0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100))
    axs[0].set_ylabel("Relative L$_2$ error of ψ (%)\nmean over 6 target families")
    axs[len(P2_ARCHS) // 2].set_xlabel("Pretraining set (random draws from ID unless marked ITER)")
    h = [Line2D([], [], color=INK, marker="o", mfc="white", ls="none", ms=3.2, label="Zero-shot"),
         Line2D([], [], color=INK, marker="s", ls="none", ms=3.2, label="Full fine-tune N = 100"),
         Line2D([], [], color=INK, marker="D", ls="none", ms=3.2, label="Full fine-tune N = 1000"),
         Line2D([], [], color=INK, ls=(0, (4, 2)), lw=0.8, label="From scratch N = 1000")]
    return axs, h


def _draw_heads(fig, sub):
    """Per-device heads versus a pooled head (P2c), FNO and WNO: one panel per evaluation group.
    Returns (axes list, legend handles)."""
    c2 = pd.read_csv(TAB / "p2c" / "p2c_long.csv")
    c_order = ["individual (ITER)", "multi-head", "single pooled", "P1 20k"]
    c_lab = ["ITER\nonly", "Multi-\nhead", "Single\npooled", "20k\nrand."]
    groups = [("controlled", "6 controlled targets (mean)"), ("anchor:KSTAR", "KSTAR"),
              ("anchor:NSTX", "NSTX"), ("anchor:Spheromak", "Spheromak")]
    g = sub.subgridspec(1, len(groups), wspace=0.1)
    axs = []
    for j, (grp, glab) in enumerate(groups):
        ax = fig.add_subplot(g[j], sharey=axs[0] if axs else None)
        axs.append(ax)
        thresholds(ax)
        for a, dx in (("FNO", -0.12), ("WNO_DWT", 0.12)):
            c = model_color(a)
            d = c2[c2.arch == a]
            if grp == "controlled":
                d = d[d.target.isin(TARGETS)].groupby(["arm", "seed"])[["zero_shot", "full_finetune/N100"]].mean()
                d = d.reset_index()
            else:
                d = d[d.target == grp]
            for col, mk, fill, ddx in (("zero_shot", "o", "open", -0.06), ("full_finetune/N100", "s", "fill", 0.06)):
                gg = d.groupby("arm")[col]
                m = 100 * gg.mean().reindex(c_order)
                sd = 100 * gg.std(ddof=1).reindex(c_order)
                x = np.arange(len(c_order)) + dx + ddx
                ax.errorbar(x, m, yerr=sd, fmt=mk, ms=3.0, color=c, mfc="white" if fill == "open" else c,
                            mec=c, mew=0.7, elinewidth=0.6, capsize=0, ls="none", zorder=4)
        ax.set_xticks(range(len(c_order)))
        ax.set_xticklabels(c_lab)
        ax.set_xlim(-0.5, len(c_order) - 0.5)
        ax.set_yscale("log")
        ax.text(0.5, 1.03, glab, transform=ax.transAxes, ha="center", va="bottom", fontsize=TITLE_FS)
        for xx in np.arange(0.5, len(c_order) - 0.5):
            ax.axvline(xx, color="#EEEEEE", lw=0.5, zorder=0)
        if j:
            plt.setp(ax.get_yticklabels(), visible=False)
    axs[0].set_ylim(0.08, 200)
    for ax in axs:
        pct_axis(ax, ticks=(0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100))
    axs[0].set_ylabel("Relative L$_2$ error of ψ (%)")
    h = [Line2D([], [], color=model_color(a), lw=2, label=ARCH_LABEL[a]) for a in ("FNO", "WNO_DWT")]
    h += [Line2D([], [], color=INK, marker="o", mfc="white", ls="none", ms=3.2, label="Zero-shot"),
          Line2D([], [], color=INK, marker="s", ls="none", ms=3.2, label="Full fine-tune N = 100")]
    return axs, h


def fig_pretraining():
    """Pretraining-set panel alone (the former fig_pretraining a; b is fig_heads)."""
    fig = plt.figure(figsize=(W2, 62 * MM))
    gs = fig.add_gridspec(1, 1, bottom=0.26, top=0.9)
    axs, h = _draw_pretraining(fig, gs[0])
    fig.canvas.draw()
    panel_letter(fig, axs[0], "a", dx=-0.06, dy=0.06)
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), columnspacing=1.5, handlelength=1.8)
    save(fig, "fig_pretraining.pdf")


def fig_heads():
    """Per-device heads versus pooled head (appendix figure)."""
    fig = plt.figure(figsize=(W2, 62 * MM))
    gs = fig.add_gridspec(1, 1, bottom=0.3, top=0.9)
    axs, h = _draw_heads(fig, gs[0])
    fig.canvas.draw()
    fig.text(0.5, axs[0].get_position().y0 - 0.16, "Pretraining arm", ha="center", va="top")
    for ax, l in zip(axs, "abcd"):
        panel_letter(fig, ax, l, dx=-0.06 if l == "a" else -0.012, dy=0.06)
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), columnspacing=1.5, handlelength=1.8)
    save(fig, "fig_heads.pdf")


def fig_nl_transfer():
    """Main-text transfer figure of the nonlinear study: (a) error versus N per target family,
    (b) adaptation strategies per model, (c) pretraining set per model. Rows 1, 3, 5 of the grid hold the
    panels; rows 2, 4, 6 are spacers (tick labels, legend, next row's titles)."""
    fig = plt.figure(figsize=(W2, 210 * MM))
    gs = fig.add_gridspec(6, 1, height_ratios=[1.0, 0.46, 1.0, 0.38, 1.0, 0.36], hspace=0.0, left=0.075,
                          right=0.99, top=0.975, bottom=0.01)
    axa, ha = _draw_transfer(fig, gs[0], shape=(1, 6))
    axb, hb = _draw_strategies(fig, gs[2])
    axc, hc = _draw_pretraining(fig, gs[4])
    axa[0, 0].set_ylabel("Relative L$_2$ error of ψ (%)")
    for ax in axa[0, :]:
        ax.set_xlabel("")
    axa[0, 2].set_xlabel("Target samples N")
    for ax in axb:
        ax.set_xlabel("")
    axb[2].set_xlabel("Target samples N")
    fig.canvas.draw()
    panel_letter(fig, axa[0, 0], "a", dx=-0.06, dy=0.012)
    panel_letter(fig, axb[0], "b", dx=-0.06, dy=0.05)
    panel_letter(fig, axc[0], "c", dx=-0.06, dy=0.05)
    for k, (h, ncol, frac) in enumerate(((ha, 5, 0.46), (hb, 6, 0.42), (hc, 4, 0.12))):
        bb = gs[2 * k + 1].get_position(fig)
        fig.legend(handles=h, loc="center", ncol=ncol, bbox_to_anchor=(0.53, bb.y0 + frac * (bb.y1 - bb.y0)),
                   columnspacing=1.3, handlelength=2.0, frameon=False)
    save(fig, "fig_nl_transfer.pdf")


# ================================================================================================
# Figure 6: POD + ridge / KRR baselines
# ================================================================================================
def fig_baselines():
    pr = pod_ridge_table()
    long = p1_long()
    fig, ax = plt.subplots(figsize=(W1, 80 * MM))
    fig.subplots_adjust(bottom=0.4, left=0.15, right=0.97, top=0.98)
    thresholds(ax)

    def xs(vals):
        n = np.array(sorted(vals)); v = np.array([vals[k] for k in n])
        ok = np.isfinite(v)
        x = np.where(n == 0, X0, n).astype(float)
        return x[ok], v[ok]

    lines = []
    for model, col in (("POD+ridge", "#9A9A9A"), ("POD+krr", "#000000")):
        for arm, ls, lw in (("transfer", "-", 0.8), ("transfer_prior", ":", 0.9), ("scratch", (0, (3.5, 1.8)), 0.7)):
            x, v = xs(pr[(model, arm)])
            ax.plot(x, v, color=col, ls=ls, lw=lw)
    pc = MODEL_COLOR["POD-MLP"]
    for arm, ls, mk in (("full_finetune", "-", "o"), ("head_only", (0, (1.2, 1.2)), "s"),
                        ("scratch", (0, (3.5, 1.8)), None)):
        x, v = xs(pr[("POD_MLP (P1)", arm)])
        ax.plot(x, v, color=pc, ls=ls, lw=1.1, marker=mk, ms=2.4)
    m, _ = target_mean(long, "WNO_DWT", "full_finetune")
    z, _ = target_mean(long, "WNO_DWT", "zero_shot")
    ax.plot(np.r_[X0, m.index.values], np.r_[z.values, m.values], color=MODEL_COLOR["WNO"], lw=1.1, marker="o",
            ms=2.4)
    log_n_axis(ax)
    ax.set_ylim(0.15, 35)
    pct_axis(ax, ticks=(0.2, 0.5, 1, 2, 5, 10, 20))
    ax.set_xlabel("Target samples N")
    ax.set_ylabel("Error, mean over 6 targets (%)")
    h = [Line2D([], [], color="#9A9A9A", lw=1.2, label="POD + ridge"),
         Line2D([], [], color="#000000", lw=1.2, label="POD + kernel ridge"),
         Line2D([], [], color=pc, lw=1.2, label="POD-MLP"),
         Line2D([], [], color=MODEL_COLOR["WNO"], lw=1.2, label="WNO (full fine-tune)"),
         Line2D([], [], color=INK, lw=0.8, label="Transfer (ridge/KRR)"),
         Line2D([], [], color=INK, lw=0.9, ls=":", label="Transfer + zero-shot prior"),
         Line2D([], [], color=INK, lw=1.1, marker="o", ms=2.4, label="Full fine-tune (POD-MLP)"),
         Line2D([], [], color=INK, lw=1.1, ls=(0, (1.2, 1.2)), marker="s", ms=2.4, label="Head only (POD-MLP)"),
         Line2D([], [], color=INK, lw=0.8, ls=(0, (3.5, 1.8)), label="From scratch")]
    fig.legend(handles=h[:4], loc="upper left", bbox_to_anchor=(0.02, 0.27), ncol=1, handlelength=2.0,
               title="Model", title_fontsize=7, alignment="left")
    fig.legend(handles=h[4:], loc="upper right", bbox_to_anchor=(1.0, 0.27), ncol=1, handlelength=2.6,
               title="Arm / strategy", title_fontsize=7, alignment="left")
    save(fig, "fig_baselines.pdf")


# ================================================================================================
# Figure 7: discretization transfer
# ================================================================================================
def fig_resolution():
    r = pd.read_csv(TAB / "p4" / "p4_resolution.csv")
    r["m"] = 100 * r["mean"]; r["s"] = 100 * r["std"]
    fams = [("Uniform", ["u33", "u65", "u129", "u257", "u513"], ["33", "65", "129", "257", "513"]),
            ("Non-nested", ["nn97", "nn193", "nn385"], ["97", "193", "385"]),
            ("Shifted", ["sh129", "sh513"], ["129", "513"]),
            ("Stretched", ["st129", "st513"], ["129", "513"]),
            ("Scattered", ["points"], ["2000\npts"])]
    models = [  # (table name, label, colour key, linestyle, marker, mfc)
        ("FNO (trained @33)", "FNO (trained on 33²)", "FNO", "-", "o", "fill"),
        ("FNO (trained @65)", "FNO (trained on 65²)", "FNO", ":", "o", "open"),
        ("WNO_DWT (trained @33)", "WNO (levels scaled off 33²)", "WNO", "-", "o", "fill"),
        ("POD_MLP (trained @33)", "POD-MLP", "POD-MLP", "-", "o", "fill"),
        ("NOMAD (trained @33)", "NOMAD", "NOMAD", "-", "o", "fill"),
        ("NOMAD + bc_mask (trained @33)", "NOMAD (BC enforced)", "NOMAD", (0, (3.5, 1.8)), "s", "open"),
        ("MIONet (trained @33)", "MIONet", "MIONet", "-", "o", "fill"),
        ("MIONet + bc_mask (trained @33)", "MIONet (BC enforced)", "MIONet", (0, (3.5, 1.8)), "s", "open"),
    ]
    fig, ax = plt.subplots(figsize=(W2, 72 * MM))
    fig.subplots_adjust(right=0.78, bottom=0.2, left=0.08, top=0.88)
    xpos, ticks, ticklab, gap = {}, [], [], 0.9
    x = 0.0
    spans = []
    for name, grids, labs in fams:
        x0 = x
        for g, l in zip(grids, labs):
            xpos[g] = x; ticks.append(x); ticklab.append(l); x += 1
        spans.append((name, x0, x - 1))
        x += gap
    for name, a, b in spans:
        ax.text((a + b) / 2, 1.02, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=TITLE_FS)
        ax.plot([a - 0.3, b + 0.3], [1.0, 1.0], transform=ax.get_xaxis_transform(), color=INK, lw=0.5,
                clip_on=False)
    for (_, _, b), (_, a2, _) in zip(spans[:-1], spans[1:]):
        ax.axvline((b + a2) / 2, color="#E3E3E3", lw=0.5, zorder=0)
    ax.axvspan(xpos["u33"] - 0.35, xpos["u33"] + 0.35, color="#F1F1F1", lw=0, zorder=0)
    thresholds(ax)
    handles = []
    for tab, lab, ck, ls, mk, fill in models:
        d = r[r.model == tab].set_index("grid")
        c = MODEL_COLOR[ck]
        for name, grids, _ in fams:
            xx = [xpos[g] for g in grids]
            mm_ = [d.loc[g, "m"] for g in grids]
            ss = [d.loc[g, "s"] for g in grids]
            ax.errorbar(xx, mm_, yerr=ss, color=c, ls=ls, lw=0.9, marker=mk, ms=2.8,
                        mfc="white" if fill == "open" else c, mec=c, mew=0.6, elinewidth=0.5, capsize=0)
        handles.append(Line2D([], [], color=c, ls=ls, lw=0.9, marker=mk, ms=2.8,
                              mfc="white" if fill == "open" else c, mec=c, mew=0.6, label=lab))
    # n/a annotations
    ax.text(xpos["points"], 0.45, "FNO, WNO:\nn/a", ha="center", va="bottom", fontsize=6.3, color="#666666")
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklab)
    ax.set_xlim(-0.6, x - gap + 0.6)
    ax.set_ylim(0.4, 120)
    pct_axis(ax, ticks=(0.5, 1, 2, 5, 10, 20, 50, 100))
    ax.set_ylim(0.04 * 10, 120)
    ax.set_xlabel("Evaluation grid (points per side)")
    ax.set_ylabel("Relative L$_2$ error of ψ\ninside the plasma (%)")
    handles.append(Patch(fc="#F1F1F1", ec="none", label="Training grid (33²; FNO also 65²)"))
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=2.6, labelspacing=0.7)
    save(fig, "fig_resolution.pdf")


FIGS = {"dataset": fig_dataset, "transfer": fig_transfer, "strategies": fig_strategies,
        "threshold": fig_threshold, "pretraining": fig_pretraining, "heads": fig_heads,
        "nl_transfer": fig_nl_transfer, "baselines": fig_baselines, "resolution": fig_resolution}

if __name__ == "__main__":
    for k in (sys.argv[1:] or FIGS):
        FIGS[k]()
