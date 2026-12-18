#!/usr/bin/env python3
"""Draft figures from the compiled tables and raw JSONs (for discussion; not the paper's final figures).

    python scripts/plot_results.py          # -> results/figures/*.png

  p1_curves.png      P1: test rel L2 vs N per target, full_finetune (solid) and scratch (dashed), every arch,
                     with the zero-shot error at N = 0 (left markers); mean over seeds, shaded ± std.
  p1_strategies.png  P1: mean over targets of each strategy vs N, one panel per arch.
  p2_pretraining.png P2: zero-shot and full_finetune N = 100 / 1000 per pretraining set, per arch.
  p4_resolution.png  P4: rel L2 (inside the plasma) vs evaluation grid, per model.
  p5_symmetry.png    P5: ID / zero-shot / head_only N = 100 per arm, FNO, MIONet, NOMAD.
"""
import csv
import json
import os
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "results", "tables")
OUT = os.path.join(ROOT, "results", "figures")
TARGETS = ["interp", "neg_delta", "low_aspect", "high_kappa", "high_delta", "fp_shift"]
ARCHS = ["FNO", "WNO_DWT", "POD_MLP", "NOMAD", "MIONet"]
COLORS = {"FNO": "C0", "WNO_DWT": "C1", "POD_MLP": "C2", "NOMAD": "C3", "MIONet": "C4",
          "MIONet+bc_mask": "C5", "NOMAD+bc_mask": "C6"}
STRATS = ["scratch", "new_head", "head_only", "partial_backbone", "full_finetune"]


def p1_summary():
    rows = list(csv.DictReader(open(os.path.join(TAB, "p1", "p1_summary.csv"))))
    d = {}
    for r in rows:
        d[(r["arch"], r["target"], r["strategy"], int(r["N"]))] = (100 * float(r["rel_l2_full_mean"]),
                                                                   100 * float(r["rel_l2_full_std"] or 0))
    return d


def p1_curves(S):
    archs = [a for a in COLORS if any(k[0] == a for k in S)]
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.5), sharey=True)
    for ax, t in zip(axs.flat, TARGETS):
        for a in archs:
            for strat, ls in (("full_finetune", "-"), ("scratch", "--")):
                Ns = sorted(k[3] for k in S if k[0] == a and k[1] == t and k[2] == strat)
                if not Ns:
                    continue
                m = [S[(a, t, strat, N)][0] for N in Ns]
                sd = [S[(a, t, strat, N)][1] for N in Ns]
                ax.plot(Ns, m, ls, color=COLORS[a], lw=1.6, label=f"{a}" if strat == "full_finetune" else None)
                ax.fill_between(Ns, [x - y for x, y in zip(m, sd)], [x + y for x, y in zip(m, sd)], color=COLORS[a], alpha=0.12)
            if (a, t, "zero_shot", 0) in S:
                ax.plot([5], [S[(a, t, "zero_shot", 0)][0]], "o", color=COLORS[a], ms=5)
        for thr in (1, 2, 5):
            ax.axhline(thr, color="0.75", lw=0.8, zorder=0)
        ax.set(xscale="log", yscale="log", title=t, xlabel="N target samples (zero-shot at 5)")
        ax.grid(alpha=0.3, which="both")
    axs[0, 0].set_ylabel("test rel L2 (%)")
    axs[1, 0].set_ylabel("test rel L2 (%)")
    axs[0, 0].legend(fontsize=8, title="solid: full_finetune\ndashed: scratch", title_fontsize=7)
    fig.suptitle("P1: error vs number of target samples (mean ± std over seeds 0/1/42)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "p1_curves.png"), dpi=130)
    plt.close(fig)


def p1_strategies(S):
    archs = [a for a in COLORS if any(k[0] == a for k in S)]
    fig, axs = plt.subplots(1, len(archs), figsize=(3.2 * len(archs), 3.6), sharey=True)
    for ax, a in zip(axs, archs):
        for i, strat in enumerate(STRATS):
            Ns = sorted({k[3] for k in S if k[0] == a and k[2] == strat})
            m = [st.mean(S[(a, t, strat, N)][0] for t in TARGETS if (a, t, strat, N) in S) for N in Ns]
            ax.plot(Ns, m, "-o", ms=3, color=f"C{i}", label=strat)
        zs = st.mean(S[(a, t, "zero_shot", 0)][0] for t in TARGETS if (a, t, "zero_shot", 0) in S)
        ax.axhline(zs, color="k", ls=":", lw=1, label="zero-shot")
        ax.set(xscale="log", yscale="log", title=a, xlabel="N")
        ax.grid(alpha=0.3, which="both")
    axs[0].set_ylabel("rel L2 (%), mean over 6 targets")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "p1_strategies.png"), dpi=130)
    plt.close(fig)


def p2_mionet():
    """P2 for every arch with data: zero-shot and full_finetune N = 1000 per pretraining set (mean over seeds)."""
    p = os.path.join(TAB, "p2", "p2_summary.csv")
    if not os.path.exists(p):
        return
    rows = list(csv.DictReader(open(p)))
    arms = ["20k random (P1)", "50k random", "100k random", "1000 random", "1000 ITER only"]
    archs = [a for a in ("MIONet", "WNO_DWT", "FNO") if any(r["arch"] == a for r in rows)]
    keys = [("zero_shot", "zero-shot"), ("full_finetune/100", "full_finetune N=100"), ("full_finetune/1000", "full_finetune N=1000")]
    fig, axs = plt.subplots(1, len(archs), figsize=(5.2 * len(archs), 4.2), squeeze=False)
    for ax, a in zip(axs[0], archs):
        for j, (k, lab) in enumerate(keys):
            m = []
            for arm in arms:
                v = [float(r[k]) for r in rows if r["arch"] == a and r["arm"] == arm and r.get(k)]
                m.append(100 * st.mean(v) if v else float("nan"))
            ax.bar([i + (j - 1) * 0.25 for i in range(len(arms))], m, 0.25, label=lab)
        ax.set_xticks(range(len(arms)), [x.replace(" random", "").replace(" (P1)", " (P1)") for x in arms], rotation=20)
        ax.set(yscale="log", title=a)
        ax.grid(alpha=0.3, axis="y", which="both")
    axs[0][0].set_ylabel("rel L2 (%), mean over 6 targets")
    axs[0][0].legend(fontsize=8)
    fig.suptitle("P2: pretraining-set size and diversity (mean over completed seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "p2_pretraining.png"), dpi=130)
    plt.close(fig)


def p4_resolution():
    p = os.path.join(TAB, "p4", "p4_resolution.csv")
    if not os.path.exists(p):
        return
    rows = list(csv.DictReader(open(p)))
    grids = ["u33", "u65", "u129", "u257", "u513", "nn97", "nn193", "nn385", "sh129", "sh513", "st129", "st513", "points"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for model in dict.fromkeys(r["model"] for r in rows):
        if model.startswith("POD_MLP interpolation"):
            continue
        y = []
        for g in grids:
            r = next((r for r in rows if r["model"] == model and r["grid"] == g), None)
            y.append(100 * float(r["mean"]) if r and r["mean"] not in ("", "n/a") and r["n_seeds"] != "0" else float("nan"))
        ax.plot(range(len(grids)), y, "-o", ms=4, label=model)
    ax.set_xticks(range(len(grids)), grids, rotation=30)
    ax.set(yscale="log", ylabel="rel L2 inside the plasma (%)",
           title="P4: discretization transfer (u = uniform, nn = non-nested, sh = shifted, st = stretched)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "p4_resolution.png"), dpi=130)
    plt.close(fig)


def p5_symmetry():
    p = os.path.join(TAB, "p5", "p5_symmetry.csv")
    if not os.path.exists(p):
        return
    rows = list(csv.DictReader(open(p)))
    archs = ["FNO", "MIONet", "NOMAD"]
    arms = ["baseline", "sym_out", "bc_mask", "reflect_aug"]
    keys = [("id_test", "ID test"), ("zero_shot", "zero-shot"), ("head_only_N100", "head_only N=100")]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, a in zip(axs, archs):
        present = [m for m in arms if any(r["arch"] == a and r["arm"] == m for r in rows)]
        for j, (k, lab) in enumerate(keys):
            v = [100 * st.mean(float(r[k]) for r in rows if r["arch"] == a and r["arm"] == m) for m in present]
            ax.bar([i + (j - 1) * 0.25 for i in range(len(present))], v, 0.25, label=lab)
        ax.set_xticks(range(len(present)), present)
        ax.set(yscale="log", title=a)
        ax.grid(alpha=0.3, axis="y", which="both")
    axs[0].set_ylabel("rel L2 (%)")
    axs[0].legend(fontsize=8)
    fig.suptitle("P5: up-down symmetry / boundary enforcement arms (mean over seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "p5_symmetry.png"), dpi=130)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    S = p1_summary()
    p1_curves(S)
    p1_strategies(S)
    p2_mionet()
    p4_resolution()
    p5_symmetry()
    print("wrote", ", ".join(sorted(os.listdir(OUT))))


if __name__ == "__main__":
    main()
