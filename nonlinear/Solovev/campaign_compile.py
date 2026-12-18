#!/usr/bin/env python3
"""
Phase 6 of docs/notes/2026-09-12-campaign-plan.md: compile every raw campaign
JSON (results/raw/{campaign,resolution,symmetry}/) into the tables and figures
the response letter and manuscript draw from. Every number is a mean +- std
over model seeds unless a table says otherwise; every table states grid size.

    python Solovev/campaign_compile.py            # excludes dry-run seed 0
    python Solovev/campaign_compile.py --include_dry

Writes results/tables/campaign_*.csv, results/tables/campaign_summary.md and
results/figures/campaign_*.png.
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw")
TAB = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "results", "figures")
PHYS = ["gs_residual_bulk", "bc_error", "B_R_rel_l2", "B_Z_rel_l2", "axis_err_a", "shafranov_err_a", "asymmetry", "div_B_rel"]
STRATEGY_LABEL = {
    "individual": "Individual (frozen backbone + new head)",
    "individual_full": "Individual, own head (genuine zero-shot)",
    "multi_head": "Multi-Head backbone + new head",
    "single_head_base": "Single-Head backbone + new head",
    "single_head_full": "Single-Head backbone + recycled head",
    "scratch": "Train from scratch on target budget",
    "partial_backbone": "Partial backbone (last block + head)",
    "full_finetune": "Full fine-tuning",
}


N_TARGETS, N_BUDGETS, N_STRATEGIES = 3, 4, 8  # a complete campaign run has 3*(4*8-1) transfer rows (no scratch at N=0)


def is_complete(kind, r):
    if kind == "campaign":
        return len(r.get("transfer", [])) == N_TARGETS * (N_BUDGETS * N_STRATEGIES - 1)
    if kind == "resolution":
        return len(r.get("devices", {})) == 5
    if kind == "symmetry":
        return len(r.get("devices", {})) == 5
    return True


def load_runs(kind, include_dry, include_partial=False):
    """campaign_core dumps its JSON after every target, so a running seed has a partial file;
    only complete runs enter the tables unless --include_partial is given."""
    runs = []
    for p in sorted(glob.glob(os.path.join(RAW, kind, "*.json"))):
        with open(p) as f:
            r = json.load(f)
        if r.get("seed", 0) == 0 and not include_dry:
            continue
        if not include_partial and not is_complete(kind, r):
            print(f"  skipping incomplete {kind} run: {os.path.basename(p)}")
            continue
        runs.append(r)
    return runs


def ms(x, pct=True):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return ""
    f = 100.0 if pct else 1.0
    return f"{f*x.mean():.2f} ± {f*x.std(ddof=0):.2f}" if x.size > 1 else f"{f*x.mean():.2f}"


def agg(df, keys, val, pct=True):
    g = df.groupby(keys)[val]
    out = g.agg(["mean", "std", "count"]).reset_index()
    out["std"] = out["std"].fillna(0.0)
    out[val] = [ms(df[(df[keys] == row[keys]).all(axis=1)][val].values, pct) for _, row in out.iterrows()]
    return out


def compile_campaign(runs):
    src, xfer, zs, floors = [], [], [], []
    for r in runs:
        a, s = r["arch"], r["seed"]
        for rec in r["source"]:
            row = dict(arch=a, seed=s, mode=rec["mode"], device=rec["device"], rel_l2=rec["rel_l2"],
                       epochs=rec["epochs"], wall_s=rec["wall_s"], n_params=rec["n_params"],
                       ref_rel_l2=rec.get("reference_metrics", {}).get("rel_l2", {}).get("mean", np.nan))
            row.update({k: rec["metrics"][k]["mean"] for k in PHYS if k in rec["metrics"]})
            src.append(row)
        for rec in r["transfer"]:
            row = dict(arch=a, seed=s, target=rec["target"], strategy=rec["strategy"], budget=rec["budget"],
                       source=rec["source"], rel_l2=rec["rel_l2"], epochs=rec["epochs"], wall_s=rec["wall_s"],
                       n_trainable=rec["n_trainable"], n_params=rec["n_params"])
            row.update({k: rec["metrics"][k]["mean"] for k in PHYS if k in rec["metrics"]})
            xfer.append(row)
        for rec in r["zero_shot_all_sources"]:
            zs.append(dict(arch=a, seed=s, target=rec["target"], best_source=rec["best_source"],
                           best_rel_l2=rec["per_source"][rec["best_source"]], mean_over_sources=rec["mean_over_sources"],
                           **{f"zs_{k}": v for k, v in rec["per_source"].items()}))
        for dev, fl in r.get("reference_floors", {}).items():
            floors.append(dict(arch=a, seed=s, device=dev, grid=r["grid"]["s"], **fl))
    return pd.DataFrame(src), pd.DataFrame(xfer), pd.DataFrame(zs), pd.DataFrame(floors)


def table_source(src):
    rows = []
    for (a, m, d), g in src.groupby(["arch", "mode", "device"]):
        row = dict(arch=a, mode=m, device=d, n_seeds=len(g), rel_l2_pct=ms(g.rel_l2), ref_rel_l2_pct=ms(g.ref_rel_l2.dropna()),
                   params=int(g.n_params.iloc[0]), epochs=f"{g.epochs.mean():.0f}", wall_s=f"{g.wall_s.mean():.0f}")
        row.update({k: ms(g[k], pct=(k not in ("gs_residual_bulk", "div_B_rel"))) for k in PHYS if k in g})
        rows.append(row)
    return pd.DataFrame(rows)


def table_transfer(xfer):
    rows = []
    for (a, t, st, b), g in xfer.groupby(["arch", "target", "strategy", "budget"]):
        row = dict(arch=a, target=t, strategy=st, strategy_label=STRATEGY_LABEL.get(st, st), budget=b, n_seeds=len(g),
                   rel_l2_pct=ms(g.rel_l2), n_trainable=int(g.n_trainable.iloc[0]), wall_s=f"{g.wall_s.mean():.1f}",
                   sources=",".join(sorted(set(g.source))))
        row.update({k: ms(g[k], pct=(k not in ("gs_residual_bulk", "div_B_rel"))) for k in PHYS if k in g})
        rows.append(row)
    return pd.DataFrame(rows)


def table_ranking(xfer):
    """Row 10: which architecture is best per (target, budget, strategy), with the gap to the
    runner-up in units of the two stds -- no universal ranking, and 'best' is only claimed
    when the gap exceeds the sum of the stds."""
    rows = []
    for (t, b, st), g in xfer.groupby(["target", "budget", "strategy"]):
        stats = g.groupby("arch").rel_l2.agg(["mean", "std", "count"]).sort_values("mean")
        if len(stats) < 2:
            continue
        best, second = stats.index[0], stats.index[1]
        gap = stats.loc[second, "mean"] - stats.loc[best, "mean"]
        noise = stats.loc[best, "std"] + stats.loc[second, "std"]
        rows.append(dict(target=t, budget=b, strategy=st, best=best, best_pct=f"{100*stats.loc[best,'mean']:.2f}",
                         runner_up=second, runner_up_pct=f"{100*stats.loc[second,'mean']:.2f}",
                         gap_pct=f"{100*gap:.2f}", separated=bool(gap > noise), n_seeds=int(stats["count"].min())))
    return pd.DataFrame(rows)


def table_cost(src, xfer):
    rows = []
    for a, g in src.groupby("arch"):
        ind = g[g["mode"] == "Individual"]
        x = xfer[xfer.arch == a]
        rows.append(dict(arch=a, total_params=int(ind.n_params.iloc[0]),
                         head_params=int(x[x.strategy == "individual"].n_trainable.iloc[0]) if len(x) else np.nan,
                         partial_params=int(x[x.strategy == "partial_backbone"].n_trainable.iloc[0]) if len(x) else np.nan,
                         source_train_wall_s=f"{ind.wall_s.mean():.0f}",
                         xfer_wall_s_N10=f"{x[(x.budget==10)&(x.strategy=='single_head_full')].wall_s.mean():.1f}" if len(x) else "",
                         xfer_wall_s_N1000=f"{x[(x.budget==1000)&(x.strategy=='single_head_full')].wall_s.mean():.1f}" if len(x) else "",
                         full_ft_wall_s_N1000=f"{x[(x.budget==1000)&(x.strategy=='full_finetune')].wall_s.mean():.1f}" if len(x) else ""))
    return pd.DataFrame(rows)


def compile_resolution(runs):
    rows = []
    for r in runs:
        for dev, rec in r["devices"].items():
            base = dict(arch=r["arch"], seed=r["seed"], trained_grid=r["trained_grid"], device=dev,
                        interp_floor=rec["calibration"]["interp_floor_rel_l2"], solver_conv=rec["calibration"]["solver_convergence_129_vs_257"])
            for s, m in rec["regular"].items():
                rows.append(dict(base, eval="regular", grid=int(s), rel_l2=m["rel_l2"]["mean"], B_R=m["B_R_rel_l2"]["mean"],
                                 bulk_resid=m["gs_residual_bulk"]["mean"], bulk_floor=m["floor"]["gs_residual_bulk"], asym=m["asymmetry"]["mean"]))
            if isinstance(rec["shifted"], dict):
                rows.append(dict(base, eval="shifted", grid=r["trained_grid"], rel_l2=rec["shifted"]["rel_l2"]["mean"], B_R=rec["shifted"]["B_R_rel_l2"]["mean"],
                                 bulk_resid=rec["shifted"]["gs_residual_bulk"]["mean"], bulk_floor=np.nan, asym=np.nan))
            for key in ("nonuniform", "irregular"):
                v = rec[key]
                if isinstance(v, dict):
                    rows.append(dict(base, eval=key, grid=r["trained_grid"], rel_l2=v["rel_l2"]["mean"],
                                     B_R=v.get("B_R_rel_l2", {}).get("mean", np.nan), bulk_resid=np.nan, bulk_floor=np.nan, asym=np.nan))
                else:
                    rows.append(dict(base, eval=key, grid=r["trained_grid"], rel_l2=np.nan, B_R=np.nan, bulk_resid=np.nan, bulk_floor=np.nan, asym=np.nan, note=v))
    df = pd.DataFrame(rows)
    out = []
    for (a, tg, ev, gr), g in df.groupby(["arch", "trained_grid", "eval", "grid"]):
        out.append(dict(arch=a, trained_grid=tg, eval=ev, eval_grid=gr, n=len(g), rel_l2_pct=ms(g.rel_l2.dropna()),
                        B_R_pct=ms(g.B_R.dropna()), bulk_resid=ms(g.bulk_resid.dropna(), pct=False), bulk_floor=ms(g.bulk_floor.dropna(), pct=False),
                        asym=ms(g.asym.dropna(), pct=False), interp_floor_pct=ms(g.interp_floor), solver_conv_pct=ms(g.solver_conv),
                        note=(g["note"].dropna().iloc[0] if "note" in g and g["note"].notna().any() else "")))
    return pd.DataFrame(out)


def compile_symmetry(runs):
    rows = []
    for r in runs:
        for dev, rec in r["devices"].items():
            for variant, v in rec.items():
                for post in ("raw", "symmetrized", "masked"):
                    m = v[post]
                    rows.append(dict(arch=r["arch"], seed=r["seed"], device=dev, variant=variant, post=post,
                                     rel_l2=m["rel_l2"]["mean"], asymmetry=m["asymmetry"]["mean"], bc_error=m["bc_error"]["mean"],
                                     bulk_resid=m["gs_residual_bulk"]["mean"],
                                     zs_rel_l2=np.mean([z["rel_l2"]["mean"] for z in v["zero_shot"].values()]) if post == "raw" else np.nan,
                                     zs_asym=np.mean([z["asymmetry"]["mean"] for z in v["zero_shot"].values()]) if post == "raw" else np.nan))
    df = pd.DataFrame(rows)
    out = []
    for (a, var, post), g in df.groupby(["arch", "variant", "post"]):
        out.append(dict(arch=a, variant=var, post=post, n=len(g), rel_l2_pct=ms(g.rel_l2), asymmetry=ms(g.asymmetry, pct=False),
                        bc_error=ms(g.bc_error, pct=False), bulk_resid=ms(g.bulk_resid, pct=False),
                        zero_shot_rel_l2_pct=ms(g.zs_rel_l2.dropna()), zero_shot_asym=ms(g.zs_asym.dropna(), pct=False)))
    return pd.DataFrame(out)


def compile_pod():
    path = os.path.join(RAW, "pod.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        p = json.load(f)
    rows = []
    for dev, r in p["source"].items():
        for reg in ("linear", "krr"):
            rows.append(dict(setting="source", device=dev, basis="own (1000)", N=1000, regressor=reg, rank=r["rank"],
                             projection_pct=round(100 * r["projection_rel_l2"], 2), rel_l2_pct=round(100 * r[reg]["rel_l2"]["mean"], 2),
                             gs_residual_bulk=round(r[reg]["metrics"]["gs_residual_bulk"]["mean"], 3), B_R_pct=round(100 * r[reg]["metrics"]["B_R_rel_l2"]["mean"], 2),
                             axis_err_a_pct=round(100 * r[reg]["metrics"]["axis_err_a"]["mean"], 2)))
    for tgt, cases in p["transfer"].items():
        for key, r in cases.items():
            basis = "pooled sources" if key.startswith("pooled") else "own (1000)"
            N = int(key.split("N")[-1])
            for reg in ("linear", "krr"):
                rows.append(dict(setting="transfer", device=tgt, basis=basis, N=N, regressor=reg, rank=r["rank"],
                                 projection_pct=round(100 * r["projection_rel_l2"], 2), rel_l2_pct=round(100 * r[reg]["rel_l2"]["mean"], 2),
                                 gs_residual_bulk=round(r[reg]["metrics"]["gs_residual_bulk"]["mean"], 3), B_R_pct=round(100 * r[reg]["metrics"]["B_R_rel_l2"]["mean"], 2),
                                 axis_err_a_pct=round(100 * r[reg]["metrics"]["axis_err_a"]["mean"], 2)))
    return pd.DataFrame(rows)


def table_discretization():
    d = pd.read_csv(os.path.join(TAB, "nonlinear_gs_dataset_summary.csv"))
    rows = []
    for _, r in d.iterrows():
        for sub, s in ((1, 129), (2, 65), (4, 33)):
            rows.append(dict(device=r.device, epsilon=r.epsilon, kappa=r.kappa, delta=r.delta, grid=s,
                             dR=r.dR * sub, dZ=r.dZ * sub, dR_over_a=r.dR * sub / r.epsilon,
                             n_train=r.n_train, n_test=r.n_test_nonlinear, n_reference=r.n_reference))
    return pd.DataFrame(rows)


def fig_transfer(xfer):
    archs = sorted(xfer.arch.unique()); targets = sorted(xfer.target.unique())
    strategies = [s for s in STRATEGY_LABEL if s in set(xfer.strategy)]
    fig, axes = plt.subplots(len(targets), len(archs), figsize=(4.2 * len(archs), 3.4 * len(targets)), squeeze=False)
    for i, t in enumerate(targets):
        for j, a in enumerate(archs):
            ax = axes[i, j]
            for st in strategies:
                g = xfer[(xfer.arch == a) & (xfer.target == t) & (xfer.strategy == st)].groupby("budget").rel_l2.agg(["mean", "std"])
                if g.empty:
                    continue
                x = np.array(g.index, dtype=float); x[x == 0] = 3  # plot N=0 at a nominal position on the log axis
                ax.errorbar(x, 100 * g["mean"], yerr=100 * g["std"].fillna(0), marker="o", ms=3, capsize=2, label=st)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"{a} → {t}", fontsize=10)
            ax.set_xticks([3, 10, 100, 1000]); ax.set_xticklabels(["0", "10", "100", "1000"])
            ax.set_xlabel("target samples N"); ax.set_ylabel("relative L2 (%)"); ax.grid(alpha=.3, which="both")
    axes[0, 0].legend(fontsize=6)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "campaign_transfer.png"), dpi=150); plt.close()


def fig_resolution(res):
    reg = res[(res["eval"] == "regular")]
    if reg.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for (a, tg), g in reg.groupby(["arch", "trained_grid"]):
        vals = [float(v.split("±")[0]) for v in g.rel_l2_pct]
        errs = [float(v.split("±")[1]) if "±" in v else 0 for v in g.rel_l2_pct]
        ax.errorbar(g.eval_grid, vals, yerr=errs, marker="o", capsize=3, label=f"{a} trained@{tg}")
    ax.set_xlabel("evaluation grid (n × n)"); ax.set_ylabel("relative L2 (%)"); ax.set_xticks([33, 65, 129]); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title("Zero-retraining resolution transfer (source devices' test sets)", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "campaign_resolution.png"), dpi=150); plt.close()


def md_table(df, cols=None):
    if df is None or df.empty:
        return "_no data yet_\n"
    df = df if cols is None else df[[c for c in cols if c in df.columns]]
    return df.to_markdown(index=False) + "\n"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--include_dry", action="store_true")
    ap.add_argument("--include_partial", action="store_true", help="also use runs that are still in progress")
    args = ap.parse_args()
    os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    parts = []

    runs = load_runs("campaign", args.include_dry, args.include_partial)
    if runs:
        src, xfer, zs, floors = compile_campaign(runs)
        t_src, t_x, t_rank, t_cost = table_source(src), table_transfer(xfer), table_ranking(xfer), table_cost(src, xfer)
        t_zs = zs.groupby(["arch", "target"]).agg(n_seeds=("seed", "count"), best_source=("best_source", lambda s: ",".join(sorted(set(s)))),
                                                  best_rel_l2=("best_rel_l2", "mean"), mean_over_sources=("mean_over_sources", "mean")).reset_index()
        t_zs["best_rel_l2_pct"] = (100 * t_zs.best_rel_l2).round(2); t_zs["mean_over_sources_pct"] = (100 * t_zs.mean_over_sources).round(2)
        t_floor = floors.groupby(["device", "grid"])[["gs_residual", "gs_residual_bulk", "bc_error", "asymmetry", "div_B_rel"]].mean().reset_index()
        for name, t in (("source", t_src), ("transfer", t_x), ("ranking", t_rank), ("cost", t_cost), ("zero_shot_sources", t_zs), ("reference_floors", t_floor)):
            t.to_csv(os.path.join(TAB, f"campaign_{name}.csv"), index=False)
        fig_transfer(xfer)
        seeds = sorted(set(src.seed)); archs = sorted(set(src.arch))
        parts.append(f"# Campaign results\n\nArchitectures: {archs}. Seeds: {seeds}. Grid: 33×33 (= 129×129 solve subsampled ×4). "
                     "Values are mean ± std over seeds.\n\n"
                     "Units: `rel_l2`, `B_R_rel_l2`, `B_Z_rel_l2`, `bc_error` (boundary-ring RMS / interior RMS) and `asymmetry` are ×100 (%); "
                     "`axis_err_a` and `shafranov_err_a` are ×100 of the minor radius a = ε (i.e. % of a); "
                     "`gs_residual_bulk` is the relative GS residual over interior nodes with a full interior stencil (ratio, not %); "
                     "`div_B_rel` is ‖∇·B‖·a/‖B‖ (ratio) and sits at the finite-difference floor for reference and prediction alike.\n")
        parts.append("## Source-task training (1,000 train / 200 test per device)\n" + md_table(t_src, ["arch", "mode", "device", "n_seeds", "rel_l2_pct", "ref_rel_l2_pct", "params", "gs_residual_bulk", "bc_error", "B_R_rel_l2", "axis_err_a", "shafranov_err_a", "asymmetry", "epochs", "wall_s"]))
        parts.append("## Reference floors (the exact field's own metrics at this grid)\n" + md_table(t_floor))
        parts.append("## Zero-shot: paper's test-set-selected best source vs. selection-free mean over sources (random-head protocol)\n" + md_table(t_zs, ["arch", "target", "n_seeds", "best_source", "best_rel_l2_pct", "mean_over_sources_pct"]))
        parts.append("## Transfer (rows 2, 5, 7): relative L2 by target × strategy × budget\n" + md_table(t_x, ["arch", "target", "strategy_label", "budget", "n_seeds", "rel_l2_pct", "n_trainable", "wall_s", "gs_residual_bulk", "bc_error", "B_R_rel_l2", "axis_err_a", "asymmetry"]))
        parts.append("## Architecture ranking (row 10): best per cell, `separated` = gap exceeds the sum of the two stds\n" + md_table(t_rank))
        parts.append("## Model size and adaptation cost (row 7)\n" + md_table(t_cost))

    res_runs = load_runs("resolution", args.include_dry, args.include_partial)
    if res_runs:
        t_res = compile_resolution(res_runs); t_res.to_csv(os.path.join(TAB, "campaign_resolution.csv"), index=False); fig_resolution(t_res)
        parts.append("## Discretization independence (row 4): no retraining; interp_floor / solver_conv are the 129² reference's own uncertainty vs. a 257² solve\n" + md_table(t_res))

    sym_runs = load_runs("symmetry", args.include_dry, args.include_partial)
    if sym_runs:
        t_sym = compile_symmetry(sym_runs); t_sym.to_csv(os.path.join(TAB, "campaign_symmetry.csv"), index=False)
        parts.append("## Geometric consistency (row 8): asymmetry = ‖ψ̂(R,Z)−ψ̂(R,−Z)‖/‖ψ̂‖\n" + md_table(t_sym))

    t_pod = compile_pod()
    if t_pod is not None:
        t_pod.to_csv(os.path.join(TAB, "campaign_pod.csv"), index=False)
        parts.append("## POD reduced-basis control (row 7): `projection_pct` is the floor no regressor can beat on that basis (deterministic, no seeds)\n" + md_table(t_pod))

    t_disc = table_discretization(); t_disc.to_csv(os.path.join(TAB, "campaign_discretization.csv"), index=False)
    parts.append("## Discretization statement: per-device mesh spacing (R0 = 1, a = ε)\n" + md_table(t_disc))

    with open(os.path.join(TAB, "campaign_summary.md"), "w") as f:
        f.write("\n".join(parts))
    print(f"wrote results/tables/campaign_summary.md ({len(parts)} sections); "
          f"campaign runs={len(runs)}, resolution runs={len(res_runs)}, symmetry runs={len(sym_runs)}")


if __name__ == "__main__":
    main()
