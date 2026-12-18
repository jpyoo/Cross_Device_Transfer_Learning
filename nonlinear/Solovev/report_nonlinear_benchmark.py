"""
Turn results/tables/nonlinear_gs_benchmark.csv (from train_nonlinear_benchmark.py)
into a summary table and a figure for the reviewer-response writeup.
"""
import csv
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("results/tables/nonlinear_gs_benchmark.csv")))
archs = sorted(set(r["arch"] for r in rows))
targets = sorted(set(r["device"] for r in rows if r["section"] == "transfer"))
sources = sorted(set(r["device"] for r in rows if r["section"] == "source"))

print("=== Source-task training (full budget, rel. L2 %) ===")
print(f"{'Device':22s} " + "  ".join(f"{a:>10s}" for a in archs))
for dev in sources:
    vals = []
    for a in archs:
        v = next((float(r["rel_l2_pct"]) for r in rows
                   if r["arch"] == a and r["section"] == "source" and r["device"] == dev), None)
        vals.append(v)
    print(f"{dev:22s} " + "  ".join(f"{v:>10.2f}" if v is not None else f"{'--':>10s}" for v in vals))

print("\n=== Transfer to target devices (rel. L2 %, by budget) ===")
budgets = sorted(set(int(r["budget"]) for r in rows if r["section"] == "transfer"))
for target in targets:
    print(f"\n  Target: {target}")
    print(f"  {'Arch':8s} " + "  ".join(f"N={b:>4d}" for b in budgets) + "   (best source)")
    for a in archs:
        vals = []
        src = ""
        for b in budgets:
            rec = next((r for r in rows if r["arch"] == a and r["section"] == "transfer"
                        and r["device"] == target and int(r["budget"]) == b), None)
            vals.append(float(rec["rel_l2_pct"]) if rec else None)
            if rec:
                src = rec["source"]
        print(f"  {a:8s} " + "  ".join(f"{v:>7.2f}" if v is not None else f"{'--':>7s}" for v in vals)
              + f"   ({src})")

# Figure: one panel per target, bars grouped by architecture across budgets
fig, axes = plt.subplots(1, len(targets), figsize=(5 * len(targets), 4), sharey=False)
if len(targets) == 1:
    axes = [axes]
width = 0.8 / len(archs)
for ax, target in zip(axes, targets):
    for i, a in enumerate(archs):
        vals = []
        for b in budgets:
            rec = next((r for r in rows if r["arch"] == a and r["section"] == "transfer"
                        and r["device"] == target and int(r["budget"]) == b), None)
            vals.append(float(rec["rel_l2_pct"]) if rec else float("nan"))
        xs = [j + i * width for j in range(len(budgets))]
        ax.bar(xs, vals, width=width, label=a)
    ax.set_xticks([j + width for j in range(len(budgets))])
    ax.set_xticklabels([f"N={b}" for b in budgets])
    ax.set_title(target)
    ax.set_ylabel("relative L2 (%)")
axes[0].legend()
plt.suptitle("Transfer to held-out target devices, nonlinear-profile GS dataset (pilot scale)")
plt.tight_layout()
plt.savefig("results/figures/nonlinear_gs_benchmark_transfer.png", dpi=150)
print("\nwrote results/figures/nonlinear_gs_benchmark_transfer.png")
