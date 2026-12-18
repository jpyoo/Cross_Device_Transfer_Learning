#!/usr/bin/env python3
"""Compile the RUN_PLAN P1 results (main adaptation study) from results/raw/gs_v2/<arch>_seed<S>.json.

    python scripts/compile_p1.py                 # -> results/tables/p1/
    python scripts/compile_p1.py --raw DIR --out DIR --thresholds 1 2 5

Which fits count as P1: in each JSON, the adaptation protocol (fit-key suffix `@<id>`) whose fits
include N = 2500 scratch (the full-pool reference that only the P1 protocol has). Other protocols
in the same file (the standard campaign run, the P0a lr ablations) are ignored. A JSON with no such
protocol, or with more than one, is reported and skipped. Only complete units (780 P1 fits and
`complete: true`) are used unless --include_partial is given.

Outputs (results/raw is never written):
  p1_long.csv        one row per (arch, seed, target, strategy, N): the mean over the 5 draws of
                     the per-draw test means of rel_l2_full / rel_l2_mask, split by in_operating_range,
                     and of each physics metric; n_draws. N = 0 is zero-shot (strategy "zero_shot").
  p1_summary.csv     the same, aggregated over seeds: mean, std (ddof=1 when >= 2 seeds), n_seeds.
  p1_threshold.csv   target samples needed to reach each threshold (RUN_PLAN: 1/2/5% mean rel L2 of
                     psi on <target>_test), per (arch, seed, target, strategy), and over seeds.
  p1_threshold.md    samples-to-threshold for EVERY strategy (scratch, new_head, head_only,
                     partial_backbone, full_finetune), mean +- std over seeds.

Samples-to-threshold, per seed (the curve is the draw-mean rel_l2_full vs N):
  - head_only / partial_backbone / full_finetune start from N = 0 (the zero-shot model is their
    N = 0 model); scratch and new_head (fresh head) start from the first budget.
  - the first budget whose error is <= threshold is found scanning N upward. Between the previous
    budget N0 (error e0 > thr) and that budget N1 (e1 <= thr), N is interpolated linearly in
    log N vs log error. When N0 = 0 (zero-shot above, N = 10 below) log N is undefined, so N1 is
    reported and flagged `upper_bound`.
  - never reached up to the largest budget -> NaN, flagged `not_reached` (">Nmax" in the .md).
  - over seeds: mean +- std only if every seed reached the threshold; otherwise the count of
    seeds that reached it is shown.
No "best strategy" is selected: picking the best strategy per cell from test results is selection
on the test set (RUN_PLAN, decided 2026-10-09). Every strategy is shown.

Variants (owner decision Q6, 2026-10-09): `<arch>_seed<S>_p1bc_sym-bc_mask.json` (the full P1 protocol with hard
boundary enforcement, --symmetry bc_mask) is compiled as the arch `<arch>+bc_mask`, next to the unmasked rows.
Other tagged files (smoke, ablations, P2/P5 arms) are not P1 and are ignored.

Archs: by default the driver's coordinate `MLP` is excluded, because RUN_PLAN (2026-10-09) drops it
from the study in favour of POD-MLP; `--archs` overrides (e.g. `--archs MLP` for an internal look).
"""

import argparse
import statistics
import csv
import glob
import json
import math
import os
import re
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGETS = ["interp", "neg_delta", "low_aspect", "high_kappa", "high_delta", "fp_shift"]
STRATEGIES = ["scratch", "new_head", "head_only", "partial_backbone", "full_finetune"]
# strategies whose N = 0 model IS the zero-shot model (pretrained backbone AND pretrained head);
# new_head starts from a fresh head, so its N = 0 point is not the zero-shot prediction.
FROM_PRETRAINED_HEAD = {"head_only", "partial_backbone", "full_finetune"}
PHYS = ["gs_residual_bulk", "bc_error", "B_R_rel_l2", "B_Z_rel_l2", "axis_err_a", "shafranov_err_a", "asymmetry"]
ARCH_ORDER = ["POD_MLP", "MLP", "FNO", "WNO", "WNO_DWT", "MIONet", "MIONet+bc_mask", "NOMAD", "NOMAD+bc_mask"]
VARIANTS = {"p1bc_sym-bc_mask": "+bc_mask"}     # file tag -> arch suffix (P1 variants compiled as their own arch)
DROPPED = {"MLP", "WNO"}   # coordinate MLP and the v3 WNO: dropped by RUN_PLAN (2026-10-09)


def p1_protocol(d):
    ids = {k.rsplit("@", 1)[1] for k in d["fits"] if "/N2500/scratch@" in k}
    return ids


def metrics(ev):
    m = lambda b: (b or {}).get("mean")
    row = dict(rel_l2_full=m(ev["rel_l2_full"]), rel_l2_mask=m(ev["rel_l2_mask"]),
               rel_l2_full_in_oprange=m(ev["operating_range"]["in"]["rel_l2_full"]),
               rel_l2_full_out_oprange=m(ev["operating_range"]["out"]["rel_l2_full"]),
               n_nonfinite=ev.get("n_nonfinite", 0))
    for p in PHYS:
        row[p] = m(ev.get("physics", {}).get(p))
    return row


def nanmean(vals):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(v)) if v else float("nan")


N_UNIT_FITS = 6 * 5 * (5 * 5 + 1)    # targets x draws x (5 budgets x 5 strategies + N=2500 scratch)


SOURCE = {}   # (arch, seed) -> id_test rel_l2_full mean of the pretrained model (the "source" error)


def load(raw, include_partial=False):
    """rows[(arch, seed, target, strategy, N)] = metrics averaged over draws."""
    rows, report = {}, []
    for path in sorted(glob.glob(os.path.join(raw, "*_seed*.json"))):
        m = re.match(r"(.+?)_seed(\d+)(?:_(.+))?\.json$", os.path.basename(path))
        if not m or (m.group(3) and m.group(3) not in VARIANTS):   # other tagged files (smoke, ablations, ...) are not P1
            continue
        arch, seed = m.group(1) + (VARIANTS[m.group(3)] if m.group(3) else ""), int(m.group(2))
        d = json.load(open(path))
        ids = p1_protocol(d)
        if len(ids) != 1:
            report.append(f"{os.path.basename(path)}: {'no' if not ids else len(ids)} P1 protocol(s); skipped")
            continue
        pid = ids.pop()
        cells = defaultdict(list)
        for k, f in d["fits"].items():
            if not k.endswith("@" + pid) or f["target"] not in TARGETS:   # P1 = the 6 controlled targets (P2c/Q7 also
                continue                                                  # adds anchor targets to some P1 JSONs)
            cells[(f["target"], f["strategy"], f["N"])].append(metrics(f["eval"]))
        n_fits = sum(len(v) for v in cells.values())
        full = n_fits == N_UNIT_FITS and bool(d.get("complete"))
        report.append(f"{os.path.basename(path)}: protocol @{pid}, {n_fits}/{N_UNIT_FITS} fits, complete={d.get('complete')}"
                      + ("" if full else (" -> INCLUDED (partial)" if include_partial else " -> skipped (partial)")))
        if not full and not include_partial:
            continue
        for (t, s, N), lst in cells.items():
            avg = {k: nanmean([r[k] for r in lst]) for k in lst[0]}
            avg["n_draws"] = len(lst)
            rows[(arch, seed, t, s, N)] = avg
        for t, ev in d["zero_shot"].items():
            r = metrics(ev); r["n_draws"] = 1
            rows[(arch, seed, t, "zero_shot", 0)] = r
        SOURCE[(arch, seed)] = d["pretrain"]["id_test"]["rel_l2_full"]["mean"]
    return rows, report


def samples_to(curve, thr):
    """curve: sorted [(N, err)]. Returns (N_needed, flag)."""
    prev = None
    for N, e in curve:
        if e is not None and not math.isnan(e) and e <= thr:
            if prev is None:
                return float(N), "at_first_point"
            N0, e0 = prev
            if N0 == 0:
                return float(N), "upper_bound"
            t = (math.log(thr) - math.log(e0)) / (math.log(e) - math.log(e0))
            return float(math.exp(math.log(N0) + t * (math.log(N) - math.log(N0)))), "interpolated"
        prev = (N, e)
    return float("nan"), "not_reached"


def write_compact(rows, seeds, out):
    """Owner request 2026-10-10: per arch, the source error (id_test of the pretrained model) and zero_shot vs every
    strategy at N = 10/30/100 (rel L2 % averaged over the 6 targets per seed; mean +- std over seeds)."""
    def ms(vals):
        vals = [100 * v for v in vals if v is not None]
        if not vals:
            return "–"
        return f"{statistics.mean(vals):.2f}" + (f" ± {statistics.stdev(vals):.2f}" if len(vals) > 1 else "")
    md = ["# P1 compact: zero-shot vs every strategy at N = 10 / 30 / 100", "",
          "Generated by `scripts/compile_p1.py`. rel L2 (%) of psi on `<target>_test`, averaged over the 6 targets per seed "
          "(draw means for N > 0), then mean ± std over seeds. Source = `id_test` error of the pretrained model "
          "(the error on its own pretraining distribution).", "",
          "| arch | seeds | source (id_test) | zero-shot |" + "".join(f" {s_} N=10 / 30 / 100 |" for s_ in STRATEGIES),
          "|---|---|---|---|" + "---|" * len(STRATEGIES)]
    for arch in sorted(seeds, key=lambda x: ARCH_ORDER.index(x) if x in ARCH_ORDER else 99):
        sd = sorted(seeds[arch])
        def tmean(seed, strat, N):
            v = [rows.get((arch, seed, t, strat, N), {}).get("rel_l2_full") for t in TARGETS]
            return None if any(x is None for x in v) else sum(v) / len(v)
        cells = [ms([SOURCE.get((arch, s_)) for s_ in sd]), ms([tmean(s_, "zero_shot", 0) for s_ in sd])]
        for strat in STRATEGIES:
            cells.append(" / ".join(ms([tmean(s_, strat, N) for s_ in sd]) for N in (10, 30, 100)))
        md.append(f"| {arch} | {len(sd)} | " + " | ".join(cells) + " |")
    open(os.path.join(out, "p1_compact.md"), "w").write("\n".join(md) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--raw", default=os.path.join(ROOT, "results/raw/gs_v2"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results/tables/p1"))
    ap.add_argument("--include_partial", action="store_true", help="also use units that are not complete")
    ap.add_argument("--archs", nargs="+", help="archs to include (default: every arch found except the dropped coordinate MLP)")
    ap.add_argument("--thresholds", nargs="+", type=float, default=[1, 2, 5], help="percent")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, report = load(a.raw, a.include_partial)
    keep = set(a.archs) if a.archs else {k[0] for k in rows} - DROPPED
    rows = {k: v for k, v in rows.items() if k[0] in keep}
    report.append("archs included: " + ", ".join(sorted(keep)) + (
        "" if a.archs else f" (excluded as dropped by RUN_PLAN 2026-10-09: {', '.join(sorted(DROPPED))})"))
    print("\n".join(report))
    if not rows:
        return
    keys = list(next(iter(rows.values())).keys())

    with open(os.path.join(a.out, "p1_long.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["arch", "seed", "target", "strategy", "N"] + keys)
        for k in sorted(rows, key=lambda k: (k[0], k[1], k[2], k[3], k[4])):
            w.writerow(list(k) + [rows[k][c] for c in keys])

    groups = defaultdict(list)
    for (arch, seed, t, s, N), r in rows.items():
        groups[(arch, t, s, N)].append(r)
    with open(os.path.join(a.out, "p1_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["arch", "target", "strategy", "N", "n_seeds"] + [f"{c}_{x}" for c in keys if c != "n_draws" for x in ("mean", "std")])
        for k in sorted(groups):
            lst = groups[k]; out = []
            for c in keys:
                if c == "n_draws":
                    continue
                v = np.array([r[c] for r in lst if r[c] is not None and not math.isnan(r[c])], float)
                out += [v.mean() if len(v) else float("nan"), v.std(ddof=1) if len(v) > 1 else float("nan")]
            w.writerow(list(k) + [len(lst)] + out)

    # samples to threshold
    seeds = defaultdict(set)
    for (arch, seed, *_rest) in rows:
        seeds[arch].add(seed)
    thr_rows, agg = [], {}
    for arch in sorted(seeds, key=lambda x: ARCH_ORDER.index(x) if x in ARCH_ORDER else 99):
        for t in TARGETS:
            for s in STRATEGIES:
                for thr in a.thresholds:
                    per_seed = []
                    for seed in sorted(seeds[arch]):
                        pts = sorted((N, r["rel_l2_full"]) for (ar, se, tt, ss, N), r in rows.items()
                                     if ar == arch and se == seed and tt == t and ss == s)
                        if not pts:
                            continue
                        if s in FROM_PRETRAINED_HEAD and (arch, seed, t, "zero_shot", 0) in rows:
                            pts = [(0, rows[(arch, seed, t, "zero_shot", 0)]["rel_l2_full"])] + pts
                        n, flag = samples_to(pts, thr / 100)
                        per_seed.append((seed, n, flag, max(p[0] for p in pts)))
                        thr_rows.append([arch, seed, t, s, thr, n, flag])
                    if per_seed:
                        ns = [n for _, n, f, _ in per_seed if f != "not_reached"]
                        agg[(arch, t, s, thr)] = dict(n_seeds=len(per_seed), n_reached=len(ns), nmax=per_seed[0][3],
                                                      mean=float(np.mean(ns)) if len(ns) == len(per_seed) else float("nan"),
                                                      std=float(np.std(ns, ddof=1)) if len(ns) == len(per_seed) and len(ns) > 1 else float("nan"),
                                                      upper=any(f == "upper_bound" for _, _, f, _ in per_seed))
    with open(os.path.join(a.out, "p1_threshold.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["arch", "seed", "target", "strategy", "threshold_pct", "samples_needed", "flag"])
        w.writerows(thr_rows)
        w.writerow([]); w.writerow(["arch", "target", "strategy", "threshold_pct", "n_seeds", "n_reached", "mean", "std", "any_upper_bound"])
        for k, v in sorted(agg.items()):
            w.writerow(list(k) + [v["n_seeds"], v["n_reached"], v["mean"], v["std"], v["upper"]])

    def fmt(v):
        if v["n_reached"] < v["n_seeds"]:
            return f">{v['nmax']} ({v['n_reached']}/{v['n_seeds']} seeds)" if v["n_reached"] else f">{v['nmax']}"
        s = f"{v['mean']:.0f}" + (f" ± {v['std']:.0f}" if not math.isnan(v["std"]) else "")
        return ("≤" + s) if v["upper"] else s
    md = ["# P1: target samples needed to reach a mean rel L2 threshold", "",
          "Generated by `scripts/compile_p1.py`; per seed, interpolated log-log between budgets (see the script "
          "docstring); mean ± std over seeds. `0` = zero-shot already below the threshold; `≤10` = between "
          "zero-shot and N = 10; `>N` = not reached by the largest budget (scratch: 2500, pretrained: 1000). "
          "Every strategy is shown; no best-per-cell selection.", ""]
    md += [r for r in report]
    # POD_MLP scratch keeps the source basis, so its error cannot go below the projection of <target>_test onto
    # that basis (owner request 2026-10-09): shown next to every POD_MLP scratch cell and in its own table.
    pod_floor = {}
    for path in sorted(glob.glob(os.path.join(a.raw, "POD_MLP_seed*.json"))):
        if not re.match(r"POD_MLP_seed\d+\.json$", os.path.basename(path)):
            continue
        d = json.load(open(path))
        for f in d["fits"].values():
            if f["strategy"] == "scratch" and "pod" in f:
                pod_floor.setdefault(f["target"], []).append(f["pod"]["test_proj_rel_l2_source"])
    pod_floor = {t: 100 * float(np.mean(v)) for t, v in pod_floor.items()}
    if pod_floor and "POD_MLP" in seeds:
        md += ["", "POD_MLP projection floor: rel L2 (%) of `<target>_test` projected onto the source (pretraining) "
               "basis. The scratch arm keeps this basis, so it cannot go below this; the transfer arms augment the "
               "basis with the N target residual modes.", "",
               "| " + " | ".join(TARGETS) + " |", "|" + "---|" * len(TARGETS),
               "| " + " | ".join(f"{pod_floor.get(t, float('nan')):.3f}" for t in TARGETS) + " |"]
    for thr in a.thresholds:
        md += ["", f"## Threshold {thr:g}%", "", "| arch | seeds | target | " + " | ".join(STRATEGIES) + " |",
               "|---|---|---|" + "---|" * len(STRATEGIES)]
        for arch in sorted(seeds, key=lambda x: ARCH_ORDER.index(x) if x in ARCH_ORDER else 99):
            for t in TARGETS:
                cells = [agg.get((arch, t, s, thr)) for s in STRATEGIES]
                if not any(cells):
                    continue
                n = max(c["n_seeds"] for c in cells if c)
                txt = [fmt(c) if c else "–" for c in cells]
                if arch == "POD_MLP" and t in pod_floor:
                    txt[STRATEGIES.index("scratch")] += f" (floor {pod_floor[t]:.2f}%)"
                md.append(f"| {arch} | {n} | {t} | " + " | ".join(txt) + " |")
    open(os.path.join(a.out, "p1_threshold.md"), "w").write("\n".join(md) + "\n")
    write_compact(rows, seeds, a.out)
    print(f"wrote {a.out}/p1_long.csv, p1_summary.csv, p1_threshold.csv, p1_threshold.md")


if __name__ == "__main__":
    main()
