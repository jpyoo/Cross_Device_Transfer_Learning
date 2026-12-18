#!/usr/bin/env python3
"""Draft of the Q1-completion report for issue #1 (English), with every number taken from
results/tables/p2/p2_summary.csv (run scripts/compile_p2.py --archs MIONet WNO_DWT FNO first).

    python scripts/draft_q1_report.py > <scratchpad>/report_q1.md

The findings quote the final 3-seed numbers (2026-10-11); re-check them if the tables change.
"""
import csv
import json
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROWS = list(csv.DictReader(open(os.path.join(ROOT, "results", "tables", "p2", "p2_summary.csv"))))
ARMS = ["20k random (P1)", "50k random", "100k random", "1000 random", "1000 ITER only"]
ARCHS = ["MIONet", "WNO_DWT", "FNO"]


def val(arch, arm, key):
    v = [float(r[key]) for r in ROWS if r["arch"] == arch and r["arm"] == arm and r.get(key)]
    return v


def cell(arch, arm, key, sd=True):
    v = val(arch, arm, key)
    if not v:
        return "–"
    m = 100 * st.mean(v)
    return f"{m:.2f}" + (f" ± {100 * st.stdev(v):.2f}" if sd and len(v) > 1 else "")


def nseeds(arch):
    return min(len(val(arch, a, "id_test")) for a in ARMS)


def table(key, title):
    L = [f"**{title}**", "", "| pretraining set | " + " | ".join(f"{a} ({nseeds(a)} seeds)" for a in ARCHS) + " |",
         "|---|" + "---|" * len(ARCHS)]
    for arm in ARMS:
        L.append(f"| {arm} | " + " | ".join(cell(a, arm, key) for a in ARCHS) + " |")
    if key.startswith("full_finetune"):
        L.append("| *scratch, same N* | " + " | ".join(cell(a, ARMS[0], key.replace("full_finetune", "scratch"), sd=False)
                                                  for a in ARCHS) + " |")
    return L + [""]


def main():
    head = json.load(open(os.path.join(ROOT, "docs", "p2c_head_table.json")))["table"]
    L = ["**Q1 complete: P2 (pretraining size and diversity) for WNO_DWT and FNO, next to MIONet, 3 seeds each.**", "",
         "Tables: `results/tables/p2/`. Figure: `results/figures/p2_pretraining.png`. Summary for the revision: "
         "`docs/RESULTS_SUMMARY.md` (updated). Rel L2 %, mean over the 6 targets (and draws 0–4); ± is the std over seeds.", "",
         "### 1. P2 results", ""]
    L += table("id_test", "Source error (id_test of the pretrained model)")
    L += table("zero_shot", "Zero-shot")
    L += table("zero_shot_neg_delta", "Zero-shot on neg_delta (the hardest target)")
    L += table("full_finetune/100", "full_finetune, N = 100")
    L += table("full_finetune/1000", "full_finetune, N = 1000")
    L += ["**Findings** (3 seeds; relative changes from 20k to 100k)",
          "- **The value of more source data is architecture-dependent.** Zero-shot error falls by 31% for WNO_DWT "
          "(neg_delta 3.8 → 2.5%), but by only 5–6% for FNO and MIONet. After adaptation the gains are closer: "
          "38% / 17% / 24% at N = 1000 for WNO_DWT / FNO / MIONet.",
          "- **Diversity matters more than size.** At an equal 1000 samples, random ID data transfer far better than a "
          "single shape (ITER) for every arch: zero-shot 2.6–17% vs 34–59%.",
          "- **Single-shape pretraining can transfer negatively.** At N = 1000, ITER-only WNO_DWT stays 2.5× worse than "
          "scratch (1.13 vs 0.45%). FNO ends at the scratch level (0.57 vs 0.56%), and MIONet is slightly worse "
          "(5.91 vs 5.74%).",
          "- **Source accuracy alone does not predict transfer.** The 100k models have the lowest source error for "
          "every arch, but only WNO_DWT turns it into a clearly better zero-shot transfer.", "",
          "### 2. Done since the last update", "",
          "- **P1 table requests** (RUN_PLAN, 2026-10-10): `results/tables/p1/p1_compact.md`. Per arch it has the source "
          "(id_test) error, zero-shot, and every strategy at N = 10/30/100, mean ± std over seeds, including the "
          "`+bc_mask` rows.",
          "- **P2c implemented** (62b1898):",
          "  - `--pretrain_source anchors5` uses the 5 ID-box anchors × 1000 train rows, with the P1 normalization.",
          "  - `--multi_head` is a shared backbone + one head per anchor. Each sample is routed to the head of the "
          "nearest anchor in (ε, κ, δ) / ID-box width, so every pretraining sample uses its own device's head.",
          "  - Adaptation starts from the backbone + the head of the committed table `docs/p2c_head_table.json` "
          "(b1ec578, committed before any evaluation). The driver recomputes the table and refuses to run if it differs.",
          "  - Targets `anchor:KSTAR|NSTX|Spheromak`: pool = the device's 1000 train rows, test = its 200 test rows, "
          "nested subsets of one seeded permutation. N = 1000 is the whole pool, so as in P1 only scratch runs there.",
          "  - CPU-tested:",
          "    - routing equals the own device for every anchor;",
          "    - the extracted single head reproduces the routed output exactly;",
          "    - default runs are unchanged.",
          "  - A preflight fix: for multi-head nets the check now samples every device.", "",
          "  | target | head |", "  |---|---|"]
    L += [f"  | {t} | {v['head']} |" for t, v in head.items()]
    L += ["",
          "- **P2c is complete** (18 units), started on each GPU as its Q1 units finished:",
          "  - multi-head and single-head pooled × FNO/WNO_DWT × 3 seeds;",
          "  - scratch on the 3 anchor targets.",
          "",
          "",
          "- **Q7** (your yes, faef146): the P2a ITER-only and P1 20k arms were adapted on the 3 anchor targets with "
          "the same protocol. The P2c tables below include them.", ""]
    print("\n".join(L))


if __name__ == "__main__":
    main()
