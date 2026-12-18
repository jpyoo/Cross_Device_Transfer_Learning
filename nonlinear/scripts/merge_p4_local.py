#!/usr/bin/env python3
"""Replace the WNO_DWT row of results/tables/p4/ with the evaluation of the owner's local WNO_DWT
pretrainings (results/raw/gs_v2_resolution/WNO_DWT_seed<S>_local.json, patched resolution-agnostic layer)
without touching the other rows (their raw JSONs live on the collaborator's server, so compile_p4.py,
which rewrites the whole table, cannot be run here).

    python scripts/merge_p4_local.py
"""
import csv
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compile_p4 as C  # noqa: E402

LABEL = "WNO_DWT (trained @33)"
NOTE = ("WNO_DWT row (2026-10-28): the owner's local pretrainings (seeds 0/1/42, `_local`; id_test 0.17-0.19 %, "
        "same as the collaborator's P1 models) evaluated with the resolution-agnostic layer of models_wno_dwt.py "
        "(J' = J + round(log2(s/33)) DWT levels, coefficients cropped/zero-padded to the trained 10x10 grid; "
        "bit-identical at 33x33). Off the training grid the published layer (db4, symmetric boundary, per-position "
        "weights) does NOT transfer: the discrete wavelet coefficients of a field sampled at another rate are not "
        "the same objects (only Haar with periodic boundaries is exactly scale-consistent under level scaling), so "
        "the errors are 48-84 %. n/a = a grid operator at scattered points.")


def main():
    J = [json.load(open(p)) for s in C.SEEDS if os.path.exists(p := os.path.join(C.RES, f"WNO_DWT_seed{s}_local.json"))]
    assert len(J) == 3, [j["seed"] for j in J]
    r = {}
    for fam, lv in C.COLS:
        v = []
        for j in J:
            e = j["cross_resolution"][fam][lv]
            v.append(e["rel_l2_mask"]["mean"] if e.get("status") == "ok" else "n/a")
        r[f"{C.LABEL[fam]}{lv}"] = v
    ap = [j["arbitrary_points"] for j in J]
    r["points"] = [a["surrogate_rel_l2"]["mean"] for a in ap] if ap[0].get("status") == "ok" else ["n/a"]
    keys = [f"{C.LABEL[fam]}{lv}" for fam, lv in C.COLS] + ["points"]
    line = f"| {LABEL} | " + " | ".join(C.fmt(r[k]) for k in keys) + " |"
    md = os.path.join(C.OUT, "p4_resolution.md")
    L = open(md).read().split("\n")
    idx = [i for i, l in enumerate(L) if l.startswith(f"| {LABEL} |")]
    assert len(idx) == 1, idx
    L[idx[0]] = line
    if NOTE not in L:
        L.insert(idx[0] + 1 + next(i for i, l in enumerate(L[idx[0] + 1:]) if not l.startswith("|")), "")
        L.insert(idx[0] + 1 + next(i for i, l in enumerate(L[idx[0] + 1:]) if not l.startswith("|")) + 1, NOTE)
    open(md, "w").write("\n".join(L))
    csvp = os.path.join(C.OUT, "p4_resolution.csv")
    rows = [row for row in csv.reader(open(csvp)) if row and row[0] != LABEL]
    head, body = rows[0], rows[1:]
    new = []
    for k in keys:
        v = r[k]
        if v and not isinstance(v[0], str):
            new.append([LABEL, k, len(v), st.mean(v), st.stdev(v) if len(v) > 1 else ""])
        else:
            new.append([LABEL, k, 0, v[0] if v else "", ""])
    # keep the original row order: WNO_DWT came right after the FNO rows
    pos = max(i for i, row in enumerate(body) if row[0].startswith("FNO")) + 1
    body = body[:pos] + new + body[pos:]
    with open(csvp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(body)
    print(line)
    print("3-seed means:", {k: (round(100 * st.mean(v), 2) if not isinstance(v[0], str) else v[0]) for k, v in r.items()})


if __name__ == "__main__":
    main()
