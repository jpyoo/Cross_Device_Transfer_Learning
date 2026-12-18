#!/usr/bin/env python3
"""Fill one arch's row of the RUN_PLAN P0b frozen-lr table from its `--tune` log.

    python scripts/fill_p0b_row.py WNO_DWT [--wall 950] [--placeholder WNO] [--next POD_MLP]

Reads the last "RUN_PLAN row: | ARCH | ... |" line of logs/tune_<ARCH>_seed0.log (written by
train_gs_v2.py --tune). It replaces the placeholder line "  | (<placeholder>: fill in after tuning;
...) | ..." in docs/RUN_PLAN.md with that row, in the table's 1e-3 notation. If --next is given, a
new placeholder row for that arch is inserted below it. A note with the tuning wall-clock and the
grid-edge cells (1e-2 / 1e-4, kept per the 2026-10-08 rule) is added under the table. Refuses to
run if the arch already has a row ("do not edit afterwards").
"""
import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRATS = ["scratch", "new_head", "head_only", "partial_backbone", "full_finetune"]


def fmt(v):
    return f"{float(v):.0e}".replace("e-0", "e-")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arch")
    ap.add_argument("--wall", help="tuning wall-clock in seconds (for the note)")
    ap.add_argument("--placeholder", help="arch name in the placeholder row to replace (default: any)")
    ap.add_argument("--next", help="insert a new placeholder row for this arch")
    a = ap.parse_args()
    log = os.path.join(ROOT, "logs", f"tune_{a.arch}_seed0.log")
    rows = [l for l in open(log) if "RUN_PLAN row:" in l]
    if not rows:
        sys.exit(f"no 'RUN_PLAN row' line in {log} (tuning not finished?)")
    cells = [c.strip() for c in rows[-1].split("RUN_PLAN row:")[1].strip().strip("|").split("|")]
    if cells[0] != a.arch or len(cells) != 1 + len(STRATS):
        sys.exit(f"unexpected row {cells}")
    lrs = [fmt(v) for v in cells[1:]]
    p = os.path.join(ROOT, "docs", "RUN_PLAN.md")
    s = open(p).read()
    if re.search(rf"^  \| {re.escape(a.arch)} \|", s, re.M):
        sys.exit(f"{a.arch} already has a row in the P0b table; not editing it (frozen)")
    pat = re.compile(r"^  \| \((?P<who>[^:]+): fill in after tuning; do not edit afterwards\) \|.*$", re.M)
    m = next((m for m in pat.finditer(s) if not a.placeholder or a.placeholder in m.group("who")), None)
    if not m:
        sys.exit("placeholder row not found")
    new = f"  | {a.arch} | " + " | ".join(lrs) + " |"
    if a.next:
        new += f"\n  | ({a.next}: fill in after tuning; do not edit afterwards) | | | | | |"
    s = s[:m.start()] + new + s[m.end():]
    edges = [f"{a.arch} {n} = {v}" for n, v in zip(STRATS, lrs) if v in ("1e-2", "1e-4")]
    note = (f"  {a.arch} row filled from `logs/tune_{a.arch}_seed0.log`"
            + (f"; tuning wall-clock {a.wall} s" if a.wall else "")
            + (f"; grid-edge cells: {', '.join(edges)}." if edges else "; no grid-edge cells."))
    i = s.index("\n## P1")
    s = s[:i].rstrip("\n") + "\n\n" + note + "\n" + s[i:]
    open(p, "w").write(s)
    print(new.splitlines()[0]); print(note)


if __name__ == "__main__":
    main()
