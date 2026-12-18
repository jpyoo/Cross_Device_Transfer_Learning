#!/usr/bin/env python3
"""RUN_PLAN P2c: write the committed target -> existing-head table, docs/p2c_head_table.json.

    python scripts/make_p2c_head_table.py

Rule (owner decision 2026-10-10, fixed before any evaluation, never from test data): for each target, the ID5 anchor
nearest to the centroid of the target's ADAPTATION pool in (epsilon, kappa, delta), each axis scaled by its ID-box width
(epsilon 0.25, kappa 1.0, delta 0.55). The driver recomputes the table and refuses to run if it disagrees.
"""
import json
import os
import subprocess
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Solovev"))
import train_gs_v2 as T  # noqa: E402

tab = T.p2c_head_table(os.path.join(ROOT, "data", "gs_v2"))
sha = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
out = dict(rule="nearest ID5 anchor to the centroid of the target's adaptation pool in (epsilon, kappa, delta) / ID-box width",
           id5=T.ID5, id_box_width=T.ID_BOX_WIDTH, made=datetime.now().strftime("%Y-%m-%d %H:%M"), code_git=sha, table=tab)
with open(T.P2C_HEAD_TABLE, "w") as fh:
    json.dump(out, fh, indent=1)
for t, v in tab.items():
    print(f"{t:18s} -> {v['head']:20s} (distance {v['distances'][v['head']]:.3f}; centroid "
          + ", ".join(f"{k} {x:.3f}" for k, x in v["centroid"].items()) + ")")
