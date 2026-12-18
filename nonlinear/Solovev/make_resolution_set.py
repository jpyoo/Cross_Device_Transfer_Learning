#!/usr/bin/env python3
"""Regenerate ONLY data/gs_v2/resolution.h5 (the multi-resolution reference set of run plan P4)
from the existing gs_v2 splits, with the same selection and solver as generate_gs_dataset_v2.py:
the first RES_PER_SPLIT[split] samples of each test split, re-solved directly on every grid of
RES_FAMILIES. Use when the main dataset exists but resolution.h5 was not transferred.

    python Solovev/make_resolution_set.py [--data data/gs_v2] [--workers 16] [--n 1]   # --n: quick check
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_gs_dataset_v2 as G  # noqa: E402

KEYS = ("epsilon", "kappa", "delta", "alpha_p", "alpha_f", "beta_f", "f_p", "q95_target", "is_reference")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/gs_v2")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n", type=int, help="cap samples per split (quick check)")
    ap.add_argument("--out", help="output file (default <data>/resolution.h5)")
    a = ap.parse_args()
    out = a.out or os.path.join(a.data, "resolution.h5")
    sel, src = [], []
    with h5py.File(os.path.join(a.data, "id_test.h5"), "r") as f:
        base_attrs = dict(version=G.VERSION, git_sha=f.attrs.get("git_sha", ""), git_dirty=f.attrs.get("git_dirty", ""),
                          config_hash=f.attrs.get("config_hash", ""), scale=1.0,
                          note="regenerated from the test splits by make_resolution_set.py")
    for split, m in G.RES_PER_SPLIT.items():
        if a.n:
            m = min(m, a.n)
        with h5py.File(os.path.join(a.data, f"{split}.h5"), "r") as f:
            P = f["params"]
            for idx in range(min(m, len(P["epsilon"]))):
                p = {k: P[k][idx].item() for k in KEYS}
                p["is_reference"] = bool(p["is_reference"])
                p["beta_p"] = float(P["beta_p_exponent"][idx])
                sel.append(p)
                src.append((split, idx))
    t0 = time.time()
    print(f"{len(sel)} samples x {sum(len(v) for v in G.RES_FAMILIES.values())} grids, {a.workers} workers", flush=True)
    with Pool(a.workers) as pool:
        results = pool.map(G._res_work, [(p, G.RES_FAMILIES) for p in sel], chunksize=1)
    n_fail = 0
    with h5py.File(out, "w") as f:
        for k, v in dict(base_attrs, split="resolution", families=G.RES_FAMILIES).items():
            f.attrs[k] = json.dumps(v) if isinstance(v, (dict, list, tuple)) else v
        f.create_dataset("source_split", data=np.array([s for s, _ in src], dtype="S24"))
        f.create_dataset("source_index", data=np.array([i for _, i in src]))
        g = f.create_group("params")
        for k in sel[0]:
            g.create_dataset(k if k != "beta_p" else "beta_p_exponent", data=np.array([p[k] for p in sel]))
        for fam, levels in G.RES_FAMILIES.items():
            for s in levels:
                recs = [r[(fam, s)] for r in results]
                ok = np.array([isinstance(r, dict) for r in recs])
                n_fail += int((~ok).sum())
                h = f.create_group(f"{fam}/{s}")
                h.create_dataset("ok", data=ok)
                h.create_dataset("fail_reason", data=np.array(["" if o else str(r) for r, o in zip(recs, ok)], dtype="S32"))
                nan_field = np.full((s, s), np.nan, np.float32)
                h.create_dataset("psi", data=np.stack([r["psi"] if o else nan_field for r, o in zip(recs, ok)]),
                                 chunks=(1, s, s), compression="gzip", compression_opts=4, shuffle=True)
                h.create_dataset("R", data=np.stack([r["R"] if o else np.full(s, np.nan) for r, o in zip(recs, ok)]))
                h.create_dataset("Z", data=np.stack([r["Z"] if o else np.full(s, np.nan) for r, o in zip(recs, ok)]))
                for k in ("psi_a", "iterations", "rel_residual", "beta_p", "li3", "q0", "q95", "F0", "R_axis"):
                    h.create_dataset(k, data=np.array([r[k] if o else np.nan for r, o in zip(recs, ok)]))
    print(f"[{time.time()-t0:7.1f}s] wrote {out}: {len(sel)} samples, failures={n_fail}", flush=True)


if __name__ == "__main__":
    main()
