#!/usr/bin/env python3
"""
RUN_PLAN P5: safety factor q of PREDICTED gs_v2 fields on interior closed flux surfaces. CPU only.

    python Solovev/eval_gs_v2_q.py --ckpt checkpoints/gs_v2/FNO_seed0/pretrain.pt
    python Solovev/eval_gs_v2_q.py --ckpt ... --n_id 200 --n_target 100        # quicker

PROTOCOL: the default proposed on issue #1 (Q3), ACCEPTED by the owner (RUN_PLAN, 2026-10-09 evening).
  * The prediction of a PRETRAINED checkpoint (zero-shot; adapted models are not stored by the driver) on
    id_test and every <target>_test, at the training grid (33x33 for --subsample 4).
  * q(x) on x = 0.1 ... 0.8 by gs_v2_q.q_profile_field (validated on true fields; x = 0.9 is excluded on 33x33),
    with the sample's stored c_f, alpha_f, beta_f, F0, and psi_a of the field being evaluated.
  * Reference: q of the TRUE field on the SAME grid, which cancels the discretization error of q on 33x33.
    The true-field-vs-stored-solver difference (the floor) is reported next to it.
  * Per surface: relative error |q_pred - q_true| / q_true. A predicted surface without a closed contour
    gives NaN and is counted (n_nan), never imputed.
Output: results/raw/gs_v2_q/<checkpoint dir name>.json (atomic).
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_gs_v2 as T  # noqa: E402
from gs_v2_q import q_profile_field  # noqa: E402

X_Q = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
SETS = ["id_test"] + [f"{t}_test" for t in T.TARGETS]
log = T.log


def q_pair(a):
    pred, true, R, Z, mask, p, qs = a
    qp = q_profile_field(pred, R, Z, mask, p["c_f"], p["alpha_f"], p["beta_f"], p["F0"], x_q=X_Q)
    qt = q_profile_field(true, R, Z, mask, p["c_f"], p["alpha_f"], p["beta_f"], p["F0"], x_q=X_Q)
    return qp, qt, qs


def summarize(rel):
    rel = np.asarray(rel, dtype=np.float64)
    out = dict(n=int(rel.shape[0]), n_nan=[int(v) for v in np.isnan(rel).sum(0)],
               median=[float(v) for v in np.nanmedian(rel, 0)], mean=[float(v) for v in np.nanmean(rel, 0)],
               p95=[float(v) for v in np.nanpercentile(rel, 95, 0)])
    out["median_over_x"] = float(np.nanmedian(rel))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n_id", type=int, default=500, help="first n of id_test")
    ap.add_argument("--n_target", type=int, default=500, help="first n of each <target>_test (all = 500)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out_dir", default=os.path.join(T.ROOT, "results", "raw", "gs_v2_q"))
    args = ap.parse_args(argv)
    t0 = time.time()
    torch.set_num_threads(8)
    dev = torch.device("cpu")
    ckpt = T.abs_path(args.ckpt)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    arch, sub = ck["arch"], ck["subsample"]
    ident = ck.get("identity") or {}
    if arch == "POD_MLP":
        T.POD_STATE["pod"] = torch.load(os.path.join(os.path.dirname(ckpt), "pod.pt"), map_location="cpu", weights_only=False)
    if ident.get("width") is not None:
        T.ARCH_WIDTH[arch] = ident["width"]
    T.SYMMETRY["mode"] = ident.get("symmetry") or "none"
    norm = T.Norm(ck["norm"])
    s = (128 // sub) + 1
    net = T.build_net(arch, s)
    net.load_state_dict(ck["model"])
    net.eval()
    name = os.path.basename(os.path.dirname(ckpt))
    D = dict(schema="eval_gs_v2_q/1", provisional="protocol = proposed default of issue #1 Q3 (2026-10-09), not yet "
             "confirmed by the owner", name=name, arch=arch, grid=s, x_q=X_Q.tolist(),
             checkpoint=dict(path=os.path.relpath(ckpt, T.ROOT), sha256=T.sha256_file(ckpt)),
             started=datetime.now(timezone.utc).isoformat(timespec="seconds"), **T.git_info(), sets={})
    pool = Pool(args.workers)
    for split in SETS:
        n = args.n_id if split == "id_test" else args.n_target
        S = T.read_split(os.path.join(T.ROOT, "data", "gs_v2", split + ".h5"), sub, n=n)
        T.to_device(S, dev)
        pred = T.predict(net, S, np.arange(S.n), norm, dev)
        true = S.psi.double().numpy()
        import h5py
        with h5py.File(os.path.join(T.ROOT, "data", "gs_v2", split + ".h5"), "r") as f:
            P = {k: f["params/" + k][:S.n].astype(np.float64) for k in ("c_f", "alpha_f", "beta_f", "F0")}
            qs = f["q_profile"][:S.n, :len(X_Q)].astype(np.float64)
        jobs = [(pred[i], true[i], S.R64[i], S.Z64[i], S.mask[i].numpy().astype(bool),
                 {k: float(P[k][i]) for k in P}, qs[i]) for i in range(S.n)]
        res = pool.map(q_pair, jobs, chunksize=8)
        qp = np.array([r[0] for r in res]); qt = np.array([r[1] for r in res]); qst = np.array([r[2] for r in res])
        with np.errstate(invalid="ignore", divide="ignore"):
            rel_pred = np.abs(qp - qt) / np.abs(qt)
            rel_floor = np.abs(qt - qst) / np.abs(qst)
        D["sets"][split] = dict(pred_vs_true_same_grid=summarize(rel_pred), floor_true_vs_stored=summarize(rel_floor),
                                psi_rel_l2_full_mean=float(np.mean(np.linalg.norm((pred - true).reshape(S.n, -1), axis=1)
                                                                   / np.linalg.norm(true.reshape(S.n, -1), axis=1))))
        e = D["sets"][split]["pred_vs_true_same_grid"]
        log(f"{name} {split}: q rel err median over x {e['median_over_x']:.3%} (x=0.1..0.8 medians "
            + " ".join(f"{100 * v:.2f}" for v in e["median"]) + f"), NaN surfaces {sum(e['n_nan'])}")
    pool.close()
    D["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    D["wall_s"] = time.time() - t0
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, name + ".json")
    blob = json.dumps(T.clean(D), indent=1, allow_nan=False).encode()
    T.atomic_write(out, lambda fh: fh.write(blob))
    log(f"DONE -> {os.path.relpath(out, T.ROOT)} ({D['wall_s']:.0f}s)")


if __name__ == "__main__":
    main()
