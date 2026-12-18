"""
Larger ID pretraining set for gs_v2: regenerates id_train with N samples (default 100k) from
the SAME candidate streams as generate_gs_dataset_v2.py, so the first 20,000 samples are
identical to data/gs_v2/id_train.h5 (chunks of 50 with seed (SEED + 17) * 1000 + k; a larger
N only appends chunks). Every other gs_v2 split -- id_test, the target adapt/test pools and
their nested few-shot subsets, anchors, resolution set -- is untouched and still applies.

Samples are written to HDF5 in batches of chunks (resizable datasets), so memory stays
bounded at any N. After writing, the first 20,000 samples are compared value-for-value
with the reference file (--check).

Output: <out>/id_train.h5, <out>/manifest.json
Run:  python Solovev/extend_gs_v2_id_train.py [--n 100000] [--workers 22] [--out data/gs_v2_id100k]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_gs_dataset_v2 as G  # noqa: E402  (sets the single-thread BLAS env vars)

import h5py  # noqa: E402
import numpy as np  # noqa: E402

SPLIT = "id_train"
CHUNK = 50          # must equal parallel_generate's chunk for the prefix property
BATCH_CHUNKS = 100  # chunks per HDF5 append (5,000 samples)


def config_dict(n):
    base = G.config_dict()
    base_hash = "sha256:" + hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()
    return dict(base_config_hash=base_hash, split=SPLIT, n=n, chunk=CHUNK,
                split_index=list(G.SPLITS).index(SPLIT), seed=G.SEED,
                prefix_reference="data/gs_v2/id_train.h5")


def append(f, recs):
    n0 = f["psi"].shape[0]
    n1 = n0 + len(recs)
    for k in G.ARRAY_KEYS:
        arr = np.stack([r[k] for r in recs])
        f[k].resize(n1, axis=0)
        f[k][n0:n1] = arr
    return n1


def create(f, first):
    comp = dict(compression="gzip", compression_opts=4, shuffle=True)
    for k in G.ARRAY_KEYS:
        a = np.asarray(first[k])
        chunks = (1,) + a.shape if a.ndim == 2 else (1250,) + a.shape
        f.create_dataset(k, shape=(0,) + a.shape, maxshape=(None,) + a.shape, dtype=a.dtype,
                         chunks=chunks, **comp)


def check_prefix(path, ref_path):
    """Value-for-value comparison of the first n_ref samples with the gs_v2 reference."""
    bad = []
    with h5py.File(path, "r") as a, h5py.File(ref_path, "r") as b:
        n = min(a["psi"].shape[0], b["psi"].shape[0])
        for k in G.ARRAY_KEYS:
            for i in range(0, n, 2000):
                j = min(i + 2000, n)
                if not np.array_equal(a[k][i:j], b[k][i:j], equal_nan=True):
                    bad.append(k); break
        for k in b["params"]:
            if not np.array_equal(a["params"][k][:n], b["params"][k][:n], equal_nan=True):
                bad.append("params/" + k)
    return n, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--out", default="data/gs_v2_id100k")
    ap.add_argument("--ref", default="data/gs_v2/id_train.h5")
    ap.add_argument("--export-config", help="write the config JSON here and exit")
    a = ap.parse_args()
    if a.n % CHUNK:
        sys.exit(f"--n must be a multiple of {CHUNK}")
    cfg = config_dict(a.n)
    if a.export_config:
        with open(a.export_config, "w") as fh:
            json.dump(cfg, fh, indent=2, sort_keys=True)
        return
    cfg_hash = "sha256:" + hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    sha, dirty = G.git_info()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{SPLIT}.h5")

    i = cfg["split_index"]
    region = G.SPLITS[SPLIT][0]
    seed = G.SEED + 17 * (i + 1)
    jobs = [(region, seed * 1000 + k, CHUNK, None) for k in range(a.n // CHUNK)]

    t0, tried, reasons, scal = time.time(), 0, {}, []
    with h5py.File(path, "w") as f, Pool(a.workers) as pool:
        for b0 in range(0, len(jobs), BATCH_CHUNKS):
            recs = []
            for out, rs, t in pool.imap(G._work, jobs[b0:b0 + BATCH_CHUNKS]):
                recs += out; tried += t
                for kk, v in rs.items():
                    reasons[kk] = reasons.get(kk, 0) + v
            if b0 == 0:
                create(f, recs[0])
            n_done = append(f, recs)
            scal += [{k: r[k] for k in G.SCALAR_KEYS + ("beta_p_exp", "poloidal_beta",
                      "interp_box_distance", "epsilon", "kappa", "delta")} for r in recs]
            print(f"[{time.time()-t0:7.1f}s] {n_done:7d}/{a.n} tried={tried} rej={reasons}", flush=True)
        g = f.create_group("params")
        for k in G.SCALAR_KEYS:
            g.create_dataset(k, data=np.array([r[k] for r in scal]))
        g.create_dataset("beta_p_exponent", data=np.array([r["beta_p_exp"] for r in scal]))
        g.create_dataset("poloidal_beta", data=np.array([r["poloidal_beta"] for r in scal]))
        g.create_dataset("interp_box_distance", data=np.array([r["interp_box_distance"] for r in scal]))
        f.create_dataset("x_table", data=G.X_TAB)
        f.create_dataset("x_q", data=G.X_Q)
        attrs = dict(version=G.VERSION, git_sha=sha, git_dirty=dirty, config_hash=cfg_hash,
                     scale=a.n / G.SPLITS[SPLIT][1], split=SPLIT, region=region,
                     box=G.REGIONS[region], f_p_range=G.FP_TRAIN, attempts=tried, rejections=reasons,
                     prefix_of=a.ref)
        for k, v in attrs.items():
            f.attrs[k] = json.dumps(v) if isinstance(v, (dict, list, tuple)) else v

    n_ref, bad = check_prefix(path, a.ref) if os.path.exists(a.ref) else (0, ["reference missing"])
    e, k, d = (np.array([r[x] for r in scal]) for x in ("epsilon", "kappa", "delta"))
    in_interp = int(sum(G.in_box(*t, G.INTERP) for t in zip(e, k, d)))
    res_max = float(max(r["rel_residual"] for r in scal))
    manifest = dict(cfg, git_sha=sha, git_dirty=dirty, config_hash=cfg_hash,
                    generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"), wall_seconds=time.time() - t0,
                    attempts=tried, rejections=reasons, n_reference=int(sum(r["is_reference"] for r in scal)),
                    in_operating_range=float(np.mean([r["in_operating_range"] for r in scal])),
                    max_rel_residual=res_max, n_in_interp_box=in_interp,
                    prefix_check=dict(n=n_ref, identical=not bad, mismatched=bad))
    with open(os.path.join(a.out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2, default=str)
    print(f"done in {time.time()-t0:.0f}s -> {path}; prefix {n_ref} identical={not bad} {bad}; "
          f"max_rel_residual={res_max:.2e}; in_interp_box={in_interp}")
    if bad or in_interp:
        sys.exit(1)


if __name__ == "__main__":
    main()
