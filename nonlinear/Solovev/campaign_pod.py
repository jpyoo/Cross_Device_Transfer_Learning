#!/usr/bin/env python3
"""
Row 7 (R2.3): the reduced-basis (POD) control. CPU only.

    python Solovev/campaign_pod.py

For each device the 1,000 training fields (33x33) give a POD basis (SVD of the
mean-centered fields; rank = smallest r capturing POD_ENERGY of the variance,
reported). A regressor maps the 6 profile parameters to the r coefficients:
    linear      ridge regression (closed form)
    krr         kernel ridge regression, RBF kernel (closed form); bandwidth and
                ridge chosen by 5-fold CV on the TRAINING set only
Predictions are full fields, so every physics metric applies.

Three questions, each answered with its own number:
  projection      rel-L2 of the test fields projected onto the basis -- the floor
                  no regressor can beat; separates basis expressiveness from fit
  source          basis + regressor from the device's own 1,000 samples, on its test set
  transfer        basis from the 5 source devices pooled; regressor fitted on N target
                  samples, N in {10, 100, 1000}; also the target's own basis at N=1000
                  (so "is a source-derived basis sufficient for a new geometry" and
                  "is the regressor the bottleneck" are separated)

Output: results/raw/pod.json and a row in the campaign tables via campaign_compile.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from load_nonlinear_gs import load_device, PARAM_KEYS  # noqa: E402
from physics_metrics import batch_metrics, params_from_file, subsampled_mask  # noqa: E402

# same split as campaign_core.py (not imported: that module needs the GPU env's torch_geometric)
SOURCE_DEVICES = ["NSTX", "ITER", "DIII_D_0", "DIII_D_1", "ITER_reactor"]
TARGET_DEVICES = ["Spheromak", "KSTAR", "DIII_D_ITER_Like_0"]

SUB = 4
POD_ENERGY = 0.99
BUDGETS = [10, 100, 1000]
RNG = np.random.default_rng(100)


def fields(d, idx):
    return d["sol"][idx][:, ::SUB, ::SUB].reshape(len(idx), -1).astype(np.float64)


def inputs(d, idx):
    x = np.stack([d[k][idx] for k in PARAM_KEYS], axis=1).astype(np.float64)
    return x


class POD:
    def __init__(self, X, energy=POD_ENERGY):
        self.mean = X.mean(0)
        U, S, Vt = np.linalg.svd(X - self.mean, full_matrices=False)
        cum = np.cumsum(S**2) / np.sum(S**2)
        self.r = int(np.searchsorted(cum, energy) + 1)
        self.basis = Vt[:self.r]           # (r, D)
        self.energy_captured = float(cum[self.r - 1])

    def encode(self, X):
        return (X - self.mean) @ self.basis.T

    def decode(self, C):
        return C @ self.basis + self.mean

    def project(self, X):
        return self.decode(self.encode(X))


class Standardize:
    def __init__(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12

    def __call__(self, X):
        return (X - self.mu) / self.sd


def ridge_fit(X, Y, lam):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    W = np.linalg.solve(Xb.T @ Xb + lam * np.eye(Xb.shape[1]), Xb.T @ Y)
    return lambda Xq: np.hstack([Xq, np.ones((len(Xq), 1))]) @ W


def rbf(A, B, gamma):
    d2 = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(d2, 0))


def krr_fit(X, Y, gamma, lam):
    K = rbf(X, X, gamma)
    alpha = np.linalg.solve(K + lam * np.eye(len(X)), Y)
    return lambda Xq: rbf(Xq, X, gamma) @ alpha


def cv_select(X, Y, fit_fn, grid, k=5):
    """k-fold CV on the given (training) data; returns the best hyperparameters."""
    n = len(X)
    if n < k:
        return grid[0]
    folds = np.array_split(RNG.permutation(n), k)
    best, best_err = None, np.inf
    for hp in grid:
        err = 0.0
        for f in folds:
            tr = np.setdiff1d(np.arange(n), f)
            pred = fit_fn(X[tr], Y[tr], *hp)(X[f])
            err += np.mean(np.linalg.norm(pred - Y[f], axis=1) / (np.linalg.norm(Y[f], axis=1) + 1e-12))
        if err < best_err:
            best, best_err = hp, err
    return best


LIN_GRID = [(lam,) for lam in (1e-6, 1e-4, 1e-2, 1.0)]
KRR_GRID = [(g, lam) for g in (0.05, 0.2, 1.0, 5.0) for lam in (1e-6, 1e-4, 1e-2)]


def rel_l2_rows(P, T):
    return np.linalg.norm(P - T, axis=1) / np.linalg.norm(T, axis=1)


def evaluate(pred_flat, dev, d, test_idx):
    s = d["sol"].shape[1] // SUB + 1
    mask, R, Z = subsampled_mask(d, SUB)
    true = d["sol"][test_idx][:, ::SUB, ::SUB].astype(np.float64)
    m = batch_metrics(pred_flat.reshape(-1, s, s), true, R, Z, mask, params_from_file(d, test_idx), float(d["epsilon"]))
    return {k: dict(mean=float(v.mean()), std=float(v.std())) for k, v in m.items()}


def fit_and_eval(pod, Xtr, Ytr, dev, d, test_idx):
    """Fit both regressors on (Xtr -> POD coefficients of Ytr), evaluate on the test set."""
    Ctr = pod.encode(Ytr)
    std = Standardize(Xtr)
    Xte = inputs(d, test_idx); Yte = fields(d, test_idx)
    out = {}
    for name, fit_fn, grid in (("linear", ridge_fit, LIN_GRID), ("krr", krr_fit, KRR_GRID)):
        hp = cv_select(std(Xtr), Ctr, fit_fn, grid)
        model = fit_fn(std(Xtr), Ctr, *hp)
        pred = pod.decode(model(std(Xte)))
        out[name] = dict(hyperparams=list(map(float, hp)), rel_l2=dict(mean=float(rel_l2_rows(pred, Yte).mean()), std=float(rel_l2_rows(pred, Yte).std())),
                         metrics=evaluate(pred, dev, d, test_idx))
    out["projection_rel_l2"] = float(rel_l2_rows(pod.project(Yte), Yte).mean())
    out["rank"] = pod.r; out["energy_captured"] = pod.energy_captured
    return out


def main():
    log = dict(subsample=SUB, grid=33, pod_energy=POD_ENERGY, source={}, transfer={})
    data = {dev: load_device(dev) for dev in SOURCE_DEVICES + TARGET_DEVICES}
    split = {dev: (np.where(~d["is_reference"] & ~d["is_test"])[0][:1000], np.where(~d["is_reference"] & d["is_test"])[0]) for dev, d in data.items()}

    # ---- source: own basis, own regressor
    for dev in SOURCE_DEVICES:
        d, (tr, te) = data[dev], split[dev]
        Ytr = fields(d, tr); pod = POD(Ytr)
        log["source"][dev] = fit_and_eval(pod, inputs(d, tr), Ytr, dev, d, te)
        r = log["source"][dev]
        print(f"[POD] {dev:14s} rank={pod.r:3d} ({100*pod.energy_captured:.1f}% energy)  projection={100*r['projection_rel_l2']:.2f}%  "
              f"linear={100*r['linear']['rel_l2']['mean']:.2f}%  krr={100*r['krr']['rel_l2']['mean']:.2f}%", flush=True)

    # ---- transfer: pooled source basis, regressor on N target samples; plus target-own basis at N=1000
    pooled = POD(np.vstack([fields(data[dev], split[dev][0]) for dev in SOURCE_DEVICES]))
    for target in TARGET_DEVICES:
        d, (tr, te) = data[target], split[target]
        log["transfer"][target] = {}
        for N in BUDGETS:
            log["transfer"][target][f"pooled_basis_N{N}"] = fit_and_eval(pooled, inputs(d, tr[:N]), fields(d, tr[:N]), target, d, te)
        own = POD(fields(d, tr[:1000]))
        log["transfer"][target]["own_basis_N1000"] = fit_and_eval(own, inputs(d, tr[:1000]), fields(d, tr[:1000]), target, d, te)
        t = log["transfer"][target]
        print(f"[POD] -> {target:18s} pooled-basis rank={pooled.r} projection={100*t['pooled_basis_N1000']['projection_rel_l2']:.2f}%  "
              + "  ".join(f"N={N}: krr={100*t[f'pooled_basis_N{N}']['krr']['rel_l2']['mean']:.2f}%" for N in BUDGETS)
              + f"  | own-basis N=1000: projection={100*t['own_basis_N1000']['projection_rel_l2']:.2f}% krr={100*t['own_basis_N1000']['krr']['rel_l2']['mean']:.2f}%", flush=True)

    os.makedirs(os.path.join(ROOT, "results", "raw"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "raw", "pod.json"), "w") as f:
        json.dump(log, f, indent=1)
    print("wrote results/raw/pod.json")


if __name__ == "__main__":
    main()
