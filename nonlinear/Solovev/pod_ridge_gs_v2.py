#!/usr/bin/env python3
"""
RUN_PLAN P3: POD + ridge regression on gs_v2 (port of campaign_pod.py). CPU only, deterministic (no seeds).

    python Solovev/pod_ridge_gs_v2.py                      # full run
    python Solovev/pod_ridge_gs_v2.py --smoke              # 1 target, draw 0, N = 10/100, small CV

PROTOCOL: the default proposed on issue #1 (Q2), ACCEPTED by the owner (RUN_PLAN, 2026-10-09 evening).
It uses the same frame as POD-MLP, so the only difference is the regressor:
  * BASIS: the POD-MLP training-set basis (checkpoints/gs_v2/POD_MLP_seed0/pod.pt: centred POD of the first 20k
    id_train fields at 129x129, r by explained variance >= 1 - 1e-6) and the P1 normalization (psi / psi_scale,
    z-scored scalars). Decoded at the exact ::4 subsample (33x33); errors as the driver (rel L2 of the
    de-normalized field on <target>_test at 33x33, full and inside the plasma).
  * REGRESSORS from the 8 normalized scalars to the r POD coefficients:
      ridge  linear ridge with an unpenalized intercept (closed form);
      krr    kernel ridge, RBF kernel, constant mean (closed form).
    Hyperparameters (alpha; gamma for krr) by 5-fold CV on a fixed subset of the PRETRAINING set only (score:
    decoded rel L2), then frozen for every arm; no target data enters any choice.
  * ARMS, per target x draw (0-4, the P1 subsets) x N (10, 30, 100, 300, 1000; scratch also 2500):
      zero_shot       fitted on the 20k pretraining samples (one model; N = 0);
      scratch         fitted on the N target samples, in the training basis (no augmentation);
      transfer        the basis augmented with the residual POD modes of the N samples (models_pod_mlp.PODNet.augment,
                      exactly as POD-MLP), the regressor refitted on the N samples alone;
      transfer_prior  same augmented basis, the zero-shot model as the prior mean: the regressor is fitted to the
                      residual coefficients (target - zero-shot prediction; added modes have zero prior). For ridge
                      this is ridge shrinkage towards the zero-shot weights, the linear analogue of fine-tuning.
Output: results/raw/gs_v2/POD_RIDGE.json (atomic). Fit keys: <target>/draw<d>/N<N>/<arm>/<method>.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_gs_v2 as T  # noqa: E402
from models_pod_mlp import PODNet, sub_index  # noqa: E402

BUDGETS = [10, 30, 100, 300, 1000]
SCRATCH_EXTRA = [2500]
ALPHAS = [1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e0]
GAMMAS = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
CV_N, CV_FOLDS, CV_SEED = 5000, 5, 20261009
log = T.log


# =============================================================================== regressors
class Ridge:
    def __init__(self, alpha):
        self.alpha = alpha

    def fit(self, X, Y):
        self.mx, self.my = X.mean(0), Y.mean(0)
        Xc = X - self.mx
        A = Xc.T @ Xc + self.alpha * len(X) * np.eye(X.shape[1])
        self.W = np.linalg.solve(A, Xc.T @ (Y - self.my))
        return self

    def predict(self, X):
        return (X - self.mx) @ self.W + self.my


class KRR:
    def __init__(self, alpha, gamma):
        self.alpha, self.gamma = alpha, gamma

    def k(self, A, B):
        d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
        return np.exp(-self.gamma * np.maximum(d2, 0.0))

    def fit(self, X, Y):
        self.X, self.my = X, Y.mean(0)
        K = self.k(X, X)
        K[np.diag_indices_from(K)] += self.alpha * len(X)
        self.A = np.linalg.solve(K, Y - self.my)
        return self

    def predict(self, X):
        out = []
        for i in range(0, len(X), 4096):
            out.append(self.k(X[i:i + 4096], self.X) @ self.A)
        return np.concatenate(out) + self.my


def make(method, hp):
    return Ridge(hp["alpha"]) if method == "ridge" else KRR(hp["alpha"], hp["gamma"])


# =============================================================================== data
class Basis:
    """mean + V (D, r) at 129x129 (normalized units), with the 33x33 node index."""
    def __init__(self, mean, V):
        self.mean, self.V = mean, V
        self.idx = sub_index(33).numpy()

    def coef(self, F):                         # F: (n, D) normalized 129 fields
        return (F - self.mean) @ self.V

    def decode33(self, C):
        return self.mean[self.idx] + C @ self.V[self.idx].T


def rel(pred, true, mask=None):
    if mask is not None:
        pred, true = pred * mask, true * mask
    return np.linalg.norm(pred - true, axis=1) / np.linalg.norm(true, axis=1)


def scalars(S, norm):
    d = norm.d
    return (S.scal.double().numpy() - np.array(d["scal_mean"])) / np.array(d["scal_std"])


def cv_select(method, X, F33, basis, n, folds, seed):
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(len(X), size=min(n, len(X)), replace=False))
    X, F33 = X[rows], F33[rows]
    grid = [dict(alpha=a) for a in ALPHAS] if method == "ridge" else \
        [dict(alpha=a, gamma=g) for a in ALPHAS for g in GAMMAS]
    fold = np.arange(len(X)) % folds
    rng.shuffle(fold)
    res = []
    for hp in grid:
        errs = []
        for k in range(folds):
            tr, va = fold != k, fold == k
            Ccv = basis.coef_cache[rows][tr]
            m = make(method, hp).fit(X[tr], Ccv)
            errs.append(rel(basis.decode33(m.predict(X[va])), F33[va]).mean())
        res.append((float(np.mean(errs)), hp))
    res.sort(key=lambda t: t[0])
    return res[0][1], [dict(hp, cv_rel_l2=e) for e, hp in res]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--methods", nargs="+", default=["ridge", "krr"])
    ap.add_argument("--out", default=os.path.join(T.ROOT, "results", "raw", "gs_v2", "POD_RIDGE.json"))
    args = ap.parse_args(argv)
    t_start = time.time()
    torch.set_num_threads(max(1, min(16, os.cpu_count() or 1)))
    data_dir = os.path.join(T.ROOT, "data", "gs_v2")
    ck = os.path.join(T.ROOT, "checkpoints", "gs_v2", "POD_MLP_seed0")
    pod = torch.load(os.path.join(ck, "pod.pt"), map_location="cpu", weights_only=False)
    norm = T.Norm(json.load(open(os.path.join(T.ROOT, "results", "raw", "gs_v2", "POD_MLP_seed0.json")))["norm"])
    ps = float(norm.d["psi_scale"])
    basis = Basis(pod["mean"].double().numpy(), pod["V"].double().numpy())
    targets = T.TARGETS[:1] if args.smoke else T.TARGETS
    draws = [0] if args.smoke else [0, 1, 2, 3, 4]
    budgets = [10, 100] if args.smoke else BUDGETS
    cv_n = 600 if args.smoke else CV_N

    log(f"POD basis r={basis.V.shape[1]} (from {os.path.relpath(ck, T.ROOT)}/pod.pt); loading the 20k pretraining set ...")
    n_pre = 2000 if args.smoke else 20000
    S = T.read_split(os.path.join(data_dir, "id_train.h5"), 1, n=n_pre, with_phys=False)
    Xp = scalars(S, norm)
    Fp = S.psi.reshape(S.n, -1).double().numpy() / ps
    basis.coef_cache = basis.coef(Fp)
    Fp33 = Fp[:, basis.idx]
    del Fp, S

    D = dict(schema="pod_ridge_gs_v2/1", provisional="protocol = proposed default of issue #1 Q2 (2026-10-09), not yet "
             "confirmed by the owner", started=datetime.now(timezone.utc).isoformat(timespec="seconds"), **T.git_info(),
             basis=dict(file=os.path.relpath(os.path.join(ck, "pod.pt"), T.ROOT), r=int(basis.V.shape[1]),
                        n_fit=pod.get("n_fit")), norm=norm.d, n_pretrain=n_pre, smoke=args.smoke,
             hyperparameters={}, cv={}, zero_shot={}, fits={})
    models0 = {}
    for m in args.methods:
        t0 = time.time()
        hp, table = cv_select(m, Xp, Fp33, basis, cv_n, CV_FOLDS, CV_SEED)
        D["hyperparameters"][m], D["cv"][m] = hp, table
        models0[m] = make(m, hp).fit(Xp, basis.coef_cache)
        log(f"{m}: CV picked {hp} (cv rel L2 {table[0]['cv_rel_l2']:.4%}); fitted on {len(Xp)} in {time.time() - t0:.0f}s")

    for t in targets:
        A = T.read_split(os.path.join(data_dir, f"{t}_adapt.h5"), 1, with_phys=False)
        Te = T.read_split(os.path.join(data_dir, f"{t}_test.h5"), 4, with_phys=False)
        Xa, Fa = scalars(A, norm), A.psi.reshape(A.n, -1).double().numpy() / ps
        Xt = scalars(Te, norm)
        true = Te.psi.reshape(Te.n, -1).double().numpy()          # de-normalized, 33x33
        mask = Te.mask.reshape(Te.n, -1).numpy().astype(np.float64)
        D["zero_shot"][t] = {}
        for m, mod in models0.items():
            pred = basis.decode33(mod.predict(Xt)) * ps
            D["zero_shot"][t][m] = dict(rel_l2_full=T.summ(rel(pred, true)), rel_l2_mask=T.summ(rel(pred, true, mask)))
        log(f"{t}: zero-shot " + ", ".join(f"{m} {D['zero_shot'][t][m]['rel_l2_full']['mean']:.3%}" for m in models0))
        for d in draws:
            for N in budgets + ([] if args.smoke else SCRATCH_EXTRA):
                if N > A.n:
                    continue
                rows = T.subset_rows(A, d, N)
                XN, FN = Xa[rows], Fa[rows]
                aug = PODNet(dict(r=basis.V.shape[1], mean=torch.from_numpy(basis.mean).float(),
                                  V=torch.from_numpy(basis.V).float(), sigma=torch.ones(basis.V.shape[1])))
                info = aug.augment(torch.from_numpy(FN).float())
                Va = aug.V.double().numpy()
                ba = Basis(basis.mean, Va)
                for m, mod in models0.items():
                    hp = D["hyperparameters"][m]
                    arms = {"scratch": (basis, basis.coef(FN), None)}
                    if N in budgets:
                        C0 = np.zeros((N, Va.shape[1]))
                        C0[:, :basis.V.shape[1]] = mod.predict(XN)
                        arms["transfer"] = (ba, ba.coef(FN), None)
                        arms["transfer_prior"] = (ba, ba.coef(FN) - C0, mod)
                    for arm, (b, Y, prior) in arms.items():
                        if N == 1 or (m == "ridge" and N <= 2):
                            continue
                        f = make(m, hp).fit(XN, Y)
                        C = f.predict(Xt)
                        if prior is not None:
                            C0t = np.zeros_like(C)
                            C0t[:, :basis.V.shape[1]] = prior.predict(Xt)
                            C = C + C0t
                        pred = b.decode33(C) * ps
                        D["fits"][f"{t}/draw{d}/N{N}/{arm}/{m}"] = dict(
                            target=t, draw=d, N=N, arm=arm, method=m, rank=int(b.V.shape[1]),
                            n_added=int(info["n_added"]) if arm != "scratch" else 0,
                            rel_l2_full=T.summ(rel(pred, true)), rel_l2_mask=T.summ(rel(pred, true, mask)))
            log(f"{t} draw {d}: done ({len(D['fits'])} fits)")
    D["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    D["wall_s"] = time.time() - t_start
    out = args.out if not args.smoke else args.out.replace(".json", "_smoke.json")
    blob = json.dumps(T.clean(D), indent=1, allow_nan=False).encode()
    T.atomic_write(out, lambda fh: fh.write(blob))
    log(f"DONE -> {os.path.relpath(out, T.ROOT)} ({D['wall_s']:.0f}s)")


if __name__ == "__main__":
    main()
