#!/usr/bin/env python3
"""
Phase 3 of docs/notes/2026-09-12-campaign-plan.md -- geometric consistency
(row 8; R2.4). Every Miller boundary in this dataset is up-down symmetric, and
the grids are exactly mirror-symmetric (odd size, Z=0 row), so
    asymmetry = ||psi_hat(R,Z) - psi_hat(R,-Z)|| / ||psi_hat||
is well defined for every prediction. campaign_core.py already records it for
every model/strategy/budget; this script runs the three remedies the appeal
letter promised to test, on the Individual source models:

    baseline        the campaign_core checkpoint, no retraining
    augmented       retrained with every training sample also presented Z-flipped
                    (input grid flipped along Z -> the Z channel reads -Z; target flipped)
    masked          retrained with the output multiplied by the interior mask inside the
                    model, so the loss sees a field that is exactly 0 outside the plasma
                    (boundary enforcement)
and, for each of the three, two inference-time post-processings:
    +symmetrized    0.5 * (psi_hat(R,Z) + psi_hat(R,-Z))
    +masked         psi_hat * mask
Each is evaluated on the device's test set (rel-L2, asymmetry, BC error, GS
residual) and zero-shot on the three target devices with the model's own head.

    python Solovev/campaign_symmetry.py --arch FNO --seed 50

Output: results/raw/symmetry/<arch>_seed<seed>.json
"""

import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)

from campaign_core import (build_net, fit, loaders, EvalSet, TRAIN, SOURCE_DEVICES, TARGET_DEVICES, BATCH, Net, ARCHS)  # noqa: E402
from load_nonlinear_gs import load_nonlinear_geometry  # noqa: E402
from physics_metrics import batch_metrics, subsampled_mask  # noqa: E402


class MaskedNet(nn.Module):
    def __init__(self, net, mask):
        super().__init__()
        self.net = net
        self.register_buffer("mask", torch.from_numpy(mask.astype(np.float32))[None, :, :, None])

    def forward(self, x):
        return self.net(x) * self.mask


def flip_z(t):  # (n, sR, sZ, C): Z is axis 2
    return torch.flip(t, dims=[2])


@torch.no_grad()
def predict(net, loader, device, post=None, mask=None):
    net.eval()
    outs = []
    for xb, _ in loader:
        p = net(xb.to(device)).cpu()
        if post == "symmetrized":
            p = 0.5 * (p + flip_z(p))
        elif post == "masked":
            p = p * torch.from_numpy(mask.astype(np.float32))[None, :, :, None]
        outs.append(p)
    return torch.cat(outs)[..., 0].numpy().astype(np.float64)


def evaluate(net, ev, device, post=None):
    pred = predict(net, ev.loader, device, post, ev.mask)
    m = batch_metrics(pred, ev.true, ev.R, ev.Z, ev.mask, ev.params, ev.epsilon)
    return {k: dict(mean=float(v.mean()), std=float(v.std())) for k, v in m.items()
            if k in ("rel_l2", "asymmetry", "bc_error", "gs_residual_bulk", "B_R_rel_l2")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="FNO", choices=ARCHS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs_scale", type=float, default=1.0)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hp = dict(TRAIN, epochs=max(1, int(TRAIN["epochs"] * args.epochs_scale)))
    ckpt_dir = os.path.join(ROOT, "checkpoints", args.arch, f"seed{args.seed}")
    out_dir = os.path.join(ROOT, "results", "raw", "symmetry"); os.makedirs(out_dir, exist_ok=True)

    evals = {dev: EvalSet(dev, 4, "test") for dev in SOURCE_DEVICES + TARGET_DEVICES}
    s = evals[SOURCE_DEVICES[0]].true.shape[1]
    log = dict(arch=args.arch, seed=args.seed, grid=s, floors={dev: evals[dev].floor for dev in evals}, devices={})

    for dev in SOURCE_DEVICES:
        tr_in, tr_out, te_in, te_out = load_nonlinear_geometry(dev, n_train=1000, subsample=4)
        mask = evals[dev].mask
        variants = {}

        base = build_net(args.arch, s).to(device)
        base.load_state_dict(torch.load(os.path.join(ckpt_dir, f"indiv_{dev}.pt"), map_location=device))
        variants["baseline"] = (base, None)

        aug_in, aug_out = torch.cat([tr_in, flip_z(tr_in)]), torch.cat([tr_out, flip_z(tr_out)])
        aug = build_net(args.arch, s).to(device)
        tr, te = loaders(aug_in, aug_out, te_in, te_out)
        best, ep, wall = fit(aug, tr, te, device, hp, f"{dev}/augmented")
        variants["augmented"] = (aug, dict(rel_l2=best, epochs=ep, wall_s=wall))

        msk = MaskedNet(build_net(args.arch, s), mask).to(device)
        tr, te = loaders(tr_in, tr_out, te_in, te_out)
        best, ep, wall = fit(msk, tr, te, device, hp, f"{dev}/masked")
        variants["masked"] = (msk, dict(rel_l2=best, epochs=ep, wall_s=wall))

        rec = {}
        for name, (net, train_info) in variants.items():
            rec[name] = dict(train=train_info,
                             raw=evaluate(net, evals[dev], device),
                             symmetrized=evaluate(net, evals[dev], device, "symmetrized"),
                             masked=evaluate(net, evals[dev], device, "masked"),
                             zero_shot={t: evaluate(net, evals[t], device) for t in TARGET_DEVICES})
            r = rec[name]["raw"]
            print(f"  {dev:16s} {name:10s} rel_l2={100*r['rel_l2']['mean']:6.2f}%  asym={r['asymmetry']['mean']:.2e}  "
                  f"bc={r['bc_error']['mean']:.2e}  | symmetrized rel_l2={100*rec[name]['symmetrized']['rel_l2']['mean']:6.2f}% "
                  f"asym={rec[name]['symmetrized']['asymmetry']['mean']:.1e}", flush=True)
        log["devices"][dev] = rec
        with open(os.path.join(out_dir, f"{args.arch}_seed{args.seed}.json"), "w") as f:
            json.dump(log, f, indent=1)
    print(f"[{args.arch} seed {args.seed}] symmetry done", flush=True)


if __name__ == "__main__":
    main()
