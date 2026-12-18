#!/usr/bin/env python3
"""
Real training run on the nonlinear-profile GS dataset (row 2 of the reviewer
response), for MLP / FNO / WNO, matching the existing protocol as closely as
the much smaller nonlinear dataset allows.

Run under the `noir` conda env (has torch+CUDA, torch_geometric, pytorch_wavelets):
    python Solovev/train_nonlinear_benchmark.py

Protocol, and where it deliberately departs from the paper's full protocol:
  - Source devices (5): NSTX, ITER, DIII_D_0, DIII_D_1, ITER_reactor
  - Target devices (3): Spheromak, KSTAR, DIII_D_ITER_Like_0
    (same source/target split as jay_mlp_baseline.py's SOURCE_TASKS/TRANSFER_TASKS,
    renamed to this project's device names)
  - Optimizer/schedule/loss: IDENTICAL to jay_mlp_baseline.py / the FNO+WNO
    training notebooks (Adam, lr=1e-3 source / 1e-2 transfer, weight_decay=1e-5 /
    1e-6, StepLR step=10 gamma=0.5, patience=50, LpLoss = relative L2), reused
    directly from jay_mlp_baseline.py rather than reimplemented.
  - Grid: subsample=2 -> 32x32 (matches the r=2 convention used throughout the
    existing notebooks/scripts).
  - Input channels: 11 (this project's independent nonlinear profile
    parameters + geometry + grid), replacing the old scalar-A convention --
    see Solovev/load_nonlinear_gs.py.
  - DEPARTURE 1 -- sample budget: the nonlinear dataset has ~200-276 kept
    samples per device (not 1200 like the old analytic dataset), so
    n_train=150 / n_test=50 here (not 1000/200), and transfer budgets are
    [0, 10, 50] (not [0, 10, 100, 1000] -- 1000 isn't available).
  - DEPARTURE 2 -- transfer strategy: only "Individual" (frozen best-zero-shot
    source backbone + new head), not the full Individual/Multi-Head/
    Single-Head-Base/Single-Head-Full comparison jay_mlp_baseline.py runs.
    That fuller comparison is row 5's concern (adaptation-strategy ablation),
    a separate, larger experiment -- not run here.
  - DEPARTURE 3 -- single seed, one run per (architecture, budget). No
    repeated-seed dispersion yet (row 10's "seeds with dispersion" requirement
    is a separate follow-up once this pilot's numbers are judged worth scaling).

This script produces real numbers for the "the extended dataset can actually
be trained and transferred with genuine neural operators, not just cast as a
grid-shape exercise" claim -- it is NOT a substitute for the full benchmark
protocol the paper otherwise uses, and should be described to the editor as a
pilot-scale demonstration, not a final camera-ready result.
"""

import copy
import csv
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from load_nonlinear_gs import load_nonlinear_geometry, N_INPUT_CHANNELS  # noqa: E402
from jay_mlp_baseline import (  # noqa: E402
    MLPBackbone, MLPHead, MLPModel, FrozenBackboneModel, LpLoss,
    make_loaders, train_loop, evaluate, count_params,
)
from models_fno import BaseFNO2d, SingleDownstreamTask as FNOFull, DownstreamTaskFrozenBaseNewHead as FNOFrozen  # noqa: E402
from models import BaseWNO2d, SingleDownstreamTask as WNOFull, DownstreamTaskFrozenBaseNewHead as WNOFrozen  # noqa: E402

SOURCE_DEVICES = ["NSTX", "ITER", "DIII_D_0", "DIII_D_1", "ITER_reactor"]
TARGET_DEVICES = ["Spheromak", "KSTAR", "DIII_D_ITER_Like_0"]
DATA_DIR = os.path.dirname(__file__)

N_TRAIN, N_TEST = 150, 50
SUBSAMPLE = 2
BATCH_SIZE = 32
BUDGETS = [0, 10, 50]
DATA_SEED = 100
TORCH_SEED = 50

TRAIN_LR, TRAIN_WD, TRAIN_STEP, TRAIN_GAMMA, TRAIN_PATIENCE, TRAIN_EPOCHS = 1e-3, 1e-5, 10, 0.5, 50, 150
XFER_LR, XFER_WD, XFER_STEP, XFER_GAMMA, XFER_PATIENCE, XFER_EPOCHS = 1e-2, 1e-6, 10, 0.5, 50, 100

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
loss_fn = LpLoss()


def build_mlp():
    backbone = MLPBackbone(in_ch=N_INPUT_CHANNELS, width=512, depth=6)
    head = MLPHead(width=512)
    return MLPModel(backbone, head).to(device), backbone, "MLP"


def build_fno():
    base = BaseFNO2d(width=128, layers=4, in_channel=N_INPUT_CHANNELS, out_channel=1, modes1=4, modes2=4)
    model = FNOFull(base_model=base, width=128).to(device)
    return model, base, "FNO"


def build_wno(s):
    base = BaseWNO2d(width=128, level=4, layers=4, size=[s, s], wavelet=["near_sym_b", "qshift_b"],
                      in_channel=N_INPUT_CHANNELS, out_channel=1, grid_range=[1, 1], omega=8)
    model = WNOFull(base_model=base, width=128).to(device)
    return model, base, "WNO"


def frozen_transfer_model(arch, backbone):
    backbone = copy.deepcopy(backbone).to(device)
    if arch == "MLP":
        return FrozenBackboneModel(backbone, MLPHead(width=512)).to(device)
    if arch == "FNO":
        return FNOFrozen(base_model=backbone, width=128).to(device)
    if arch == "WNO":
        return WNOFrozen(base_model=backbone, width=128).to(device)
    raise ValueError(arch)


def main():
    torch.manual_seed(TORCH_SEED)
    np.random.seed(TORCH_SEED)
    print(f"device: {device}")

    print("\n[1/3] Loading data...")
    all_data = {}
    for dev in SOURCE_DEVICES + TARGET_DEVICES:
        tr_in, tr_out, te_in, te_out = load_nonlinear_geometry(
            dev, DATA_DIR, n_train=N_TRAIN, n_test=N_TEST, subsample=SUBSAMPLE, seed=DATA_SEED)
        all_data[dev] = (tr_in, tr_out, te_in, te_out)
        print(f"  {dev}: train={tuple(tr_in.shape)} test={tuple(te_in.shape)}")
    s = all_data[SOURCE_DEVICES[0]][0].shape[1]

    ARCHS = {
        "MLP": lambda: build_mlp(),
        "FNO": lambda: build_fno(),
        "WNO": lambda: build_wno(s),
    }

    rows = []  # results accumulator -> CSV

    for arch_name, builder in ARCHS.items():
        print(f"\n{'='*70}\n{arch_name}\n{'='*70}")

        # --- [2/3] Individual source training ---
        print(f"[2/3] {arch_name}: individual source training")
        src_backbones = {}
        for dev in SOURCE_DEVICES:
            tr_in, tr_out, te_in, te_out = all_data[dev]
            train_loader, test_loader = make_loaders(tr_in, tr_out, te_in, te_out, BATCH_SIZE)
            model, backbone, _ = builder()
            if dev == SOURCE_DEVICES[0]:
                n_total, n_trainable = count_params(model)
                print(f"  {arch_name} params: {n_total} total ({n_trainable} trainable)")
            best_loss, best_state = train_loop(
                model, train_loader, test_loader, device, loss_fn,
                TRAIN_LR, TRAIN_WD, TRAIN_STEP, TRAIN_GAMMA, TRAIN_EPOCHS, TRAIN_PATIENCE,
                desc=f"{arch_name}/{dev}")
            model.load_state_dict(best_state)
            print(f"  {dev}: source rel-L2 = {100*best_loss:.3f}%")
            rows.append(dict(arch=arch_name, section="source", device=dev, strategy="Individual",
                              budget="full", rel_l2_pct=100 * best_loss))
            src_backbones[dev] = copy.deepcopy(model.backbone if arch_name == "MLP" else model.base_model).cpu()

        # --- [3/3] Transfer to target devices ---
        print(f"\n[3/3] {arch_name}: transfer to target devices")
        for target in TARGET_DEVICES:
            tr_in, tr_out, te_in, te_out = all_data[target]
            _, test_loader = make_loaders(tr_in, tr_out, te_in, te_out, BATCH_SIZE)

            # pick the source backbone with the best zero-shot loss on this target
            best_src, best_zs_loss = None, float("inf")
            for dev in SOURCE_DEVICES:
                m = frozen_transfer_model(arch_name, src_backbones[dev])
                l = evaluate(m, test_loader, device, loss_fn, desc=f"{arch_name}/{target}/zs-probe-{dev}")
                if l < best_zs_loss:
                    best_zs_loss, best_src = l, dev
            print(f"  target={target}: best zero-shot source = {best_src} ({100*best_zs_loss:.3f}%)")

            for budget in BUDGETS:
                model = frozen_transfer_model(arch_name, src_backbones[best_src])
                if budget == 0:
                    loss = evaluate(model, test_loader, device, loss_fn, desc=f"{arch_name}/{target}/N=0")
                else:
                    train_loader, _ = make_loaders(tr_in, tr_out, te_in, te_out, BATCH_SIZE, n_finetune=budget)
                    loss, best_state = train_loop(
                        model, train_loader, test_loader, device, loss_fn,
                        XFER_LR, XFER_WD, XFER_STEP, XFER_GAMMA, XFER_EPOCHS, XFER_PATIENCE,
                        desc=f"{arch_name}/{target}/N={budget}")
                print(f"    N={budget:>3d}: rel-L2 = {100*loss:.3f}%  (source={best_src})")
                rows.append(dict(arch=arch_name, section="transfer", device=target, strategy="Individual",
                                  budget=budget, rel_l2_pct=100 * loss, source=best_src))

    os.makedirs("results/tables", exist_ok=True)
    out_path = "results/tables/nonlinear_gs_benchmark.csv"
    with open(out_path, "w", newline="") as f:
        fieldnames = ["arch", "section", "device", "strategy", "budget", "rel_l2_pct", "source"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            r.setdefault("source", "")
            w.writerow(r)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
