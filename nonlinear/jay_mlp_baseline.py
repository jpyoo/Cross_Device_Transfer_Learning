#!/usr/bin/env python3
"""
MLP Baseline for Solov'ev Grad-Shafranov Equilibrium Benchmark.

Mirrors the exact experiment structure of the neural operator benchmark:
  - 5 source geometries: individual, multi-head, single-head training
  - 3 target geometries: transfer with N_target in {0, 10, 100, 1000}
  - Same data loading, featurization, LpLoss metric, and hyperparameters

Model design (comparable parameter count to operator projection heads):
  - Backbone:  4-layer MLP on concatenated (A, eps, kap, dlt, R, Z) per point
  - Head:      1 linear layer, width 128 -> 1
  - Transfer:  freeze backbone, fine-tune head only (same as operators)

Input:  (B, s, s, 6)  channels = [A, epsilon, kappa, delta, R, Z]
Output: (B, s, s, 1)  predicted flux psi

Usage
-----
Drop this file next to your .mat data (or pass --data_dir). Requires only:
  torch, numpy, scipy, scikit-learn, tqdm

python mlp_baseline.py --data_dir /path/to/Solovev
python mlp_baseline.py --data_dir /path/to/Solovev --save_dir ./mlp_checkpoints
"""

import argparse
import copy
import csv
import os
import sys
import resource

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Geometry table  (epsilon, kappa, delta, .mat filename)
# Edit 'mat' keys if your local filenames differ from the defaults below.
# ---------------------------------------------------------------------------
GEOMETRIES = {
    # Source tasks
    "NSTX":         dict(eps=0.78, kap=2.00, dlt=0.35,
                         mat="solovev_data_NSTX.mat"),
    "ITER":         dict(eps=0.32, kap=1.70, dlt=0.33,
                         mat="solovev_data_ITER.mat"),
    "D3D0":         dict(eps=0.37, kap=1.55, dlt=0.43,
                         mat="solovev_data_DIII_D_0a0.3701607453924407_k1.55051_d0.427296_R1.0_s64.mat"),
    "D3D1":         dict(eps=0.37, kap=1.60, dlt=0.36,
                         mat="solovev_data_DIII_D_1a0.370283489656626_k1.59757_d0.360779_R1.0_s64.mat"),
    "ITER_REACTOR": dict(eps=0.43, kap=1.98, dlt=0.22,
                         mat="solovev_data_ITER_reactora0.428524156187955_k1.98_d0.216_R1.0_s64.mat"),
    # Target tasks
    "SPHER":        dict(eps=0.95, kap=1.00, dlt=0.20,
                         mat="solovev_data_Spheromak.mat"),
    "KSTAR":        dict(eps=0.25, kap=1.81, dlt=0.76,
                         mat="solovev_data_KSTARa0.250642829184523_k1.81202744_d0.76286881_R1.0_s64.mat"),
    "D3ITER":       dict(eps=0.35, kap=1.17, dlt=0.08,
                         mat="solovev_data_DIII_D_ITER_Like_0a0.3523952802359882_k1.1679_d0.08_R1.0_s64.mat"),
}

SOURCE_TASKS  = ["NSTX", "ITER", "D3D0", "D3D1", "ITER_REACTOR"]
TRANSFER_TASKS = ["SPHER", "KSTAR", "D3ITER"]


# ---------------------------------------------------------------------------
# Loss: relative L2 (identical to LpLoss.rel in utilities.py)
# ---------------------------------------------------------------------------
class LpLoss:
    def __call__(self, pred, target):
        n = pred.size(0)
        diff  = torch.norm(pred.reshape(n, -1) - target.reshape(n, -1), 2, 1)
        ynorm = torch.norm(target.reshape(n, -1), 2, 1)
        return torch.mean(diff / ynorm)


# ---------------------------------------------------------------------------
# Model: backbone + head with the same decomposition used for all operators.
#
# Backbone: 6 linear layers (width 512), GeLU activations, maps per-point
#           6-dim feature -> 512-dim representation. No cross-point coupling.
# Head:     single linear 512 -> 1.
# ---------------------------------------------------------------------------
class MLPBackbone(nn.Module):
    """Pointwise backbone: maps (B, s, s, 6) -> (B, s, s, 128)."""
    def __init__(self, in_ch=6, width=512, depth=6):
        super().__init__()
        layers = [nn.Linear(in_ch, width), nn.GELU()]
        for _ in range(depth - 2):
            layers += [nn.Linear(width, width), nn.GELU()]
        layers += [nn.Linear(width, width)]   # final layer, no activation
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.float())


class MLPHead(nn.Module):
    """Projection head: maps (B, s, s, 512) -> (B, s, s, 1)."""
    def __init__(self, width=512):
        super().__init__()
        self.fc = nn.Linear(width, 1)

    def forward(self, x):
        return self.fc(x)


class MLPModel(nn.Module):
    """Full model = backbone + head. Forward: (B,s,s,6) -> (B,s,s,1)."""
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, x):
        return self.head(self.backbone(x.float()))


class FrozenBackboneModel(nn.Module):
    """Transfer model: backbone frozen, only head is trained."""
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.head = head

    def forward(self, x):
        return self.head(self.backbone(x.float()))


def count_params(model):
    total   = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ---------------------------------------------------------------------------
# Data loading: identical to the operator notebooks.
# .mat file contains:
#   coeff : (N, grid_size)          particular solution psi_p along R
#   sol   : (N, grid_size, grid_size)  homogeneous solution psi_H
# Full flux: psi = psi_H(R,Z) + psi_p(R) broadcast over Z
# Input tensor: [A, eps, kap, dlt, R, Z]  shape (N, s, s, 6)
# ---------------------------------------------------------------------------
def load_geometry(name, data_dir, n_train, n_test, subsample, grid_size, seed):
    g = GEOMETRIES[name]
    path = os.path.join(data_dir, g["mat"])
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset for {name} not found at:\n  {path}\n"
            f"Check --data_dir or edit the 'mat' key in GEOMETRIES.")

    r = subsample
    s = grid_size // r
    raw = loadmat(path)
    coeff = raw["coeff"][:, ::r]          # (N, s)
    sol   = raw["sol"][:, ::r, ::r]       # (N, s, s)

    # Build (R, Z) grid for this geometry
    r_min, r_max = 1.0 - g["eps"], 1.0 + g["eps"]
    z_max = g["kap"] * g["eps"]
    r_arr = np.linspace(r_min, r_max, s).astype(np.float32)
    z_arr = np.linspace(-z_max, z_max, s).astype(np.float32)
    grid_np = np.vstack(
        [xx.ravel() for xx in np.meshgrid(r_arr, z_arr)]
    ).T.reshape(s, s, 2)  # (s, s, 2)

    # Split
    c_tr, c_te, s_tr, s_te = train_test_split(
        coeff, sol, test_size=n_test, random_state=seed, shuffle=True)
    c_tr, s_tr = c_tr[:n_train], s_tr[:n_train]

    # Recover A from the stored particular-solution row (same as notebooks)
    denom = 0.5 * np.log(r_arr) * (r_arr**2) - 0.125 * r_arr**4

    def recover_A(rows):
        out = np.zeros(rows.shape[0], dtype=np.float32)
        for i, p in enumerate(rows):
            out[i] = np.mean((p - 0.125 * r_arr**4) / denom)
        return out

    def assemble(a_vals, coeff_rows, sol_grid, n):
        a_ch    = torch.tensor(a_vals).view(n,1,1,1).repeat(1,s,s,1)
        geom_ch = (torch.tensor([g["eps"],g["kap"],g["dlt"]], dtype=torch.float32)
                   .view(1,1,1,3).repeat(n,s,s,1))
        grid_ch = torch.tensor(grid_np).unsqueeze(0).repeat(n,1,1,1)
        inp = torch.cat([a_ch, geom_ch, grid_ch], dim=-1).float()  # (n,s,s,6)
        psi_p = torch.tensor(coeff_rows).view(n,1,s,1).repeat(1,s,1,1)
        out   = (torch.tensor(sol_grid).view(n,s,s,1) + psi_p).float()
        return inp, out

    tr_in, tr_out = assemble(recover_A(c_tr), c_tr, s_tr, n_train)
    te_in, te_out = assemble(recover_A(c_te), c_te, s_te, n_test)
    return tr_in, tr_out, te_in, te_out


def make_loaders(tr_in, tr_out, te_in, te_out, batch_size, n_finetune=None):
    """Return (train_loader, test_loader). n_finetune=None uses all training data."""
    if n_finetune is not None:
        tr_in  = tr_in[:n_finetune]
        tr_out = tr_out[:n_finetune]
    train_ds = torch.utils.data.TensorDataset(tr_in, tr_out)
    test_ds  = torch.utils.data.TensorDataset(te_in, te_out)
    # For zero-shot n_finetune=0 the train loader is empty; skip with guard
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=min(batch_size, max(1, len(train_ds))), shuffle=True)
    test_loader  = torch.utils.data.DataLoader(test_ds, batch_size=batch_size)
    return train_loader, test_loader


# ---------------------------------------------------------------------------
# Training loop (reused for both source full-training and transfer fine-tuning)
# ---------------------------------------------------------------------------
def train_loop(model, train_loader, test_loader, device, loss_fn,
               lr, weight_decay, decay_steps, decay_rate, epochs, patience,
               desc=""):
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=decay_steps, gamma=decay_rate)

    best_loss  = float("inf")
    best_state = None
    pat_steps  = 0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in tqdm(range(epochs), desc=desc, leave=False):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb.to(device)), yb.to(device))
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        total = 0.0
        with torch.no_grad():
            for xb, yb in test_loader:
                total += loss_fn(model(xb.to(device)), yb.to(device)).item()
        test_loss = total / len(test_loader)

        if test_loss < best_loss:
            best_loss  = test_loss
            best_state = copy.deepcopy(model.state_dict())
            pat_steps  = 0
        else:
            pat_steps += 1
        if pat_steps > patience:
            break

    if torch.cuda.is_available():
        peak_gpu = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        tqdm.write(f"[{desc}] Peak Training VRAM: {peak_gpu:.2f} MB")

    return best_loss, best_state


def evaluate(model, test_loader, device, loss_fn, desc="Inference"):
    model.eval()
    total = 0.0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for xb, yb in test_loader:
            total += loss_fn(model(xb.to(device)), yb.to(device)).item()
    if torch.cuda.is_available():
        peak_gpu = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        print(f"[{desc}] Peak Inference VRAM: {peak_gpu:.2f} MB")
    return total / len(test_loader)


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="MLP baseline matching the neural operator benchmark protocol")
    ap.add_argument("--data_dir", required=True,
                    help="Directory containing the .mat dataset files")
    ap.add_argument("--save_dir", default="mlp_checkpoints",
                    help="Directory to save best model states (.pt files)")
    ap.add_argument("--out",      default="results_mlp_baseline.csv",
                    help="Output CSV for all results")
    # Data
    ap.add_argument("--n_train",    type=int,   default=1000)
    ap.add_argument("--n_test",     type=int,   default=200)
    ap.add_argument("--subsample",  type=int,   default=2,
                    help="Stride to subsample 64x64 -> 32x32 (paper default 2)")
    ap.add_argument("--grid_size",  type=int,   default=64)
    ap.add_argument("--data_seed",  type=int,   default=100,
                    help="Fixed random state for train/test split (100 in paper)")
    # Model
    ap.add_argument("--width",  type=int, default=512)
    ap.add_argument("--depth",  type=int, default=6,
                    help="Total MLP layers (backbone depth before final head)")
    # Full-training hyperparameters (match paper Table S12)
    ap.add_argument("--train_epochs",       type=int,   default=150)
    ap.add_argument("--train_lr",           type=float, default=1e-3)
    ap.add_argument("--train_weight_decay", type=float, default=1e-5)
    ap.add_argument("--train_decay_steps",  type=int,   default=10)
    ap.add_argument("--train_decay_rate",   type=float, default=0.5)
    ap.add_argument("--train_patience",     type=int,   default=50)
    ap.add_argument("--batch_size",         type=int,   default=32)
    # Transfer hyperparameters (match paper Table S12)
    ap.add_argument("--transfer_epochs",       type=int,   default=100)
    ap.add_argument("--transfer_lr",           type=float, default=1e-2)
    ap.add_argument("--transfer_weight_decay", type=float, default=1e-6)
    ap.add_argument("--transfer_decay_steps",  type=int,   default=10)
    ap.add_argument("--transfer_decay_rate",   type=float, default=0.5)
    ap.add_argument("--transfer_patience",     type=int,   default=50)
    # Transfer fine-tuning budgets (0 = zero-shot)
    ap.add_argument("--finetune_budgets", type=int, nargs="+",
                    default=[0, 10, 100, 1000])
    ap.add_argument("--seed", type=int, default=50,
                    help="Torch manual seed (50 matches the operator notebooks)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    os.makedirs(args.save_dir, exist_ok=True)
    loss_fn = LpLoss()

    # -----------------------------------------------------------------------
    # Step 1: Load all geometry data
    # -----------------------------------------------------------------------
    print("\n[1/3] Loading datasets...")
    all_data = {}
    for name in SOURCE_TASKS + TRANSFER_TASKS:
        tr_in, tr_out, te_in, te_out = load_geometry(
            name, args.data_dir, args.n_train, args.n_test,
            args.subsample, args.grid_size, args.data_seed)
        all_data[name] = (tr_in, tr_out, te_in, te_out)
        print(f"  {name}: train={tr_in.shape}  test={te_in.shape}")

    s = all_data[SOURCE_TASKS[0]][0].shape[1]  # grid side length (32)

    # -----------------------------------------------------------------------
    # Step 2: Source-task full training  (Individual / Multi-Head / Single-Head)
    # Produces:
    #   indiv_backbones[i], indiv_heads[i]     -- per-task trained models
    #   shared_backbone_mh, shared_heads_mh    -- multi-head shared backbone
    #   shared_backbone_sh, shared_head_sh     -- single-head shared backbone
    # -----------------------------------------------------------------------
    print("\n[2/3] Source-task full training...")

    # --- Individual training: one separate model per source task ---
    print("\n  >> Individual training")
    source_results_indiv = {}
    indiv_backbones = []
    indiv_heads     = []

    for task in SOURCE_TASKS:
        tr_in, tr_out, te_in, te_out = all_data[task]
        train_loader, test_loader = make_loaders(
            tr_in, tr_out, te_in, te_out, args.batch_size)

        backbone = MLPBackbone(in_ch=6, width=args.width, depth=args.depth).to(device)
        head     = MLPHead(width=args.width).to(device)
        model    = MLPModel(backbone, head).to(device)

        n_total, n_train_p = count_params(model)
        if task == SOURCE_TASKS[0]:
            print(f"     Model params: {n_total} total  ({n_train_p} trainable)")

        best_loss, best_state = train_loop(
            model, train_loader, test_loader, device, loss_fn,
            args.train_lr, args.train_weight_decay,
            args.train_decay_steps, args.train_decay_rate,
            args.train_epochs, args.train_patience,
            desc=f"Individual {task}")

        model.load_state_dict(best_state)
        torch.save(best_state, os.path.join(args.save_dir, f"indiv_{task}.pt"))

        pct = 100.0 * best_loss
        source_results_indiv[task] = pct
        print(f"     {task}: {pct:.3f}%")

        indiv_backbones.append(copy.deepcopy(model.backbone).cpu())
        indiv_heads.append(copy.deepcopy(model.head).cpu())

    # --- Multi-head training: shared backbone, one head per source task ---
    print("\n  >> Multi-head training (shared backbone)")
    shared_backbone_mh = MLPBackbone(
        in_ch=6, width=args.width, depth=args.depth).to(device)
    shared_heads_mh = nn.ModuleList(
        [MLPHead(args.width) for _ in SOURCE_TASKS]).to(device)

    # Combined parameter list
    mh_params = (list(shared_backbone_mh.parameters()) +
                 list(shared_heads_mh.parameters()))
    opt_mh = torch.optim.Adam(
        mh_params, lr=args.train_lr, weight_decay=args.train_weight_decay)
    sch_mh = torch.optim.lr_scheduler.StepLR(
        opt_mh, step_size=args.train_decay_steps, gamma=args.train_decay_rate)

    # Build loaders for all source tasks
    src_loaders_train = []
    src_loaders_test  = []
    for task in SOURCE_TASKS:
        tr_in, tr_out, te_in, te_out = all_data[task]
        trl, tel = make_loaders(tr_in, tr_out, te_in, te_out, args.batch_size)
        src_loaders_train.append(trl)
        src_loaders_test.append(tel)

    # Zip training: iterate all source tasks together per batch
    from itertools import zip_longest
    best_mh_losses = [float("inf")] * len(SOURCE_TASKS)
    best_mh_state  = None
    pat_mh = 0

    for epoch in tqdm(range(args.train_epochs), desc="Multi-head", leave=False):
        shared_backbone_mh.train()
        shared_heads_mh.train()
        for batches in zip_longest(*src_loaders_train):
            opt_mh.zero_grad()
            total_loss = 0.0
            for i, batch in enumerate(batches):
                if batch is None:
                    continue
                xb, yb = batch
                feat = shared_backbone_mh(xb.to(device))
                pred = shared_heads_mh[i](feat)
                total_loss += loss_fn(pred, yb.to(device))
            total_loss.backward()
            opt_mh.step()
        sch_mh.step()

        shared_backbone_mh.eval()
        shared_heads_mh.eval()
        test_losses = []
        with torch.no_grad():
            for i, tel in enumerate(src_loaders_test):
                t = 0.0
                for xb, yb in tel:
                    feat = shared_backbone_mh(xb.to(device))
                    pred = shared_heads_mh[i](feat)
                    t += loss_fn(pred, yb.to(device)).item()
                test_losses.append(t / len(tel))

        mean_loss = sum(test_losses) / len(test_losses)
        if mean_loss < sum(best_mh_losses) / len(best_mh_losses):
            best_mh_losses = test_losses[:]
            best_mh_state = {
                "backbone": copy.deepcopy(shared_backbone_mh.state_dict()),
                "heads":    copy.deepcopy(shared_heads_mh.state_dict()),
            }
            pat_mh = 0
        else:
            pat_mh += 1
        if pat_mh > args.train_patience:
            break

    torch.save(best_mh_state, os.path.join(args.save_dir, "shared_multi_head.pt"))
    source_results_mh = {}
    for i, task in enumerate(SOURCE_TASKS):
        pct = 100.0 * best_mh_losses[i]
        source_results_mh[task] = pct
        print(f"     {task}: {pct:.3f}%")

    # --- Single-head training: shared backbone, one head for all source tasks ---
    print("\n  >> Single-head training (shared backbone + shared head)")
    shared_backbone_sh = MLPBackbone(
        in_ch=6, width=args.width, depth=args.depth).to(device)
    shared_head_sh = MLPHead(args.width).to(device)

    sh_params = (list(shared_backbone_sh.parameters()) +
                 list(shared_head_sh.parameters()))
    opt_sh = torch.optim.Adam(
        sh_params, lr=args.train_lr, weight_decay=args.train_weight_decay)
    sch_sh = torch.optim.lr_scheduler.StepLR(
        opt_sh, step_size=args.train_decay_steps, gamma=args.train_decay_rate)

    best_sh_losses = [float("inf")] * len(SOURCE_TASKS)
    best_sh_state  = None
    pat_sh = 0

    for epoch in tqdm(range(args.train_epochs), desc="Single-head", leave=False):
        shared_backbone_sh.train()
        shared_head_sh.train()
        for batches in zip_longest(*src_loaders_train):
            opt_sh.zero_grad()
            total_loss = 0.0
            for batch in batches:
                if batch is None:
                    continue
                xb, yb = batch
                pred = shared_head_sh(shared_backbone_sh(xb.to(device)))
                total_loss += loss_fn(pred, yb.to(device))
            total_loss.backward()
            opt_sh.step()
        sch_sh.step()

        shared_backbone_sh.eval()
        shared_head_sh.eval()
        test_losses = []
        with torch.no_grad():
            for tel in src_loaders_test:
                t = 0.0
                for xb, yb in tel:
                    pred = shared_head_sh(shared_backbone_sh(xb.to(device)))
                    t += loss_fn(pred, yb.to(device)).item()
                test_losses.append(t / len(tel))

        mean_loss = sum(test_losses) / len(test_losses)
        if mean_loss < sum(best_sh_losses) / len(best_sh_losses):
            best_sh_losses = test_losses[:]
            best_sh_state = {
                "backbone": copy.deepcopy(shared_backbone_sh.state_dict()),
                "head":     copy.deepcopy(shared_head_sh.state_dict()),
            }
            pat_sh = 0
        else:
            pat_sh += 1
        if pat_sh > args.train_patience:
            break

    torch.save(best_sh_state, os.path.join(args.save_dir, "shared_single_head.pt"))
    source_results_sh = {}
    for i, task in enumerate(SOURCE_TASKS):
        pct = 100.0 * best_sh_losses[i]
        source_results_sh[task] = pct
        print(f"     {task}: {pct:.3f}%")

    # Reload best states into the shared models (needed for transfer below)
    shared_backbone_mh.load_state_dict(best_mh_state["backbone"])
    shared_heads_mh.load_state_dict(best_mh_state["heads"])
    shared_backbone_sh.load_state_dict(best_sh_state["backbone"])
    shared_head_sh.load_state_dict(best_sh_state["head"])

    # -----------------------------------------------------------------------
    # Step 3: Transfer learning
    # Four transfer strategies, matching the operator benchmark (Cell 45):
    #   (a) Individual: best per-source-task backbone + NEW head
    #   (b) Multi-head: shared MH backbone + NEW head
    #   (c) Single-head base: shared SH backbone + NEW head
    #   (d) Single-head full: shared SH backbone + OLD shared head
    # Each strategy is evaluated at N_target in {0, 10, 100, 1000}.
    # -----------------------------------------------------------------------
    print("\n[3/3] Transfer learning...")

    # Strategy names used in results (match paper Table 2 columns)
    STRATEGIES = ["Individual", "Multi-Head", "Single-Head Base", "Single-Head Full"]
    # Fine-tuning budgets (0 = zero-shot)
    BUDGETS = args.finetune_budgets

    # transfer_results[target][strategy][budget] = rel_L2 pct
    transfer_results = {t: {s: {} for s in STRATEGIES} for t in TRANSFER_TASKS}

    for target in TRANSFER_TASKS:
        tr_in, tr_out, te_in, te_out = all_data[target]
        _, test_loader = make_loaders(
            tr_in, tr_out, te_in, te_out, args.batch_size)
        print(f"\n  Target: {target}")

        for budget in BUDGETS:
            print(f"    Budget N={budget}")

            # Build transfer models for this (target, budget) pair.
            # For each strategy: frozen backbone + (new or recycled) head.
            transfer_models = {}

            # (a) Individual: best-performing individual source backbone + new head
            #     Take the individual source with best zero-shot as the backbone.
            #     For comparability, we average over all 5 sources (same as paper
            #     "best from multi-task" column uses the multi-task backbone).
            #     Here we pick the BEST individual source (lowest zero-shot loss)
            #     as the single-source representative, matching Table 2 left side.
            best_src_loss = float("inf")
            best_src_idx  = 0
            if budget == 0:
                # Evaluate zero-shot for each individual source
                for i, src in enumerate(SOURCE_TASKS):
                    bb = copy.deepcopy(indiv_backbones[i]).to(device)
                    hd = MLPHead(args.width).to(device)
                    m  = FrozenBackboneModel(bb, hd).to(device)
                    l  = evaluate(m, test_loader, device, loss_fn)
                    if l < best_src_loss:
                        best_src_loss = l
                        best_src_idx  = i
            # For all budgets use the best-zero-shot individual source
            bb_indiv = copy.deepcopy(indiv_backbones[best_src_idx]).to(device)
            hd_indiv = MLPHead(args.width).to(device)
            transfer_models["Individual"] = FrozenBackboneModel(bb_indiv, hd_indiv).to(device)

            # (b) Multi-head: shared MH backbone + new head
            bb_mh = copy.deepcopy(shared_backbone_mh).to(device)
            hd_mh = MLPHead(args.width).to(device)
            transfer_models["Multi-Head"] = FrozenBackboneModel(bb_mh, hd_mh).to(device)

            # (c) Single-head base: shared SH backbone + new head
            bb_sh_base = copy.deepcopy(shared_backbone_sh).to(device)
            hd_sh_base = MLPHead(args.width).to(device)
            transfer_models["Single-Head Base"] = FrozenBackboneModel(
                bb_sh_base, hd_sh_base).to(device)

            # (d) Single-head full: shared SH backbone + OLD shared head (recycled)
            bb_sh_full = copy.deepcopy(shared_backbone_sh).to(device)
            hd_sh_full = copy.deepcopy(shared_head_sh).to(device)
            transfer_models["Single-Head Full"] = FrozenBackboneModel(
                bb_sh_full, hd_sh_full).to(device)

            for strat, model in transfer_models.items():
                if budget == 0:
                    # Zero-shot: no fine-tuning at all
                    loss = evaluate(model, test_loader, device, loss_fn)
                else:
                    train_loader, _ = make_loaders(
                        tr_in, tr_out, te_in, te_out,
                        args.batch_size, n_finetune=budget)
                    best_loss, best_state = train_loop(
                        model, train_loader, test_loader, device, loss_fn,
                        args.transfer_lr, args.transfer_weight_decay,
                        args.transfer_decay_steps, args.transfer_decay_rate,
                        args.transfer_epochs, args.transfer_patience,
                        desc=f"{target}/{strat}/N={budget}")
                    model.load_state_dict(best_state)
                    loss = best_loss

                    # Save checkpoint
                    ck_dir = os.path.join(args.save_dir, "transfer",
                                          target, strat.replace(" ", "_"))
                    os.makedirs(ck_dir, exist_ok=True)
                    torch.save(model.state_dict(),
                               os.path.join(ck_dir, f"N{budget}.pt"))

                pct = 100.0 * loss
                transfer_results[target][strat][budget] = pct
                print(f"      {strat:20s}: {pct:.3f}%")

    # -----------------------------------------------------------------------
    # Save CSV and print summary tables
    # -----------------------------------------------------------------------
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        # Source results
        w.writerow(["section", "task_or_target", "methodology_or_strategy",
                    "budget", "rel_L2_pct"])
        for task in SOURCE_TASKS:
            w.writerow(["source", task, "Individual", "full",
                        f"{source_results_indiv[task]:.3f}"])
            w.writerow(["source", task, "Shared Multi-Head", "full",
                        f"{source_results_mh[task]:.3f}"])
            w.writerow(["source", task, "Shared Single-Head", "full",
                        f"{source_results_sh[task]:.3f}"])
        # Transfer results
        for target in TRANSFER_TASKS:
            for strat in STRATEGIES:
                for budget in BUDGETS:
                    w.writerow([
                        "transfer", target, strat, budget,
                        f"{transfer_results[target][strat][budget]:.3f}"])
    print(f"\nResults written to: {args.out}")

    # -----------------------------------------------------------------------
    # Print tables ready to insert into the paper
    # -----------------------------------------------------------------------
    n_params_total, _ = count_params(
        MLPModel(MLPBackbone(6, args.width, args.depth), MLPHead(args.width)))
    n_head = count_params(MLPHead(args.width))[0]

    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Model: MLPBackbone (depth={args.depth}, width={args.width}) + "
          f"MLPHead  |  {n_params_total} total params  ({n_head} head params)")
    print(f"Grid:  {args.grid_size}x{args.grid_size} -> {args.grid_size//args.subsample}x"
          f"{args.grid_size//args.subsample} (subsample={args.subsample})")

    print("\n--- Table 1 insert (Unconstrained Full Training, Relative L2 %) ---")
    header = f"{'Model':10s} {'Method':20s} " + "  ".join(f"{t:>14s}" for t in SOURCE_TASKS)
    print(header)
    for method, results in [("Individual",    source_results_indiv),
                             ("Multi-Head",    source_results_mh),
                             ("Single-Head",   source_results_sh)]:
        row = f"{'MLP':10s} {method:20s} " + "  ".join(f"{results[t]:>14.3f}" for t in SOURCE_TASKS)
        print(row)

    print("\n--- Table 2 insert (Transfer Learning, Relative L2 %) ---")
    for target in TRANSFER_TASKS:
        print(f"\n  Target: {target}")
        print(f"  {'Strategy':22s} " + "  ".join(f"N={b:>5d}" for b in BUDGETS))
        for strat in STRATEGIES:
            row = f"  {strat:22s} " + "  ".join(
                f"{transfer_results[target][strat][b]:>8.3f}" for b in BUDGETS)
            print(row)

    print("\n--- LaTeX rows for Table 1 (Individual methodology) ---")
    cells = " & ".join(f"{source_results_indiv[t]:.2f}" for t in SOURCE_TASKS)
    print(f"\\multirow{{3}}{{*}}{{\\textbf{{MLP}}}} & Individual & {cells} \\\\")
    cells = " & ".join(f"{source_results_mh[t]:.2f}" for t in SOURCE_TASKS)
    print(f" & Shared Multi-Head & {cells} \\\\")
    cells = " & ".join(f"{source_results_sh[t]:.2f}" for t in SOURCE_TASKS)
    print(f" & Shared Single-Head & {cells} \\\\")
    print("\\cmidrule{2-7}")

    print("\n--- LaTeX rows for Table 2 (Multi-task single-head columns) ---")
    # Paper Table 2 reports best-from-multi-task; that is Single-Head Full here
    strat = "Single-Head Full"
    for target in TRANSFER_TASKS:
        d = transfer_results[target][strat]
        zs  = d.get(0,   float("nan"))
        n10  = d.get(10,  float("nan"))
        n100 = d.get(100, float("nan"))
        n1k  = d.get(1000,float("nan"))
        print(f"& {target:<10s} & {zs:.2f} & {n10:.2f} & {n100:.2f} & {n1k:.2f} \\\\")

if __name__ == "__main__":
    sys.exit(main())