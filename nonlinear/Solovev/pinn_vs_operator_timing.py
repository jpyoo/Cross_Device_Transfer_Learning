#!/usr/bin/env python3
"""
Timing comparison: a per-instance PINN vs. our pretrained operator (FNO), on
the SAME source/target device pair (NSTX -> KSTAR) used elsewhere in the
nonlinear-dataset pilot -- concrete evidence for the "amortized inference"
distinction from the referenced PINN transfer-learning work (row 6,
docs/notes/2026-09-07-reviewer-response-plan.md).

Run under the `noir` conda env:
    python Solovev/pinn_vs_operator_timing.py

What this measures, and the point each measurement makes:
  1. PINN, from scratch, on ONE target (KSTAR) equilibrium instance: this is
     the only thing a PINN can do for a genuinely new geometry -- there is no
     zero-shot option. Best checkpoint (by relative L2 against the known
     numerical solution) and time to reach it, before training either plateaus
     or (observed in practice on this problem) becomes numerically unstable.
  2. PINN, warm-started from a DIFFERENT PINN pretrained on ONE source (NSTX)
     equilibrium instance, then fine-tuned on the same KSTAR instance: the
     closest a per-instance PINN gets to "transfer learning". Still requires
     full per-instance optimization -- warm-starting from a differently-shaped
     source domain provides no reliable head start here.
  3. Operator (FNO): pretrained ONCE on 5 source devices (this is the
     amortized cost, paid once, not per target instance), then (a) a single
     forward pass on brand-new KSTAR instances (zero-shot, no optimization at
     all) and (b) fine-tuned on a handful of KSTAR samples (N=10), timed
     separately.

Caveats disclosed, not hidden (see pinn_gs.py's docstring and
docs/notes/2026-09-09-pinn-vs-operator-timing.md for the full writeup):
the PINN is given the TRUE psi_axis as a known constant (a mild simplification
that if anything advantages it); it uses standard stabilization (tanh
activations, gradient clipping, LR decay, best-checkpoint tracking) but no
further PINN-specific tuning (Fourier features, adaptive collocation, LBFGS
polish, curriculum schedules) that the wider PINN literature uses to improve
convergence -- so its best-case numbers here are a reasonable, not
maximally-tuned, baseline.
"""

import copy
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pinn_gs import CoordMLP, train_pinn  # noqa: E402
from gs_solver import interior_mask  # noqa: E402
from load_nonlinear_gs import load_nonlinear_geometry, N_INPUT_CHANNELS  # noqa: E402
from jay_mlp_baseline import make_loaders, train_loop, evaluate, LpLoss  # noqa: E402
from models_fno import BaseFNO2d, SingleDownstreamTask as FNOFull, DownstreamTaskFrozenBaseNewHead as FNOFrozen  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = os.path.dirname(__file__)


def load_instance(dev, idx_offset=0):
    d = np.load(os.path.join(DATA_DIR, f"{dev}_nonlinear_gs.npz"))
    idx = np.where(~d["is_reference"])[0][idx_offset]
    epsilon, kappa, delta = float(d["epsilon"]), float(d["kappa"]), float(d["delta"])
    profile = dict(amp_p=float(d["amp_p"][idx]), alpha_p=float(d["alpha_p"][idx]), beta_p=float(d["beta_p"][idx]),
                   amp_f=float(d["amp_f"][idx]), alpha_f=float(d["alpha_f"][idx]), beta_f=float(d["beta_f"][idx]))
    psi_full = d["sol"][idx]
    R, Z = d["R"], d["Z"]
    psi_axis = float(psi_full[np.unravel_index(np.argmax(np.abs(psi_full)), psi_full.shape)])
    mask, RR, ZZ = interior_mask(R, Z, epsilon, kappa, delta)
    return epsilon, kappa, delta, profile, psi_axis, dict(R=R, Z=Z, mask=mask, psi=psi_full)


def run_pinn_experiments():
    print("=== PINN: from-scratch on KSTAR target instance ===")
    eps_t, kap_t, del_t, prof_t, axis_t, gt_t = load_instance("KSTAR", 0)
    torch.manual_seed(0)
    model_scratch = CoordMLP(width=64, depth=5).to(device)
    best_t, best_l2, div_at, _ = train_pinn(
        model_scratch, eps_t, kap_t, del_t, prof_t, axis_t, device,
        n_interior=512, n_boundary=128, max_epochs=4000, max_time_s=60,
        ground_truth=gt_t, seed=0, lr=1e-3)
    print(f"  best: t={best_t:.2f}s rel_l2={best_l2:.4f}  (diverged_at={div_at})")

    print("\n=== PINN: pretrain on NSTX source instance ===")
    eps_s, kap_s, del_s, prof_s, axis_s, gt_s = load_instance("NSTX", 0)
    torch.manual_seed(1)
    model_src = CoordMLP(width=64, depth=5).to(device)
    best_s, best_l2_s, div_s, _ = train_pinn(
        model_src, eps_s, kap_s, del_s, prof_s, axis_s, device,
        n_interior=512, n_boundary=128, max_epochs=4000, max_time_s=60,
        ground_truth=gt_s, seed=1, lr=1e-3)
    print(f"  best: t={best_s:.2f}s rel_l2={best_l2_s:.4f}  (diverged_at={div_s})")

    print("\n=== PINN: warm-start from NSTX-pretrained weights, fine-tune on KSTAR ===")
    model_ft = copy.deepcopy(model_src)
    best_ft, best_l2_ft, div_ft, _ = train_pinn(
        model_ft, eps_t, kap_t, del_t, prof_t, axis_t, device,
        n_interior=512, n_boundary=128, max_epochs=4000, max_time_s=60,
        ground_truth=gt_t, seed=2, lr=1e-3)
    print(f"  best: t={best_ft:.2f}s rel_l2={best_l2_ft:.4f}  (diverged_at={div_ft})")

    return dict(
        pinn_scratch=dict(time_to_best_s=best_t, best_rel_l2=best_l2, diverged_at_s=div_at),
        pinn_source_pretrain=dict(time_to_best_s=best_s, best_rel_l2=best_l2_s, diverged_at_s=div_s),
        pinn_warmstart_transfer=dict(time_to_best_s=best_ft, best_rel_l2=best_l2_ft, diverged_at_s=div_ft),
    )


def run_operator_experiments():
    print("\n=== FNO: source pretraining on NSTX (amortized, paid once) ===")
    torch.manual_seed(50)
    tr_in, tr_out, te_in, te_out = load_nonlinear_geometry("NSTX", DATA_DIR, n_train=150, n_test=50, subsample=2, seed=100)
    train_loader, test_loader = make_loaders(tr_in, tr_out, te_in, te_out, 32)
    base = BaseFNO2d(width=128, layers=4, in_channel=N_INPUT_CHANNELS, out_channel=1, modes1=4, modes2=4)
    model = FNOFull(base_model=base, width=128).to(device)
    loss_fn = LpLoss()

    t0 = time.time()
    src_loss, best_state = train_loop(model, train_loader, test_loader, device, loss_fn,
                                       1e-3, 1e-5, 10, 0.5, 150, 50, desc="FNO/NSTX-source")
    src_time = time.time() - t0
    model.load_state_dict(best_state)
    print(f"  source pretrain: t={src_time:.2f}s  NSTX rel_l2={100*src_loss:.2f}%")
    backbone = copy.deepcopy(model.base_model).cpu()

    print("\n=== FNO: zero-shot forward pass on KSTAR (no optimization) ===")
    tr_in_k, tr_out_k, te_in_k, te_out_k = load_nonlinear_geometry("KSTAR", DATA_DIR, n_train=150, n_test=50, subsample=2, seed=100)
    zs_model = FNOFrozen(base_model=copy.deepcopy(backbone).to(device), width=128).to(device)
    zs_model.eval()
    t0 = time.time()
    with torch.no_grad():
        _ = zs_model(te_in_k.to(device))
    torch.cuda.synchronize() if device.type == "cuda" else None
    zs_forward_time = time.time() - t0
    _, zs_test_loader = make_loaders(tr_in_k, tr_out_k, te_in_k, te_out_k, 32)
    zs_loss = evaluate(zs_model, zs_test_loader, device, loss_fn, desc="FNO/KSTAR-zeroshot")
    n_test = te_in_k.shape[0]
    print(f"  forward pass over {n_test} test instances: t={zs_forward_time:.4f}s "
          f"({1000*zs_forward_time/n_test:.3f} ms/instance)  rel_l2={100*zs_loss:.2f}%")

    print("\n=== FNO: few-shot fine-tune on KSTAR (N=10) ===")
    ft_model = FNOFrozen(base_model=copy.deepcopy(backbone).to(device), width=128).to(device)
    ft_train_loader, _ = make_loaders(tr_in_k, tr_out_k, te_in_k, te_out_k, 32, n_finetune=10)
    t0 = time.time()
    ft_loss, ft_best_state = train_loop(ft_model, ft_train_loader, zs_test_loader, device, loss_fn,
                                         1e-2, 1e-6, 10, 0.5, 100, 50, desc="FNO/KSTAR-N10")
    ft_time = time.time() - t0
    print(f"  fine-tune N=10: t={ft_time:.2f}s  rel_l2={100*ft_loss:.2f}%")

    return dict(
        fno_source_pretrain=dict(time_s=src_time, nstx_rel_l2_pct=100 * src_loss),
        fno_zeroshot=dict(forward_pass_total_s=zs_forward_time, ms_per_instance=1000 * zs_forward_time / n_test,
                           n_test_instances=n_test, kstar_rel_l2_pct=100 * zs_loss),
        fno_finetune_n10=dict(time_s=ft_time, kstar_rel_l2_pct=100 * ft_loss),
    )


def main():
    pinn_results = run_pinn_experiments()
    op_results = run_operator_experiments()
    out = dict(pinn=pinn_results, operator=op_results)
    os.makedirs("results/tables", exist_ok=True)
    path = "results/tables/pinn_vs_operator_timing.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {path}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
