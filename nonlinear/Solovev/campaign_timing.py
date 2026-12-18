#!/usr/bin/env python3
"""
Phase 5 of docs/notes/2026-09-12-campaign-plan.md -- wall-clock measurements
that are only valid on an OTHERWISE IDLE GPU (the campaign runs record timings
too, but under 6-9-way contention; those are comparable within a run, not
absolute). Refuses to run if other campaign processes are alive.

  (1) Adaptation cost (rows 5, 7): for each architecture with checkpoints, the
      wall-clock of every transfer strategy at N in {10, 100, 1000} on one target
      (KSTAR), full protocol, plus single-forward-pass inference time per sample.
  (2) PINN per-solution cost (row 6): a from-scratch PINN solve for each of
      N_PINN target equilibria (mean +- std of time-to-best and best rel-L2), the
      same disclosed simplification as before (known psi_axis), and the same
      operator forward pass on the same instances for the amortized comparison.

    python Solovev/campaign_timing.py

Output: results/raw/timing.json
"""

import copy
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)

from campaign_core import build_net, build_head, Net, set_trainable, fit, loaders, XFER, BATCH  # noqa: E402
from load_nonlinear_gs import load_nonlinear_geometry, load_device  # noqa: E402
from physics_metrics import subsampled_mask, params_from_file  # noqa: E402
from pinn_gs import CoordMLP, train_pinn  # noqa: E402

TARGET, SOURCE = "KSTAR", "NSTX"
N_PINN = 5
SEED = 50


def gpu_quiet():
    out = subprocess.run(["pgrep", "-fa", "[c]ampaign_core.py|[c]ampaign_symmetry.py|[c]ampaign_resolution.py"],
                         capture_output=True, text=True).stdout.strip()
    return out == ""


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    assert gpu_quiet(), "other campaign processes are running -- timings would be contaminated"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = dict(device=str(device), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               target=TARGET, source=SOURCE, seed=SEED, adaptation={}, inference_ms_per_sample={}, pinn={})

    tr_in, tr_out, te_in, te_out = load_nonlinear_geometry(TARGET, n_train=1000, subsample=4)
    s = tr_in.shape[1]
    _, test_loader = loaders(tr_in, tr_out, te_in, te_out)

    # ---- (1) operator adaptation cost and inference time
    for arch in ("MLP", "FNO", "WNO"):
        ckpt = os.path.join(ROOT, "checkpoints", arch, f"seed{SEED}")
        if not os.path.exists(os.path.join(ckpt, "single_head.pt")):
            print(f"[{arch}] no checkpoints yet, skipping", flush=True); continue
        sh = torch.load(os.path.join(ckpt, "single_head.pt"), map_location=device)
        backbone = build_net(arch, s).backbone; backbone.load_state_dict(sh["backbone"])
        head = build_head(arch); head.load_state_dict(sh["heads"][0])
        op = arch != "MLP"

        # inference: forward pass over the 200 test samples, batched, warm
        net = Net(copy.deepcopy(backbone), copy.deepcopy(head), op).to(device).eval()
        with torch.no_grad():
            for _ in range(3):
                for xb, _ in test_loader: net(xb.to(device))
            sync(); t0 = time.time(); n = 0
            for _ in range(5):
                for xb, _ in test_loader: net(xb.to(device)); n += len(xb)
            sync(); out["inference_ms_per_sample"][arch] = 1000 * (time.time() - t0) / n
        print(f"[{arch}] inference {out['inference_ms_per_sample'][arch]:.3f} ms/sample", flush=True)

        out["adaptation"][arch] = {}
        for strategy, mode, fresh_head in (("single_head_base", "head", True), ("single_head_full", "head", False),
                                           ("partial_backbone", "partial", False), ("full_finetune", "full", False),
                                           ("scratch", "full", None)):
            for budget in (10, 100, 1000):
                if strategy == "scratch":
                    net = build_net(arch, s).to(device)
                else:
                    net = Net(copy.deepcopy(backbone), build_head(arch) if fresh_head else copy.deepcopy(head), op).to(device)
                n_tr = set_trainable(net, mode, arch)
                tr_loader, _ = loaders(tr_in, tr_out, te_in, te_out, n_finetune=budget)
                sync(); t0 = time.time()
                rel, ep, _ = fit(net, tr_loader, test_loader, device, XFER, f"{strategy}/N{budget}")
                sync(); wall = time.time() - t0
                out["adaptation"][arch][f"{strategy}_N{budget}"] = dict(wall_s=wall, epochs=ep, rel_l2=rel, n_trainable=n_tr)
                print(f"[{arch}] {strategy:18s} N={budget:<5d} {wall:7.1f}s  ({ep} ep)  rel_l2={100*rel:.2f}%  trainable={n_tr}", flush=True)

    # ---- (2) PINN per-solution cost vs. operator forward pass on the same instances
    d = load_device(TARGET)
    idx = np.where(~d["is_reference"] & d["is_test"])[0][:N_PINN]
    mask129, R129, Z129 = subsampled_mask(d, 1)
    eps, kap, dlt = float(d["epsilon"]), float(d["kappa"]), float(d["delta"])
    pinn_rows = []
    for i in idx:
        prm = params_from_file(d, [i])[0]
        psi_true = d["sol"][i].astype(np.float64)
        psi_axis = float(psi_true[np.unravel_index(np.argmax(np.abs(psi_true)), psi_true.shape)])
        torch.manual_seed(int(i))
        model = CoordMLP(width=64, depth=5).to(device)
        sync(); t0 = time.time()
        best_t, best_l2, div_at, _ = train_pinn(model, eps, kap, dlt, prm, psi_axis, device, n_interior=512, n_boundary=128,
                                                max_epochs=4000, max_time_s=60, ground_truth=dict(R=R129, Z=Z129, mask=mask129, psi=psi_true), seed=int(i), lr=1e-3)
        sync(); total = time.time() - t0
        pinn_rows.append(dict(idx=int(i), time_to_best_s=best_t, best_rel_l2=best_l2, diverged_at_s=div_at, total_s=total))
        print(f"[PINN] instance {i}: best {best_l2:.3f} at {best_t:.1f}s, diverged={div_at}", flush=True)
    out["pinn"] = dict(instances=pinn_rows,
                       time_to_best_s=dict(mean=float(np.mean([r["time_to_best_s"] for r in pinn_rows])), std=float(np.std([r["time_to_best_s"] for r in pinn_rows]))),
                       best_rel_l2=dict(mean=float(np.mean([r["best_rel_l2"] for r in pinn_rows])), std=float(np.std([r["best_rel_l2"] for r in pinn_rows]))),
                       n_diverged=int(sum(r["diverged_at_s"] is not None for r in pinn_rows)),
                       note="known psi_axis supplied (advantages the PINN); standard stabilization only; see pinn_gs.py")

    with open(os.path.join(ROOT, "results", "raw", "timing.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote results/raw/timing.json", flush=True)


if __name__ == "__main__":
    main()
