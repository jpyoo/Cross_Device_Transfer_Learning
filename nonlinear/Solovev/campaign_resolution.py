#!/usr/bin/env python3
"""
Phase 2 of docs/notes/2026-09-12-campaign-plan.md -- discretization independence
(row 4; R1, R2.5) and the coarse<->dense transfer the PI asked for.

    python Solovev/campaign_resolution.py --arch FNO --seed 50
    python Solovev/campaign_resolution.py --arch FNO --seed 50 --trained_subsample 2

Takes the Individual source models trained by campaign_core.py (at 33x33 by
default, or 65x65 with --trained_subsample 2 from a --stage source_individual
run) and evaluates them WITHOUT retraining on each source device's own test set:

  regular grids   33x33 (training), 65x65, 129x129 -- exact subsamples of one 129x129
                  solve, so every resolution is the same equilibrium
  shifted grid    the training-size grid displaced by half a cell in R and Z
  non-uniform     Chebyshev-clustered tensor grid, training size   } coordinate-based
  irregular       2,000 uniform random query points per sample     } models only (MLP);
                  FNO/WNO require a regular grid -- recorded as not applicable, which is
                  itself the row-4 finding about what the claim can cover

Ground truth off the stored grid comes from bicubic interpolation of the 129x129
field. That interpolation is calibrated, not assumed: each source device's test
set is also solved directly at 257x257 (same domain, 129 nests in it exactly),
and the script reports (a) the interpolation floor, rel-L2 between interpolated
129 and direct 257 on the 257 nodes, and (b) the solver's own discretization
convergence, rel-L2 between the 257 solve restricted to the 129 nodes and the
129 solve. Every evaluation is reported next to the reference floor of its
resolution (physics_metrics.reference_floor).

Output: results/raw/resolution/<arch>_seed<seed>_trained<s>.json
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.interpolate import RectBivariateSpline

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)

from campaign_core import build_net, SOURCE_DEVICES, BATCH, ARCHS, COORDINATE_BASED  # noqa: E402
from load_nonlinear_gs import load_device, assemble, N_INPUT_CHANNELS, PARAM_KEYS  # noqa: E402
from physics_metrics import batch_metrics, params_from_file, subsampled_mask, reference_floor, rel_l2, B_fields  # noqa: E402
from gs_solver import DeviceOperator, solve_fixed_boundary_gs, interior_mask  # noqa: E402

FINE = 257
FINE_DIR = os.path.join(ROOT, "data", "nonlinear_gs_fine257")


# ----------------------------------------------------------------------------- fine reference
def fine_reference(dev, d, test_idx):
    """Direct 257x257 solve of every test sample (stored parameters, no re-normalization)."""
    os.makedirs(FINE_DIR, exist_ok=True)
    path = os.path.join(FINE_DIR, f"{dev}.npz")
    if os.path.exists(path):
        f = np.load(path)
        if np.array_equal(f["idx"], test_idx):
            return f
    eps, kap, dlt = float(d["epsilon"]), float(d["kappa"]), float(d["delta"])
    op = DeviceOperator(eps, kap, dlt, FINE)
    assert np.allclose(op.R[::2], d["R"]) and np.allclose(op.Z[::2], d["Z"]), "257 grid must nest the 129 grid"
    sols, ips = [], []
    for i in test_idx:
        res = solve_fixed_boundary_gs(eps, kap, dlt, FINE, *[float(d[k][i]) for k in ("amp_p", "amp_f", "alpha_p", "beta_p", "alpha_f", "beta_f")], op=op)
        assert res["converged"], (dev, i)
        sols.append(res["psi"].astype(np.float32))
    np.savez(path, sol=np.stack(sols), R=op.R, Z=op.Z, idx=test_idx)
    return np.load(path)


def calibrate(d, fine, test_idx):
    """Interpolation floor and solver convergence, mean over the test set."""
    R129, Z129, R257, Z257 = d["R"], d["Z"], fine["R"], fine["Z"]
    mask257, _, _ = interior_mask(R257, Z257, float(d["epsilon"]), float(d["kappa"]), float(d["delta"]))
    mask129, _, _ = interior_mask(R129, Z129, float(d["epsilon"]), float(d["kappa"]), float(d["delta"]))
    interp_floor, solver_conv = [], []
    for k, i in enumerate(test_idx[:50]):
        s129 = d["sol"][i].astype(np.float64); s257 = fine["sol"][k].astype(np.float64)
        interp = RectBivariateSpline(R129, Z129, s129, kx=3, ky=3)(R257, Z257)
        interp_floor.append(rel_l2(interp, s257, mask257))
        solver_conv.append(rel_l2(s257[::2, ::2], s129, mask129))
    return dict(interp_floor_rel_l2=float(np.mean(interp_floor)), solver_convergence_129_vs_257=float(np.mean(solver_conv)))


# ----------------------------------------------------------------------------- inputs at arbitrary coordinates
def inputs_on_grid(d, idx, R, Z):
    n, sR, sZ = len(idx), len(R), len(Z)
    params = np.stack([d[k][idx] for k in PARAM_KEYS], axis=1).astype(np.float32)
    geom = np.array([float(d["epsilon"]), float(d["kappa"]), float(d["delta"])], dtype=np.float32)
    grid = np.stack(np.meshgrid(R.astype(np.float32), Z.astype(np.float32), indexing="ij"), axis=-1)
    inp = np.concatenate([np.broadcast_to(params[:, None, None, :], (n, sR, sZ, 6)),
                          np.broadcast_to(geom[None, None, None, :], (n, sR, sZ, 3)),
                          np.broadcast_to(grid[None], (n, sR, sZ, 2))], axis=-1)
    return torch.from_numpy(np.ascontiguousarray(inp))


def inputs_at_points(d, idx, pts):
    """pts (P, 2): the same features at scattered (R, Z) points -> (n, P, 11)."""
    n, P = len(idx), len(pts)
    params = np.stack([d[k][idx] for k in PARAM_KEYS], axis=1).astype(np.float32)
    geom = np.array([float(d["epsilon"]), float(d["kappa"]), float(d["delta"])], dtype=np.float32)
    inp = np.concatenate([np.broadcast_to(params[:, None, :], (n, P, 6)),
                          np.broadcast_to(geom[None, None, :], (n, P, 3)),
                          np.broadcast_to(pts.astype(np.float32)[None], (n, P, 2))], axis=-1)
    return torch.from_numpy(np.ascontiguousarray(inp))


def truth_on_grid(fine, k_list, R, Z):
    return np.stack([RectBivariateSpline(fine["R"], fine["Z"], fine["sol"][k].astype(np.float64), kx=3, ky=3)(R, Z) for k in k_list])


def truth_at_points(fine, k_list, pts):
    return np.stack([RectBivariateSpline(fine["R"], fine["Z"], fine["sol"][k].astype(np.float64), kx=3, ky=3)(pts[:, 0], pts[:, 1], grid=False) for k in k_list])


POINTS_PER_BATCH = 32 * 65 * 65  # evaluation-only memory budget: 129^2 grids get batch 7, 33^2 gets 32


@torch.no_grad()
def predict(net, inp, device):
    """Evaluation in memory-bounded batches: the width-512 pointwise MLP at 129x129 needs
    ~1 GB per activation at batch 32, and this runs next to the training processes."""
    net.eval()
    per_sample = int(np.prod(inp.shape[1:-1]))
    b = max(1, min(BATCH, POINTS_PER_BATCH // per_sample))
    out = torch.cat([net(inp[i:i + b].to(device)).cpu() for i in range(0, len(inp), b)])
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out[..., 0].numpy().astype(np.float64)


def summarize(arr):
    return dict(mean=float(np.mean(arr)), std=float(np.std(arr)), median=float(np.median(arr)))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=ARCHS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--trained_subsample", type=int, default=4)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    coordinate_based = args.arch in COORDINATE_BASED
    s_trained = {4: 33, 2: 65, 1: 129}[args.trained_subsample]
    ckpt_dir = os.path.join(ROOT, "checkpoints", args.arch, f"seed{args.seed}" + ("" if args.trained_subsample == 4 else f"_sub{args.trained_subsample}"))
    out_dir = os.path.join(ROOT, "results", "raw", "resolution"); os.makedirs(out_dir, exist_ok=True)
    log = dict(arch=args.arch, seed=args.seed, trained_grid=s_trained, coordinate_based=coordinate_based, devices={})

    for dev in SOURCE_DEVICES:
        d = load_device(dev)
        eps = float(d["epsilon"])
        test_idx = np.where(~d["is_reference"] & d["is_test"])[0]
        params = params_from_file(d, test_idx)
        fine = fine_reference(dev, d, test_idx)
        k_list = list(range(len(test_idx)))
        net = build_net(args.arch, s_trained).to(device)
        net.load_state_dict(torch.load(os.path.join(ckpt_dir, f"indiv_{dev}.pt"), map_location=device))
        rec = dict(calibration=calibrate(d, fine, test_idx), regular={}, shifted=None, nonuniform=None, irregular=None)
        print(f"[{args.arch} seed {args.seed} trained@{s_trained}] {dev}: interp floor {rec['calibration']['interp_floor_rel_l2']:.2e}, "
              f"solver 129-vs-257 {rec['calibration']['solver_convergence_129_vs_257']:.2e}", flush=True)

        # regular grids: exact subsamples of the stored 129 field
        for sub, s in ((4, 33), (2, 65), (1, 129)):
            inp, out = assemble(d, test_idx, sub)
            mask, R, Z = subsampled_mask(d, sub)
            pred = predict(net, inp, device)
            true = out[..., 0].numpy().astype(np.float64)
            m = batch_metrics(pred, true, R, Z, mask, params, eps)
            floor = {k: float(np.mean([reference_floor(true[i], R, Z, mask, params[i], eps)[k] for i in range(20)]))
                     for k in ("gs_residual", "gs_residual_bulk", "bc_error", "asymmetry")}
            rec["regular"][s] = dict({k: summarize(v) for k, v in m.items()}, floor=floor, dR=float(R[1] - R[0]))
            print(f"    {s:3d}x{s:<3d} rel_l2={100*m['rel_l2'].mean():6.2f}%  bulk_resid={m['gs_residual_bulk'].mean():.3f} (floor {floor['gs_residual_bulk']:.3f})  "
                  f"asym={m['asymmetry'].mean():.2e}  B_R={100*m['B_R_rel_l2'].mean():.1f}%", flush=True)

        # shifted grid: training-size grid displaced by half a cell
        mask_t, R_t, Z_t = subsampled_mask(d, args.trained_subsample)
        R_sh, Z_sh = R_t + 0.5 * (R_t[1] - R_t[0]), Z_t + 0.5 * (Z_t[1] - Z_t[0])
        mask_sh, _, _ = interior_mask(R_sh, Z_sh, eps, float(d["kappa"]), float(d["delta"]))
        pred = predict(net, inputs_on_grid(d, test_idx, R_sh, Z_sh), device)
        true = truth_on_grid(fine, k_list, R_sh, Z_sh)
        m = batch_metrics(pred, true, R_sh, Z_sh, mask_sh, params, eps)
        m.pop("asymmetry")  # a half-cell-shifted grid is not mirror-symmetric; the metric is undefined here
        rec["shifted"] = {k: summarize(v) for k, v in m.items()}
        print(f"    shifted {s_trained}x{s_trained} rel_l2={100*m['rel_l2'].mean():6.2f}%  B_R={100*m['B_R_rel_l2'].mean():.1f}%", flush=True)

        if coordinate_based:
            # non-uniform (Chebyshev) tensor grid at training size
            cheb = lambda a, b, n: 0.5 * (a + b) + 0.5 * (b - a) * np.cos(np.pi * (2 * np.arange(n) + 1) / (2 * n))[::-1]
            R_c, Z_c = cheb(R_t[0], R_t[-1], s_trained), cheb(Z_t[0], Z_t[-1], s_trained)
            mask_c, _, _ = interior_mask(R_c, Z_c, eps, float(d["kappa"]), float(d["delta"]))
            pred = predict(net, inputs_on_grid(d, test_idx, R_c, Z_c), device)
            true = truth_on_grid(fine, k_list, R_c, Z_c)
            rl = np.array([rel_l2(pred[i], true[i]) for i in range(len(pred))])
            bR = np.array([rel_l2(B_fields(pred[i], R_c, Z_c)[0], B_fields(true[i], R_c, Z_c)[0], mask_c) for i in range(len(pred))])
            rec["nonuniform"] = dict(rel_l2=summarize(rl), B_R_rel_l2=summarize(bR), grid="Chebyshev tensor grid, training size")
            print(f"    Chebyshev  rel_l2={100*rl.mean():6.2f}%  B_R={100*bR.mean():.1f}%", flush=True)

            # irregular random query points inside the bounding box
            rng = np.random.default_rng(args.seed)
            pts = rng.uniform([R_t[0], Z_t[0]], [R_t[-1], Z_t[-1]], size=(2000, 2))
            pred = predict(net, inputs_at_points(d, test_idx, pts), device)
            true = truth_at_points(fine, k_list, pts)
            rl = np.array([rel_l2(pred[i], true[i]) for i in range(len(pred))])
            rec["irregular"] = dict(rel_l2=summarize(rl), n_points=2000)
            print(f"    irregular  rel_l2={100*rl.mean():6.2f}%", flush=True)
        else:
            rec["nonuniform"] = rec["irregular"] = "not applicable: architecture requires a regular grid"

        log["devices"][dev] = rec
        with open(os.path.join(out_dir, f"{args.arch}_seed{args.seed}_trained{s_trained}.json"), "w") as f:
            json.dump(log, f, indent=1)
    print(f"[{args.arch} seed {args.seed}] resolution done", flush=True)


if __name__ == "__main__":
    main()
