#!/usr/bin/env python3
"""
Phase 1 of docs/notes/2026-09-12-campaign-plan.md: the core benchmark on the
revision dataset, one architecture and one seed per invocation.

    python Solovev/campaign_core.py --arch FNO --seed 50

Protocol (identical to the submitted paper's, from jay_mlp_baseline.py and the
FNO/WNO training notebooks, except where the campaign plan says otherwise):
  source devices  NSTX, ITER, DIII_D_0, DIII_D_1, ITER_reactor   (1000 train / 200 test each)
  target devices  Spheromak, KSTAR, DIII_D_ITER_Like_0
  grid            33x33 (= subsample 4 of the 129x129 solve; the paper's 32 + the Z=0 row)
  source training Individual | Multi-Head | Single-Head, 150 epochs, Adam 1e-3, wd 1e-5,
                  StepLR(10, 0.5), patience 50, batch 32, best-by-test checkpoint
  transfer        budgets N in {0, 10, 100, 1000}, 100 epochs, Adam 1e-2, wd 1e-6,
                  StepLR(10, 0.5), patience 50
  strategies      the paper's four:  individual (best-zero-shot Individual backbone + new head)
                                     multi_head (MH backbone + new head)
                                     single_head_base (SH backbone + new head)
                                     single_head_full (SH backbone + recycled SH head)
                  NOTE: in the paper's protocol the first three pair a frozen backbone with a
                  freshly initialized head, so their N=0 rows are random-head evaluations, not
                  predictions -- kept for comparability, and complemented by:
                                     individual_full (best Individual backbone + its own trained head)
                  which is the genuine zero-shot prediction of the best source model.
                  row 5's additions, all on the SH backbone:
                                     scratch (fresh model, target budget only; undefined at N=0)
                                     partial_backbone (last operator block + recycled head trainable)
                                     full_finetune (everything trainable, from SH weights)
  per strategy    trainable-parameter count and adaptation wall-clock are recorded
  metrics         per-sample relative L2 (the paper's metric) + every row-9 physics metric
                  (physics_metrics.py) + up-down asymmetry, on every evaluated test set;
                  Individual source models are also evaluated on the device's exact-Solov'ev
                  reference set (the controlled reference case)
  selection note  "best-zero-shot source" is chosen on the target TEST set, as the paper does;
                  all five per-source zero-shot numbers are recorded so a selection-free
                  average can be reported alongside

Outputs
  results/raw/campaign/<arch>_seed<seed>.json     every number, with provenance
  checkpoints/<arch>/seed<seed>/*.pt              backbones/heads for phases 2-3
"""

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from itertools import zip_longest

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from load_nonlinear_gs import load_nonlinear_geometry, load_device, N_INPUT_CHANNELS, assemble  # noqa: E402
from physics_metrics import batch_metrics, params_from_file, subsampled_mask, reference_floor  # noqa: E402
from jay_mlp_baseline import MLPBackbone, MLPHead  # noqa: E402
from utilities import MLP as OperatorHeadMLP  # noqa: E402  (the notebooks' projection head)
from models_fno import BaseFNO2d  # noqa: E402
from models import BaseWNO2d  # noqa: E402
from models_deeponet_adapters import MIONetBackbone, MIONetHead, NOMADBackbone, NOMADHead, DeepONetNet  # noqa: E402

ARCHS = ["MLP", "FNO", "WNO", "MIONet", "NOMAD", "WNO_DWT", "POD_MLP"]
WNO_DWT_WIDTH, WNO_DWT_LEVEL = 34, 3   # standard WNO, official v1.0.0 Darcy form (approx + LH/HL/HH); width 34 ~ the v3 WNO's 1.79M params
COORDINATE_BASED = {"MLP", "MIONet", "NOMAD"}   # can be evaluated at arbitrary points
DEEPONET = {"MIONet", "NOMAD"}

SOURCE_DEVICES = ["NSTX", "ITER", "DIII_D_0", "DIII_D_1", "ITER_reactor"]
TARGET_DEVICES = ["Spheromak", "KSTAR", "DIII_D_ITER_Like_0"]
BUDGETS = [0, 10, 100, 1000]
BATCH = 32
TRAIN = dict(epochs=150, lr=1e-3, wd=1e-5, step=10, gamma=0.5, patience=50)
XFER = dict(epochs=100, lr=1e-2, wd=1e-6, step=10, gamma=0.5, patience=50)
WIDTH = 128  # operator lifting width (paper); MLP uses its own 512


# ----------------------------------------------------------------------------- models
class Net(nn.Module):
    """backbone -> (permute for operators) -> head. One wrapper for every architecture so
    the training loops, strategies and parameter-freezing logic are shared."""
    def __init__(self, backbone, head, operator):
        super().__init__()
        self.backbone, self.head, self.operator = backbone, head, operator

    def forward(self, x):
        h = self.backbone(x.float())
        if self.operator:
            h = h.permute(0, 2, 3, 1)  # (B, width, s, s) -> (B, s, s, width)
        return self.head(h)


def build_backbone(arch, s):
    if arch == "MLP":
        return MLPBackbone(in_ch=N_INPUT_CHANNELS, width=512, depth=6)
    if arch == "FNO":
        return BaseFNO2d(width=WIDTH, layers=4, in_channel=N_INPUT_CHANNELS, out_channel=1, modes1=4, modes2=4)
    if arch == "WNO":
        return BaseWNO2d(width=WIDTH, level=4, layers=4, size=[s, s], wavelet=["near_sym_b", "qshift_b"],
                         in_channel=N_INPUT_CHANNELS, out_channel=1, grid_range=[1, 1], omega=8)
    if arch == "WNO_DWT":   # models_wno_dwt.py: db4 DWT, symmetric, approx + level-J LH/HL/HH mixed per position (official Darcy form)
        from models_wno_dwt import DWTWNO2d
        return DWTWNO2d(width=WNO_DWT_WIDTH, level=WNO_DWT_LEVEL, layers=4, size=[s, s], in_channel=N_INPUT_CHANNELS)
    if arch == "MIONet":
        return MIONetBackbone(hidden_dim=WIDTH)
    if arch == "NOMAD":
        return NOMADBackbone(hidden_dim=WIDTH)
    raise ValueError(arch)


def build_head(arch):
    if arch == "MLP":
        return MLPHead(width=512)
    if arch == "MIONet":
        return MIONetHead(hidden_dim=WIDTH)
    if arch == "NOMAD":
        return NOMADHead(hidden_dim=WIDTH)
    if arch == "WNO_DWT":
        return OperatorHeadMLP(WNO_DWT_WIDTH, 1, 128)
    return OperatorHeadMLP(WIDTH, 1, 128)


def make_net(arch, backbone, head):
    """The one place a network is assembled from a backbone and a head."""
    if arch in DEEPONET:
        return DeepONetNet(backbone, head)
    return Net(backbone, head, operator=(arch not in COORDINATE_BASED))


def build_net(arch, s, backbone=None, head=None):
    return make_net(arch, backbone if backbone is not None else build_backbone(arch, s),
                    head if head is not None else build_head(arch))


def last_block_params(arch, backbone):
    if arch in ("MLP", "POD_MLP"):   # POD_MLP: backbone.net is a ModuleList of Linear+GELU blocks (models_pod_mlp)
        return list(backbone.net[-1].parameters())
    if arch in DEEPONET:
        return backbone.last_block_params()
    return list(backbone.conv[-1].parameters()) + list(backbone.w[-1].parameters())


def set_trainable(net, mode, arch):
    for p in net.parameters():
        p.requires_grad = False
    if mode == "head":
        params = list(net.head.parameters())
    elif mode == "partial":
        params = list(net.head.parameters()) + last_block_params(arch, net.backbone)
    elif mode == "full":
        params = list(net.parameters())
    else:
        raise ValueError(mode)
    for p in params:
        p.requires_grad = True
    return sum(p.numel() for p in params)


def n_params(module):
    return sum(p.numel() for p in module.parameters())


# ----------------------------------------------------------------------------- data
def loaders(tr_in, tr_out, te_in, te_out, n_finetune=None):
    if n_finetune is not None:
        tr_in, tr_out = tr_in[:n_finetune], tr_out[:n_finetune]
    train = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(tr_in, tr_out),
                                        batch_size=min(BATCH, max(1, len(tr_in))), shuffle=True)
    test = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(te_in, te_out), batch_size=BATCH)
    return train, test


def rel_l2_per_sample(pred, target):
    n = pred.shape[0]
    return torch.norm((pred - target).reshape(n, -1), 2, 1) / torch.norm(target.reshape(n, -1), 2, 1)


def loss_fn(pred, target):
    return rel_l2_per_sample(pred, target).mean()


@torch.no_grad()
def predict(net, loader, device):
    net.eval()
    outs = []
    for xb, _ in loader:
        outs.append(net(xb.to(device)).cpu())
    return torch.cat(outs)


@torch.no_grad()
def test_rel_l2(net, loader, device):
    pred = predict(net, loader, device)
    target = torch.cat([yb for _, yb in loader])
    return rel_l2_per_sample(pred, target).mean().item()


# ----------------------------------------------------------------------------- training
def fit(net, train_loader, test_loader, device, hp, desc):
    """Best-by-test early-stopped training, exactly jay_mlp_baseline.train_loop's protocol,
    returning (best_test_rel_l2, epochs_run, wall_clock_s). Restores the best state."""
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=hp["lr"], weight_decay=hp["wd"])
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=hp["step"], gamma=hp["gamma"])
    best, best_state, pat = float("inf"), None, 0
    t0 = time.time()
    ep = 0
    for ep in range(hp["epochs"]):
        net.train()
        for xb, yb in train_loader:
            opt.zero_grad()
            loss_fn(net(xb.to(device)), yb.to(device)).backward()
            opt.step()
        sch.step()
        t = test_rel_l2(net, test_loader, device)
        if t < best:
            best, best_state, pat = t, copy.deepcopy(net.state_dict()), 0
        else:
            pat += 1
        if pat > hp["patience"]:
            break
    net.load_state_dict(best_state)
    return best, ep + 1, time.time() - t0


def fit_shared(backbone, heads, train_loaders, test_loaders, device, hp, arch, desc):
    """Multi-Head (len(heads)==n devices) or Single-Head (one shared head) source training:
    per step, one batch from every device, losses summed -- the notebooks' zip_longest loop."""
    nets = [make_net(arch, backbone, heads[i if len(heads) > 1 else 0]) for i in range(len(train_loaders))]
    params = list(backbone.parameters()) + [p for h in heads for p in h.parameters()]
    opt = torch.optim.Adam(params, lr=hp["lr"], weight_decay=hp["wd"])
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=hp["step"], gamma=hp["gamma"])
    best, best_state, pat, best_per = float("inf"), None, 0, None
    t0 = time.time()
    ep = 0
    for ep in range(hp["epochs"]):
        backbone.train(); [h.train() for h in heads]
        for batches in zip_longest(*train_loaders):
            opt.zero_grad()
            # The notebooks sum the five device losses and call backward once. Calling backward
            # per device and stepping once accumulates the identical summed gradient but frees
            # each device's activations before the next forward -- peak memory of ONE device
            # instead of five (the five-way version OOMs the 12 GB card once several
            # architectures/seeds share it).
            for i, b in enumerate(batches):
                if b is None:
                    continue
                xb, yb = b
                loss_fn(nets[i](xb.to(device)), yb.to(device)).backward()
            opt.step()
        sch.step()
        per = [test_rel_l2(nets[i], test_loaders[i], device) for i in range(len(nets))]
        mean = float(np.mean(per))
        if mean < best:
            best, best_per, pat = mean, per, 0
            best_state = (copy.deepcopy(backbone.state_dict()), [copy.deepcopy(h.state_dict()) for h in heads])
        else:
            pat += 1
        if pat > hp["patience"]:
            break
    backbone.load_state_dict(best_state[0])
    for h, st in zip(heads, best_state[1]):
        h.load_state_dict(st)
    return best_per, ep + 1, time.time() - t0


# ----------------------------------------------------------------------------- evaluation
class EvalSet:
    """A test set plus everything the physics metrics need about it."""
    def __init__(self, device_name, subsample, which):
        d = load_device(device_name)
        is_ref, is_test = d["is_reference"], d["is_test"]
        idx = np.where(is_ref)[0] if which == "reference" else np.where(~is_ref & is_test)[0]
        self.name, self.which = device_name, which
        self.inp, self.out = assemble(d, idx, subsample)
        self.true = self.out[..., 0].numpy().astype(np.float64)
        self.mask, self.R, self.Z = subsampled_mask(d, subsample)
        self.params = params_from_file(d, idx)
        self.epsilon = float(d["epsilon"])
        self.loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(self.inp, self.out), batch_size=BATCH)
        self.floor = {k: float(np.mean([reference_floor(self.true[i], self.R, self.Z, self.mask, self.params[i], self.epsilon)[k]
                                         for i in range(min(20, len(idx)))]))
                      for k in ("gs_residual", "gs_residual_bulk", "bc_error", "asymmetry", "div_B_rel")}

    def evaluate(self, net, device):
        pred = predict(net, self.loader, device)[..., 0].numpy().astype(np.float64)
        m = batch_metrics(pred, self.true, self.R, self.Z, self.mask, self.params, self.epsilon)
        return {k: dict(mean=float(v.mean()), std=float(v.std()), median=float(np.median(v))) for k, v in m.items()}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=ARCHS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--subsample", type=int, default=4)
    ap.add_argument("--epochs_scale", type=float, default=1.0, help="debug only: scale all epoch counts")
    ap.add_argument("--stage", default="all", choices=["all", "source_individual"],
                    help="source_individual: stop after the Individual source models (used for the "
                         "65x65-trained models the dense->coarse resolution test needs)")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_hp = dict(TRAIN, epochs=max(1, int(TRAIN["epochs"] * args.epochs_scale)))
    xfer_hp = dict(XFER, epochs=max(1, int(XFER["epochs"] * args.epochs_scale)))
    # 33x33 (subsample 4) is the default protocol; other resolutions get their own directory so a
    # 65x65 run (dense->coarse test) can never overwrite the main checkpoints
    ckpt_dir = os.path.join(ROOT, "checkpoints", args.arch, f"seed{args.seed}" + ("" if args.subsample == 4 else f"_sub{args.subsample}"))
    os.makedirs(ckpt_dir, exist_ok=True)
    out_dir = os.path.join(ROOT, "results", "raw", "campaign")
    os.makedirs(out_dir, exist_ok=True)

    log = dict(arch=args.arch, seed=args.seed, subsample=args.subsample, device=str(device),
               git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               train_hp=train_hp, xfer_hp=xfer_hp, batch=BATCH, source=[], transfer=[], zero_shot_all_sources=[])

    # ---- data
    data = {dev: load_nonlinear_geometry(dev, n_train=1000, subsample=args.subsample) for dev in SOURCE_DEVICES + TARGET_DEVICES}
    s = data[SOURCE_DEVICES[0]][0].shape[1]
    evals = {dev: EvalSet(dev, args.subsample, "test") for dev in SOURCE_DEVICES + TARGET_DEVICES}
    ref_evals = {dev: EvalSet(dev, args.subsample, "reference") for dev in SOURCE_DEVICES}
    log["grid"] = dict(s=s, dR=float(evals[SOURCE_DEVICES[0]].R[1] - evals[SOURCE_DEVICES[0]].R[0]))
    log["reference_floors"] = {dev: evals[dev].floor for dev in evals}
    print(f"[{args.arch} seed {args.seed}] grid {s}x{s} on {device}", flush=True)

    # ---- source: Individual
    indiv = {}
    for dev in SOURCE_DEVICES:
        tr, te = loaders(*data[dev])
        net = build_net(args.arch, s).to(device)
        best, ep, wall = fit(net, tr, te, device, train_hp, f"indiv/{dev}")
        rec = dict(mode="Individual", device=dev, rel_l2=best, epochs=ep, wall_s=wall,
                   n_params=n_params(net), n_trainable=n_params(net),
                   metrics=evals[dev].evaluate(net, device), reference_metrics=ref_evals[dev].evaluate(net, device))
        log["source"].append(rec)
        indiv[dev] = net
        torch.save(net.state_dict(), os.path.join(ckpt_dir, f"indiv_{dev}.pt"))
        print(f"  Individual {dev:16s} rel_l2={100*best:6.2f}%  ref={100*rec['reference_metrics']['rel_l2']['mean']:6.2f}%  ({ep} ep, {wall:.0f}s)", flush=True)

    if args.stage == "source_individual":
        with open(os.path.join(out_dir, f"{args.arch}_seed{args.seed}_sub{args.subsample}_individual.json"), "w") as f:
            json.dump(log, f, indent=1)
        print(f"[{args.arch} seed {args.seed}] source_individual stage done", flush=True)
        return

    # ---- source: Multi-Head and Single-Head (shared backbone)
    src_loaders = [loaders(*data[dev]) for dev in SOURCE_DEVICES]
    shared = {}
    for mode, n_heads in (("Multi-Head", len(SOURCE_DEVICES)), ("Single-Head", 1)):
        backbone = build_backbone(args.arch, s).to(device)
        heads = [build_head(args.arch).to(device) for _ in range(n_heads)]
        per, ep, wall = fit_shared(backbone, heads, [l[0] for l in src_loaders], [l[1] for l in src_loaders],
                                   device, train_hp, args.arch, mode)
        for i, dev in enumerate(SOURCE_DEVICES):
            net = make_net(args.arch, backbone, heads[i if n_heads > 1 else 0])
            log["source"].append(dict(mode=mode, device=dev, rel_l2=per[i], epochs=ep, wall_s=wall,
                                      n_params=n_params(backbone) + sum(n_params(h) for h in heads),
                                      metrics=evals[dev].evaluate(net, device)))
        shared[mode] = (backbone, heads)
        torch.save(dict(backbone=backbone.state_dict(), heads=[h.state_dict() for h in heads]),
                   os.path.join(ckpt_dir, f"{mode.lower().replace('-', '_')}.pt"))
        print(f"  {mode:12s} " + "  ".join(f"{dev}={100*p:.2f}%" for dev, p in zip(SOURCE_DEVICES, per)) + f"  ({ep} ep, {wall:.0f}s)", flush=True)

    mh_backbone, _ = shared["Multi-Head"]
    sh_backbone, sh_heads = shared["Single-Head"]

    # ---- transfer
    def transfer_net(strategy, best_src):
        """Fresh transfer model for a strategy; returns (net, trainable_mode)."""
        mk = lambda bb, hd: make_net(args.arch, copy.deepcopy(bb), hd).to(device)
        if strategy == "individual":
            return mk(indiv[best_src].backbone, build_head(args.arch)), "head"
        if strategy == "individual_full":
            # the best source model with ITS OWN trained head: the only genuinely zero-shot
            # prediction an Individual backbone can make (the paper's `individual` row pairs
            # the frozen backbone with a fresh random head, so its N=0 entry is not a prediction)
            return mk(indiv[best_src].backbone, copy.deepcopy(indiv[best_src].head)), "head"
        if strategy == "multi_head":
            return mk(mh_backbone, build_head(args.arch)), "head"
        if strategy == "single_head_base":
            return mk(sh_backbone, build_head(args.arch)), "head"
        if strategy == "single_head_full":
            return mk(sh_backbone, copy.deepcopy(sh_heads[0])), "head"
        if strategy == "partial_backbone":
            return mk(sh_backbone, copy.deepcopy(sh_heads[0])), "partial"
        if strategy == "full_finetune":
            return mk(sh_backbone, copy.deepcopy(sh_heads[0])), "full"
        if strategy == "scratch":
            return build_net(args.arch, s).to(device), "full"
        raise ValueError(strategy)

    STRATEGIES = ["individual", "individual_full", "multi_head", "single_head_base", "single_head_full",
                  "scratch", "partial_backbone", "full_finetune"]

    for target in TARGET_DEVICES:
        tr_in, tr_out, te_in, te_out = data[target]
        _, test_loader = loaders(tr_in, tr_out, te_in, te_out)

        # zero-shot of every Individual source backbone + fresh head (paper's selection rule)
        zs = {}
        for src in SOURCE_DEVICES:
            net = make_net(args.arch, copy.deepcopy(indiv[src].backbone), build_head(args.arch)).to(device)
            zs[src] = test_rel_l2(net, test_loader, device)
        best_src = min(zs, key=zs.get)
        log["zero_shot_all_sources"].append(dict(target=target, per_source=zs, best_source=best_src,
                                                 mean_over_sources=float(np.mean(list(zs.values())))))
        print(f"  target {target}: best zero-shot source {best_src} ({100*zs[best_src]:.1f}%), mean over sources {100*np.mean(list(zs.values())):.1f}%", flush=True)

        for budget in BUDGETS:
            for strategy in STRATEGIES:
                if strategy == "scratch" and budget == 0:
                    continue
                net, mode = transfer_net(strategy, best_src)
                n_trainable = set_trainable(net, mode, args.arch)
                if budget == 0:
                    rel, ep, wall = test_rel_l2(net, test_loader, device), 0, 0.0
                else:
                    tr_loader, _ = loaders(tr_in, tr_out, te_in, te_out, n_finetune=budget)
                    rel, ep, wall = fit(net, tr_loader, test_loader, device, xfer_hp, f"{target}/{strategy}/N{budget}")
                rec = dict(target=target, strategy=strategy, budget=budget, source=best_src, rel_l2=rel,
                           epochs=ep, wall_s=wall, n_trainable=n_trainable, n_params=n_params(net),
                           metrics=evals[target].evaluate(net, device))
                log["transfer"].append(rec)
                print(f"    N={budget:>4d} {strategy:18s} rel_l2={100*rel:7.2f}%  trainable={n_trainable:>9d}  {wall:6.1f}s", flush=True)

        with open(os.path.join(out_dir, f"{args.arch}_seed{args.seed}.json"), "w") as f:
            json.dump(log, f, indent=1)

    with open(os.path.join(out_dir, f"{args.arch}_seed{args.seed}.json"), "w") as f:
        json.dump(log, f, indent=1)
    print(f"[{args.arch} seed {args.seed}] done -> results/raw/campaign/{args.arch}_seed{args.seed}.json", flush=True)


if __name__ == "__main__":
    main()
