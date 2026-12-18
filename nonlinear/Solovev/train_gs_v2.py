#!/usr/bin/env python3
"""
Training / transfer driver for the gs_v2 Grad-Shafranov dataset.
One invocation = ONE architecture x ONE seed.  Resumable: kill it at any time and re-run
the same command; every completed unit is already on disk and is skipped.

    python Solovev/train_gs_v2.py --arch FNO --seed 0 --smoke            # ~1-2 min pipeline check
    python Solovev/train_gs_v2.py --arch FNO --seed 0                    # full run (20k pretrain)
    python Solovev/train_gs_v2.py --arch NOMAD --seed 0 --id_train data/gs_v2_id100k/id_train.h5 --n_train 50000 --out_tag n50k
    python Solovev/train_gs_v2.py --config configs/exp/train_gs_v2_default.json --arch MLP --seed 1

See docs/TRAINING_gs_v2.md for the user guide and docs/notes/gs_v2_dataset_README.md for the data.

PIPELINE (each bullet = independent, individually-saved "units")
  1. pretrain   on the first --n_train samples of --id_train; evaluate on id_test; save checkpoint
  2. anchors    zero-shot on the is_test samples of anchors.h5, reported per device
  3. per target in {interp, neg_delta, low_aspect, high_kappa, high_delta, fp_shift}:
       zero-shot (N=0) on <target>_test, then for each draw x N in {10,100,1000} x strategy
       {scratch, head_only, partial_backbone, full_finetune}: fit on the STORED nested subset
       subsets/draw{d}/N{n} of <target>_adapt.h5, evaluate on <target>_test.
     The same subset indices are used for scratch and for every pretrained strategy.
     Opt-in (RUN_PLAN P1): strategy new_head (fresh head on the frozen pretrained backbone), and any other
     N (e.g. 30, 300), rebuilt from the generator's nested permutation (subset_rows). N = pool size (2500)
     runs scratch only.

ARCHITECTURES  MLP, FNO, WNO, MIONet, NOMAD  (builders, head/backbone split and the four
  trainable-parameter strategies are imported from campaign_core.py).
  SP2GNO is deliberately NOT supported: it needs per-device precomputed graph tensors
  (*_edge_ind.pt, *_U.pt, ...), which do not exist for gs_v2's per-sample (R, Z) boxes.

INPUTS (design choices)
  Every gs_v2 sample has its own R, Z box, so every model sees R and Z (never only the bare array).
  Grid models (MLP pointwise, FNO, WNO): (B, s, s, 11) with channels
        0-7  scalars broadcast as constant channels:  epsilon, kappa, delta, alpha_p, alpha_f,
                                                       beta_p_exponent, beta_f, f_p
        8    R   9 Z   (this sample's own coordinates)      10 plasma mask (1 inside, 0 outside)
  MIONet / NOMAD: the 8 scalars go to the branch nets (profile branch = alpha_p, alpha_f,
  beta_p_exponent, beta_f, f_p; geometry branches = epsilon, kappa, delta), (R, Z) go to the trunk.
  They do NOT see the mask (it is a function of epsilon, kappa, delta, R, Z and must be learned).
  Excluded on purpose: q95_target (does not affect psi) and params/poloidal_beta (a derived
  diagnostic, NOT the profile exponent; the exponent is params/beta_p_exponent).
  NORMALIZATION: statistics are computed on the pretraining set ONLY (the first n_train samples;
  for --pretrain_source anchor/id_random arms, the P1 pretraining set, see P1_NORM_N) and saved inside the checkpoint and the JSON; every target reuses them (nothing is re-fit on a
  target).  Scalars: z-score per scalar.  R and Z: one global mean/std each (not per sample, which
  would erase the physical box size).  psi: divided by one global RMS, NOT shifted (psi = 0 outside
  the plasma must stay 0).  All reported errors are on DE-normalized psi, float64.

SPLIT OF HYPERPARAMETERS (reused from campaign_core.TRAIN / XFER)
  pretrain: Adam lr 1e-3, wd 1e-5, StepLR(10, 0.5), batch 32, 150 epochs
  adapt   : Adam lr 1e-2, wd 1e-6, StepLR(10, 0.5), batch min(32, N), 100 epochs
  DEVIATION from campaign_core.fit: the old loop restored the checkpoint with the lowest error on the
  TEST set (selection on the reported set).  Here the model after the LAST epoch is used (the
  StepLR schedule has decayed to ~0 by then); id_test is only logged every --eval_every epochs as
  a monitor and never selects anything.  Fits that go non-finite are rolled back to the last
  finite epoch and flagged diverged=true instead of crashing the run.
  No parameter in these architectures is a frequency/bandwidth/geometry scale, so one Adam group
  with weight decay is used, as in the campaign.  All math is fp32 (no autocast).

METRICS (every evaluation)
  Per-sample relative L2 of psi on the full grid (rel_l2_full) and inside the plasma mask
  (rel_l2_mask); mean/median/std/p90/max; also split by params/in_operating_range.  For interp
  (and all zero-shot evaluations) per-sample errors are stored next to interp_box_distance.
  Physics metrics, computed on the s x s subsampled grid per sample with that sample's own R, Z, mask
  using the primitives of physics_metrics.py: gs_residual (5-point stencil, bulk nodes only =
  gs_residual_bulk; plus all-interior gs_residual), bc_error, B_R / B_Z relative L2, magnetic-axis
  error (in minor radii), Shafranov-shift error, up-down asymmetry.  physics_metrics.gs_residual
  itself uses the OLD (v1) profile family, so the v2 source term
  R^2 c_p (1-x^alpha_p)^beta_p + c_f (1-x^alpha_f)^beta_f, x = 1 - psi/psi_axis(pred) is implemented
  here (_source_v2), using the stored c_p, c_f.  It is checked against the reference solution:
  the same metrics on the TRUE field are the discretization floor and are stored under
  eval_sets.<name>.physics_floor (about 5e-5 at 129^2, about 6e-3 at 33^2) -- compare predictions
  against that floor, not against zero.
  TODO (not implemented): div_B (non-discriminative, demoted in the manuscript), q-profile /
  li / beta_p of the predicted field (needs the solver's flux-surface machinery).

OUTPUTS
  results/raw/gs_v2/<arch>_seed<seed>[_<tag>].json      written atomically after EVERY unit
  checkpoints/gs_v2/<arch>_seed<seed>[_<tag>]/pretrain.pt  (+ pretrain_last.pt while training)
"""

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
import zlib
from datetime import datetime, timezone

import h5py
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from campaign_core import (ARCHS, COORDINATE_BASED, DEEPONET, TRAIN, XFER, WIDTH, BATCH,  # noqa: E402
                           Net, build_backbone, build_head, set_trainable, n_params)
from models_deeponet_adapters import (MIONetBackbone, NOMADBackbone, DeepONetNet,  # noqa: E402
                                      MIONetHead, NOMADHead)
import physics_metrics as pm  # noqa: E402

SCHEMA = "train_gs_v2/1"
TARGETS = ["interp", "neg_delta", "low_aspect", "high_kappa", "high_delta", "fp_shift"]
STRATEGIES = ["scratch", "new_head", "head_only", "partial_backbone", "full_finetune"]
DEFAULT_STRATEGIES = ["scratch", "head_only", "partial_backbone", "full_finetune"]   # pre-extension default
STRATEGY_MODE = {"scratch": "full", "new_head": "head", "head_only": "head", "partial_backbone": "partial",
                 "full_finetune": "full"}
STORED_BUDGETS = (10, 100, 1000)      # nested subsets stored in every <target>_adapt.h5
# RUN_PLAN P0b: adapt-lr tuning (--tune). Fits on the draw-0 subsets, scored on validation rows
# perm[1000:1250] of the draw-0 permutation of <target>_adapt.h5 (outside every N <= 1000 subset of draw 0).
# <target>_test is never read.
TUNE = dict(draw=0, budgets=[10, 100], val_rows=[1000, 1250], lrs=[1e-2, 3e-3, 1e-3, 3e-4, 1e-4],
            criterion="per strategy: mean over the 6 targets x budgets of the validation rel_l2_full mean "
                      "(a fit with non-finite validation errors counts as +inf); lowest wins, ties go to the larger lr")
# NOTE: the profile exponent is params/beta_p_exponent -- NOT params/poloidal_beta (a diagnostic).
SCALAR_KEYS = ["epsilon", "kappa", "delta", "alpha_p", "alpha_f", "beta_p_exponent", "beta_f", "f_p"]
PROFILE_IDX = [3, 4, 5, 6, 7]         # alpha_p, alpha_f, beta_p_exponent, beta_f, f_p  -> MIONet/NOMAD profile branch
CH_R, CH_Z, CH_MASK, N_CH = 8, 9, 10, 11
PHYS_KEYS = ["c_p", "c_f", "alpha_p", "alpha_f", "beta_p_exponent", "beta_f"]
META_KEYS = ["in_operating_range", "interp_box_distance", "is_reference", "psi_axis"]

DEFAULTS = dict(
    arch=None, seed=0, id_train=None, n_train=20000, data_dir="data/gs_v2", subsample=4,
    targets=TARGETS, draws=[0, 1, 2, 3, 4], budgets=list(STORED_BUDGETS), strategies=DEFAULT_STRATEGIES,
    epochs_pretrain=TRAIN["epochs"], epochs_adapt=XFER["epochs"], device="auto", out_tag="", smoke=False,
    batch=BATCH, eval_every=10, ckpt_every=5, max_eval=None, verify_sha=False, no_physics=False, preflight=False,
    out_dir="results/raw/gs_v2", ckpt_dir="checkpoints/gs_v2",
    pretrain_hp=dict(lr=TRAIN["lr"], wd=TRAIN["wd"], step=TRAIN["step"], gamma=TRAIN["gamma"]),
    adapt_hp=dict(lr=XFER["lr"], wd=XFER["wd"], step=XFER["step"], gamma=XFER["gamma"]),
    # ---- extensions (every default reproduces the pre-extension behaviour)
    pretrain_only=False,
    adapt_hp_strategy={},            # {"head_only": {"lr": 1e-3}, ...}: per-strategy overrides of adapt_hp
    pretrain_source="id_train",      # id_train | anchor:<DEVICE> | id_random:<K>
    width=None,                      # RUN_PLAN P3 capacity sweep: hidden width of MIONet/NOMAD/POD_MLP (None = default)
    symmetry="none",                 # RUN_PLAN P5 up-down symmetry ablation arm (see SYMMETRY_ARMS)
    residual_loss=0.0,               # RUN_PLAN P5 residual-loss arm: weight lambda of gs_residual_loss (0 = off)
    multi_head=False,                # RUN_PLAN P2c: one head per ID5 device (needs --pretrain_source anchors5)
    tune=False, tune_lrs=TUNE["lrs"],   # RUN_PLAN P0b lr tuning on validation rows (see TUNE)
)
# RESUME IDENTITY, split in two (docs/TRAINING_gs_v2.md, "Pretrain reuse"):
#  * PRETRAIN_KEYS define the backbone.  A JSON / pretrain.pt is reused iff these agree.  A key that is
#    absent from an older JSON is compared against PRETRAIN_DEFAULTS (so pre-extension runs still resume).
#  * everything about adaptation (epochs_adapt, adapt_hp, adapt_hp_strategy, ...) is the ADAPT PROTOCOL.
#    It never enters the pretrain identity; instead it is hashed into `adapt_id` (adapt_protocol()), which is
#    part of every fit key.  Changing it therefore neither retrains the backbone nor mixes old and new fits.
PRETRAIN_KEYS = ["arch", "seed", "subsample", "n_train", "batch", "epochs_pretrain", "pretrain_hp", "smoke",
                 "max_eval", "pretrain_source", "width", "symmetry", "residual_loss", "multi_head"]
PRETRAIN_DEFAULTS = dict(pretrain_source="id_train", width=None, symmetry="none", residual_loss=0.0, multi_head=False)
IDENTITY_KEYS = PRETRAIN_KEYS       # kept name for importers
ADAPT_KEYS = ["epochs_adapt", "adapt_hp", "adapt_hp_strategy", "batch"]


# =============================================================================== utilities
def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def clean(o):
    """JSON-safe: numpy -> python, non-finite float -> None."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def atomic_write(path, writer):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)       # atomic: a kill leaves either the old or the new file, never half of one


def abs_path(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def sha256_file(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def git_info():
    def run(*a):
        return subprocess.check_output(["git", *a], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    try:
        return dict(git_sha=run("rev-parse", "HEAD"),
                    git_dirty=bool(run("status", "--porcelain", "--untracked-files=no")))
    except Exception:       # noqa: BLE001  (no git / not a checkout: still run, but say so)
        return dict(git_sha="unknown", git_dirty=None)


def unit_seed(base, key):
    """Seed of one fit, independent of execution order -> a resumed run reproduces an uninterrupted one."""
    return (zlib.crc32(f"{base}|{key}".encode()) & 0x7FFFFFFF)


def subset_rows(S, draw, N):
    """Sorted pool rows of the few-shot subset (draw, N) of an _adapt split S.

    Stored subsets (N = 10/100/1000) are returned as is. Any other N <= pool size is rebuilt from the
    generator's permutation (generate_gs_dataset_v2: default_rng([SEED, split index, draw]).permutation),
    so it is nested with the stored ones: N=30 contains N=10, N=300 contains N=100, N=pool is the whole pool.
    Before using the permutation, every stored subset of the draw is checked to be a prefix of it."""
    stored = S.subsets[f"draw{draw}"]
    if f"N{N}" in stored:
        return stored[f"N{N}"]
    if not 0 < N <= S.n:
        sys.exit(f"budget N={N} is outside 1..{S.n} (pool size of {S.attrs.get('split')})")
    return np.sort(draw_permutation(S, draw)[:N])


def draw_permutation(S, draw):
    """The generator's permutation of the pool rows for one draw of an _adapt split S, checked against the
    stored subsets (each must be its sorted prefix)."""
    from generate_gs_dataset_v2 import SEED, SPLITS      # lazy: only needed for non-stored rows
    split = S.attrs["split"]
    perm = np.random.default_rng([SEED, list(SPLITS).index(split), draw]).permutation(S.n)
    for k, rows in S.subsets[f"draw{draw}"].items():
        if not np.array_equal(np.sort(perm[:len(rows)]), rows):
            sys.exit(f"cannot rebuild subsets of {split}: stored draw{draw}/{k} is not a prefix of the "
                     "generator permutation (dataset regenerated with different settings?)")
    return perm


def validation_rows(S, draw=TUNE["draw"], lo=TUNE["val_rows"][0], hi=TUNE["val_rows"][1]):
    """Sorted pool rows perm[lo:hi] of the draw's permutation: the --tune validation set. Disjoint from every
    subset (draw, N <= lo) by construction; checked against the stored ones."""
    rows = np.sort(draw_permutation(S, draw)[lo:hi])
    for k, sub_rows in S.subsets[f"draw{draw}"].items():
        if len(sub_rows) <= lo:
            assert not np.intersect1d(rows, sub_rows).size, f"validation rows overlap stored subset draw{draw}/{k}"
    return rows


def adapt_hp_for(cfg, strategy):
    """Effective adaptation hyperparameters of one strategy: adapt_hp updated by adapt_hp_strategy[strategy]."""
    hp = dict(cfg["adapt_hp"])
    hp.update(cfg.get("adapt_hp_strategy", {}).get(strategy, {}))
    return hp


def adapt_protocol(cfg):
    """(adapt_id, protocol dict).  The protocol is everything about HOW adaptation is done (not WHICH units
    are run).  adapt_id is "" for the standard protocol (campaign XFER defaults, no overrides) so those fit keys
    keep their historical form; any other protocol gets '@<8 hex of the protocol hash>' appended to every fit key."""
    proto = {k: cfg[k] for k in ADAPT_KEYS}
    proto = json.loads(json.dumps(clean(proto), sort_keys=True))
    std = json.loads(json.dumps(clean(dict(epochs_adapt=XFER["epochs"], adapt_hp=DEFAULTS["adapt_hp"],
                                           adapt_hp_strategy={}, batch=BATCH)), sort_keys=True))
    if proto == std:
        return "", proto
    return "@" + hashlib.sha256(json.dumps(proto, sort_keys=True).encode()).hexdigest()[:8], proto


# =============================================================================== data
class Split:
    """One h5 split at one subsample, subsampled WHILE READING. Arrays indexed [sample, i_R, j_Z]."""
    pass


def read_split(path, sub, n=None, rows=None, chunk=1000, with_phys=True):
    """Read `psi, mask, R, Z` + scalars + metadata, subsampled `[::sub]` per chunk (a 129^2 array of
    the whole file is never materialized).  `n`: first n samples; `rows`: sorted explicit row ids."""
    S = Split()
    with h5py.File(path, "r") as f:
        total = f["psi"].shape[0]
        sel = np.arange(total) if rows is None else np.asarray(rows)
        if n is not None:
            sel = sel[:n]
        if len(sel) == 0:
            raise ValueError(f"{path}: empty selection")
        assert np.all(np.diff(sel) > 0), "rows must be sorted and unique"
        lo, hi = int(sel[0]), int(sel[-1]) + 1
        psi, mask, R, Z = [], [], [], []
        for a in range(lo, hi, chunk):
            b = min(a + chunk, hi)
            r = sel[(sel >= a) & (sel < b)] - a
            if len(r) == 0:
                continue
            psi.append(f["psi"][a:b, ::sub, ::sub][r])
            mask.append(f["mask"][a:b, ::sub, ::sub][r])
            R.append(f["R"][a:b, ::sub][r])
            Z.append(f["Z"][a:b, ::sub][r])
        S.psi = torch.from_numpy(np.concatenate(psi).astype(np.float32))
        S.mask = torch.from_numpy(np.concatenate(mask).astype(bool))
        S.R64, S.Z64 = np.concatenate(R).astype(np.float64), np.concatenate(Z).astype(np.float64)
        def rd(ds):      # one contiguous read + in-memory pick (h5py fancy indexing with 1e5 ids is very slow)
            return ds[lo:hi][sel - lo]
        p = {k: rd(f["params/" + k]) for k in set(SCALAR_KEYS + META_KEYS + (PHYS_KEYS if with_phys else []))}
        S.scal = torch.from_numpy(np.stack([p[k] for k in SCALAR_KEYS], 1).astype(np.float32))
        S.meta = {k: p[k] for k in p}
        S.sel = sel
        S.names = rd(f["device"]).astype(str) if "device" in f else None
        S.is_test = rd(f["is_test"]).astype(bool) if "is_test" in f else None
        S.subsets = ({d: {nn_: f["subsets"][d][nn_][:] for nn_ in f["subsets"][d]} for d in f["subsets"]}
                     if "subsets" in f else None)
        S.attrs = {k: (v.item() if hasattr(v, "item") else v) for k, v in f.attrs.items()
                   if k in ("version", "split", "git_sha", "config_hash", "git_dirty", "scale", "anchor_regions")}
    S.n, S.s = S.psi.shape[0], S.psi.shape[1]
    return S


def to_device(S, device, limit_bytes=3 << 30):
    """Move tensors to the GPU when they fit (keeps the batch loop free of host->device copies)."""
    size = S.psi.numel() * 4 + S.mask.numel() + S.scal.numel() * 4
    S.R_t = torch.from_numpy(S.R64.astype(np.float32))
    S.Z_t = torch.from_numpy(S.Z64.astype(np.float32))
    S.on = device if (device.type != "cpu" and size < limit_bytes) else torch.device("cpu")
    for k in ("psi", "mask", "scal", "R_t", "Z_t"):
        setattr(S, k, getattr(S, k).to(S.on))
    return S


class Norm:
    """Normalization statistics from the PRETRAINING set only."""
    def __init__(self, d):
        self.d = d

    @staticmethod
    def fit(S):
        sc = S.scal.double()
        std = sc.std(0)
        std = torch.where(std > 1e-8, std, torch.ones_like(std))
        R, Z = torch.from_numpy(S.R64), torch.from_numpy(S.Z64)
        return Norm(dict(scal_mean=sc.mean(0).tolist(), scal_std=std.tolist(),
                         R_mean=float(R.mean()), R_std=float(R.std()), Z_mean=float(Z.mean()), Z_std=float(Z.std()),
                         psi_scale=float(S.psi.double().pow(2).mean().sqrt()), keys=SCALAR_KEYS,
                         n_samples=S.n, source="pretraining set only"))

    def tensors(self, device):
        d = self.d
        return dict(sm=torch.tensor(d["scal_mean"], dtype=torch.float32, device=device),
                    ss=torch.tensor(d["scal_std"], dtype=torch.float32, device=device))


def build_input(S, rows, norm, nt):
    """(B, s, s, 11) float32 on S.on for the given row positions (built on the fly: never stored)."""
    d = norm.d
    sc = (S.scal[rows] - nt["sm"].to(S.on)) / nt["ss"].to(S.on)                   # (B, 8)
    B, s = sc.shape[0], S.s
    R = ((S.R_t[rows] - d["R_mean"]) / d["R_std"])[:, :, None].expand(B, s, s)    # varies along i_R
    Z = ((S.Z_t[rows] - d["Z_mean"]) / d["Z_std"])[:, None, :].expand(B, s, s)    # varies along j_Z
    m = S.mask[rows].float()
    cst = sc[:, None, None, :].expand(B, s, s, sc.shape[1])
    return torch.cat([cst, R[..., None], Z[..., None], m[..., None]], dim=-1)


# =============================================================================== models
def _split_gs(x):
    """(B, s, s, 11) -> trunk coords (B, N, 2), profile scalars (B, 5), eps/kappa/delta (B, 1) each."""
    shape = x.shape[1:-1]
    flat = x.reshape(x.shape[0], -1, x.shape[-1]).float()
    first = flat[:, 0, :]           # scalars are constant over the grid: read them at the first point
    return (flat[..., CH_R:CH_Z + 1], first[:, PROFILE_IDX], first[:, 0:1], first[:, 1:2], first[:, 2:3], shape)


class GSMIONetBackbone(MIONetBackbone):
    """models_deeponet_adapters.MIONetBackbone with the gs_v2 input layout: profile branch takes
    5 scalars (alpha_p, alpha_f, beta_p_exponent, beta_f, f_p) instead of the v1 6."""
    def __init__(self, hidden_dim=128):
        super().__init__(hidden_dim)
        self.base.branch_net_a = self.base.build_mlp(len(PROFILE_IDX), hidden_dim, hidden_dim, 4 - 1)

    def forward(self, x):
        coords, a, e, k, d, shape = _split_gs(x)
        trunk, fa, fe, fk, fd = self.base(coords, a, e, k, d)
        return trunk, fa, fe, fk, fd, shape


class GSNOMADBackbone(NOMADBackbone):
    def __init__(self, hidden_dim=128):
        super().__init__(hidden_dim)
        self.base.branch_net_a = self.base.build_mlp(len(PROFILE_IDX), hidden_dim, hidden_dim, 3)

    def forward(self, x):
        coords, a, e, k, d, shape = _split_gs(x)
        trunk, branch = self.base(coords, a, e, k, d)
        return trunk, branch, shape


class _Stats:
    """training-diagnostics stats() for the wrapper: collapse (pred_std ~ 0) and input scale."""
    @torch.no_grad()
    def stats(self, x):
        was = self.training
        self.eval()
        pred = self(x)
        self.train(was)
        return {"pred_std": pred.std().item(), "pred_abs_mean": pred.abs().mean().item(),
                "x_norm": x.float().norm(dim=-1).mean().item()}


class GSNet(_Stats, Net):
    pass


class GSDeepONet(_Stats, DeepONetNet):
    pass


@torch.no_grad()
def calibrate_output_scale(net, s, target_std=1.0):
    """MIONet multiplies FOUR branch features; with PyTorch's default init the initial output has
    std ~1e-5, so the first-layer gradients are ~1e-7 of the weights (training-diagnostics
    preflight flags them FROZEN and the network starts as a constant).  Rescale the five head
    Linear layers (weights AND biases, by the same factor, so the map stays homogeneous) so that
    the initial prediction std on a fixed random probe is target_std (the normalized psi has RMS 1).
    This is an initialization change only; the architecture and parameter count are untouched,
    and it differs from the Sept-12 campaign's MIONet init."""
    gen = torch.Generator().manual_seed(1234)
    probe = torch.randn(16, s, s, N_CH, generator=gen)
    dev = next(net.parameters()).device
    layers = [net.head.trunk_layer, net.head.branch_layer_a, net.head.branch_layer_e,
              net.head.branch_layer_k, net.head.branch_layer_d]
    for _ in range(3):            # biases make the map only approximately homogeneous: iterate
        std = net(probe.to(dev)).std().item()
        g = (target_std / max(std, 1e-30)) ** (1.0 / len(layers))
        for lin in layers:
            lin.weight.mul_(g); lin.bias.mul_(g)
    return net


PRETRAIN_SOURCE_SEED = 20261006   # id_random row sampling (same constant as the dataset generator / WIP branch)

# RUN_PLAN P2c (owner decision 2026-10-10): multi-head pretraining on the 5 ID-box anchors, the paper's device protocol.
ID5 = ["DIII_D_0", "DIII_D_1", "DIII_D_ITER_Like_0", "ITER", "ITER_reactor"]   # head index = position in this list
ANCHOR_TARGETS = ["KSTAR", "NSTX", "Spheromak"]       # out-of-box anchors used as targets ("anchor:<DEVICE>")
ID_BOX_WIDTH = dict(epsilon=0.25, kappa=1.0, delta=0.55)   # generate_gs_dataset_v2.ID widths: the head-distance scale
P2C_SUBSET_SEED = 20261010                            # nested N-subsets of an anchor target's 1000 train rows
P2C_HEAD_TABLE = os.path.join(ROOT, "docs", "p2c_head_table.json")
MULTIHEAD = {"on": False}                             # --multi_head of this run (set in main once the norm is known)


def anchor_params(data_dir):
    """(epsilon, kappa, delta) of every anchor device (constant per device)."""
    with h5py.File(os.path.join(data_dir, "anchors.h5"), "r") as f:
        names = f["device"][:].astype(str)
        P = {k: f["params/" + k][:] for k in ("epsilon", "kappa", "delta")}
    return {d: tuple(float(P[k][names == d][0]) for k in ("epsilon", "kappa", "delta")) for d in sorted(set(names))}


def head_distance(a, b):
    return math.sqrt(sum(((x - y) / ID_BOX_WIDTH[k]) ** 2 for k, x, y in zip(("epsilon", "kappa", "delta"), a, b)))


def p2c_head_table(data_dir):
    """RUN_PLAN P2c existing-head choice, fixed before any evaluation: for each target, the ID5 anchor nearest to the
    centroid of the target's ADAPTATION pool in (epsilon, kappa, delta), each axis scaled by its ID-box width.
    Never uses test data."""
    A = anchor_params(data_dir)
    out = {}
    for t in TARGETS + [f"anchor:{d}" for d in ANCHOR_TARGETS]:
        if t.startswith("anchor:"):
            c = A[t.split(":", 1)[1]]
            src = "anchors.h5 train rows of the device (constant shape)"
        else:
            with h5py.File(os.path.join(data_dir, f"{t}_adapt.h5"), "r") as f:
                c = tuple(float(f["params/" + k][:].mean()) for k in ("epsilon", "kappa", "delta"))
            src = f"{t}_adapt.h5 (all pool rows)"
        dist = {d: head_distance(c, A[d]) for d in ID5}
        h = min(dist, key=dist.get)
        out[t] = dict(head=h, head_index=ID5.index(h), centroid=dict(zip(("epsilon", "kappa", "delta"), c)),
                      distances={d: round(v, 6) for d, v in dist.items()}, centroid_from=src)
    return out


def load_head_table(data_dir):
    """The committed table (docs/p2c_head_table.json), checked against a recomputation from the data."""
    if not os.path.exists(P2C_HEAD_TABLE):
        sys.exit(f"{P2C_HEAD_TABLE} is missing: run scripts/make_p2c_head_table.py and commit it before any P2c run")
    tab = json.load(open(P2C_HEAD_TABLE))["table"]
    now = p2c_head_table(data_dir)
    bad = {t: (tab.get(t, {}).get("head"), now[t]["head"]) for t in now if tab.get(t, {}).get("head") != now[t]["head"]}
    if bad:
        sys.exit(f"committed head table disagrees with the data: {bad}")
    return tab


class MultiHeadGSNet(nn.Module):
    """RUN_PLAN P2c multi-head model: one shared backbone, one head per ID5 device (as the original
    MultiHeadMultiDownstreamTask). Each sample is routed to the head of the ID5 anchor nearest to its
    (epsilon, kappa, delta) in ID-box-width units (input channels 0-2, normalized: the centers and scales are
    stored in normalized units). Pretraining samples sit exactly on an anchor, so each one uses its own device's
    head; other inputs (e.g. id_test) use the nearest head. Adaptation never uses this routing: it takes ONE head
    from the committed head table (single_head)."""
    def __init__(self, backbone, heads, centers, scales):
        super().__init__()
        self.backbone, self.heads = backbone, nn.ModuleList(heads)
        self.register_buffer("centers", centers)    # (5, 3) normalized
        self.register_buffer("scales", scales)      # (3,) ID-box widths in normalized units

    def route(self, x):
        g = x[:, 0, 0, 0:3].float()
        d = (((g[:, None, :] - self.centers[None]) / self.scales) ** 2).sum(-1)
        return d.argmin(1)

    def forward(self, x):
        h = self.backbone(x.float()).permute(0, 2, 3, 1)
        idx = self.route(x)
        out = torch.stack([hd(h) for hd in self.heads], 0)            # (K, B, s, s, 1)
        return out[idx, torch.arange(x.shape[0], device=x.device)]

    def single_head(self, k):
        return GSNet(self.backbone, self.heads[k], operator=True)


def multihead_buffers(norm):
    A = {d: v for d, v in anchor_params(MULTIHEAD["data_dir"]).items()}
    sm, ss = np.array(norm.d["scal_mean"][:3]), np.array(norm.d["scal_std"][:3])
    centers = torch.tensor([(np.array(A[d]) - sm) / ss for d in ID5], dtype=torch.float32)
    scales = torch.tensor([ID_BOX_WIDTH[k] for k in ("epsilon", "kappa", "delta")] / ss, dtype=torch.float32)
    return centers, scales
P1_NORM_N = 20000                  # P2a arms normalize with the P1 statistics: the first 20000 of <data_dir>/id_train.h5


def pretrain_rows(cfg, data_dir, id_train):
    """(h5 path, rows or None, description) of the pretraining set (RUN_PLAN P2a). rows=None means the
    first n_train samples of id_train (the default)."""
    src = cfg["pretrain_source"]
    if src == "id_train":
        return id_train, None, dict(kind="id_train", file=os.path.basename(id_train), rows=f"first {cfg['n_train']}")
    if src == "anchors5":                     # RUN_PLAN P2c: the 1000 train rows of each ID5 anchor (5000)
        a_path = os.path.join(data_dir, "anchors.h5")
        with h5py.File(a_path, "r") as f:
            names, test = f["device"][:].astype(str), f["is_test"][:].astype(bool)
        rows = np.nonzero(np.isin(names, ID5) & ~test)[0]
        if cfg["smoke"]:
            rows = np.sort(np.concatenate([np.nonzero((names == d) & ~test)[0][:cfg["n_train"] // 5] for d in ID5]))
        return a_path, rows, dict(kind="anchors5", devices=ID5, file="anchors.h5", n=len(rows),
                                  rows_sha=hashlib.sha256(rows.astype(np.int64).tobytes()).hexdigest()[:16])
    if src.startswith("anchor:"):
        dev = src.split(":", 1)[1]
        a_path = os.path.join(data_dir, "anchors.h5")
        with h5py.File(a_path, "r") as f:
            names, test = f["device"][:].astype(str), f["is_test"][:].astype(bool)
        rows = np.nonzero((names == dev) & ~test)[0]
        if len(rows) == 0:
            sys.exit(f"--pretrain_source {src}: no non-test anchor samples for {dev!r}; devices: {sorted(set(names))}")
        if cfg["smoke"]:
            rows = rows[:cfg["n_train"]]
        return a_path, rows, dict(kind="anchor", device=dev, file="anchors.h5", n=len(rows),
                                  rows_sha=hashlib.sha256(rows.astype(np.int64).tobytes()).hexdigest()[:16])
    K, pool_n = int(src.split(":", 1)[1]), cfg["n_train"]
    if cfg["smoke"]:
        K = min(K, pool_n)
    if K > pool_n:
        sys.exit(f"--pretrain_source {src} needs --n_train >= {K} (the pool is the first n_train of id_train)")
    rows = np.sort(np.random.default_rng([PRETRAIN_SOURCE_SEED, 77, cfg["seed"]]).choice(pool_n, size=K, replace=False))
    return id_train, rows, dict(kind="id_random", K=K, pool=f"first {pool_n} of {os.path.basename(id_train)}", n=K,
                                rows_sha=hashlib.sha256(rows.astype(np.int64).tobytes()).hexdigest()[:16])


POD_STATE = {}   # POD_MLP: the training-set basis (set by ensure_pod before any POD_MLP net is built)


def ensure_pod(cfg, id_train, norm, ck_dir, D):
    """POD_MLP basis (models_pod_mlp.fit_pod) of the first n_train id_train fields at 129x129, in the
    driver's normalized units. Computed once per pretraining configuration and saved as <ck_dir>/pod.pt;
    re-used (and checked) on resume. Recorded in the JSON under 'pod'."""
    from models_pod_mlp import fit_pod, POD_EV, POD_RMAX, POD_WIDTH, POD_DEPTH
    path = os.path.join(ck_dir, "pod.pt")
    src_path, src_rows, src_info = pretrain_rows(cfg, abs_path(cfg["data_dir"]), id_train)
    key = dict(id_train=os.path.basename(id_train), n_train=cfg["n_train"], psi_scale=float(norm.d["psi_scale"]),
               ev=POD_EV, r_max=POD_RMAX, pretrain_source=cfg["pretrain_source"], rows=src_info.get("rows_sha"))
    if os.path.exists(path):
        pod = torch.load(path, map_location="cpu", weights_only=False)
        if pod.get("key") != key:
            sys.exit(f"{path} was built for {pod.get('key')}, not {key}; delete it to rebuild")
    else:
        t0 = time.time()
        S1 = (read_split(id_train, 1, n=cfg["n_train"], with_phys=False) if src_rows is None
              else read_split(src_path, 1, rows=src_rows, with_phys=False))      # the arm's own pretraining set
        F = S1.psi.reshape(S1.n, -1)
        del S1
        F = (F.double() if F.numel() < 5e8 else F) / float(norm.d["psi_scale"])
        pod = fit_pod(F, POD_EV, POD_RMAX)
        pod["key"] = key
        del F
        atomic_write(path, lambda f: torch.save(pod, f))
        log(f"POD basis: r={pod['r']} explained variance {pod['explained_variance']:.8f} ({time.time() - t0:.0f}s) -> {path}")
    POD_STATE["pod"] = pod
    D["pod"] = dict(r=pod["r"], explained_variance=pod["explained_variance"], ev_threshold=pod["ev_threshold"],
                    r_max=pod["r_max"], n_fit=pod["n_fit"], file=os.path.relpath(path, ROOT), sha256=sha256_file(path),
                    width=arch_width("POD_MLP"), depth=POD_DEPTH, centred=True, resolution=129,
                    loss="per-sample relative L2 of the decoded field on the training grid (as every arch)")
    return pod


# RUN_PLAN P5 up-down symmetry ablation (--symmetry). Every gs_v2 boundary is midplane-symmetric and every
# training grid is symmetric about Z = 0 (Z[j] = -Z[s-1-j]), so the reflection Z -> -Z is the array flip along
# the Z axis (dim 2 of the (B, s, s, C) input and of the (B, s, s[, 1]) field). The equilibria themselves are
# symmetric, so a reflected target equals the target.
#   reflect_aug  every training batch (pretraining AND adaptation): each sample's input and target are flipped
#                along Z with probability 1/2 (seeded per epoch). For a coordinate model (MIONet, NOMAD) the
#                flip only permutes the query points of a symmetric sample, so this arm equals the baseline up
#                to batch randomness; for a grid operator (FNO) the flipped input array is a different input.
#   sym_out      output symmetrization: u <- (u + flip_Z(u)) / 2 (exactly symmetric on the training grid).
#   bc_mask      boundary enforcement: u <- u * mask (psi = 0 outside the plasma and on the boundary, exactly).
# The model's parameters and state_dict keys are unchanged (the forward is wrapped through a subclass).
# The fourth arm of RUN_PLAN P5, a residual-based loss term, is NOT implemented: its weight and source
# definition are open questions (issue #1).
SYMMETRY_ARMS = ("none", "reflect_aug", "sym_out", "bc_mask")
RESIDUAL = {"lam": 0.0}       # --residual_loss of this run (set in main)


def gs_residual_loss(u, y, S, r, norm):
    """RUN_PLAN P5 residual-loss arm. DROPPED by the owner (2026-10-09: physics-guided losses are out of the study's
    scope); kept, unused, because it is tested and default-off. Definition (the default proposed on issue #1 Q5). Per sample,
    || Delta* psi - (R^2 A_p(x) + A_F(x)) ||_bulk / || source of the TRUE field ||_bulk, mean over the batch, with
      psi   = u * psi_scale, the de-normalized prediction (B, s, s);
      Delta* by the 3-point stencils of physics_metrics.laplace_star (the sample's own uniform R, Z);
      x     = 1 - psi / psi_a with the sample's TRUE psi_a (params/psi_axis) and stored c_p, c_f, profile
              exponents, as physics_one's v2 source;
      bulk  = interior nodes whose 5-point stencil is interior (physics_metrics.bulk_mask), i.e. gs_residual_bulk.
    The source is DETACHED (stop-gradient): (1 - x^a)^b has unbounded derivatives at x = 0 and 1, so the
    gradient flows only through the linear operator Delta*. The denominator is the source of the TRUE field y
    (normalized like u): with the prediction's own source, a near-zero early prediction gives x = 1 everywhere,
    a zero source and an unbounded ratio. For the true field the value equals physics_one's gs_residual_bulk
    with psi_a = the stored axis value. Even the exact field has a bulk residual of ~6e-3 at 33x33."""
    if not hasattr(S, "phys_t"):
        S.phys_t = {k: torch.as_tensor(np.asarray(S.meta[k], dtype=np.float32), device=S.on)
                    for k in ("c_p", "c_f", "alpha_p", "beta_p_exponent", "alpha_f", "beta_f", "psi_axis")}
    dev = u.device
    g = {k: v[r].to(dev)[:, None, None] for k, v in S.phys_t.items()}
    psi = u * float(norm.d["psi_scale"])
    R, Z = S.R_t[r].to(dev), S.Z_t[r].to(dev)
    dR, dZ = (R[:, 1] - R[:, 0])[:, None, None], (Z[:, 1] - Z[:, 0])[:, None, None]
    c = psi[:, 1:-1, 1:-1]
    lap = ((psi[:, 2:, 1:-1] - 2 * c + psi[:, :-2, 1:-1]) / dR ** 2
           - (psi[:, 2:, 1:-1] - psi[:, :-2, 1:-1]) / (2 * dR) / R[:, 1:-1, None]
           + (psi[:, 1:-1, 2:] - 2 * c + psi[:, 1:-1, :-2]) / dZ ** 2)
    def source(field):
        x = (1.0 - field / g["psi_axis"]).clamp(0.0, 1.0)
        return (R[:, 1:-1, None] ** 2 * g["c_p"] * (1.0 - x ** g["alpha_p"]) ** g["beta_p_exponent"]
                + g["c_f"] * (1.0 - x ** g["alpha_f"]) ** g["beta_f"])
    with torch.no_grad():
        src = source(c)
        m = S.mask[r].to(dev)
        b = m[:, 1:-1, 1:-1] & m[:, 2:, 1:-1] & m[:, :-2, 1:-1] & m[:, 1:-1, 2:] & m[:, 1:-1, :-2]
        bf = b.to(psi.dtype)
        src_true = source((y * float(norm.d["psi_scale"]))[:, 1:-1, 1:-1].to(psi.dtype))
        den = torch.sqrt((src_true ** 2 * bf).flatten(1).sum(1)).clamp_min(1e-30)
    num = torch.sqrt((((lap - src) ** 2) * bf).flatten(1).sum(1) + 1e-30)
    return (num / den).mean()
SYMMETRY = {"mode": "none"}   # --symmetry of this run (set in main)


class _SymOut:
    def forward(self, x):
        u = super().forward(x)
        return 0.5 * (u + u.flip(2))


class _BCMask:
    def forward(self, x):
        return super().forward(x) * x[..., CH_MASK:CH_MASK + 1].to(dtype=torch.float32)


_SYM_CLASSES = {}


def apply_symmetry(net, mode):
    """Wrap net's forward for the output-side arms (sym_out, bc_mask); no-op otherwise."""
    mix = {"sym_out": _SymOut, "bc_mask": _BCMask}.get(mode)
    if mix is None:
        return net
    base = type(net)
    key = (mix, base)
    if key not in _SYM_CLASSES:
        _SYM_CLASSES[key] = type(f"{base.__name__}_{mode}", (mix, base), {})
    net.__class__ = _SYM_CLASSES[key]
    return net


WIDTH_ARCHS = ("MIONet", "NOMAD", "POD_MLP")   # archs that take --width
ARCH_WIDTH = {}   # --width of this run (set in main); absent = the default width


def arch_width(arch):
    from models_pod_mlp import POD_WIDTH
    return ARCH_WIDTH.get(arch) or (POD_WIDTH if arch == "POD_MLP" else WIDTH)


def build_net(arch, s):
    """Fresh randomly-initialized (backbone, head) network for the gs_v2 input layout (with the run's
    --symmetry output wrapper, if any)."""
    if MULTIHEAD["on"]:
        return MultiHeadGSNet(build_backbone(arch, s), [build_head(arch) for _ in ID5], *MULTIHEAD["buffers"])
    return apply_symmetry(_build_net(arch, s), SYMMETRY["mode"])


def _build_net(arch, s):
    w = arch_width(arch)
    if arch == "POD_MLP":
        from models_pod_mlp import PODNet
        return PODNet(POD_STATE["pod"], width=w)
    if arch == "MIONet":
        return calibrate_output_scale(GSDeepONet(GSMIONetBackbone(w), MIONetHead(w)), s)
    if arch == "NOMAD":
        return GSDeepONet(GSNOMADBackbone(w), NOMADHead(w))
    if arch in ("MLP", "FNO", "WNO", "WNO_DWT"):
        return GSNet(build_backbone(arch, s), build_head(arch), operator=(arch not in COORDINATE_BASED))
    raise ValueError(f"unsupported arch {arch!r}; choose from {ARCHS} "
                     "(SP2GNO is not supported: its graph tensors do not apply to per-sample grids)")


def with_fresh_head(net, arch, s):
    """new_head strategy: keep net's (pretrained) backbone, replace its head by a freshly initialized one.
    MIONet's head gets the same output-scale calibration as a fresh MIONet (see calibrate_output_scale),
    here measured with the pretrained backbone in place."""
    if arch == "MIONet":
        net.head = MIONetHead(arch_width(arch)).to(next(net.parameters()).device)
        return calibrate_output_scale(net, s)
    if arch == "POD_MLP":
        return net.fresh_head()
    net.head = (NOMADHead(arch_width(arch)) if arch == "NOMAD" else build_head(arch)).to(next(net.parameters()).device)
    return net


def adapt_net(strategy, arch, s, pretrained, device, pod_fields=None):
    """The network a fit of `strategy` starts from (call after seeding with the fit's unit seed).
    POD_MLP, pretrained strategies only: the basis is augmented with exact POD modes of the residuals of
    `pod_fields` (the N adaptation fields at 129x129, normalized) before training (RUN_PLAN P3);
    the result is in net.pod_aug. Scratch keeps the training-set basis."""
    if strategy == "scratch":
        return build_net(arch, s).to(device)          # fresh init, same subset as the pretrained strategies
    net = with_fresh_head(pretrained(), arch, s) if strategy == "new_head" else pretrained()
    if arch == "POD_MLP" and pod_fields is not None:
        net.pod_aug = net.augment(pod_fields.to(device))
    return net


def pod_fields_of(arch, path, norm):
    """POD_MLP: all rows of an h5 split at 129x129, flattened and normalized (CPU float32); None otherwise."""
    if arch != "POD_MLP":
        return None
    S = read_split(path, 1, with_phys=False)
    return S.psi.reshape(S.n, -1) / float(norm.d["psi_scale"])


def pod_report(net, test_fields, device):
    """Measured only (never used to build anything): projection error of <target>_test onto the
    training-set basis and onto the fit's (augmented) basis."""
    if test_fields is None:
        return None
    r0 = POD_STATE["pod"]["r"]
    T = test_fields.to(device)
    e_src, e_aug = net.project(T, net.V[:, :r0]), net.project(T)
    out = dict(rank=net.rank, n_added=net.rank - r0, test_proj_rel_l2_source=float(e_src.mean()),
               test_proj_rel_l2_basis=float(e_aug.mean()))
    out.update({k: v for k, v in getattr(net, "pod_aug", {}).items() if k != "rank"})
    return out


def rel_l2_loss(pred, target):
    n = pred.shape[0]
    return (torch.norm((pred - target).reshape(n, -1), 2, 1) / torch.norm(target.reshape(n, -1), 2, 1)).mean()


# =============================================================================== evaluation
def summ(a):
    a = np.asarray(a, dtype=np.float64)
    f = a[np.isfinite(a)]
    if len(f) == 0:
        return dict(n=0, mean=None, median=None, std=None, p90=None, max=None)
    return dict(n=int(len(f)), mean=f.mean(), median=np.median(f), std=f.std(), p90=np.percentile(f, 90), max=f.max())


@torch.no_grad()
def predict(net, S, rows, norm, device, bs=256):
    """De-normalized predicted psi, float64 numpy (n, s, s)."""
    net.eval()
    nt = norm.tensors(S.on)
    out = []
    for i in range(0, len(rows), bs):
        r = torch.as_tensor(rows[i:i + bs], dtype=torch.long, device=S.on)
        x = build_input(S, r, norm, nt).to(device)
        out.append(net(x)[..., 0].double().cpu() * norm.d["psi_scale"])
    return torch.cat(out).numpy()


def _source_v2(psi, R, mask, g):
    """GS source R^2 A_p + A_F for the v2 profile family, x = 1 - psi/psi_axis taken from THE FIELD
    BEING EVALUATED (self-consistency of a prediction; no ground truth enters).  The v1
    physics_metrics.source_term uses a different profile convention and must not be used here."""
    pa, _ = pm._axis_value(psi, mask)
    x = np.clip(1.0 - psi / pa, 0.0, 1.0)
    Ap = g["c_p"] * (1.0 - x ** g["alpha_p"]) ** g["beta_p_exponent"]
    Af = g["c_f"] * (1.0 - x ** g["alpha_f"]) ** g["beta_f"]
    return R[:, None] ** 2 * Ap + Af


def physics_one(pred, true, R, Z, mask, g, eps):
    """physics_metrics primitives on ONE sample with its own R, Z, mask. Arrays indexed [R, Z]."""
    keys = ("gs_residual", "gs_residual_bulk", "bc_error", "B_R_rel_l2", "B_Z_rel_l2", "axis_err_a",
            "shafranov_err_a", "asymmetry")
    if not np.all(np.isfinite(pred)) or not mask.any():
        return {k: np.nan for k in keys}
    lap = pm.laplace_star(pred, R, Z)
    src = _source_v2(pred, R, mask, g)
    fin = np.isfinite(lap)
    out = {}
    for name, m in (("gs_residual", mask & fin), ("gs_residual_bulk", pm.bulk_mask(mask) & fin)):
        out[name] = float(np.linalg.norm((lap - src)[m]) / max(np.linalg.norm(src[m]), 1e-300))
    out["bc_error"] = pm.bc_error(pred, mask)
    BRp, BZp = pm.B_fields(pred, R, Z)
    BRt, BZt = pm.B_fields(true, R, Z)
    out["B_R_rel_l2"] = pm.rel_l2(BRp, BRt, mask)
    out["B_Z_rel_l2"] = pm.rel_l2(BZp, BZt, mask)
    ap, at = pm.axis_location(pred, R, Z, mask), pm.axis_location(true, R, Z, mask)
    out["axis_err_a"] = float(np.hypot(ap[0] - at[0], ap[1] - at[1]) / eps)
    out["shafranov_err_a"] = float(abs(ap[0] - at[0]) / eps)    # R_geo = 1 cancels
    out["asymmetry"] = pm.asymmetry(pred)
    return out


def physics_batch(pred, true, S, rows, msk):
    res = []
    for j, i in enumerate(rows):
        g = {k: float(S.meta[k][i]) for k in PHYS_KEYS}
        res.append(physics_one(pred[j], true[j], S.R64[i], S.Z64[i], msk[j], g,
                               float(S.meta["epsilon"][i])))
    return {k: np.array([r[k] for r in res]) for k in res[0]}


def physics_floor(S, n=50):
    """Same metrics on the TRUE field: the discretization floor at this resolution."""
    rows = np.arange(min(n, S.n))
    true = S.psi[torch.as_tensor(rows, device=S.on)].double().cpu().numpy()
    msk = S.mask[torch.as_tensor(rows, device=S.on)].cpu().numpy()
    return {k: summ(v) for k, v in physics_batch(true, true, S, rows, msk).items()
            if k in ("gs_residual", "gs_residual_bulk", "bc_error", "asymmetry")}


def quick_rel_l2(net, S, norm, device, n):
    """Mean full-grid relative L2 on the first n samples (cheap monitor; no physics)."""
    rows = np.arange(min(n, S.n))
    pred = predict(net, S, rows, norm, device)
    true = S.psi[torch.as_tensor(rows, device=S.on)].double().cpu().numpy().reshape(len(rows), -1)
    return float(np.nanmean(np.linalg.norm(pred.reshape(len(rows), -1) - true, axis=1) / np.linalg.norm(true, axis=1)))


def evaluate(net, S, norm, device, physics=True, per_sample=False, rows=None):
    """All metrics for net on the rows of S (default all)."""
    rows = np.arange(S.n) if rows is None else np.asarray(rows)
    t0 = time.time()
    pred = predict(net, S, rows, norm, device)
    rt = torch.as_tensor(rows, device=S.on)
    true = S.psi[rt].double().cpu().numpy()
    msk = S.mask[rt].cpu().numpy()
    diff = (pred - true).reshape(len(rows), -1)
    tn = np.linalg.norm(true.reshape(len(rows), -1), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        e_full = np.linalg.norm(diff, axis=1) / tn
        dm, tm = np.where(msk, pred - true, 0.0), np.where(msk, true, 0.0)
        e_mask = np.linalg.norm(dm.reshape(len(rows), -1), axis=1) / np.linalg.norm(tm.reshape(len(rows), -1), axis=1)
    opr = S.meta["in_operating_range"][rows].astype(bool)
    out = dict(n=len(rows), n_nonfinite=int((~np.isfinite(e_full)).sum()),
               rel_l2_full=summ(e_full), rel_l2_mask=summ(e_mask),
               operating_range={nm: dict(n=int(m.sum()), rel_l2_full=summ(e_full[m]), rel_l2_mask=summ(e_mask[m]))
                                for nm, m in (("in", opr), ("out", ~opr))})
    if physics:
        ph = physics_batch(pred, true, S, rows, msk)
        out["physics"] = {k: summ(v) for k, v in ph.items()}
        out["physics"]["_note"] = "bulk/all-interior GS residual etc. on the s x s grid; compare with eval_sets.<name>.physics_floor"
        if opr.any():
            out["physics_in_operating_range"] = {k: summ(v[opr]) for k, v in ph.items()}
    if per_sample:
        out["per_sample"] = dict(rel_l2_full=np.round(e_full, 6), rel_l2_mask=np.round(e_mask, 6),
                                 interp_box_distance=S.meta["interp_box_distance"][rows],
                                 in_operating_range=opr, row=S.sel[rows])
    out["eval_s"] = time.time() - t0
    return out


# =============================================================================== training
def train_loop(net, S, rows, norm, hp, epochs, batch, device, seed, desc, resume=None, save_cb=None,
               monitor=None, ckpt_every=5):
    """Fixed-epoch Adam + StepLR training on rows of S (relative-L2 loss, like campaign_core.fit but
    final-epoch model, no test-set selection).  Resumable via `resume` / `save_cb`.
    Returns dict(history, wall_s, epochs, diverged, train_loss)."""
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=hp["lr"], weight_decay=hp["wd"])
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=hp["step"], gamma=hp["gamma"])
    nt = norm.tensors(S.on)
    rows_t = torch.as_tensor(rows, dtype=torch.long, device=S.on)
    n = len(rows)
    ep0, hist, wall0, diverged = 0, [], 0.0, False
    if resume is not None:
        net.load_state_dict(resume["model"]); opt.load_state_dict(resume["opt"]); sch.load_state_dict(resume["sched"])
        ep0, hist, wall0 = resume["epoch"], resume["history"], resume["wall_s"]
        log(f"{desc}: resuming from epoch {ep0}/{epochs}")
    last_good = copy.deepcopy(net.state_dict())
    t0 = time.time()
    gen = torch.Generator()
    for ep in range(ep0, epochs):
        gen.manual_seed(seed * 1000003 + ep)        # epoch permutation independent of resume history
        aug_gen = torch.Generator().manual_seed(seed * 1000003 + ep + 7919)   # reflect_aug flips (P5)
        perm = torch.randperm(n, generator=gen).to(S.on)
        net.train()
        tot = torch.zeros((), device=device)
        for i in range(0, n, batch):
            r = rows_t[perm[i:i + batch]]
            x = build_input(S, r, norm, nt).to(device)
            y = (S.psi[r] / norm.d["psi_scale"]).to(device)
            if SYMMETRY["mode"] == "reflect_aug":    # RUN_PLAN P5: flip input and target along Z, p = 1/2
                flip = (torch.rand(len(r), generator=aug_gen) < 0.5).to(device)
                x = torch.where(flip[:, None, None, None], x.flip(2), x)
                y = torch.where(flip[:, None, None], y.flip(2), y)
            opt.zero_grad(set_to_none=True)
            u = net(x)[..., 0]
            loss = rel_l2_loss(u, y)
            if RESIDUAL["lam"] > 0:                  # RUN_PLAN P5 residual-loss arm
                loss = loss + RESIDUAL["lam"] * gs_residual_loss(u, y, S, r, norm)
            loss.backward()
            opt.step()
            tot += loss.detach() * len(r)
        sch.step()
        tl = (tot / n).item()                       # one host sync per epoch
        if not math.isfinite(tl):
            log(f"{desc}: NON-FINITE loss at epoch {ep + 1}; rolling back to last finite epoch and stopping")
            net.load_state_dict(last_good)
            diverged = True
            break
        last_good = copy.deepcopy(net.state_dict())
        rec = dict(epoch=ep + 1, train_loss=tl, lr=opt.param_groups[0]["lr"])
        if monitor is not None and ((ep + 1) % monitor["every"] == 0 or ep + 1 == epochs):
            rec["monitor_rel_l2"] = monitor["fn"](net)      # logged only; NEVER used for selection
        hist.append(rec)
        if save_cb and (ep + 1) % max(1, ckpt_every) == 0 and ep + 1 < epochs:
            save_cb(dict(model=net.state_dict(), opt=opt.state_dict(), sched=sch.state_dict(), epoch=ep + 1,
                         history=hist, wall_s=wall0 + time.time() - t0))
        if (ep + 1) % max(1, epochs // 10) == 0 or ep == 0 or ep + 1 == epochs:
            log(f"{desc}: epoch {ep + 1}/{epochs} train_rel_l2={tl:.4f} lr={rec['lr']:.2e}"
                + (f" monitor={rec['monitor_rel_l2']:.4f}" if "monitor_rel_l2" in rec else ""))
    return dict(history=hist, wall_s=wall0 + time.time() - t0, epochs=len(hist), diverged=diverged,
                train_loss=hist[-1]["train_loss"] if hist else None)


# =============================================================================== result store
class Store:
    """The JSON result file. `commit()` rewrites it atomically; call after every completed unit."""
    def __init__(self, path):
        self.path = path
        self.data = None

    def load(self):
        if os.path.exists(self.path):
            with open(self.path) as f:
                self.data = json.load(f)
            return True
        return False

    def commit(self):
        blob = json.dumps(clean(self.data), indent=1, allow_nan=False).encode()
        atomic_write(self.path, lambda f: f.write(blob))


def data_file_record(data, path, verify_sha):
    """Path, size, SHA256 (from the dataset's SHA256SUMS when present and trusted, else computed)
    and the h5 provenance attrs (git_sha / config_hash of the generator)."""
    name = os.path.basename(path)
    rel = os.path.relpath(path, ROOT)
    path_key = path if rel.startswith("..") else rel   # repo-relative key, so JSONs compare across machines
    rec = data.setdefault("data_files", {}).get(path_key)
    if rec:
        return rec
    sums = os.path.join(os.path.dirname(path), "SHA256SUMS")
    sha, how = None, "computed"
    if os.path.exists(sums) and not verify_sha:
        for line in open(sums):
            parts = line.split()
            if len(parts) == 2 and parts[1].lstrip("*") == name:
                sha, how = parts[0], "SHA256SUMS"
    if sha is None:
        log(f"hashing {name} ({os.path.getsize(path) / 1e9:.2f} GB) ...")
        sha = sha256_file(path)
    with h5py.File(path, "r") as f:
        attrs = {k: (v.item() if hasattr(v, "item") else v) for k, v in f.attrs.items()
                 if k in ("version", "split", "git_sha", "config_hash", "git_dirty", "scale")}
        n = int(f["psi"].shape[0])
    rec = dict(path=path_key, size_bytes=os.path.getsize(path), sha256=sha, sha256_source=how, n_samples=n, attrs=attrs)
    data["data_files"][path_key] = rec
    return rec


# =============================================================================== config
def parse_config(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="Full documentation: the module docstring and docs/TRAINING_gs_v2.md")
    ap.add_argument("--config", help="JSON file with the same keys as the CLI flags (CLI flags override it)")
    ap.add_argument("--arch", choices=ARCHS, help="MLP | FNO | WNO | MIONet | NOMAD (SP2GNO unsupported)")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--id_train", help="pretraining h5 (default <data_dir>/id_train.h5); e.g. data/gs_v2_id100k/id_train.h5")
    ap.add_argument("--n_train", type=int, help="use the FIRST n_train samples of id_train")
    ap.add_argument("--data_dir", help="directory with id_test.h5, <target>_adapt/_test.h5, anchors.h5")
    ap.add_argument("--subsample", type=int, choices=[1, 2, 4], help="grid stride: 4 -> 33x33 (default), 2 -> 65x65, 1 -> 129x129")
    ap.add_argument("--targets", nargs="+", help=f"subset of {TARGETS}; P2c also anchor:KSTAR anchor:NSTX anchor:Spheromak")
    ap.add_argument("--draws", nargs="+", type=int)
    ap.add_argument("--budgets", nargs="+", type=int,
                    help="few-shot sizes N. 10/100/1000 are stored; others (e.g. 30, 300) are rebuilt from the same "
                         "nested permutation. N = pool size (2500) runs only the scratch strategy")
    ap.add_argument("--strategies", nargs="+", choices=STRATEGIES)
    ap.add_argument("--epochs_pretrain", type=int)
    ap.add_argument("--epochs_adapt", type=int)
    ap.add_argument("--device", help="auto | cuda | cuda:1 | cpu")
    ap.add_argument("--out_tag", help="suffix for the output JSON / checkpoint dir")
    ap.add_argument("--smoke", action="store_true", default=None,
                    help="tiny end-to-end check: n_train 64, 2 epochs, 1 target, 1 draw, N=10, <=200 eval samples; tag 'smoke'")
    ap.add_argument("--batch", type=int, help="pretraining batch size (adaptation uses min(batch, N))")
    ap.add_argument("--eval_every", type=int, help="log id_test error every k pretraining epochs (monitor only)")
    ap.add_argument("--ckpt_every", type=int, help="save a resumable mid-pretraining checkpoint every k epochs")
    ap.add_argument("--max_eval", type=int, help="cap evaluation samples per set (debug / smoke)")
    ap.add_argument("--verify_sha", action="store_true", default=None,
                    help="compute data-file SHA-256 instead of trusting the dataset's SHA256SUMS (slow for the 100k file)")
    ap.add_argument("--no_physics", action="store_true", default=None, help="skip physics metrics (rel L2 only)")
    ap.add_argument("--preflight", action="store_true", default=None,
                    help="run training-diagnostics health_checks.preflight on the model before training (always on with --smoke)")
    ap.add_argument("--pretrain_only", action="store_true", default=None,
                    help="stop after pretraining + id_test evaluation + anchors (a later run with the same pretraining "
                         "settings but any adaptation settings reuses pretrain.pt)")
    ap.add_argument("--adapt_lr", type=float, help="global adaptation lr (overrides adapt_hp.lr for every strategy)")
    ap.add_argument("--adapt_lr_strategy", nargs="+", metavar="STRATEGY=LR",
                    help="per-strategy adaptation lr, e.g. new_head=1e-3 full_finetune=1e-4 (wins over --adapt_lr)")
    ap.add_argument("--tune", action="store_true", default=None,
                    help="RUN_PLAN P0b: fit every strategy at every --tune_lrs value on draw 0, N = 10/100, and score "
                         "on validation rows of the adapt pool (never <target>_test); writes the 'tune' block of the "
                         "JSON and the selected lr per strategy. Reuses pretrain.pt")
    ap.add_argument("--tune_lrs", nargs="+", type=float, help=f"lr grid for --tune (default {TUNE['lrs']})")
    ap.add_argument("--pretrain_source",
                    help="RUN_PLAN P2a: id_train (default: the first n_train of id_train) | anchor:<DEVICE> (the 1000 "
                         "non-test anchors of that device, e.g. anchor:ITER) | id_random:<K> (K random samples of the "
                         "first n_train of id_train, seeded by the run seed). Non-default sources get an automatic out_tag")
    ap.add_argument("--width", type=int,
                    help=f"RUN_PLAN P3 capacity sweep: hidden width of {'/'.join(WIDTH_ARCHS)} (default {WIDTH}; POD_MLP "
                         "512). Gets an automatic out_tag w<width>")
    ap.add_argument("--symmetry", choices=SYMMETRY_ARMS,
                    help="RUN_PLAN P5 up-down symmetry ablation arm (default none; see SYMMETRY_ARMS). "
                         "Gets an automatic out_tag sym-<arm>")
    ap.add_argument("--residual_loss", type=float,
                    help="RUN_PLAN P5 residual-loss arm: add lambda * gs_residual_loss to every training loss "
                         "(pretraining and adaptation; default 0 = off). Gets an automatic out_tag res<lambda>")
    ap.add_argument("--multi_head", action="store_true", default=None,
                    help="RUN_PLAN P2c: shared backbone + one head per ID5 anchor (needs --pretrain_source anchors5); "
                         "adaptation uses the head of the committed table docs/p2c_head_table.json. out_tag gets _mh")
    ap.add_argument("--out_dir"); ap.add_argument("--ckpt_dir")
    a = ap.parse_args(argv)
    cfg = copy.deepcopy(DEFAULTS)
    fc = {}
    if a.config:
        with open(a.config) as f:
            fc = json.load(f)
        bad = set(fc) - set(DEFAULTS) - {"_comment"}
        if bad:
            ap.error(f"unknown keys in {a.config}: {sorted(bad)}")
        fc.pop("_comment", None)
        for k, v in fc.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    alr, alrs = a.adapt_lr, a.adapt_lr_strategy
    for k, v in vars(a).items():
        if k not in ("config", "adapt_lr", "adapt_lr_strategy") and v is not None:
            cfg[k] = v
    if alr is not None:
        cfg["adapt_hp"]["lr"] = alr
    for kv in alrs or []:
        st, _, lr = kv.partition("=")
        if st not in STRATEGIES or not lr:
            ap.error(f"--adapt_lr_strategy expects STRATEGY=LR with STRATEGY in {STRATEGIES}, got {kv!r}")
        cfg["adapt_hp_strategy"].setdefault(st, {})["lr"] = float(lr)
    bad = set(cfg["adapt_hp_strategy"]) - set(STRATEGIES)
    if bad:
        ap.error(f"adapt_hp_strategy has unknown strategies {sorted(bad)}")
    src = cfg["pretrain_source"]
    if not (src in ("id_train", "anchors5") or (src.startswith("anchor:") and len(src) > 7)
            or (src.startswith("id_random:") and src[10:].isdigit() and int(src[10:]) > 0)):
        ap.error(f"--pretrain_source must be id_train | anchors5 | anchor:<DEVICE> | id_random:<K>, got {src!r}")
    if src.startswith("anchor:"):
        cfg["n_train"] = 1000          # the 1000 non-test anchors of the device (identity records the real size)
    if src == "anchors5":
        cfg["n_train"] = 5000          # 5 ID-box anchors x 1000 train rows (RUN_PLAN P2c)
    if cfg["multi_head"]:
        if src != "anchors5":
            ap.error("--multi_head needs --pretrain_source anchors5")
        if cfg["arch"] not in ("FNO", "WNO_DWT"):
            ap.error("--multi_head is implemented for the grid operators FNO and WNO_DWT (RUN_PLAN P2c)")
        if cfg["symmetry"] != "none" or cfg["width"] is not None:
            ap.error("--multi_head does not combine with --symmetry / --width")
        if "scratch" in cfg["strategies"]:
            ap.error("--multi_head: scratch does not depend on the pretraining; run it in the single-head anchors5 JSON")
    bad_t = [t for t in cfg["targets"] if t not in TARGETS and not (t.startswith("anchor:") and t[7:] in ANCHOR_TARGETS)]
    if bad_t:
        ap.error(f"unknown targets {bad_t}; choose from {TARGETS} and anchor:{{{','.join(ANCHOR_TARGETS)}}}")
    if src != "id_train" and not cfg["out_tag"]:
        cfg["out_tag"] = "src-" + src.replace(":", "-")   # never share a JSON/checkpoint with the id_train run
    if cfg["multi_head"] and "mh" not in cfg["out_tag"].split("_"):
        cfg["out_tag"] = f"{cfg['out_tag']}_mh" if cfg["out_tag"] else "mh"
    if cfg["arch"] is None:
        ap.error("--arch is required (flag or config)")
    if cfg["arch"] not in ARCHS:
        ap.error(f"arch {cfg['arch']} not in {ARCHS}")
    if cfg["width"] is not None:
        if cfg["arch"] not in WIDTH_ARCHS:
            ap.error(f"--width applies to {WIDTH_ARCHS}, not {cfg['arch']}")
        if cfg["width"] < 1:
            ap.error("--width must be >= 1")
        wtag = f"w{cfg['width']}"
        if wtag not in cfg["out_tag"].split("_"):           # never share a JSON/checkpoint with the default width
            cfg["out_tag"] = f"{cfg['out_tag']}_{wtag}" if cfg["out_tag"] else wtag
    if cfg["symmetry"] != "none":
        stag = f"sym-{cfg['symmetry']}"
        if stag not in cfg["out_tag"].split("_"):           # never share a JSON/checkpoint with the baseline
            cfg["out_tag"] = f"{cfg['out_tag']}_{stag}" if cfg["out_tag"] else stag
    if cfg["residual_loss"]:
        if cfg["residual_loss"] < 0:
            ap.error("--residual_loss must be >= 0")
        rtag = f"res{cfg['residual_loss']:g}"
        if rtag not in cfg["out_tag"].split("_"):
            cfg["out_tag"] = f"{cfg['out_tag']}_{rtag}" if cfg["out_tag"] else rtag
    if cfg["tune"]:
        explicit = set(fc) | {k for k, v in vars(a).items() if v is not None}
        if cfg["pretrain_only"]:
            ap.error("--tune and --pretrain_only are exclusive")
        if alr is not None or alrs or cfg["adapt_hp_strategy"]:
            ap.error("--tune chooses the adapt lr itself; drop --adapt_lr / --adapt_lr_strategy / adapt_hp_strategy")
        if "draws" in explicit and list(cfg["draws"]) != [TUNE["draw"]]:
            ap.error(f"--tune uses draw {TUNE['draw']} only (its validation rows come from that draw's permutation)")
        cfg["draws"] = [TUNE["draw"]]
        if "budgets" not in explicit:
            cfg["budgets"] = list(TUNE["budgets"])
        if max(cfg["budgets"]) > TUNE["val_rows"][0]:
            ap.error(f"--tune budgets must be <= {TUNE['val_rows'][0]} so they cannot overlap the validation rows")
        if "strategies" not in explicit:
            cfg["strategies"] = list(STRATEGIES)
    cfg["smoke_applied"] = bool(cfg["smoke"])
    if cfg["smoke"]:
        cfg.update(n_train=min(cfg["n_train"], 64), epochs_pretrain=2, epochs_adapt=2, targets=cfg["targets"][:1],
                   draws=[cfg["draws"][0]], budgets=[10], max_eval=cfg["max_eval"] or 200, eval_every=1,
                   ckpt_every=1, preflight=True)
        if not cfg["out_tag"].endswith("smoke"):   # never write a smoke run into a real run's JSON/checkpoint
            cfg["out_tag"] = cfg["out_tag"] + "_smoke" if cfg["out_tag"] else "smoke"
    cfg["id_train"] = cfg["id_train"] or os.path.join(cfg["data_dir"], "id_train.h5")
    return cfg


def run_preflight(cfg, S, norm, device):
    """health_checks.preflight on a THROWAWAY model built by the driver (the real model is untouched)."""
    for sk in (os.path.join(ROOT, "tools"), os.path.join(ROOT, ".claude", "skills", "training-diagnostics", "scripts")):
        if os.path.exists(os.path.join(sk, "health_checks.py")):
            sys.path.insert(0, sk)
            break
    try:
        import health_checks
    except ImportError:
        log("preflight requested but training-diagnostics health_checks.py is not available; skipped")
        return dict(ran=False, reason="health_checks not importable")
    torch.manual_seed(cfg["seed"])
    net = build_net(cfg["arch"], S.s).to(device)
    nt = norm.tensors(S.on)
    r = torch.arange(min(8, S.n), device=S.on)
    if MULTIHEAD["on"]:   # P2c: the rows are grouped by device; span all of them so every head gets a gradient
        r = torch.as_tensor(np.unique(np.linspace(0, S.n - 1, 10).round().astype(int)), device=S.on)
    x = build_input(S, r, norm, nt).to(device)
    y = (S.psi[r] / norm.d["psi_scale"]).to(device)
    ok = health_checks.preflight(net, x, lambda p, t: rel_l2_loss(p[..., 0], t), y, n_classes=2)
    return dict(ran=True, passed=bool(ok), n_params=n_params(net),
                peak_gpu_gb=(torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None))


# =============================================================================== lr tuning (RUN_PLAN P0b)
def tune_base_id(cfg):
    """Adapt-protocol id of the tuning runs: every adaptation setting except the lr, which is what is tuned."""
    base = copy.deepcopy(cfg)
    base["adapt_hp"]["lr"], base["adapt_hp_strategy"] = XFER["lr"], {}
    return adapt_protocol(base)


def tune_key(tgt, draw, N, st, lr, base_id):
    return f"{tgt}/draw{draw}/N{N}/{st}/lr={lr:g}{base_id}"


def tune_selection(T, cfg, base_id):
    """Apply TUNE['criterion'] over the full RUN_PLAN grid (all 6 targets x TUNE budgets). complete=False
    when a cell is missing (e.g. a --smoke or --targets-restricted run): the choice is then provisional."""
    out = {}
    for st in cfg["strategies"]:
        per_lr, n_cells = {}, {}
        for lr in cfg["tune_lrs"]:
            vals = []
            for tgt in TARGETS:
                for N in TUNE["budgets"]:
                    f = T["fits"].get(tune_key(tgt, TUNE["draw"], N, st, lr, base_id))
                    if f is not None:
                        m = f["val"]["rel_l2_full"]["mean"]
                        vals.append(math.inf if (m is None or f["val"]["n_nonfinite"]) else m)
            n_cells[f"{lr:g}"] = len(vals)
            if vals:
                per_lr[lr] = float(np.mean(vals))
        complete = all(n == len(TARGETS) * len(TUNE["budgets"]) for n in n_cells.values())
        best = None
        if per_lr:
            lo = min(per_lr.values())
            best = max(lr for lr, v in per_lr.items() if v - lo <= 1e-12)       # ties -> larger lr
        out[st] = dict(lr=best, mean_val_rel_l2=(per_lr.get(best) if best is not None else None),
                       per_lr={f"{lr:g}": v for lr, v in per_lr.items()}, n_cells=n_cells, complete=complete)
    return out


def run_tune(cfg, D, store, pretrained, norm, data_dir, sub, s, device):
    """Fit every (target, N, strategy, lr) of the tuning grid on draw 0 and score it on the validation rows."""
    arch, seed, dr = cfg["arch"], cfg["seed"], TUNE["draw"]
    if seed != 0:
        log(f"NOTE: RUN_PLAN P0b tunes on seed 0; this is seed {seed}")
    base_id, base_proto = tune_base_id(cfg)
    T = D.setdefault("tune", {})
    T.setdefault("spec", dict(TUNE, lrs=cfg["tune_lrs"], base_protocol=base_proto, base_id=base_id,
                              note="validation rows are adapt-pool rows used only for tuning; <target>_test is not read"))
    for k in ("val_rows", "zero_shot_val", "fits", "selection"):
        T.setdefault(k, {})
    t_all = time.time()
    for tgt in cfg["targets"]:
        ad_path = os.path.join(data_dir, f"{tgt}_adapt.h5")
        data_file_record(D, ad_path, cfg["verify_sha"])
        pool = read_split(ad_path, sub)
        to_device(pool, device)
        pool129 = pod_fields_of(arch, ad_path, norm)      # POD_MLP: N adaptation fields for basis augmentation
        vrows = validation_rows(pool)
        if cfg["max_eval"]:
            vrows = vrows[:cfg["max_eval"]]
        vsha = hashlib.sha256(np.asarray(vrows, dtype=np.int64).tobytes()).hexdigest()[:16]
        old = T["val_rows"].get(tgt)
        if old and old["sha"] != vsha:
            sys.exit(f"validation rows of {tgt} differ from the ones in the JSON ({old['sha']} vs {vsha})")
        T["val_rows"][tgt] = dict(draw=dr, perm_slice=TUNE["val_rows"], n=len(vrows), sha=vsha)
        if tgt not in T["zero_shot_val"]:
            T["zero_shot_val"][tgt] = evaluate(pretrained(), pool, norm, device, physics=False, rows=vrows)
            store.commit()
            log(f"tune {tgt}: zero-shot on validation rows {T['zero_shot_val'][tgt]['rel_l2_full']['mean']}")
        for N in cfg["budgets"]:
            idx = subset_rows(pool, dr, N)
            assert not np.intersect1d(idx, vrows).size, f"training subset N={N} overlaps the validation rows"
            for st in cfg["strategies"]:
                for lr in cfg["tune_lrs"]:
                    key = tune_key(tgt, dr, N, st, lr, base_id)
                    if key in T["fits"]:
                        continue
                    useed = unit_seed(seed, f"{tgt}/draw{dr}/N{N}/{st}")   # = the main fit's seed: same init and batch order for every lr
                    torch.manual_seed(useed)
                    net = adapt_net(st, arch, s, pretrained, device,
                                  pod_fields=None if pool129 is None else pool129[torch.as_tensor(idx)])
                    n_tr = set_trainable(net, STRATEGY_MODE[st], arch)
                    hp = dict(cfg["adapt_hp"], lr=lr)
                    res = train_loop(net, pool, idx, norm, hp, cfg["epochs_adapt"], min(cfg["batch"], N), device, useed, key)
                    ev = evaluate(net, pool, norm, device, physics=False, rows=vrows)
                    T["fits"][key] = dict(target=tgt, draw=dr, N=N, strategy=st, lr=lr, adapt_hp=hp,
                                          **({"pod": getattr(net, "pod_aug", None)} if arch == "POD_MLP" else {}),
                                          epochs_adapt=cfg["epochs_adapt"], n_trainable=n_tr, seed=useed,
                                          subset_sha=hashlib.sha256(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()[:16],
                                          val=ev, **res)
                    store.commit()
                    log(f"{key}: val rel_l2_full mean {ev['rel_l2_full']['mean']} | fit {res['wall_s']:.1f}s")
                    del net
        del pool
        if device.type == "cuda":
            torch.cuda.empty_cache()
    sel = tune_selection(T, cfg, base_id)
    T["selection"][base_id or "(standard)"] = sel
    fits = [f for k, f in T["fits"].items() if k.endswith(base_id) or not base_id]
    T["budget"] = dict(n_fits=len(fits), fit_wall_s=float(sum(f["wall_s"] for f in fits)),
                       last_session_wall_s=time.time() - t_all)
    store.commit()
    log("tune selection (" + ("final" if all(v["complete"] for v in sel.values()) else "PROVISIONAL: grid incomplete") + "):")
    for st, v in sel.items():
        log(f"  {st:17s} lr={v['lr']:g}  mean val rel L2={v['mean_val_rel_l2']:.4g}  per lr={v['per_lr']}")
    log("  RUN_PLAN row: | " + arch + " | " + " | ".join(f"{sel[st]['lr']:g}" if st in sel else "" for st in STRATEGIES) + " |")
    log("  use with: --adapt_lr_strategy " + " ".join(f"{st}={v['lr']:g}" for st, v in sel.items()))


# =============================================================================== main
def main(argv=None):
    cfg = parse_config(argv)
    arch, seed = cfg["arch"], cfg["seed"]
    ARCH_WIDTH.clear()
    if cfg["width"] is not None:
        ARCH_WIDTH[arch] = cfg["width"]
    SYMMETRY["mode"] = cfg["symmetry"]
    RESIDUAL["lam"] = float(cfg["residual_loss"] or 0.0)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if cfg["device"] == "auto" else cfg["device"])
    sub = cfg["subsample"]
    data_dir = abs_path(cfg["data_dir"])
    id_train = abs_path(cfg["id_train"])
    name = f"{arch}_seed{seed}" + (f"_{cfg['out_tag']}" if cfg["out_tag"] else "")
    out_path = os.path.join(abs_path(cfg["out_dir"]), name + ".json")
    ck_dir = os.path.join(abs_path(cfg["ckpt_dir"]), name)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    os.makedirs(ck_dir, exist_ok=True)
    for p in [id_train, os.path.join(data_dir, "id_test.h5"), os.path.join(data_dir, "anchors.h5")] + \
             [os.path.join(data_dir, f"{t}_{k}.h5") for t in cfg["targets"] if not t.startswith("anchor:") for k in ("adapt", "test")]:
        if not os.path.exists(p):
            sys.exit(f"missing data file: {p}\n(see docs/TRAINING_gs_v2.md, 'Where to put the data')")
    if cfg["n_train"] < 1:
        sys.exit("--n_train must be >= 1")
    physics = not cfg["no_physics"]
    torch.manual_seed(seed); np.random.seed(seed)

    # ---- result store / resume
    store = Store(out_path)
    resumed = store.load()
    ident = {k: cfg[k] for k in PRETRAIN_KEYS}
    adapt_id, adapt_proto = adapt_protocol(cfg)
    cfg_public = {k: v for k, v in cfg.items() if k not in ("device",)}
    if resumed:
        old = store.data
        if old.get("schema") != SCHEMA:
            sys.exit(f"{out_path} has schema {old.get('schema')}, expected {SCHEMA}")
        diff = {k: (old["identity"].get(k, PRETRAIN_DEFAULTS.get(k)), ident[k]) for k in PRETRAIN_KEYS
                if old["identity"].get(k, PRETRAIN_DEFAULTS.get(k)) != ident[k]}
        if diff or old["identity"].get("id_train") != os.path.basename(id_train):
            sys.exit(f"{out_path} was produced with a different PRETRAINING configuration: {diff} "
                     f"(id_train {old['identity'].get('id_train')} vs {os.path.basename(id_train)}).\n"
                     "Use a different --out_tag, or delete the JSON and checkpoint dir to start over.")
        n_done = len(old.get("fits", {}))
        log(f"RESUMING {out_path}: pretrain_done={old['pretrain'].get('done')}, zero_shot={len(old['zero_shot'])}, "
            f"anchors={len(old['anchors_zero_shot'])}, fits={n_done}")
        if old.get("config") != clean(cfg_public):
            old.setdefault("config_history", []).append(old["config"]); old["config"] = clean(cfg_public)
    else:
        store.data = dict(schema=SCHEMA, identity=dict(ident, id_train=os.path.basename(id_train)), config=clean(cfg_public),
                          pretrain=dict(done=False), zero_shot={}, anchors_zero_shot={}, fits={}, eval_sets={},
                          data_files={}, preflight=None, runs=[], adapt_protocols={},
                          physics_note=("Physics metrics: gs_residual, bc_error, B_R/B_Z, axis, Shafranov, asymmetry, computed per "
                                        "sample on the subsampled grid; compare with eval_sets.<name>.physics_floor. "
                                        "NOT implemented: div_B, q/li/beta_p of the predicted field."
                                        if physics else "physics metrics disabled (--no_physics)"))
    D = store.data
    D.setdefault("adapt_protocols", {})
    if not cfg["pretrain_only"] and not cfg["tune"]:
        D["adapt_protocols"][adapt_id or "(standard)"] = adapt_proto
    log(f"adapt protocol id: {adapt_id or '(standard)'}")
    cfg_hash = "sha256:" + hashlib.sha256(json.dumps(clean({k: v for k, v in cfg_public.items()
                                                            if k not in ("out_dir", "ckpt_dir", "device")}),
                                                     sort_keys=True).encode()).hexdigest()
    gi = git_info()
    D["runs"].append(dict(started=datetime.now(timezone.utc).isoformat(timespec="seconds"), **gi, config_hash=cfg_hash,
                          host=socket.gethostname(), python=platform.python_version(), torch=torch.__version__,
                          cuda=torch.version.cuda, gpu=(torch.cuda.get_device_name(device) if device.type == "cuda" else None),
                          argv=sys.argv[1:], resumed=resumed))
    D["git_sha"], D["git_dirty"], D["config_hash"] = D["runs"][0]["git_sha"], D["runs"][0]["git_dirty"], D["runs"][0]["config_hash"]
    if gi["git_dirty"]:
        log("WARNING: git working tree is dirty; the recorded git_sha does not fully describe the code")
    data_file_record(D, id_train, cfg["verify_sha"])
    store.commit()
    log(f"{name}: arch={arch} seed={seed} sub={sub} device={device} n_train={cfg['n_train']} out={out_path}")

    def cap(S):
        return None if cfg["max_eval"] is None else np.arange(min(cfg["max_eval"], S.n))

    def eval_floor(key, S):
        if physics and key not in D["eval_sets"]:
            D["eval_sets"][key] = dict(n=S.n, s=S.s, physics_floor=physics_floor(S))

    # =========================================================== 1. pretrain
    ck_final, ck_last = os.path.join(ck_dir, "pretrain.pt"), os.path.join(ck_dir, "pretrain_last.pt")
    id_test = to_device(read_split(os.path.join(data_dir, "id_test.h5"), sub, n=cfg["max_eval"]), device)
    data_file_record(D, os.path.join(data_dir, "id_test.h5"), cfg["verify_sha"])
    s = id_test.s
    if D["pretrain"].get("done"):
        if not os.path.exists(ck_final):
            sys.exit(f"JSON says pretraining is done but {ck_final} is missing. Restore it (the fits in the JSON "
                     "belong to that model) or delete the JSON to start over.")
        ck = torch.load(ck_final, map_location="cpu", weights_only=False)
        if sha256_file(ck_final) != D["pretrain"]["ckpt_sha256"]:
            sys.exit(f"{ck_final} does not match the checkpoint recorded in the JSON (sha256 differs)")
        norm = Norm(ck["norm"])
        if cfg["multi_head"]:
            MULTIHEAD.update(on=True, data_dir=data_dir); MULTIHEAD["buffers"] = multihead_buffers(norm)
        if arch == "POD_MLP":
            ensure_pod(cfg, id_train, norm, ck_dir, D)
        log(f"pretraining already done ({D['pretrain']['epochs']} epochs); loaded {ck_final}")
        pre_state = ck["model"]
    else:
        t0 = time.time()
        log(f"loading first {cfg['n_train']} samples of {id_train} at stride {sub} ...")
        src_path, src_rows, src_info = pretrain_rows(cfg, data_dir, id_train)
        if src_rows is None:
            train = read_split(id_train, sub, n=cfg["n_train"])
            if train.n < cfg["n_train"]:
                sys.exit(f"{id_train} has only {train.n} samples (< --n_train {cfg['n_train']})")
        else:
            train = read_split(src_path, sub, rows=src_rows)
        D["pretrain_source"] = src_info
        to_device(train, device)
        if src_rows is None:
            norm = Norm.fit(train)
        else:
            # P2a (decided 2026-10-09): every arm uses the P1 normalization, so the input encoding is identical
            # across arms and only the pretraining data differ. A single-device set has constant epsilon/kappa/
            # delta (std 0), which its own statistics cannot scale.
            ref_path = os.path.join(data_dir, "id_train.h5")
            ref_n = min(P1_NORM_N, cfg["n_train"]) if cfg["smoke"] else P1_NORM_N
            norm = Norm.fit(read_split(ref_path, sub, n=ref_n, with_phys=False))
            norm.d.update(n_samples=ref_n, source=f"P1 pretraining set: first {ref_n} of {os.path.basename(ref_path)}")
        log(f"loaded {train.n} x {train.s}^2 in {time.time() - t0:.0f}s; psi_scale={norm.d['psi_scale']:.4f}")
        D["norm"] = norm.d
        if cfg["multi_head"]:
            MULTIHEAD.update(on=True, data_dir=data_dir); MULTIHEAD["buffers"] = multihead_buffers(norm)
            D["multi_head"] = dict(heads=ID5, routing="nearest ID5 anchor in (epsilon, kappa, delta) / ID-box width",
                                   id_box_width=ID_BOX_WIDTH)
        if arch == "POD_MLP":
            ensure_pod(cfg, id_train, norm, ck_dir, D)
        eval_floor("id_test", id_test)
        if cfg["preflight"] and not (D["preflight"] or {}).get("passed"):
            D["preflight"] = run_preflight(cfg, train, norm, device)
            store.commit()
            if D["preflight"].get("ran") and not D["preflight"]["passed"]:
                sys.exit("PREFLIGHT FAILED; not training (see output above)")
        torch.manual_seed(seed)
        net = build_net(arch, s).to(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        resume = None
        if os.path.exists(ck_last):
            r = torch.load(ck_last, map_location=device, weights_only=False)
            if {k: r.get("identity", {}).get(k, PRETRAIN_DEFAULTS.get(k)) for k in PRETRAIN_KEYS} == ident:
                resume = r
            else:
                log("ignoring pretrain_last.pt from a different configuration")
        mon = dict(every=cfg["eval_every"], fn=lambda m: quick_rel_l2(m, id_test, norm, device, 500))

        def save_last(state):
            state["identity"] = ident
            atomic_write(ck_last, lambda f: torch.save(state, f))
            D["pretrain"] = dict(done=False, epoch=state["epoch"], history=state["history"])
            store.commit()

        res = train_loop(net, train, np.arange(train.n), norm, dict(cfg["pretrain_hp"]), cfg["epochs_pretrain"], cfg["batch"],
                         device, seed, f"pretrain[{arch}]", resume=resume, save_cb=save_last, monitor=mon,
                         ckpt_every=cfg["ckpt_every"])
        peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None
        atomic_write(ck_final, lambda f: torch.save(dict(model=net.state_dict(), norm=norm.d, arch=arch, subsample=sub,
                                                         n_train=cfg["n_train"], seed=seed, identity=ident), f))
        ev = evaluate(net, id_test, norm, device, physics=physics, per_sample=False, rows=cap(id_test))
        D["pretrain"] = dict(done=True, ckpt=os.path.relpath(ck_final, ROOT) if ck_final.startswith(ROOT) else ck_final,
                             ckpt_sha256=sha256_file(ck_final), n_train=train.n, n_params=n_params(net),
                             peak_gpu_gb=peak, id_test=ev, **res)
        store.commit()
        if os.path.exists(ck_last):
            os.remove(ck_last)
        log(f"pretrain done: {res['epochs']} epochs, {res['wall_s']:.0f}s, id_test rel_l2_full mean "
            f"{ev['rel_l2_full']['mean']}, diverged={res['diverged']}")
        pre_state = copy.deepcopy(net.state_dict())
        del train, net
        if device.type == "cuda":
            torch.cuda.empty_cache()
    norm = Norm(norm.d)
    D["norm"] = norm.d

    head_tab = load_head_table(data_dir) if cfg["multi_head"] else None
    if head_tab is not None:
        D["p2c_head_table"] = {t: v["head"] for t, v in head_tab.items()}

    def pretrained(head=None):
        """The pretrained net. Multi-head (P2c): head=None -> the routed multi-head net; head=k -> backbone + head k
        as an ordinary single-head net (what every adaptation strategy starts from)."""
        net = build_net(arch, s).to(device)
        net.load_state_dict(pre_state)
        if head is not None and isinstance(net, MultiHeadGSNet):
            net = net.single_head(head).to(device)
        return net

    def head_of(tgt):
        return None if head_tab is None else head_tab[tgt]["head_index"]

    # =========================================================== 2. anchors (zero-shot)
    a_path = os.path.join(data_dir, "anchors.h5")
    if os.path.exists(a_path):
        data_file_record(D, a_path, cfg["verify_sha"])
        with h5py.File(a_path, "r") as f:
            names_all, test_all = f["device"][:].astype(str), f["is_test"][:].astype(bool)
        devs = sorted(set(names_all))
        todo = [d for d in devs if d not in D["anchors_zero_shot"]]
        if todo:
            net = pretrained()
            for d in todo:
                if head_tab is not None:   # P2c: own head on its own device (the source error); table head otherwise
                    net = pretrained(ID5.index(d) if d in ID5 else head_of(f"anchor:{d}"))
                rows = np.nonzero((names_all == d) & test_all)[0]
                if cfg["max_eval"]:
                    rows = rows[:min(cfg["max_eval"], 50 if cfg["smoke"] else cfg["max_eval"])]
                A = to_device(read_split(a_path, sub, rows=rows), device)
                eval_floor(f"anchors/{d}", A)
                D["anchors_zero_shot"][d] = evaluate(net, A, norm, device, physics=physics)
                D["anchors_zero_shot"][d]["note"] = ("DIII_D_0/1, DIII_D_ITER_Like_0, ITER, ITER_reactor lie inside the ID box "
                                                     "(not unseen); KSTAR, NSTX, Spheromak are out-of-box with an uncontrolled combined shift")
                if head_tab is not None:
                    D["anchors_zero_shot"][d]["head"] = d if d in ID5 else head_tab[f"anchor:{d}"]["head"]
                store.commit()
                log(f"anchors zero-shot {d}: rel_l2_full mean {D['anchors_zero_shot'][d]['rel_l2_full']['mean']}")
            del net

    if cfg["tune"]:
        run_tune(cfg, D, store, pretrained, norm, data_dir, sub, s, device)
        D["runs"][-1]["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        store.commit()
        log(f"--tune: done -> {out_path} (block 'tune'); main fits untouched")
        return

    if cfg["pretrain_only"]:
        D["runs"][-1]["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        D["pretrain_only_done"] = True
        store.commit()
        log(f"--pretrain_only: stopping after pretraining + anchors -> {out_path}; "
            f"re-run without it (any adaptation settings) to reuse {ck_final}")
        return
    D.pop("pretrain_only_done", None)

    # =========================================================== 3. targets
    for tgt in cfg["targets"]:
        anchor_dev = tgt.split(":", 1)[1] if tgt.startswith("anchor:") else None
        if anchor_dev:             # RUN_PLAN P2c anchor target: pool = its 1000 train rows, test = its 200 test rows
            ad_path = a_path
            with h5py.File(a_path, "r") as f:
                nm, ts = f["device"][:].astype(str), f["is_test"][:].astype(bool)
            pool_rows, test_rows = np.nonzero((nm == anchor_dev) & ~ts)[0], np.nonzero((nm == anchor_dev) & ts)[0]
            if cfg["max_eval"]:
                test_rows = test_rows[:cfg["max_eval"]]
            pool_n = len(pool_rows)
        else:
            ad_path = os.path.join(data_dir, f"{tgt}_adapt.h5")
            with h5py.File(ad_path, "r") as f:
                pool_n = f["psi"].shape[0]
        pre_t = (lambda h=head_of(tgt): pretrained(h))
        # N = the whole pool is a from-scratch reference point only (RUN_PLAN P1): no pretrained strategy there
        units = [(dr, N, st) for dr in cfg["draws"] for N in cfg["budgets"] for st in cfg["strategies"]
                 if N < pool_n or st == "scratch"]
        keys = {(dr, N, st): f"{tgt}/draw{dr}/N{N}/{st}{adapt_id}" for dr, N, st in units}
        pending = [u for u in units if keys[u] not in D["fits"]]
        need_zs = tgt not in D["zero_shot"]
        if not pending and not need_zs:
            log(f"target {tgt}: all units present, skipping")
            continue
        if anchor_dev:
            T = to_device(read_split(a_path, sub, rows=test_rows), device)
        else:
            T = to_device(read_split(os.path.join(data_dir, f"{tgt}_test.h5"), sub, n=cfg["max_eval"]), device)
            data_file_record(D, os.path.join(data_dir, f"{tgt}_test.h5"), cfg["verify_sha"])
        eval_floor(f"{tgt}_test", T)
        keep_ps = (tgt == "interp")
        if need_zs:
            D["zero_shot"][tgt] = evaluate(pre_t(), T, norm, device, physics=physics, per_sample=True)
            if head_tab is not None:
                D["zero_shot"][tgt]["head"] = head_tab[tgt]["head"]
            store.commit()
            log(f"{tgt} zero-shot: rel_l2_full mean {D['zero_shot'][tgt]['rel_l2_full']['mean']}")
        if not pending:
            continue
        data_file_record(D, ad_path, cfg["verify_sha"])
        pool = read_split(ad_path, sub, rows=pool_rows) if anchor_dev else read_split(ad_path, sub)
        to_device(pool, device)
        if anchor_dev and arch == "POD_MLP":
            sys.exit("anchor targets are not implemented for POD_MLP (basis augmentation reads <target>_adapt.h5)")
        pool129 = None if anchor_dev else pod_fields_of(arch, ad_path, norm)      # POD_MLP: adaptation fields
        test129 = None if anchor_dev else pod_fields_of(arch, os.path.join(data_dir, f"{tgt}_test.h5"), norm)
        for (dr, N, st) in pending:
            key = keys[(dr, N, st)]
            idx = (np.sort(np.random.default_rng([P2C_SUBSET_SEED, ANCHOR_TARGETS.index(anchor_dev), dr]).permutation(pool.n)[:N])
                   if anchor_dev else subset_rows(pool, dr, N))     # anchor targets: nested prefixes of one permutation
            assert len(idx) == N and idx.max() < pool.n, f"bad subset {key}"
            useed = unit_seed(seed, key[:len(key) - len(adapt_id)])     # independent of the adapt protocol: same init / batch order across protocols
            torch.manual_seed(useed)
            net = adapt_net(st, arch, s, pre_t, device,
                                  pod_fields=None if pool129 is None else pool129[torch.as_tensor(idx)])
            n_tr = set_trainable(net, STRATEGY_MODE[st], arch)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            hp_st = adapt_hp_for(cfg, st)
            res = train_loop(net, pool, idx, norm, hp_st, cfg["epochs_adapt"], min(cfg["batch"], N), device,
                             useed, f"{key}")
            ev = evaluate(net, T, norm, device, physics=physics, per_sample=keep_ps)
            D["fits"][key] = dict(target=tgt, draw=dr, N=N, strategy=st, adapt_id=adapt_id, adapt_hp=hp_st,
                                  **({"pod": pod_report(net, test129, device)} if arch == "POD_MLP" else {}),
                                  epochs_adapt=cfg["epochs_adapt"], n_trainable=n_tr, n_params=n_params(net),
                                  peak_gpu_gb=(torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None),
                                  subset_sha=hashlib.sha256(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()[:16],
                                  seed=useed, eval=ev, **res,
                                  **({"head": head_tab[tgt]["head"]} if head_tab is not None and st != "scratch" else {}))
            store.commit()
            log(f"{key}: rel_l2_full mean {ev['rel_l2_full']['mean']} | trainable {n_tr} | fit {res['wall_s']:.1f}s")
            del net
        del pool, T
        if device.type == "cuda":
            torch.cuda.empty_cache()

    D["runs"][-1]["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    D["complete"] = True
    store.commit()
    log(f"DONE -> {out_path}")


if __name__ == "__main__":
    main()
