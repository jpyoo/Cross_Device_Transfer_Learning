"""POD-MLP: the P1 MLP baseline of RUN_PLAN (spec: docs/RUN_PLAN.md, P3, decided 2026-10-09).

Encode / predict / decode:
  1. POD of the psi fields at the original 129x129 resolution, computed on the pretraining training
     set (the first n_train samples of id_train), in the driver's normalized units (psi / psi_scale).
     Centred: mean field + r modes. r = the smallest rank whose explained variance (of the centred
     data) is >= POD_EV, capped at POD_RMAX.
  2. An MLP maps the 8 normalized scalars to r coefficients, each expressed in units of that mode's
     standard deviation over the training set (sigma_k), so all outputs are O(1).
  3. Decode: psi = mean + sum_k (sigma_k z_k) v_k, evaluated at the nodes of the training grid
     (the exact ::2 / ::4 subsample of 129 for s = 65 / 33). Loss and errors are the driver's usual
     per-sample relative L2 on that grid (the same as every other arch).

Transfer (pretrained strategies only: new_head, head_only, partial_backbone, full_finetune):
  `augment(fields)`, before training, with ONLY the N adaptation fields (129x129, normalized):
  project onto the current basis, SVD of the residuals, keep the leading residual modes by the same
  explained-variance criterion on the residual energy (capped at N), orthonormalize them against the
  basis (re-orthogonalization + QR, so the augmented basis stays exactly orthonormal), append them.
  Each new mode gets one new head output unit with weight and bias ZERO (the adapted model equals
  the pretrained one before training); sigma of a new mode = rms of the N samples' projections.
  The basis is a buffer, never trainable. Scratch keeps the training-set basis fixed (no augmentation).

Backbone / head split (campaign_core strategies): backbone = the MLP blocks (`net`, a ModuleList of
Linear+GELU blocks; `partial_backbone` trains net[-1] + head); head = the final Linear (hidden -> r).
"""

import torch
import torch.nn as nn

POD_EV = 1.0 - 1e-6        # explained-variance threshold for r (and for the added modes)
POD_RMAX = 400
POD_WIDTH, POD_DEPTH = 512, 4
N_SCALARS = 8
S_FULL = 129


def fit_pod(fields, ev=POD_EV, r_max=POD_RMAX, seed=0):
    """fields: (n, 129*129) float64, normalized psi. Returns dict(mean, V (D, r), sigma (r,), r, ev, ...)."""
    mean = fields.mean(0)
    Xc = fields - mean
    tot = float((Xc ** 2).sum())
    g = torch.Generator().manual_seed(seed)
    q = min(r_max + 20, min(Xc.shape))
    torch.manual_seed(seed)
    _, S, V = torch.svd_lowrank(Xc, q=q, niter=6)
    S, V = S[:r_max], V[:, :r_max]
    cum = (S ** 2).cumsum(0) / tot
    hit = torch.nonzero(cum >= ev)
    r = int(hit[0]) + 1 if len(hit) else len(S)
    V = V[:, :r].contiguous()
    sigma = S[:r] / (fields.shape[0] ** 0.5)          # std of the coefficients over the training set
    return dict(mean=mean.float(), V=V.float(), sigma=sigma.float(), r=r, explained_variance=float(cum[r - 1]),
                ev_threshold=ev, r_max=r_max, n_fit=int(fields.shape[0]), total_energy=tot)


def sub_index(s, device=None):
    """Flat indices (into 129*129) of the s x s grid that is the exact ::stride subsample of 129."""
    stride = (S_FULL - 1) // (s - 1)
    if (s - 1) * stride != S_FULL - 1:
        raise ValueError(f"POD-MLP decodes on exact subsamples of {S_FULL} (33, 65, 129); got s={s}")
    i = torch.arange(0, S_FULL, stride, device=device)
    return (i[:, None] * S_FULL + i[None, :]).reshape(-1)


class PODMLPBackbone(nn.Module):
    def __init__(self, width=POD_WIDTH, depth=POD_DEPTH):
        super().__init__()
        dims = [N_SCALARS] + [width] * depth
        self.net = nn.ModuleList(nn.Sequential(nn.Linear(a, b), nn.GELU()) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x):
        h = x[:, 0, 0, :N_SCALARS].float()             # the 8 scalars are constant channels 0-7
        for blk in self.net:
            h = blk(h)
        return h


class PODNet(nn.Module):
    def __init__(self, pod, width=POD_WIDTH, depth=POD_DEPTH):
        super().__init__()
        self.backbone = PODMLPBackbone(width, depth)
        self.head = nn.Linear(width, pod["r"])
        self.register_buffer("mean", pod["mean"].clone())
        self.register_buffer("V", pod["V"].clone())
        self.register_buffer("sigma", pod["sigma"].clone())
        self._sub = {}

    @property
    def rank(self):
        return self.V.shape[1]

    def _idx(self, s, device):
        k = (s, str(device))
        if k not in self._sub:
            self._sub[k] = sub_index(s, device)
        return self._sub[k]

    def forward(self, x):
        s = x.shape[1]
        z = self.head(self.backbone(x))                # (B, r)
        idx = self._idx(s, x.device)
        field = self.mean[idx] + (z * self.sigma) @ self.V[idx].T
        return field.reshape(x.shape[0], s, s, 1)

    def stats(self, x):                                 # training-diagnostics hook (as GSNet)
        with torch.no_grad():
            pred = self(x)
        return {"pred_std": pred.std().item(), "pred_abs_mean": pred.abs().mean().item(), "rank": self.rank}

    def fresh_head(self):
        """new_head: a freshly initialized head for the current rank."""
        self.head = nn.Linear(self.head.in_features, self.rank).to(self.V.device)
        return self

    @torch.no_grad()
    def project(self, fields, V=None):
        """Relative L2 projection error of fields (n, D, normalized) onto mean + span(V)."""
        V = self.V if V is None else V
        c = (fields - self.mean) @ V
        rec = self.mean + c @ V.T
        return (fields - rec).norm(dim=1) / fields.norm(dim=1)

    @torch.no_grad()
    def augment(self, fields, ev=POD_EV):
        """Append exact POD modes of the residuals of `fields` (N, D; the N adaptation samples only).
        Returns a dict for the report. New head rows are zero, so the model output is unchanged."""
        N = fields.shape[0]
        Xc = fields.to(self.V) - self.mean
        R = Xc - (Xc @ self.V) @ self.V.T
        res_energy = float((R ** 2).sum())
        if N == 0 or res_energy <= 0:
            return dict(n_added=0, residual_energy_frac=0.0, rank=self.rank)
        _, S, Wt = torch.linalg.svd(R.double(), full_matrices=False)
        cum = (S ** 2).cumsum(0) / float((S ** 2).sum())
        hit = torch.nonzero(cum >= ev)
        k = min(int(hit[0]) + 1 if len(hit) else len(S), N)
        k = int((S[:k] > S[0] * 1e-7).sum())             # drop numerically null directions
        W = Wt[:k].T.to(self.V)
        for _ in range(2):                              # re-orthogonalize against the basis, then QR
            W = W - self.V @ (self.V.T @ W)
        W, _ = torch.linalg.qr(W)
        sig = ((R @ W) ** 2).mean(0).sqrt().clamp_min(1e-12)
        old = self.head
        new = nn.Linear(old.in_features, old.out_features + k).to(old.weight.device)
        new.weight.zero_(); new.bias.zero_()
        new.weight[:old.out_features] = old.weight
        new.bias[:old.out_features] = old.bias
        self.head = new
        self.V = torch.cat([self.V, W], 1)
        self.sigma = torch.cat([self.sigma, sig], 0)
        self._sub = {}
        tot = float((Xc ** 2).sum())
        return dict(n_added=k, residual_energy_frac=res_energy / tot if tot > 0 else 0.0, rank=self.rank)
