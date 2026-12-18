"""Orthogonal 2-D DWT / IDWT as fixed strided convolutions (pure torch, no numpy in forward).

Copied verbatim (below this header) from Kazuma's resilient-neural-operator project,
`src/models/wavelets.py` at commit 25ba0a9 (same author). It was checked there against pywt and
pytorch_wavelets 1.3.0 (coefficients, subband order, symmetric-mode sizes). Used by
`models_wno_dwt.py` for the standard (paper / official v1.0.0) WNO.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def filter_bank(wavelet: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(lo, hi) analysis filters in correlation order (reversed dec_lo / dec_hi), float64.
    Taken from pywt at construction (stored as buffers, so a deployed model needs no pywt)."""
    import pywt

    w = pywt.Wavelet(wavelet)
    if not w.orthogonal:
        raise ValueError(f"{wavelet}: only orthogonal wavelets (the synthesis is the adjoint)")
    lo = torch.tensor(w.dec_lo[::-1], dtype=torch.float64)
    hi = torch.tensor(w.dec_hi[::-1], dtype=torch.float64)
    return lo, hi


MODES = ("periodization", "symmetric")


def _sym_pad_last(x: torch.Tensor, left: int, right: int) -> torch.Tensor:
    """Half-sample symmetric extension of the last axis (pywt "symmetric": x1 x0 | x0 ... |
    xN-1 xN-2), built from flips and slices (ONNX-exportable)."""
    parts = []
    if left:
        parts.append(x[..., :left].flip(-1))
    parts.append(x)
    if right:
        parts.append(x[..., -right:].flip(-1))
    return torch.cat(parts, -1)


def _analysis_1d(x: torch.Tensor, wk: torch.Tensor, dim: int, mode: str) -> torch.Tensor:
    """One stride-2 correlation along `dim` (-1 = W or -2 = H) of x (B, C, H, W) with the K
    filters in `wk` ((K, 1, 1, L) for W, (K, 1, L, 1) for H) -> (B, C, K, ...). Channels are
    folded into the batch, so the conv weight is a constant buffer (ONNX needs a static kernel).
    periodization: circular pad (L/2 - 1, L/2), N/2 outputs. symmetric (pywt): half-sample
    symmetric pad (L - 2, L - 1), floor((N + L - 1)/2) outputs."""
    B, C, H, W = x.shape
    K, L = wk.shape[0], max(wk.shape[2], wk.shape[3])
    xb = x.reshape(B * C, 1, H, W)
    if dim == -2:
        xb = xb.transpose(-1, -2)
    if mode == "periodization":
        xp = F.pad(xb, (L // 2 - 1, L // 2, 0, 0), mode="circular")
    else:
        xp = _sym_pad_last(xb, L - 2, L - 1)
    kw = wk if dim == -1 else wk.transpose(-1, -2)  # always correlate along the last axis
    y = F.conv2d(xp, kw.to(x.dtype), stride=(1, 2))
    if dim == -2:
        y = y.transpose(-1, -2)
    return y.view(B, C, K, *y.shape[2:])


def _fold_last(z: torch.Tensor, n: int, lp: int) -> torch.Tensor:
    """Periodic fold of the last axis: position i -> (i - lp) mod n, for len(z) = n + L - 2 with
    L - 2 <= n. Slices, pads and adds only (ONNX has no index_add)."""
    core = z[..., lp : lp + n]
    head = z[..., :lp]  # -> the last lp positions
    tail = z[..., lp + n :]  # -> the first len(tail) positions
    out = core
    if lp:
        out = out + F.pad(head, (n - lp, 0))
    if tail.shape[-1]:
        out = out + F.pad(tail, (0, n - tail.shape[-1]))
    return out


def _synthesis_1d(y: torch.Tensor, wk: torch.Tensor, dim: int, n: int, mode: str) -> torch.Tensor:
    """Inverse of `_analysis_1d`: y (B, C, K, h, w) -> (B, C, ...) of length n along `dim`.
    periodization: the adjoint, overhang folded back periodically. symmetric (pywt idwt):
    upsample + full convolution with the reconstruction filters, samples [L - 2, L - 2 + n)."""
    B, C, K, h, w = y.shape
    L = max(wk.shape[2], wk.shape[3])
    yb = y.reshape(B * C, K, h, w)
    if dim == -2:
        yb = yb.transpose(-1, -2)
    kw = wk if dim == -1 else wk.transpose(-1, -2)
    z = F.conv_transpose2d(yb, kw.to(y.dtype), stride=(1, 2))  # (BC, 1, ., 2m + L - 2)
    if mode == "periodization":
        z = _fold_last(z, n, L // 2 - 1)
    else:
        z = z[..., L - 2 : L - 2 + n]
    if dim == -2:
        z = z.transpose(-1, -2)
    return z.view(B, C, *z.shape[2:])


def _banks(wavelet: str) -> tuple[torch.Tensor, torch.Tensor]:
    lo, hi = filter_bank(wavelet)
    f = torch.stack([lo, hi]).float()  # (2, L): [lo, hi]
    return f.view(2, 1, 1, -1), f.view(2, 1, -1, 1)  # along W, along H


class DWT2d(nn.Module):
    """J-level 2-D DWT, `mode` "periodization" (exact N/2 halving; the edge form) or
    "symmetric" (pywt / pytorch_wavelets default, used by the published WNO).
    forward(x) -> (yl, [yh_1 (finest), ..., yh_J])."""

    def __init__(self, wavelet: str = "haar", levels: int = 1, mode: str = "periodization"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.wavelet, self.levels, self.mode = wavelet, int(levels), mode
        bw, bh = _banks(wavelet)
        self.register_buffer("bank_w", bw)  # persistent: a deployed model needs no pywt
        self.register_buffer("bank_h", bh)

    def level(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, C, H, W = x.shape
        L = self.bank_w.shape[-1]
        if min(H, W) < max(L // 2, L - 2):  # the extension would need more than one wrap/mirror
            raise ValueError(
                f"DWT2d({self.wavelet}, {self.mode}): level input {H}x{W} shorter than "
                f"max(L/2, L - 2) = {max(L // 2, L - 2)} (review 2026-10-07, M1)"
            )
        if self.mode == "periodization" and (H % 2 or W % 2):
            raise ValueError(f"DWT2d(periodization): odd size {H}x{W}")
        r = _analysis_1d(x, self.bank_w, -1, self.mode)  # (B, C, 2, H, w): along W [lo, hi]
        w2 = r.shape[-1]
        rr = _analysis_1d(r.reshape(B, 2 * C, H, w2), self.bank_h, -2, self.mode)  # along H
        rr = rr.view(B, C, 2, 2, rr.shape[-2], w2)  # [W band][H band]
        cA = rr[:, :, 0, 0]
        # pywt.dwt2 order: cH = H-detail of W-approx, cV = W-detail of H-approx, cD = both
        yh = torch.stack([rr[:, :, 0, 1], rr[:, :, 1, 0], rr[:, :, 1, 1]], 2)
        return cA, yh

    def forward(self, x: torch.Tensor):
        yh = []
        for _ in range(self.levels):
            x, d = self.level(x)
            yh.append(d)
        return x, yh


class IDWT2d(nn.Module):
    """Inverse of `DWT2d` (same wavelet and mode): forward((yl, yh), size=None) -> x. In
    symmetric mode a reconstructed approximation one sample larger than the next finer detail
    is cropped (as pywt.waverec2 / pytorch_wavelets); `size` crops the final output."""

    def __init__(self, wavelet: str = "haar", mode: str = "periodization"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.wavelet, self.mode = wavelet, mode
        bw, bh = _banks(wavelet)
        self.register_buffer("bank_w", bw)
        self.register_buffer("bank_h", bh)
        self.L = bw.shape[-1]

    def _n(self, m: int) -> int:
        return 2 * m if self.mode == "periodization" else 2 * m - self.L + 2

    def level(self, cA: torch.Tensor, yh: torch.Tensor) -> torch.Tensor:
        B, C, h, w = yh.shape[0], yh.shape[1], yh.shape[-2], yh.shape[-1]
        if cA.shape[-2] - h not in (0, 1) or cA.shape[-1] - w not in (0, 1):
            raise ValueError(f"IDWT2d: approximation {tuple(cA.shape[-2:])} vs detail {(h, w)}")
        cA = cA[..., :h, :w]
        w_lo = torch.stack([cA, yh[:, :, 0]], 2)  # W-approx: [H lo, H hi]
        w_hi = torch.stack([yh[:, :, 1], yh[:, :, 2]], 2)  # W-detail: [H lo, H hi]
        r = _synthesis_1d(
            torch.stack([w_lo, w_hi], 2).reshape(B, 2 * C, 2, h, w),
            self.bank_h,
            -2,
            self._n(h),
            self.mode,
        )  # undo H
        return _synthesis_1d(
            r.reshape(B, C, 2, r.shape[-2], w), self.bank_w, -1, self._n(w), self.mode
        )  # undo W

    def forward(self, coeffs, size=None) -> torch.Tensor:
        x, yh = coeffs
        for d in reversed(yh):
            x = self.level(x, d)
        if size is not None:
            x = x[..., : size[0], : size[1]]
        return x
