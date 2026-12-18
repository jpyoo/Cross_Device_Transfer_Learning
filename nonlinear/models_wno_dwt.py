"""Standard Wavelet Neural Operator (Tripura & Chakraborty, arXiv 2205.02191 / CMAME 2023):
the DWT form of the paper and of the official code `Version 1.0.0` (github.com/TapasTripura/WNO).

Why this file exists: `models.BaseWNO2d` (+ `utilities.WaveConv2dCwt`) is the official but
deleted "v3" layer (`wavelet_convolution_v3.py`, added 2025-01-19, removed 2025-08-19, still in
github.com/TapasTripura/WNO-V3). It is a DTCWT followed by an FFT of the wavelet coefficients,
truncated to modes//omega + 1. No paper describes it, and at 33x33 with J=4, omega=8 it keeps
1x1 Fourier mode per block. This module is the published form, for comparison.

Wavelet integral layer = official v1.0.0 `WaveConv2d` as in `wno_2d_Darcy.py` (also `wno_2d_ERA5.py`,
`wno_2d_ERA5_time.py`; github.com/TapasTripura/WNO, HEAD 8133e13): a J-level 2-D
DWT (db4, pywt "symmetric" boundary). The level-J approximation and ALL THREE level-J details
(LH, HL, HH) are each mixed by a real per-position channel matrix (einsum "bixy,ioxy->boxy");
every finer level passes through unchanged; inverse DWT. Weights are real, initialised
uniform[0, 1/(c_in c_out)), as in the official code. The official scripts are split 3/3: Darcy,
ERA5, ERA5_time mix approx + LH/HL/HH; time_NS, AC and Darcy_notch mix only approx + LH (their
weights3/4 are commented out). The Darcy form is used here because the GS problem is closest to
the paper's basic Darcy benchmark (steady, elliptic) -- decided 2026-10-09.
Verified numerically against the official Darcy WaveConv2d (same weights, float32): see
scripts/check_wno_dwt_parity.py. One deliberate difference: for odd sizes the inverse DWT returns
one extra row/column, which is cropped back to the input size (the official scripts pad the input
by 1 instead).

Backbone interface = models.BaseWNO2d (same attribute names, so campaign_core's head/backbone
split and its partial-backbone strategy work unchanged): `fc0` lift on (B, s, s, C_in),
`conv[i]` wavelet layers, `w[i]` 1x1 convs, act between layers (GELU, as v1.0.0 / the paper),
none after the last. Output (B, width, s, s). Grid coordinates are not appended: the gs_v2
inputs already carry each sample's physical R, Z.

The DWT/IDWT are fixed strided convolutions (`wavelets_dwt.py`), pure torch: no numpy and no
per-forward module construction.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from wavelets_dwt import DWT2d, IDWT2d


class WaveConv2dDWT(nn.Module):
    # Resolution-agnostic evaluation (owner request, 2026-10-27, for the discretization-transfer test):
    # the published layer sizes its weights to the level-J coefficient grid of the TRAINING resolution.
    # With this flag, an input of another size is transformed with J' = J + round(log2(s / s_train))
    # levels, so that the level-J' approximation/detail grid matches the trained one (the wavelet
    # analogue of FNO keeping a fixed number of Fourier modes); any residual size mismatch from the
    # boundary extension is cropped / zero-padded. At the training size the forward pass is unchanged.
    resolution_agnostic = True

    def __init__(self, width, size, level=3, wavelet="db4", mode="symmetric"):
        super().__init__()
        self.size = list(size)
        self.level, self.wavelet, self.mode = level, wavelet, mode
        self.dwt = DWT2d(wavelet, level, mode)
        self.idwt = IDWT2d(wavelet, mode)
        self._dwts = {}          # (levels, device) -> DWT2d, for other input sizes (plain dict: not in state_dict)
        with torch.no_grad():  # coefficient sizes from a dummy transform, as the official code
            yl, _ = self.dwt(torch.zeros(1, 1, *self.size))
        self.modes1, self.modes2 = yl.shape[-2:]
        scale = 1.0 / (width * width)
        shape = (width, width, self.modes1, self.modes2)
        self.weights1 = nn.Parameter(scale * torch.rand(*shape))   # approximation
        self.weights2 = nn.Parameter(scale * torch.rand(*shape))   # level-J LH
        self.weights3 = nn.Parameter(scale * torch.rand(*shape))   # level-J HL
        self.weights4 = nn.Parameter(scale * torch.rand(*shape))   # level-J HH

    @staticmethod
    def mul2d(x, w):
        return torch.einsum("bixy,ioxy->boxy", x, w)

    def _dwt_for(self, levels, device):
        if levels == self.level:
            return self.dwt
        key = (levels, str(device))
        if key not in self._dwts:
            self._dwts[key] = DWT2d(self.wavelet, levels, self.mode).to(device)
        return self._dwts[key]

    @staticmethod
    def _fit(t, h, w):
        """Crop or zero-pad the last two dims of t to (h, w)."""
        t = t[..., :h, :w]
        ph, pw = h - t.shape[-2], w - t.shape[-1]
        if ph > 0 or pw > 0:
            t = F.pad(t, (0, max(pw, 0), 0, max(ph, 0)))
        return t

    def forward(self, x):
        s = tuple(x.shape[-2:])
        levels = self.level
        if self.resolution_agnostic and list(s) != self.size:
            levels = max(1, self.level + int(round(math.log2(max(s) / max(self.size)))))
        yl, yh = self._dwt_for(levels, x.device)(x)
        top = yh[-1]                                   # (B, C, 3, h, w): level-J LH, HL, HH (all mixed)
        h, w = yl.shape[-2:]
        if (h, w) != (self.modes1, self.modes2):       # only off the training grid
            yl, top = self._fit(yl, self.modes1, self.modes2), self._fit(top, self.modes1, self.modes2)
        mixed = torch.stack([self.mul2d(top[:, :, 0], self.weights2), self.mul2d(top[:, :, 1], self.weights3),
                             self.mul2d(top[:, :, 2], self.weights4)], 2)
        out_l = self.mul2d(yl, self.weights1)
        if (h, w) != (self.modes1, self.modes2):
            out_l, mixed = self._fit(out_l, h, w), self._fit(mixed, h, w)
        return self.idwt((out_l, [*yh[:-1], mixed]), size=s)


class DWTWNO2d(nn.Module):
    def __init__(self, width, level, layers, size, in_channel, wavelet="db4", mode="symmetric"):
        super().__init__()
        self.width, self.layers = width, layers
        self.fc0 = nn.Linear(in_channel, width)
        self.conv = nn.ModuleList(WaveConv2dDWT(width, size, level, wavelet, mode) for _ in range(layers))
        self.w = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(layers))

    def forward(self, x):
        x = self.fc0(x).permute(0, 3, 1, 2)            # (B, s, s, C) -> (B, width, s, s)
        for i, (k, w) in enumerate(zip(self.conv, self.w)):
            x = k(x) + w(x)
            if i != self.layers - 1:
                x = F.gelu(x)
        return x
