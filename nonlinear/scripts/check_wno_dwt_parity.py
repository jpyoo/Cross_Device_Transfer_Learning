#!/usr/bin/env python3
"""Numerical parity of models_wno_dwt.WaveConv2dDWT with the official WNO v1.0.0 `WaveConv2d`.

    git clone https://github.com/TapasTripura/WNO /some/dir/WNO      # not vendored: no licence
    python scripts/check_wno_dwt_parity.py "/some/dir/WNO/Version 1.0.0/wno_2d_Darcy.py"

The official file is only parsed: its `WaveConv2d` class is extracted with `ast` and executed in an
isolated namespace (none of the script's top-level code runs). Both layers get the same weights and
input (float32, CPU; the official layer builds its pytorch_wavelets transforms in float32). They are
compared on the input-sized [:n, :n] window. The official inverse DWT returns n+1 for odd n, and the
official scripts pad the input to even size, while ours crops back to n.
Passes if the max abs difference is <= 1e-5. Checked 2026-10-09 against HEAD 8133e13: Darcy 0 diff
to float32 rounding (~1e-6); the NS script (approx + LH only) differs by design.
"""
import ast
import os
import sys

import torch
from pytorch_wavelets import DWT, IDWT

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models_wno_dwt import WaveConv2dDWT  # noqa: E402


def official_waveconv(path):
    src = open(path).read()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "WaveConv2d")
    ns = dict(torch=torch, nn=torch.nn, DWT=DWT, IDWT=IDWT, device=torch.device("cpu"))
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), ns)
    return ns["WaveConv2d"]


def main():
    path = sys.argv[1]
    torch.manual_seed(0)
    C, J = 6, 3
    worst = 0.0
    for n in (33, 64):
        x = torch.randn(4, C, n, n)
        off = official_waveconv(path)(C, C, J, torch.zeros(1, C, n, n))
        ours = WaveConv2dDWT(C, [n, n], level=J)
        names = [k for k in ("weights1", "weights2", "weights3", "weights4") if hasattr(off, k)]
        if names != ["weights1", "weights2", "weights3", "weights4"]:
            print(f"{os.path.basename(path)} has {names}: not the 4-tensor (Darcy) form; parity not expected")
        with torch.no_grad():
            for k in names:
                getattr(ours, k).copy_(getattr(off, k))
        yo, yu = off(x.clone()), ours(x.clone())
        d = (yo[..., :n, :n] - yu).abs().max().item()
        worst = max(worst, d)
        print(f"n={n}: official {tuple(yo.shape[-2:])}, ours {tuple(yu.shape[-2:])}, max |diff| = {d:.3e}")
    print("PASS" if worst <= 1e-5 else "FAIL")
    sys.exit(0 if worst <= 1e-5 else 1)


if __name__ == "__main__":
    main()
