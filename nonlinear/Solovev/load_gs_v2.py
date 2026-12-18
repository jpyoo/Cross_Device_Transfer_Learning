"""
Loader for the gs_v2 dataset (Solovev/generate_gs_dataset_v2.py). Dependencies: numpy, h5py.

    from load_gs_v2 import load_split, dimensionalize, subsample
    d = load_split("data/gs_v2/id_train.h5")              # dict of numpy arrays
    d = load_split("data/gs_v2/id_train.h5", operating_range_only=True)
    a = load_split("data/gs_v2/low_aspect_adapt.h5")
    few = a["subsets"]["draw0"]["N10"]       # indices of a fixed 10-shot subset (nested in N100, N1000)
    psi_Wb, Ip_A = dimensionalize(d["psi"], d["F0"], R0=1.67, B0=2.0)
    psi65, R65, Z65 = subsample(d["psi"], d["R"], d["Z"], 2)   # exact nested 65x65

Conventions (see data/gs_v2/README.md): code units R0 = 1, mu0 = 1, Ip = 1;
psi < 0 inside the plasma, 0 outside; arrays indexed [sample, i_R, j_Z].
"""
import h5py
import numpy as np

MU0 = 4e-7 * np.pi


def load_split(path, operating_range_only=False, exclude_reference=False, fields=None):
    """Arrays + params of one split file. Note: `subsets` index the UNFILTERED file; do not
    combine them with operating_range_only / exclude_reference."""
    out = {}
    with h5py.File(path, "r") as f:
        keep = np.ones(f["psi"].shape[0], bool)
        if operating_range_only:
            keep &= f["params/in_operating_range"][:].astype(bool)
        if exclude_reference:
            keep &= ~f["params/is_reference"][:].astype(bool)
        idx = np.nonzero(keep)[0]
        for k, v in f.items():
            if k == "subsets":   # adapt files: fixed nested few-shot index sets (unfiltered indices)
                out["subsets"] = {d: {n: v[d][n][:] for n in v[d]} for d in v}
                continue
            if isinstance(v, h5py.Group):
                for kk, vv in v.items():
                    out[kk] = vv[:][idx]
            elif fields is None or k in fields:
                arr = v[:]
                out[k] = arr[idx] if arr.ndim >= 1 and arr.shape[0] == len(keep) else arr
        out["attrs"] = dict(f.attrs)
        out["index"] = idx
    if "mask" in out:
        out["mask"] = out["mask"].astype(bool)
    return out


def dimensionalize(psi_hat, F0_hat, R0, B0):
    """Physical flux [Wb/rad] and plasma current [A] for a chosen major radius R0 [m]
    and vacuum toroidal field B0 [T] at R0. q(x) is unchanged (it fixed F0_hat).
    F0_phys = R0 B0 = F0_hat * mu0 Ip  =>  Ip = R0 B0 / (mu0 F0_hat);  psi = mu0 R0 Ip psi_hat."""
    F0_hat = np.asarray(F0_hat, float)
    Ip = R0 * B0 / (MU0 * F0_hat)
    scale = MU0 * R0 * Ip
    shp = (-1,) + (1,) * (np.ndim(psi_hat) - 1)
    return psi_hat * np.reshape(scale, shp), Ip


def subsample(psi, R, Z, step):
    """Exact nested sub-grid (129 -> 65 for step 2, -> 33 for step 4). Odd grid sizes
    keep the Z = 0 row, so the up-down symmetry of the field is preserved."""
    return psi[..., ::step, ::step], R[..., ::step], Z[..., ::step]


if __name__ == "__main__":
    import sys
    d = load_split(sys.argv[1])
    print({k: (v.shape if hasattr(v, "shape") else type(v).__name__) for k, v in d.items() if k != "attrs"})
    print({k: d["attrs"][k] for k in ("version", "split", "git_sha", "config_hash") if k in d["attrs"]})
