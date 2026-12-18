"""
Loader for the revision dataset (data/nonlinear_gs/<device>.npz, built by
generate_nonlinear_dataset.py), assembling tensors in the input/output
convention every model in this project already uses:

    Input  (n, s, s, 11): per-point features -- the 6 achieved profile
        parameters [amp_p, alpha_p, beta_p, amp_f, alpha_f, beta_f] and the
        3 geometry parameters [epsilon, kappa, delta] broadcast to every grid
        point, concatenated with the (R, Z) grid. This replaces the old
        [A, epsilon, kappa, delta, R, Z] (n, s, s, 6) convention: A doesn't
        exist once p' and FF' vary independently. Models take the channel
        count as a config value (WNO/FNO `in_channel`, MLP `in_ch`) -> 11.
    Output (n, s, s, 1): the full psi(R, Z) field.

Resolution: the stored field is 129x129 (odd on purpose -- see the generator);
`subsample` = 4 -> 33x33 (the training grid, the paper's 32x32 plus the Z=0
row), 2 -> 65x65, 1 -> 129x129. Every sub-grid contains Z=0 and is exactly
mirror-symmetric, so Z -> -Z is an index flip at every resolution. Coordinates
are R[::k], Z[::k] -- carried from the file, never re-derived with linspace,
so a model trained at one resolution and evaluated at another sees consistent
(R, Z) channels.

Split: taken from the file's `is_test` flag (fixed at generation time, one
split for every consumer). `n_train` may cap the training set (for budget
experiments); it never reshuffles.
"""

import os
import numpy as np
import torch

DEVICES = ["DIII_D_0", "DIII_D_1", "DIII_D_ITER_Like_0", "ITER",
           "ITER_reactor", "KSTAR", "NSTX", "Spheromak"]
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "nonlinear_gs")

N_PARAM_CHANNELS, N_GEOM_CHANNELS, N_GRID_CHANNELS = 6, 3, 2
N_INPUT_CHANNELS = N_PARAM_CHANNELS + N_GEOM_CHANNELS + N_GRID_CHANNELS  # 11
PARAM_KEYS = ("amp_p", "alpha_p", "beta_p", "amp_f", "alpha_f", "beta_f")


def load_device(device_name, data_dir=DATA_DIR):
    path = os.path.join(data_dir, f"{device_name}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found -- run Solovev/generate_nonlinear_dataset.py first")
    return np.load(path)


def assemble(d, idx, subsample=4):
    """Tensors for the samples at `idx`, at resolution 128/subsample."""
    r = subsample
    sol = d["sol"][idx][:, ::r, ::r]
    R, Z = d["R"][::r], d["Z"][::r]
    s = sol.shape[1]
    n = len(idx)
    params = np.stack([d[k][idx] for k in PARAM_KEYS], axis=1).astype(np.float32)
    grid = np.stack(np.meshgrid(R.astype(np.float32), Z.astype(np.float32), indexing="ij"), axis=-1)  # (s,s,2)
    geom = np.array([float(d["epsilon"]), float(d["kappa"]), float(d["delta"])], dtype=np.float32)

    inp = np.concatenate([
        np.broadcast_to(params[:, None, None, :], (n, s, s, N_PARAM_CHANNELS)),
        np.broadcast_to(geom[None, None, None, :], (n, s, s, N_GEOM_CHANNELS)),
        np.broadcast_to(grid[None], (n, s, s, N_GRID_CHANNELS)),
    ], axis=-1).astype(np.float32)
    out = sol[..., None].astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(inp)), torch.from_numpy(np.ascontiguousarray(out))


def load_nonlinear_geometry(device_name, n_train=None, subsample=4, data_dir=DATA_DIR,
                            include_reference=False):
    """Returns (train_in, train_out, test_in, test_out[, ref_in, ref_out]).

    train = nonlinear & ~is_test (capped at n_train, first n_train in file
    order -- generation order is already random), test = nonlinear & is_test,
    reference = exact Solov'ev samples (evaluation-only).
    """
    d = load_device(device_name, data_dir)
    is_ref, is_test = d["is_reference"], d["is_test"]
    tr_idx = np.where(~is_ref & ~is_test)[0]
    te_idx = np.where(~is_ref & is_test)[0]
    if n_train is not None:
        tr_idx = tr_idx[:n_train]
    tr_in, tr_out = assemble(d, tr_idx, subsample)
    te_in, te_out = assemble(d, te_idx, subsample)
    if not include_reference:
        return tr_in, tr_out, te_in, te_out
    ref_in, ref_out = assemble(d, np.where(is_ref)[0], subsample)
    return tr_in, tr_out, te_in, te_out, ref_in, ref_out


def device_meta(device_name, data_dir=DATA_DIR):
    d = load_device(device_name, data_dir)
    return dict(epsilon=float(d["epsilon"]), kappa=float(d["kappa"]), delta=float(d["delta"]),
                R=d["R"], Z=d["Z"], M1=float(d["M1"]), M2=float(d["M2"]))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from jay_mlp_baseline import MLPBackbone, MLPHead, MLPModel, LpLoss  # noqa: E402

    for sub, s_expected in ((4, 32), (2, 64), (1, 128)):
        tr_in, tr_out, te_in, te_out, ref_in, ref_out = load_nonlinear_geometry(
            "DIII_D_0", n_train=None, subsample=sub, include_reference=True)
        assert tr_in.shape[1:] == (s_expected, s_expected, N_INPUT_CHANNELS), tr_in.shape
        assert tr_out.shape[1:] == (s_expected, s_expected, 1)
        assert torch.isfinite(tr_in).all() and torch.isfinite(tr_out).all()
        print(f"subsample={sub}: train {tuple(tr_in.shape)} test {tuple(te_in.shape)} ref {tuple(ref_in.shape)}")

    tr_in, tr_out, te_in, te_out = load_nonlinear_geometry("DIII_D_0", n_train=32, subsample=4)
    model = MLPModel(MLPBackbone(in_ch=N_INPUT_CHANNELS, width=64, depth=4), MLPHead(width=64))
    pred = model(tr_in)
    loss = LpLoss()(pred, tr_out)
    loss.backward()
    assert pred.shape == tr_out.shape and torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print(f"forward/backward OK, random-init rel-L2 = {loss.item():.3f}")
    print("SMOKE TEST PASSED")
