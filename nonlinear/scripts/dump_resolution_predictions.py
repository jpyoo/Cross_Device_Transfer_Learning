"""Dump predicted psi fields of ONE equilibrium on several discretizations for the qualitative
discretization-transfer figure (scripts/make_resolution_figure.py).

No retraining and no new protocol: the seed-0 pretraining checkpoints of the P4 resolution study are
evaluated with the same code path as Solovev/eval_gs_v2_resolution.py (imported, never edited) on one row of
data/gs_v2/resolution.h5, and every relative L2 error is checked against the per-sample value stored in the
P4 raw results (results/raw/gs_v2_resolution/<run>.json).

Output: results/figures_data/resolution_predictions.npz with
    row, source_split, params/<k>
    <lvl>/R, <lvl>/Z (1-d), <lvl>/mask, <lvl>/gt, <lvl>/<model>           lvl in LEVELS (grids)
    points/pts (P, 2), points/ref, points/<model>                         coordinate models and POD-MLP only
and results/figures_data/resolution_predictions_check.json (dump vs stored rel-L2 inside the plasma).

    python scripts/dump_resolution_predictions.py [--row 175] [--device cpu] [--force]
"""
import argparse, json, sys
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.interpolate import RectBivariateSpline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Solovev"))
import train_gs_v2 as T  # noqa: E402
import eval_gs_v2_resolution as E  # noqa: E402  (Ref, plasma_mask, make_S, pod_*, seeded_points, rel)

# figure name -> run dir of the P4 study (seed 0; WNO = the owner's local pretraining evaluated with the
# resolution-agnostic layer, as in results/tables/p4; NOMAD/MIONet with the boundary enforced)
MODELS = {"FNO": "FNO_seed0", "WNO_DWT": "WNO_DWT_seed0_local", "POD_MLP": "POD_MLP_seed0",
          "NOMAD+bc_mask": "NOMAD_seed0_p1bc_sym-bc_mask", "MIONet+bc_mask": "MIONet_seed0_p1bc_sym-bc_mask"}
# level tag -> (h5 group, stride, raw-JSON family, raw-JSON level key)
LEVELS = {"u33": ("uniform/129", 4, "uniform_subsampled_129", "33"), "u129": ("uniform/129", 1, "uniform", "129"),
          "u513": ("uniform/513", 1, "uniform", "513"), "st129": ("stretched/129", 1, "stretched", "129"),
          "sh129": ("shifted/129", 1, "shifted", "129")}
OUT = ROOT / "results" / "figures_data" / "resolution_predictions.npz"
DATA = ROOT / "data" / "gs_v2" / "resolution.h5"
RAW = ROOT / "results" / "raw" / "gs_v2_resolution"
POINTS, POINTS_SEED = 2000, 20261008   # the P4 defaults (eval_gs_v2_resolution.main)


def load_net(run, dev):
    ck = torch.load(ROOT / "checkpoints/gs_v2" / run / "pretrain.pt", map_location="cpu", weights_only=False)
    arch, sub = ck["arch"], ck["subsample"]
    if arch == "POD_MLP":
        T.POD_STATE["pod"] = torch.load(ROOT / "checkpoints/gs_v2" / run / "pod.pt", map_location="cpu", weights_only=False)
    ident = ck.get("identity") or {}
    T.ARCH_WIDTH.clear()
    if ident.get("width") is not None:
        T.ARCH_WIDTH[arch] = ident["width"]
    T.SYMMETRY["mode"] = ident.get("symmetry") or "none"
    net = T.build_net(arch, 128 // sub + 1).to(dev)
    net.load_state_dict(ck["model"])
    net.eval()
    return net, arch, T.Norm(ck["norm"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", type=int, default=175, help="row of resolution.h5 (175 = negative-triangularity test 0)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if OUT.exists() and not a.force:
        print(f"{OUT} exists; use --force to rebuild"); return
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    r = a.row
    out, check = {"row": np.array(r)}, []
    with h5py.File(DATA, "r") as f:
        P = {k: f["params/" + k][:] for k in E.SCALARS}
        P["source_split"] = f["source_split"][:].astype(str)
        out["source_split"] = np.array(P["source_split"][r])
        for k in E.SCALARS:
            out[f"params/{k}"] = np.array(P[k][r])
        refs = {lv: E.Ref(f, grp, st) for lv, (grp, st, _, _) in LEVELS.items()}
        r129 = refs["u129"]
        r513 = E.Ref(f, "uniform/513", 1)
    for lv, Rr in refs.items():
        assert Rr.valid[r], (lv, "solve not valid for this row")
        out[f"{lv}/R"], out[f"{lv}/Z"] = Rr.R[r], Rr.Z[r]
        out[f"{lv}/mask"] = E.plasma_mask(P["epsilon"][r], P["kappa"][r], P["delta"][r], Rr.R[r], Rr.Z[r])
        out[f"{lv}/gt"] = Rr.psi[r].astype(np.float64)
    # scattered points: the same seeded draw and the same spline reference as eval_points
    rng = np.random.default_rng([POINTS_SEED, int(r)])
    R5, Z5 = r513.R[r], r513.Z[r]
    pts = E.seeded_points(P["epsilon"][r], P["kappa"][r], P["delta"][r], R5, Z5, 4 * max(R5[1] - R5[0], Z5[1] - Z5[0]), POINTS, rng)
    ref_pts = RectBivariateSpline(R5, Z5, r513.psi[r].astype(np.float64), kx=3, ky=3).ev(pts[:, 0], pts[:, 1])
    out["points/pts"], out["points/ref"] = pts, ref_pts

    for mname, run in MODELS.items():
        net, arch, norm = load_net(run, dev)
        raw = json.load(open(RAW / f"{run}.json"))
        for lv, (grp, st, fam, key) in LEVELS.items():
            Rr = refs[lv]
            P2 = dict(P); P2["_mask"] = [out[f"{lv}/mask"]]
            if arch == "POD_MLP":
                pred, _, _ = E.pod_predict_level(net, P, Rr, np.array([r]), norm, dev, r129)
            else:
                S = E.make_S(P2, Rr, np.array([r]), dev)
                pred = T.predict(net, S, np.arange(1), norm, dev, bs=1)
            pred = pred[0]
            out[f"{lv}/{mname}"] = pred
            e = float(E.rel(pred[None], out[f"{lv}/gt"][None], out[f"{lv}/mask"][None])[0])
            ent = raw["cross_resolution"][fam][key]
            stored = ent["per_sample"]["rel_l2_mask"][ent["per_sample"]["row"].index(r)] if ent.get("status") == "ok" else None
            check.append(dict(model=mname, level=lv, dump=e, stored=stored,
                              rel_diff=None if stored is None else (e - stored) / stored))
            print(f"{mname:14s} {lv:6s} dump {100*e:7.3f} %  stored {('%7.3f' % (100*stored)) if stored is not None else '   n/a '} %", flush=True)
        # scattered points
        if arch == "POD_MLP":
            dec = E.pod_decode129(net, P, np.array([r]), norm, dev)[0]
            pr = RectBivariateSpline(r129.R[r], r129.Z[r], dec, kx=3, ky=3).ev(pts[:, 0], pts[:, 1])
        elif arch in E.COORDINATE_BASED:
            nt, d = norm.tensors(dev), norm.d
            sc = (torch.tensor([[P[k][r] for k in E.SCALARS]], dtype=torch.float32, device=dev) - nt["sm"]) / nt["ss"]
            x = torch.empty(1, len(pts), T.N_CH, device=dev)
            x[..., :8] = sc[:, None, :]
            x[..., T.CH_R] = (torch.tensor(pts[:, 0], dtype=torch.float32, device=dev) - d["R_mean"]) / d["R_std"]
            x[..., T.CH_Z] = (torch.tensor(pts[:, 1], dtype=torch.float32, device=dev) - d["Z_mean"]) / d["Z_std"]
            x[..., T.CH_MASK] = 1.0
            with torch.no_grad():
                pr = net(x)[..., 0].double().cpu().numpy()[0] * d["psi_scale"]
        else:
            pr = None
        if pr is not None:
            out[f"points/{mname}"] = pr
            e = float(np.linalg.norm(pr - ref_pts) / np.linalg.norm(ref_pts))
            ap_ = raw["arbitrary_points"]
            stored = ap_["per_sample"]["surrogate_rel_l2"][ap_["per_sample"]["row"].index(r)] if ap_.get("status") == "ok" else None
            check.append(dict(model=mname, level="points", dump=e, stored=stored,
                              rel_diff=None if stored is None else (e - stored) / stored))
            print(f"{mname:14s} points dump {100*e:7.3f} %  stored {('%7.3f' % (100*stored)) if stored is not None else '   n/a '} %", flush=True)
        del net
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **out)
    json.dump(check, open(OUT.with_name("resolution_predictions_check.json"), "w"), indent=1)
    bad = [c for c in check if c["rel_diff"] is not None and abs(c["rel_diff"]) > 1e-3]
    print("wrote", OUT, len(out), "arrays;", "all errors match the stored per-sample values" if not bad else f"MISMATCH: {bad}")


if __name__ == "__main__":
    main()
