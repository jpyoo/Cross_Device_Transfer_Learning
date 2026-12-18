"""Dump predicted psi fields for the nonlinear-study prediction figure (RUN_PLAN P6 item 1).

Inputs : checkpoints/gs_v2/<run>/pretrain.pt (+ pod.pt for POD_MLP), results/raw/gs_v2/<run>.json (read only:
         fit seed, subset_sha, adapt hp), data/gs_v2/<fam>_{adapt,test}.h5.
Output : results/figures_data/nonlinear_predictions.npz (format: docstring of make_prediction_figure.py),
         results/figures_data/nonlinear_predictions_check.json (refit vs stored rel-L2 on the full test set).
Method : zero_shot = pretrained net; full_finetune/<N> = the P1 refit of Solovev/train_gs_v2.py main() (same unit
         seed, stored subset draw0/N, Adam+StepLR, batch min(32,N), 100 epochs, lr/wd/step/gamma from the JSON
         fit record), imported not re-implemented. Fields are de-normalised (physical psi), 33 x 33 grid.
Command: python scripts/dump_nonlinear_predictions.py [--device cpu] [--force]
Idempotent: rewrites the npz from scratch; exits early if it exists unless --force.
"""
import argparse, hashlib, json, os, sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Solovev"))
import train_gs_v2 as T  # noqa: E402  (imported, never edited)
from campaign_core import set_trainable  # noqa: E402

FAMS = ["interp", "neg_delta", "low_aspect", "high_kappa", "high_delta", "fp_shift"]
NS = [10, 100, 1000]
SUB = 4
# figure model name -> (arch, run dir, symmetry arm)
MODELS = {"FNO": ("FNO", "FNO_seed0", "none"), "WNO_DWT": ("WNO_DWT", "WNO_DWT_seed0", "none"),
          "POD_MLP": ("POD_MLP", "POD_MLP_seed0", "none"),
          "NOMAD+bc_mask": ("NOMAD", "NOMAD_seed0_p1bc_sym-bc_mask", "bc_mask"),
          "MIONet+bc_mask": ("MIONet", "MIONet_seed0_p1bc_sym-bc_mask", "bc_mask")}
OUT = ROOT / "results" / "figures_data" / "nonlinear_predictions.npz"
DATA = ROOT / "data" / "gs_v2"


def rel_l2(pred, true):
    d, t = (pred - true).reshape(len(pred), -1), true.reshape(len(pred), -1)
    return float((np.linalg.norm(d, axis=1) / np.linalg.norm(t, axis=1)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if OUT.exists() and not a.force:
        print(f"{OUT} exists; use --force to rebuild"); return
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    out, check = {}, []
    tests = {f: T.read_split(str(DATA / f"{f}_test.h5"), SUB) for f in FAMS}
    for f, S in tests.items():
        out[f"{f}/R"], out[f"{f}/Z"] = np.asarray(S.R64 if S.R64.ndim == 1 else S.R64[0]), \
            np.asarray(S.Z64 if S.Z64.ndim == 1 else S.Z64[0])
        out[f"{f}/mask"] = S.mask[0].cpu().numpy().astype(bool)
        out[f"{f}/gt"] = S.psi[0].double().cpu().numpy()
    for mname, (arch, run, sym) in MODELS.items():
        js = json.load(open(ROOT / "results/raw/gs_v2" / f"{run}.json"))
        ck_dir = ROOT / "checkpoints/gs_v2" / run
        ck = torch.load(ck_dir / "pretrain.pt", map_location="cpu", weights_only=False)
        norm = T.Norm(ck["norm"])
        T.SYMMETRY["mode"] = sym
        T.ARCH_WIDTH.clear()
        if js["config"].get("width"):
            T.ARCH_WIDTH[arch] = js["config"]["width"]
        if arch == "POD_MLP":
            T.POD_STATE["pod"] = torch.load(ck_dir / "pod.pt", map_location="cpu", weights_only=False)
        s = tests[FAMS[0]].s

        def pretrained():
            net = T.build_net(arch, s).to(dev)
            net.load_state_dict(ck["model"])
            return net

        for f in FAMS:
            S = tests[f]
            T.to_device(S, dev)
            allrows = np.arange(S.n)
            true = S.psi.double().cpu().numpy()

            def record(tag, net, stored):
                pred = T.predict(net, S, allrows, norm, dev)
                e = rel_l2(pred, true)
                out[f"{f}/{mname}/{tag}"] = pred[0]
                check.append(dict(model=mname, family=f, fit=tag, refit=e, stored=stored,
                                  rel_diff=(e - stored) / stored))
                print(f"{mname:15s} {f:11s} {tag:20s} refit {e:.5f} stored {stored:.5f} ({(e-stored)/stored:+.1%})", flush=True)

            record("zero_shot", pretrained(), js["zero_shot"][f]["rel_l2_full"]["mean"])
            ad = str(DATA / f"{f}_adapt.h5")
            pool = T.to_device(T.read_split(ad, SUB), dev)
            pool129 = T.pod_fields_of(arch, ad, norm)
            for N in NS:
                aid = next(iter(js["adapt_protocols"]))                      # one protocol per JSON
                key = f"{f}/draw0/N{N}/full_finetune{aid}"
                fit = js["fits"][key]
                idx = T.subset_rows(pool, 0, N)
                sha = hashlib.sha256(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()[:16]
                assert sha == fit["subset_sha"], f"{mname} {key}: subset sha {sha} != {fit['subset_sha']}"
                useed = T.unit_seed(js["config"]["seed"], key[:len(key) - len(aid)])
                assert useed == fit["seed"], f"{key}: seed {useed} != stored {fit['seed']}"
                torch.manual_seed(useed)
                net = T.adapt_net("full_finetune", arch, s, pretrained, dev,
                                  pod_fields=None if pool129 is None else pool129[torch.as_tensor(idx)])
                set_trainable(net, T.STRATEGY_MODE["full_finetune"], arch)
                T.train_loop(net, pool, idx, norm, fit["adapt_hp"], fit["epochs_adapt"], min(js["config"]["batch"], N),
                             dev, useed, key)
                record(f"full_finetune/{N}", net, fit["eval"]["rel_l2_full"]["mean"])
                del net
            del pool
            T.to_device  # (test split stays on device; small)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **out)
    json.dump(check, open(OUT.with_name("nonlinear_predictions_check.json"), "w"), indent=1)
    print("wrote", OUT, len(out), "arrays")


if __name__ == "__main__":
    main()
