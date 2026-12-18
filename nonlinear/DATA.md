# Data

Data files are **not** in this repository; they are shared separately. Put them at the paths
below (relative to the repository root). Every directory carries a `manifest.json` (git SHA of
the generating code, config hash, per-split QA) and, where applicable, `SHA256SUMS`. Verify with

    (cd data/gs_v2 && sha256sum -c SHA256SUMS)
    (cd data/gs_v2_id100k && sha256sum -c SHA256SUMS)

## 1. gs_v2 — the main dataset (nonlinear p′/FF′, continuous shape sampling)

| Path | Size | What |
|---|---|---|
| `data/gs_v2/*.h5` | 1.6 GB | id_train (20k), id_test, 6 target families × (adapt 2,500 + test 500), anchors, resolution set |
| `data/gs_v2_id100k/id_train.h5` | 2.4 GB | **optional** 100k ID training set; first 20,000 samples identical to `data/gs_v2/id_train.h5` |

Full description (physics, splits, few-shot subsets, conventions, caveats):
`docs/notes/gs_v2_dataset_README.md`. Loader: `Solovev/load_gs_v2.py`.

To regenerate instead (deterministic; ~10 min on 22 CPU cores for gs_v2, ~9 min for the 100k set):

    python Solovev/generate_gs_dataset_v2.py --out data/gs_v2
    python Solovev/extend_gs_v2_id_train.py --n 100000 --out data/gs_v2_id100k

Both check their own output (the 100k script verifies its first 20k against gs_v2's id_train).
Solver verification: `python Solovev/verify_gs_solver_v2.py`.

## 2. Older datasets (only for reproducing the earlier Solov'ev-family campaign)

| Path | Size | Used by |
|---|---|---|
| `data/nonlinear_gs/<device>.npz` | 0.7 GB | `Solovev/campaign_*.py` (per-device nonlinear set, 129×129) |
| `Solovev/solovev_data_*.mat` | 0.3 GB | the original submitted paper's analytic Solov'ev data; root notebooks, `jay_mlp_baseline.py` |
| `Solovev/*_nonlinear_gs.npz` | 80 MB | `Solovev/train_nonlinear_benchmark.py` (pilot) |

`data/nonlinear_gs` can be regenerated with `python Solovev/generate_nonlinear_dataset.py`.
Note it comes from a first-order solver (`gs_solver.py`); gs_v2's second-order solver supersedes it.
