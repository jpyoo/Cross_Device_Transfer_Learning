# Cross-Device Transfer Learning for Grad–Shafranov Equilibria

Code, data recipes, pretrained models and result files for

> **Towards Data-Efficient Cross-Geometry Transfer of Neural Operator Surrogates for
> Grad–Shafranov Equilibria.** J. P. Yoo, W. Howes, Y. Ghai, K. Kobayashi, S. Chakraborty,
> S. B. Alam. Nature Communications, manuscript NCOMMS-26-049166 (revised version; the first
> submission was titled *Towards Data-Efficient Cross-Device Generalization of Grad–Shafranov
> Equilibria via Transfer Learning Neural Operators*).

The paper asks what a neural operator pretrained on fixed-boundary Grad–Shafranov equilibria of
many plasma shapes learns that transfers to an unseen shape, grid or profile family, and how much
target data the transfer saves. Two studies answer it:

| Part | Where | What |
|---|---|---|
| **Solov'ev study** | `cdtl/`, `scripts/`, `configs/` | the analytic Cerfon–Freidberg family on eight device shapes; FNO, WNO, MIONet, NOMAD, Sp²GNO and an MLP baseline; pretrain on five devices, adapt to three held-out ones |
| **Nonlinear study** | `nonlinear/` (own [README](nonlinear/README.md)) | second-order fixed-boundary solver; 20,000 equilibria with nonlinear p′, FF′ and continuous shape; five adaptation strategies at equal target budgets; pretraining-set size and composition; conventional baselines (POD-MLP, ridge, kernel ridge); physics diagnostics; discretization transfer; validation against ITER, DIII-D and KSTAR G-EQDSK equilibria; inference cost |

`docs/MODEL_CARD.md` describes the models, `docs/REPRODUCIBILITY.md` the run plan behind every
table of the paper.

## Repository layout

```
cdtl/                      Solov'ev study: importable package (geometries, analytic solver, data, losses,
                           operator backbones + transfer heads, MLP baseline)
scripts/                   Solov'ev study: generate_data.py, train_mlp_baseline.py
configs/                   Solov'ev study: example configuration
nonlinear/                 nonlinear study (the revision): solver, dataset generation, training/adaptation
  Solovev/                   gs_solver_v2.py, generate_gs_dataset_v2.py, train_gs_v2.py, physics_metrics.py,
                             eval_gs_v2_resolution.py, eval_gs_v2_q.py, timing_gs_v2.py, geqdsk.py, ...
  models*.py, utilities.py   model definitions shared by both studies
  scripts/                   compile_p*.py (tables from result files), make_paper_*.py (figures, LaTeX tables),
                             validate_geqdsk.py, make_geqdsk_table.py, make_cost_table.py
  configs/exp/               configuration of every experiment (JSON)
  data/gs_v2/                manifest + SHA-256 checksums of the dataset (files regenerated, see below)
  docs/                      TRAINING_gs_v2.md, RUN_PLAN.md, CHECKPOINTS.md, RESULTS_SUMMARY.md, dataset README
  results/tables, figures    compiled tables and figures of the paper
docs/                      model card, reproducibility guide
```

## System requirements

**Operating systems.** Linux: the nonlinear study was developed and run on Ubuntu 24.04; the
Solov'ev package was also tested on Ubuntu 22.04 and macOS 13 for CPU-only use. Windows is untested
(WSL2 should work).

**Software.** Two pinned environments, one per part.

| | Solov'ev study (`requirements*.txt`) | Nonlinear study (`nonlinear/requirements.txt`) |
|---|---|---|
| Python | 3.10 | 3.11 |
| PyTorch | 2.1.x (CUDA 12.x for GPU) | 2.13.0 (CUDA 12.6 build used) |
| NumPy / SciPy | 1.26 / 1.11 | 2.4.6 / 1.17.1 |
| scikit-learn | 1.3 | 1.9.0 |
| h5py, pandas, matplotlib | – | 3.16.0, 3.0.5, 3.11.1 |
| wavelets (WNO) | PyWavelets 1.5.0, ptwt 0.1.8, pytorch-wavelets 1.3.0 | PyWavelets 1.8.0, ptwt 1.0.1, pytorch_wavelets 1.3.0 |
| graph (Sp²GNO) | torch-geometric **2.4.0 exactly**, networkx 3.2 | torch_geometric 2.8.0.post1 (imported by `utilities.py`; Sp²GNO itself is not trained in the nonlinear study) |
| data generation | JAX 0.4.23, SymPy 1.12 | SymPy 1.14 (solver verification only) |

**Hardware.** No special hardware is needed for dataset generation, the demos or the MLP and
POD/ridge baselines (CPU). Operator pretraining uses one CUDA GPU; every nonlinear-study run fits
in 12 GB (RTX 3060 used; peak 0.35–2.9 GB per architecture at the 33×33 grid). The Solov'ev study
ran on NVIDIA A100 and H200 GPUs; the inference and solver timings of the paper were measured on
one GH200 quarter node (one GPU, 72 Grace cores) of NCSA DeltaAI.

## Installation

```bash
# nonlinear study (the revision)
cd nonlinear
conda env create -f environment.yml && conda activate gs-operator     # Python 3.11 + requirements.txt
# or: python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
# install the torch build matching your CUDA from https://pytorch.org if the default wheel differs

# Solov'ev study
cd ..
python -m venv .venv-solovev && source .venv-solovev/bin/activate
pip install -r requirements.txt            # + requirements-data.txt (JAX) and requirements-graph.txt (Sp²GNO) if needed
```

**Typical install time** on a desktop with a broadband connection: about 10 minutes for either
environment, almost all of it the PyTorch wheel download (CPU-only wheels: about 5 minutes).

## Demo

### Nonlinear study: end-to-end pipeline on a small generated dataset

```bash
cd nonlinear
# 1. generate a 5% scale dataset (1,000 ID training equilibria, 100 ID test, 125 + 25 per target family,
#    60 per device anchor), with the same solver, QA and nested few-shot subsets as the full set
python Solovev/generate_gs_dataset_v2.py --scale 0.05 --workers 8 --skip-resolution --out data/gs_v2_demo

# 2. smoke run of the training/adaptation driver: FNO, 64 training samples, 2 epochs, one target family,
#    one draw, N = 10, all five adaptation strategies, pre-training health checks on
python Solovev/train_gs_v2.py --arch FNO --seed 0 --smoke --data_dir data/gs_v2_demo --out_tag demo
```

**Expected output.** Step 1 prints one line per split as it is solved and ends with
`done in <s>s -> data/gs_v2_demo`, leaving the `.h5` files and `manifest.json` there. Step 2 prints
the preflight health checks, the pretraining epochs, the zero-shot evaluation and one line per
adaptation fit of the form

```
interp/draw0/N10/head_only@...: rel_l2_full mean 0.63 | trainable 16641 | fit 0.0s
...
DONE -> results/raw/gs_v2/FNO_seed0_demo_smoke.json
```

Errors of order one are expected here: the smoke run checks the pipeline, not the accuracy. The
JSON has the same schema as the result files of the paper (`config`, `pretrain`, `zero_shot`,
`fits`, `eval_sets`, `physics` blocks, data checksums, `git_sha`, `config_hash`).

**Expected run time** (24-core desktop, RTX 3060): step 1 about 45 s with 8 workers; step 2 about
5 s on the GPU and about 5 s with `--device cpu`.

### Solov'ev study: MLP baseline on a generated demo dataset

```bash
python scripts/generate_data.py --geometries NSTX ITER --n_samples 40 --grid_size 64 --out_dir data/demo --workers 2
python scripts/train_mlp_baseline.py --data_dir data/demo --geometries NSTX ITER --epochs 20 --out results/demo_mlp_baseline.csv
```

Prints per-epoch progress and a per-geometry summary such as `NSTX  rel_L2 = 0.041 (params: 82,305)`
and writes `results/demo_mlp_baseline.csv`; relative L2 errors should be well under 10%. Under one
minute on a desktop CPU.

## Instructions for use

### Full data and runs of the nonlinear study

```bash
cd nonlinear
python Solovev/verify_gs_solver_v2.py                                   # solver verification against exact solutions
python Solovev/generate_gs_dataset_v2.py --out data/gs_v2               # about 10 min with 22 workers; checksums in data/gs_v2/SHA256SUMS
python Solovev/extend_gs_v2_id_train.py --n 100000 --out data/gs_v2_id100k   # optional 100k pretraining set

python Solovev/train_gs_v2.py --arch FNO --seed 0                        # pretrain on 20k, adapt to all targets (seeds 0, 1, 42 in the paper)
python Solovev/train_gs_v2.py --arch FNO --seed 0 --pretrain_only        # pretraining only; a later run reuses checkpoints/gs_v2/FNO_seed0/pretrain.pt
python Solovev/train_gs_v2.py --arch FNO --seed 0 --id_train data/gs_v2_id100k/id_train.h5 --n_train 100000 --out_tag n100k
python Solovev/eval_gs_v2_resolution.py ...                              # discretization transfer of a pretrained checkpoint, no retraining
python Solovev/timing_gs_v2.py                                           # inference and solver cost
python scripts/compile_p1.py && python scripts/make_paper_tables.py      # tables from the result files
```

`nonlinear/docs/TRAINING_gs_v2.md` documents every option (targets, draws, budgets, strategies,
learning-rate tuning on validation rows, symmetry arms, per-device heads, resume), and
`nonlinear/docs/RUN_PLAN.md` the full run list of the paper. Architectures: `FNO`, `WNO`,
`MIONet`, `NOMAD`, `POD_MLP`, `MLP`.

### Using the pretrained models

Download `checkpoints_gs_v2_pretrained.tar.gz` from the release and unpack it at
`nonlinear/checkpoints/gs_v2/` (one directory per run, `pretrain.pt`, plus `pod.pt` for POD-MLP).
Running the driver with the same architecture, seed and tag then skips pretraining and performs
only the adaptation or evaluation requested; `nonlinear/docs/CHECKPOINTS.md` lists the run names
and SHA-256 of every checkpoint behind the reported numbers. Solov'ev-study weights are in
`checkpoints_solovev_study.tar.gz`.

### Your own equilibria

The nonlinear-study models take the boundary parameters (ε, κ, δ), the profile scalars
(α_p, β_p, α_f, β_f, f_p) and the grid; `nonlinear/Solovev/load_gs_v2.py` documents the HDF5
layout and the nondimensionalization (R0 = 1, μ0 = 1, Ip = 1, ψ = 0 on the boundary), and
`nonlinear/Solovev/geqdsk.py` with `nonlinear/scripts/validate_geqdsk.py` show how a G-EQDSK file
is converted, fitted and evaluated zero-shot.

### Reproducing the paper

`docs/REPRODUCIBILITY.md` maps every table and figure to the runs and compile scripts. The raw
result files of all runs (`results_raw.tar.gz`) let the tables be rebuilt without any training.

## Release assets

Attached to the GitHub release tagged for the revision (`SHA256SUMS` alongside):

| Asset | Content |
|---|---|
| `checkpoints_gs_v2_pretrained.tar.gz` | pretrained checkpoints of every nonlinear-study run (unpack at `nonlinear/checkpoints/gs_v2/`) |
| `checkpoints_solovev_study.tar.gz` | Solov'ev-study checkpoints (FNO, WNO, MIONet, NOMAD, MLP) |
| `results_raw.tar.gz` | raw result files behind every table and figure (unpack at `nonlinear/results/`) |

Datasets are regenerated deterministically with the commands above and verified against the
shipped checksums. The three G-EQDSK equilibria (ITER IMAS export; DIII-D and KSTAR EFIT
reconstructions) are not redistributed; see the paper's Data availability statement.

## Citation

```bibtex
@article{yoo2026transfer,
  title   = {Towards Data-Efficient Cross-Geometry Transfer of Neural Operator Surrogates
             for Grad--Shafranov Equilibria},
  author  = {Yoo, Jay Phil and Howes, William and Ghai, Yashika and
             Kobayashi, Kazuma and Chakraborty, Souvik and Alam, Syed Bahauddin},
  year    = {2026},
  note    = {Nature Communications, manuscript NCOMMS-26-049166}
}
```

## License

MIT, see [LICENSE](LICENSE).

## Acknowledgments

This work used Delta and DeltaAI at NCSA (NSF awards OAC-2005572 and OAC-2320345) and the State of
Illinois. We thank Mark Cianciosa for discussions on equilibrium reconstructions.
