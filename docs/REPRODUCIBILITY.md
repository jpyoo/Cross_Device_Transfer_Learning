# Reproducibility guide

Part A covers the Solov'ev study (`cdtl/`, the analytic family of the original submission). Part B
covers the nonlinear study (`nonlinear/`), which produced the main results of the revised paper.

# Part B: nonlinear study (`nonlinear/`)

## Hardware and software used

- Dataset generation and the solver references: CPU only (22 worker processes on a 24-core
  desktop; the solver throughput reported in the paper was measured on the 72 Grace cores of one
  DeltaAI GH200 quarter node, `nonlinear/configs/exp/timing_solver72_deltaai.json`).
- Pretraining and adaptation runs: one NVIDIA RTX 3060 (12 GB) per run; the inference timings of the
  paper were measured on one GH200 GPU (`nonlinear/configs/exp/timing_deltaai_gh200.json`,
  `nonlinear/Solovev/timing_gs_v2.py`).
- Python 3.11, PyTorch 2.13 + CUDA 12.6, Ubuntu 24.04; exact package versions in
  `nonlinear/requirements.txt`.

## Data

Regenerate deterministically (about 10 min with 22 workers for the main set, 9 min for the 100k set):

    cd nonlinear
    python Solovev/verify_gs_solver_v2.py                         # solver verification against exact solutions
    python Solovev/generate_gs_dataset_v2.py --out data/gs_v2     # 20k ID + 6 target families + anchors + resolution set
    python Solovev/extend_gs_v2_id_train.py --n 100000 --out data/gs_v2_id100k
    (cd data/gs_v2 && sha256sum -c SHA256SUMS)                    # must match the checksums shipped here

`data/gs_v2/README.md` and `docs/notes/gs_v2_dataset_README.md` document the files, the nested
few-shot subsets (`subsets/draw{0..4}/N{10,100,1000}`), conventions and caveats; `manifest.json`
holds the generating commit and configuration hash, which every result file echoes back.

## Runs

Every run is `python Solovev/train_gs_v2.py --arch <ARCH> --seed <S> [options]`, with
ARCH ∈ {FNO, WNO, MIONet, NOMAD, POD_MLP, MLP} and S ∈ {0, 1, 42}. The driver pretrains on the
in-distribution set, evaluates zero-shot, then adapts to every target family under all five
strategies for every stored draw and budget, writing `results/raw/gs_v2/<ARCH>_seed<S>[_tag].json`
after each unit and resuming on re-run. `docs/TRAINING_gs_v2.md` explains the options; the exact
configuration of every run of the paper is recorded in its result JSON (`config`, `git_sha`,
`config_hash`, data-file checksums) and indexed, with checkpoint checksums, in `docs/CHECKPOINTS.md`.

| Paper item | Runs / scripts | Compiled by |
|---|---|---|
| adaptation learning rates (prespecified) | `--tune` for each architecture (seed 0, draw 0, N = 10 and 100, 250 validation rows per family outside every subset) | `scripts/fill_p0b_row.py` |
| main transfer study: five strategies, six targets, five draws, three seeds | `<ARCH>_seed<S>` | `scripts/compile_p1.py` → `results/tables/p1/` |
| pretraining-set size and composition | `--n_train 1000`, `--n_train 50000`, `--id_train data/gs_v2_id100k/id_train.h5 --n_train 100000`, `--pretrain_source` for the single-device and five-device arms | `scripts/compile_p2.py`, `scripts/compile_p2c.py` (per-device heads, `--multi_head`) |
| conventional controls and capacity | `Solovev/pod_ridge_gs_v2.py` (ridge, kernel ridge on the POD basis), `--width` sweeps | `scripts/compile_pod_ridge.py`, `scripts/compile_width.py` |
| discretization transfer | `Solovev/eval_gs_v2_resolution.py` on the pretrained checkpoints (no retraining); `Solovev/make_resolution_set.py` | `scripts/compile_p4.py` |
| physical consistency, symmetry, safety factor | physics block of every result JSON; `--symmetry <arm>`; `Solovev/eval_gs_v2_q.py` | `scripts/compile_p5.py`, `scripts/compile_q.py` |
| G-EQDSK validation (ITER, DIII-D, KSTAR) | `scripts/validate_geqdsk.py <file> --tag <TAG>` (files from the device teams, see the paper's Data availability) | `scripts/make_geqdsk_table.py`, `scripts/make_geqdsk_figure.py` |
| inference and solver cost | `Solovev/timing_gs_v2.py` | `scripts/make_cost_table.py` |
| manuscript tables and figures | compiled tables + `data/gs_v2/*.h5` | `scripts/make_paper_tables.py`, `scripts/make_paper_figures.py`, `scripts/make_prediction_figure.py`, `scripts/make_resolution_figure.py`, `scripts/make_results_figure.py` |

The raw result files of every run of the paper (`results/raw/gs_v2/*.json`, 165 files, plus the
resolution, safety-factor, G-EQDSK and timing results) are in the release asset
`results_raw.tar.gz`; unpack it at `nonlinear/results/raw/` and the compile scripts rebuild every
table without any training. The pretrained checkpoints are in `checkpoints_gs_v2_pretrained.tar.gz`
(unpack at `nonlinear/checkpoints/gs_v2/`); adapted models are not stored, because every fit is
reproducible from `pretrain.pt`, the fit seed and the subset recorded in the JSON.

## Time (order of magnitude, RTX 3060, 33×33 grid)

| arch | pretrain 20k × 150 epochs | pretrain 100k | full adaptation (6 targets × 5 draws × 3 N × 4 strategies) |
|---|---|---|---|
| FNO | ~0.6 h | ~2.9 h | ~1.7 h |
| WNO | ~7.8 h | ~39 h | ~26 h |
| MIONet | ~0.15 h | ~0.8 h | ~0.4 h |
| NOMAD | ~0.2 h | ~1.1 h | ~0.8 h |
| MLP / POD-MLP | ~1.2 h | ~5.7 h | ~3.4 h |

## Determinism

Seeds fix initialization, data order and the few-shot subsets (the subsets are stored in the data
files, not drawn at run time). GPU kernels are not bitwise deterministic; re-runs reproduce the
reported numbers to within the seed dispersion given in the tables.

# Part A: Solov'ev study (`cdtl/`)

paper.

## Hardware

- Dataset generation and the numerical baseline: NVIDIA GH200 Superchip,
  72-core ARM Grace CPU, `multiprocessing` parallelization (no GPU).
- Operator training/inference: NVIDIA A100 (Delta cluster, NCSA) and GH200.
- The MLP baseline runs on CPU or a single GPU.

## Source / target split

| Role   | Geometries                                  |
|--------|---------------------------------------------|
| Source | NSTX, ITER, D3D0, D3D1, ITER-Reactor        |
| Target | SPHER, KSTAR, D3D-ITER                       |

Geometry parameters `(ε, κ, δ)` are listed in `cdtl/geometries.py` and match
Supplementary Table S1. No target-geometry sample is used during pre-training.

## Data

- `A ~ Uniform[-0.2, 1.0]`, 1,200 samples per geometry (1,000 train / 200 test).
- Native 64×64 grid, subsampled by stride 2 to 32×32 (1,024 points) at load time.
- Train/test split seed: `random_state = 100` (fixed; see *Cross-validation*).

## Hyperparameters

| Parameter        | Full-training | Transfer |
|------------------|---------------|----------|
| Batch size       | 32            | 32       |
| Max epochs       | 150           | 100      |
| Learning rate    | 1e-3          | 1e-2     |
| LR decay steps   | 10            | 10       |
| LR decay rate    | 0.5           | 0.5      |
| Optimizer        | Adam          | Adam     |
| Weight decay     | 1e-5          | 1e-6     |
| Early-stop patience | 50         | 50       |

These match Supplementary Table S12 and are the defaults in
`scripts/train_mlp_baseline.py`.

## Transfer strategies

1. **Individual** — pre-train per source geometry, transfer directly.
2. **Multi-head** — shared backbone, one head per source task.
3. **Single-head base** — shared backbone + single head; fine-tune backbone.
4. **Single-head full** — shared backbone + single head; fine-tune head only.

Transfer freezes the operator backbone and updates only the projection head
(`Q` for FNO/WNO/Sp²GNO; final combined layers for NOMAD; final branch/trunk
layers for MIONet).

## Cross-validation

A single fixed random split is used rather than k-fold cross-validation,
consistent with standard practice in neural-operator benchmarking: training five
architectures across four transfer strategies and four fine-tuning budgets makes
repeated splitting computationally prohibitive. The 200-sample test set per
geometry is drawn independently of `N_target` and never used for training or
model selection. To assess split sensitivity, vary `--data_seed` / `--seed`.

## Determinism

Set `--seed` (model init / shuffling) and `--data_seed` (train/test split).
Exact bitwise reproducibility additionally requires fixed cuDNN flags; small
run-to-run variation on GPU is expected and does not affect the reported
conclusions.

## Note on A recovery

When loading data, the profile constant `A` is recovered from the stored
particular-solution row by averaging over R. Because the 32×32 evaluation grid
is rebuilt as `linspace(r_min, r_max, 32)` rather than the stride-2 subsample of
the 64-point grid, this recovery is approximate (a known property of the original
pipeline, preserved here for exact reproducibility). `scripts/generate_data.py`
also stores the exact `A` array, which can be used directly if preferred.
