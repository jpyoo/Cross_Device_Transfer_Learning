# Neural-operator transfer for Grad–Shafranov equilibria

Code of the nonlinear study of "Towards Data-Efficient Cross-Geometry Transfer of Neural Operator
Surrogates for Grad–Shafranov Equilibria" (revised from "Towards Data-Efficient Cross-Device
Generalization of Grad–Shafranov Equilibria via Transfer Learning Neural Operators"). The question: does a neural operator
pretrained on fixed-boundary Grad–Shafranov (GS) equilibria across many plasma shapes give a
representation that adapts to an unseen shape, or profile family, with fewer target samples
than training from scratch?

- **Task:** forward fixed-boundary GS. Input: boundary shape (ε, κ, δ) and the p′(ψ), FF′(ψ)
  profile parameters. Output: the poloidal flux ψ(R, Z). This is not equilibrium
  reconstruction from diagnostics.
- **Models:** FNO, WNO, MIONet, NOMAD (a DeepONet variant), MLP baseline; SP2GNO in the older
  notebooks. POD reduced-basis control.
- **Primary metric:** relative L2 error of ψ (`utilities.py` `LpLoss`; per-sample in the
  drivers). Physics metrics: GS residual, boundary-condition error, B_R/B_Z error,
  magnetic-axis location, Shafranov shift (`Solovev/physics_metrics.py`).

Exported from the research workspace at commit `9625686`.

## Setup

    conda env create -f environment.yml && conda activate gs-operator
    # or: pip install -r requirements.txt   (Python 3.11)

Then put the data in place: see **[DATA.md](DATA.md)**.

## Quick start: train on gs_v2

**What to run:** [docs/RUN_PLAN.md](docs/RUN_PLAN.md) (final run list; seeds 0, 1, 42).

The training driver is `Solovev/train_gs_v2.py`, and the full guide is
**[docs/TRAINING_gs_v2.md](docs/TRAINING_gs_v2.md)**. In short:

    # 1–2 minute end-to-end pipeline check
    python Solovev/train_gs_v2.py --arch FNO --seed 0 --smoke --out_tag smoke

    # one full run: pretrain on ID, then adapt to every target family at N = 10/100/1000
    python Solovev/train_gs_v2.py --arch FNO --seed 50

    # pretraining-size sweep with the 100k set (first 20k = the standard set)
    python Solovev/train_gs_v2.py --arch FNO --seed 50 \
        --id_train data/gs_v2_id100k/id_train.h5 --n_train 100000 --out_tag n100k

Results go to `results/raw/gs_v2/<arch>_seed<seed>[_tag].json` and are written after every
completed unit. Re-running the same command resumes and skips finished units.

### Protocol in one paragraph

Pretrain on the in-distribution (ID) shape box, then adapt to six held-out target families,
each shifting one factor:
- `interp`: a held-out box inside the ID ranges;
- `neg_delta`, `low_aspect`, `high_kappa`, `high_delta`: single-factor geometry extrapolation;
- `fp_shift`: a diamagnetic, FF′ < 0 profile family.

Each target ships fixed, nested few-shot subsets (N = 10 ⊂ 100 ⊂ 1000, 5 draws). Use them for
both the pretrained-adaptation and the from-scratch arms, so the "target samples needed to reach
an accuracy" comparison is paired. Details and caveats, including which anchors are not truly
unseen: `docs/notes/gs_v2_dataset_README.md`.

## Repository layout

```
Solovev/
  gs_solver_v2.py, verify_gs_solver_v2.py    second-order (Shortley–Weller) fixed-boundary GS solver + its verification
  generate_gs_dataset_v2.py, qa_gs_dataset_v2.py, extend_gs_v2_id_train.py, load_gs_v2.py
                                             gs_v2 dataset: generation, QA, 100k extension, loader
  train_gs_v2.py                             gs_v2 training / adaptation driver
  physics_metrics.py                         GS residual, BC error, B_R/B_Z, axis, Shafranov shift
  campaign_*.py                              earlier campaign on the per-device nonlinear set (see below)
  gs_solver.py, generate_nonlinear_dataset.py, load_nonlinear_gs.py   earlier first-order solver + dataset
  utils.py                                   analytic Solov'ev (Cerfon–Freidberg) Device class
models*.py, utilities.py, lipschitz.py       model definitions (FNO, MIONet, NOMAD, SP2GNO, …), LpLoss
*_U.pt, *_edge_*.pt, *_lip_embeds.pt         SP2GNO graph tensors for the original 8 device grids (SP2GNO only)
*.ipynb, jay_*.py                            original-paper training/inference notebooks (analytic Solov'ev data;
                                             their data/model paths point at the original cluster: edit before running)
configs/exp/                                 run and data-generation configs (JSON)
tools/health_checks.py                       pre-training health checks (dead layers, scale mismatch), run by train_gs_v2.py --preflight/--smoke
docs/                                        dataset README, range provenance, campaign protocol, training guide
data/*/                                      manifests + checksums only (data shared separately)
results/{tables,figures,raw}/                results of the earlier campaign (see status)
```

## Status of the results in `results/`

`results/tables/p1 … p5`, `results/tables/geqdsk` and `results/figures` are the compiled tables and
figures of the revised paper. The raw result files they are built from (one JSON per run,
`results/raw/gs_v2/*.json` and the resolution, safety-factor, G-EQDSK and timing results) are too
large for git and are shipped as the release asset `results_raw.tar.gz`; the pretrained checkpoints
as `checkpoints_gs_v2_pretrained.tar.gz` (see the top-level README). `docs/CHECKPOINTS.md` indexes
every run with its checksum. The `campaign_*` tables and `results/raw/campaign` come from an earlier
campaign on the per-device nonlinear dataset (`data/nonlinear_gs`, first-order solver) that the
gs_v2 study supersedes; they are kept for provenance (`Solovev/campaign_*.py`,
`docs/notes/2026-09-12-campaign-plan.md`).

## Conventions worth knowing

- **Normalization:** ψ is nondimensional with R0 = 1, μ0 = 1, Ip = 1. ψ < 0 inside the plasma
  and ψ = 0 on the boundary. `load_gs_v2.dimensionalize` converts to Wb/rad.
- **Grids:** each gs_v2 sample has its own (R, Z) grid. Models must receive R, Z, or (ε, κ, δ),
  as inputs.
- **Subsampling:** 129 → 65 → 33 are exact nested subsamples (odd sizes keep a Z = 0 row).
- **Resolution:** state it as points per minor radius, not grid size.
- **Operating-range flag:** `in_operating_range` labels samples; it does not filter them.
  Report errors split by it.
