# Training guide: `Solovev/train_gs_v2.py` on the gs_v2 dataset

One invocation trains/evaluates **one architecture with one seed**: pretrain on in-distribution (ID)
equilibria, then evaluate zero-shot and few-shot-adapt to six shifted target families, plus
zero-shot on eight named device shapes ("anchors"). Everything is written to one JSON that is
updated after every completed step, so a killed job loses at most one step and can be re-run to
resume.

Architectures: `MLP`, `FNO`, `WNO`, `MIONet`, `NOMAD`. (SP2GNO is not supported: it needs per-device
graph tensors, which do not exist for gs_v2's per-sample grids.)

## 1. Setup

You need the whole repository checkout (the driver imports `Solovev/campaign_core.py`,
`Solovev/models_deeponet_adapters.py`, `Solovev/physics_metrics.py`, `Solovev/gs_solver.py` and the
root `models*.py`, `utilities.py`, `jay_mlp_baseline.py`), plus:

    torch, numpy, h5py, scipy, pytorch_wavelets (WNO)         # we used torch 2.13 + CUDA 12.6, Python 3.11

**Where to put the data** (paths are relative to the repository root unless absolute):

    data/gs_v2/                 id_train.h5 (20k)  id_test.h5  anchors.h5
                                <target>_adapt.h5  <target>_test.h5   for the 6 targets
    data/gs_v2_id100k/id_train.h5   (optional, 100k; its first 20k samples equal gs_v2's id_train)

`resolution.h5` is not used. Files and their SHA-256 are listed in `data/gs_v2/SHA256SUMS`; the driver
copies those hashes into the output (`sha256_source: SHA256SUMS`); if the list is absent, or with `--verify_sha`, it hashes the files itself (slow for the 100k file).
Use another location with `--data_dir /path/to/gs_v2 --id_train /path/to/id_train.h5`.

## 2. Commands

    PY=python        # your interpreter

    # 1-2 minute end-to-end check (n_train 64, 2 epochs, 1 target, 1 draw, N=10, <=200 eval samples).
    # Writes results/raw/gs_v2/<arch>_seed0_smoke.json and runs the preflight health checks.
    $PY Solovev/train_gs_v2.py --arch FNO --seed 0 --smoke

    # A full single run (20k pretrain, 150 epochs; 6 targets x 5 draws x 3 budgets x 4 strategies = 360 fits)
    $PY Solovev/train_gs_v2.py --arch FNO --seed 0 --preflight

    # Only some targets / draws (extends an existing JSON of the same run; see Resume)
    $PY Solovev/train_gs_v2.py --arch NOMAD --seed 0 --targets interp fp_shift --draws 0 1 --budgets 10 100

    # Pretraining-size sweep with the 100k file (separate tag per size so outputs do not collide)
    for N in 20000 50000 100000; do
      $PY Solovev/train_gs_v2.py --arch MIONet --seed 0 \
          --id_train data/gs_v2_id100k/id_train.h5 --n_train $N --out_tag n$N
    done

    # From a config file (CLI flags override it); default: configs/exp/train_gs_v2_default.json
    $PY Solovev/train_gs_v2.py --config configs/exp/train_gs_v2_default.json --arch WNO --seed 1

Other flags: `--subsample {4,2,1}` (33/65/129 grid; default 4), `--strategies`, `--epochs_pretrain`,
`--epochs_adapt`, `--batch` (pretrain batch size, default 32), `--device auto|cuda|cuda:1|cpu`,
`--max_eval N` (cap eval samples per set), `--no_physics`, `--ckpt_every`, `--eval_every`,
`--out_dir`, `--ckpt_dir`. `python Solovev/train_gs_v2.py -h` lists them all.

Seeds: the revision uses **0, 1 and 42** (see `docs/RUN_PLAN.md`). Run each as a separate invocation
(`--seed 0`, `--seed 1`, `--seed 42`); small models can run in parallel on one GPU.

**Interpretation rules from the dataset README** (do not pool anchors into pretraining when
reporting `interp`; report errors split by `in_operating_range`; anchors DIII-D x2/ITER x2 lie inside
the ID box and are not unseen) apply unchanged. The driver never pools anchors into anything.

## 3. What the driver does (design choices)

* **Inputs.** Every sample has its own (R, Z) box, so all models receive R and Z.
  Grid models (MLP pointwise, FNO, WNO): 11 channels = the 8 scalars broadcast as constants
  (epsilon, kappa, delta, alpha_p, alpha_f, `beta_p_exponent`, beta_f, f_p) + R + Z + plasma mask.
  MIONet/NOMAD: the scalars go to the branch nets, (R, Z) to the trunk (no mask).
  Excluded: `q95_target` (does not affect psi) and `poloidal_beta` (a derived diagnostic, not the exponent).
* **Normalization** is fit on the pretraining set only and saved in the checkpoint and the JSON
  (`norm`); the same statistics are used for every target. Scalars: z-score. R, Z: one global mean/std
  each. psi: divided by a global RMS, not shifted. All reported errors are on de-normalized psi.
* **Training.** Hyperparameters are those of the earlier campaign (`campaign_core.TRAIN` / `XFER`):
  pretrain Adam 1e-3, wd 1e-5, StepLR(10, 0.5), batch 32, 150 epochs; adapt Adam 1e-2, wd 1e-6,
  100 epochs, batch min(32, N). Loss: per-sample relative L2. The **last-epoch** model is used
  (the old loop kept the best-on-test epoch, which selects on the reported set); id_test is logged
  only as a monitor. A fit whose loss goes non-finite is rolled back and flagged `diverged`.
  Note that lr 1e-2 is aggressive for `scratch` / `full_finetune` and sometimes diverges at N=10.
* **Strategies.** `scratch` (fresh init), `head_only` (backbone frozen, pretrained head trainable),
  `partial_backbone` (head + last backbone block), `full_finetune`. All four use the *stored* nested
  subset `subsets/draw{d}/N{n}` of the target's adapt pool (identical indices for scratch and pretrained;
  `subset_sha` in each fit lets you verify this).
* **Opt-in strategy and budgets (RUN_PLAN P1).** The defaults above are unchanged.
  - `--strategies ... new_head`: a freshly initialized head on the frozen pretrained backbone. MIONet's
    fresh head gets the same output-scale calibration as a fresh MIONet.
  - `--budgets` other than 10/100/1000 (e.g. `10 30 100 300 1000 2500`): the subset is rebuilt from the
    generator's permutation, so N=30 ⊃ N=10, N=300 ⊃ N=100, and N=2500 is the whole pool. Before the
    permutation is used, every stored subset of that draw is checked to be its prefix.
  - N = pool size (2500) runs only `scratch`. The pretrained strategies are skipped there.
* **MIONet initialization.** MIONet multiplies four branch features, which makes the default-init output
  ~1e-5 and trips the gradient preflight; the driver rescales the five head layers so the initial
  prediction std is 1. (Architecture and parameter count unchanged; differs from the Sept-12 campaign init.)
* **Physics metrics** (per sample on the s x s grid with that sample's own R, Z, mask):
  GS residual, boundary-condition error, B_R/B_Z relative L2, magnetic-axis error (in minor radii),
  Shafranov-shift error, up-down asymmetry. They use `physics_metrics.py` primitives plus a v2 source
  term implemented in the driver (the library's source term is for the old profile family).
  **Compare against the floor** in `eval_sets.<name>.physics_floor` (the same metric on the true field at this
  resolution; about 6e-3 `gs_residual_bulk` at 33x33). Use `gs_residual_bulk`, not `gs_residual`: the all-interior
  residual is ~1 even for the exact field at 33x33 because ring nodes see the boundary a cell too far out.
  **Not implemented (TODO):** div B, and q / li / beta_p of the predicted field.

## 4. Output fields

`results/raw/gs_v2/<arch>_seed<seed>[_<tag>].json` (checkpoints in `checkpoints/gs_v2/<same name>/`):

| field | meaning |
|---|---|
| `git_sha`, `git_dirty`, `config_hash`, `runs[]` | provenance of the first launch; `runs` has one entry per (re)start with host, torch, GPU, argv, timestamps. `git_dirty` ignores untracked files. |
| `config`, `identity` | resolved configuration; `identity` keys must match on resume |
| `data_files{}` | per file: size, SHA-256 (and where it came from), `n_samples`, HDF5 attrs (`git_sha`, `config_hash` of the generator) |
| `norm` | normalization statistics (also inside `pretrain.pt`) |
| `preflight` | result of the health check on the driver-built model (`passed`, parameter count, peak GPU GB) |
| `pretrain` | `done`, `epochs`, `wall_s`, `n_params`, `peak_gpu_gb`, `diverged`, `history[]` (per epoch: `train_loss`, `lr`, and `monitor_rel_l2` on id_test every `--eval_every`), `ckpt`, `ckpt_sha256`, `id_test` (an evaluation block) |
| `zero_shot.<target>` | evaluation of the pretrained model on `<target>_test` (N = 0), with `per_sample` |
| `anchors_zero_shot.<device>` | zero-shot on the `is_test` samples of each anchor device |
| `fits["<target>/draw<d>/N<n>/<strategy>"]` | `n_trainable`, `n_params`, `wall_s` (training only), `epochs`, `train_loss`, `history[]`, `diverged`, `peak_gpu_gb`, `subset_sha`, `seed`, `eval` |
| `eval_sets.<name>` | size, grid size and `physics_floor` of each evaluated set |
| `complete` | true when the requested units are all present |

An **evaluation block** (`eval`, `zero_shot.*`, `pretrain.id_test`, ...) contains `n`, `n_nonfinite`,
`rel_l2_full` and `rel_l2_mask` (summaries `n, mean, median, std, p90, max` of the per-sample relative L2 on the
full grid and inside the plasma mask), `operating_range.{in,out}` (the same split by
`in_operating_range`), `physics` (summaries of each physics metric) and `physics_in_operating_range`,
`eval_s`, and, for all zero-shot blocks and for every `interp` fit, `per_sample` (`rel_l2_full`,
`rel_l2_mask`, `interp_box_distance`, `in_operating_range`, `row`). A `null` is a non-finite number.

## 5. Resume

Re-run **the identical command** after a crash, a kill or a reboot. The driver
1. loads the JSON and refuses to continue if the identity keys (arch, seed, subsample, n_train, epochs,
   batch, hyperparameters, `--max_eval`, `--smoke`, id_train file name) differ (use another `--out_tag`);
2. if pretraining finished, loads `pretrain.pt` (checking its SHA-256 against the JSON) and skips it;
   if it was interrupted, continues from `pretrain_last.pt` (saved every `--ckpt_every` epochs, default 5);
3. skips every zero-shot, anchor and fit already in the JSON; each fit is seeded from its own key, so a
   resumed run reproduces an uninterrupted one up to GPU non-determinism.

The JSON is replaced atomically (write temp file, fsync, rename), so a kill never leaves a half-written file.
You may re-run with a larger `--targets/--draws/--budgets/--strategies` selection to add units to the same JSON.
To start over, delete the JSON and the checkpoint directory.

## 6. Time and GPU memory (ESTIMATES)

Measured on an RTX 3060 (12 GB), 33x33 grid, batch 32, `--n_train 2000`, a few epochs, then extrapolated linearly
(per-sample epoch cost for pretraining; per-epoch cost per N and strategy for adaptation, plus evaluation). Your
GPU will differ; treat as order-of-magnitude. Adaptation total = 6 targets x 5 draws x 3 N x 4 strategies, 100 epochs each.

| arch | params | peak GPU (GB) | pretrain 20k x 150 ep | pretrain 100k x 150 ep | full adaptation (360 fits) |
|---|---|---|---|---|---|
| MLP | 1.32 M | 1.2 | ~1.2 h | ~5.7 h | ~3.4 h |
| FNO | 2.18 M | 1.0 | ~0.6 h | ~2.9 h | ~1.7 h |
| WNO | 1.79 M | 2.9 | ~7.8 h | ~39 h | ~26 h |
| MIONet | 0.25 M | 0.35 | ~0.15 h | ~0.8 h | ~0.4 h |
| NOMAD | 0.27 M | 1.9 | ~0.2 h | ~1.1 h | ~0.8 h |

Add ~0.5 GB for a 100k training set held on the GPU (33x33); at `--subsample 1` the data stays in host RAM
(> 3 GB) and memory/time are several times higher (not measured). Host RAM for 100k at 33x33 is ~1 GB.
Time is dominated by pretraining (all archs) and by the N=1000 fits; WNO is ~10x slower per sample than the
others. For a first look, use `--targets interp --draws 0` or reduce `--epochs_pretrain`.

## Pretrain once, then adapt (any number of adaptation settings)

    # P1 step 1: pretraining only (+ id_test and anchor zero-shot evaluation)
    python Solovev/train_gs_v2.py --arch FNO --seed 0 --pretrain_only

    # step 2: adaptation; reuses checkpoints/gs_v2/FNO_seed0/pretrain.pt, no retraining
    python Solovev/train_gs_v2.py --arch FNO --seed 0 --adapt_lr 1e-3
    # per-strategy lr (wins over --adapt_lr); config key: adapt_hp_strategy
    python Solovev/train_gs_v2.py --arch FNO --seed 0 --adapt_lr 1e-3 --adapt_lr_strategy full_finetune=1e-4

How resume works:
- **Pretraining settings** decide whether `pretrain.pt` is reused: arch, seed, subsample, n_train, batch,
  epochs_pretrain, pretrain_hp, pretrain_source and the id_train file. A different pretraining setting
  needs a new `--out_tag`.
- **Adaptation settings** (epochs_adapt, adapt_hp, per-strategy overrides) are hashed into an
  adaptation-protocol id.
  - The standard campaign settings (lr 1e-2) have an empty id. Any other setting appends `@<8 hex>`
    to every fit key, e.g. `interp/draw0/N10/head_only@3f2a91c0`.
  - Several protocols can therefore live in one JSON without mixing. Each protocol is listed under
    `adapt_protocols`, and each fit records its `adapt_hp`.
  - A fit's random init and batch order do not depend on the protocol, so protocols are compared on
    identical initializations.
- `pretrain_source` other than `id_train` (RUN_PLAN P2a) is not implemented yet and is rejected.

## Adapt-lr tuning on a validation split (`--tune`, RUN_PLAN P0b)

    # needs (or first runs) the seed-0 pretraining of that arch; never reads <target>_test
    python Solovev/train_gs_v2.py --arch FNO --seed 0 --tune

**What it fits:** every strategy (all five, including `new_head`) at every lr in `--tune_lrs`
(default 1e-2, 3e-3, 1e-3, 3e-4, 1e-4), on the stored draw-0 subsets N = 10 and 100 of all six
targets. That is 300 fits per arch. Other adaptation settings (epochs, wd, StepLR, batch) are the
run's usual ones.

**How it scores them:**
- Each fit is scored on the **validation rows** `perm[1000:1250]` of the draw-0 permutation of
  `<target>_adapt.h5`: 250 pool rows outside every N ≤ 1000 subset of draw 0. The driver checks
  this disjointness.
- Each fit uses the same unit seed as the corresponding main fit, so every lr starts from the same
  initialization and batch order.

**Output:** the block `tune` of the run's JSON, which is the same file as the main run, so the
pretraining is reused:
- `fits` (validation metrics, not test);
- `zero_shot_val` (the pretrained model on the validation rows, for reference);
- `val_rows` (the hash of the rows per target);
- `selection` (per strategy: chosen lr, mean validation rel L2 per lr, and `complete`);
- `budget` (number of fits and their wall-clock, for the tuning-budget statement).

The log ends with the RUN_PLAN table row and the matching `--adapt_lr_strategy` arguments.

**Selection criterion:** the lowest mean, over the 6 targets × 2 budgets, of the validation
`rel_l2_full` mean. A fit with non-finite validation errors counts as +inf, and ties go to the
larger lr. `complete: false` means the grid was restricted (e.g. `--targets`, `--smoke`), so the
choice is provisional.

**Rules:**
- `--tune` uses draw 0 only and budgets ≤ 1000.
- It refuses `--adapt_lr` / `--adapt_lr_strategy`.
- Re-running resumes: finished tuning fits are skipped.
