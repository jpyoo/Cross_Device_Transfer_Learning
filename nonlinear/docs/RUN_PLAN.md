# Run plan for the revision (gs_v2)

This is the **final list of runs** for the revised manuscript. Each item traces to a commitment
made to the journal in the appeal (21 Sep 2026), numbered §1–§4 as in that letter. Runs that
are not listed here are not needed.

**Seeds: 0, 1, 42** for every model run (three seeds; report mean ± std over them).
Data: `data/gs_v2` (+ `data/gs_v2_id100k` for P2b). Driver: `Solovev/train_gs_v2.py`.

**Ownership (2026-10-08): Kazuma implements and runs everything in this plan on his server.**
That covers all training, all adaptation strategies, and the code each **TODO** item needs. No
training or inference runs on the original workspace machine.

Status key: **ready** = runnable with the current code · **TODO** = code not written yet; to be
implemented on the collaborator side (list at the end).

## Central outcome (all phases feed it)

The number of target equilibria needed to reach **common, prespecified accuracy thresholds**,
together with physics errors and computational cost. Two consequences:

- **Thresholds (fixed 2026-10-08, before any P1 analysis): 1%, 2% and 5% mean relative L2
  of ψ on `<target>_test`.** Do not change them after seeing results.
- The N grid needs to be fine enough to interpolate "samples to threshold". Add N = 30 and
  300 (taken from the same nested permutation as N = 10/100/1000), and N = 2500 (the whole
  pool) for `scratch` only (**TODO**).

## Owner decisions, 2026-10-09 evening (answers to issue #1 Q1–Q6)

These override the phase text below wherever the two differ.

- **Q1 — P2 archs = WNO_DWT and FNO** (the two best by the P0b validation ranking), plus MIONet.
  This applies to P2a and P2b, seeds 0, 1, 42.
- **Q2 — POD + ridge: the proposed protocol is accepted.** It uses the same frame as POD-MLP:
  - basis from the pretraining training set;
  - augmentation from the N adaptation samples only;
  - the three proposed arms.
- **Q3 — q of a prediction: the proposed protocol is accepted.** q at normalized flux x = 0.1–0.8,
  compared with q of the true field **on the same grid** (never against a finer-grid reference).
- **Q4 — Capacity sweep: one set of training hyperparameters.** Every width uses the same
  pretraining settings and the frozen P0b adapt-lr row of its arch. Widths are **not**
  re-tuned: several hyperparameter sets would make the paper disorganized.
  - Scope (default, unless the owner says otherwise): pretraining + zero-shot + the P1
    adaptation protocol at N = 100.
- **Q5 — Residual-loss arm: dropped from P5.** A GS-residual training loss makes a
  physics-guided model, which is outside the scope of this study.
  - P5 = baseline · `reflect_aug` · `sym_out` · `bc_mask`, plus the NOMAD `bc_mask` addition.
  - The manuscript says physics-informed losses are out of scope.
- **Q6 — `bc_mask` added to P1 for MIONet and NOMAD.**
  - Full P1 protocol (every strategy, budget, draw and target) with `--symmetry bc_mask`,
    seeds 0, 1, 42.
  - It uses the same frozen P0b lr rows as the unmasked runs, with no re-tuning.
  - Both versions are reported side by side: the unmasked P1 rows stay.
- **POD-MLP scratch** (e.g. neg_delta never reaches 1–2%): next to the scratch results, report
  the POD projection error of `<target>_test` onto the source basis. That error is the floor of
  this arm.
- **Cost table (`p3_cost.md`):**
  - name the GPU that the inference timings ran on (the footer currently says "GPU: None");
  - state whether the solver stops on a tolerance or after a fixed 60 Picard iterations. If it
    is fixed, also time the solver run to its convergence tolerance at 33 and at 129.

## Owner decision, 2026-10-10: P2c — multi-head pretraining (the paper's device protocol)

The submitted paper's design: a shared body learns the GS solution across devices and each device
has its own head. A new geometry then (i) uses an existing head, (ii) gets a new head trained on
its N samples, or (iii) fine-tunes an existing head. Every P1/P2a/P2b model is pretrained with a
**single** head. P2c adds the multi-head arm so that the revision tests this design directly.
**TODO** (code), queued **after the Q1 units**.

- **Sources:** the 5 ID-box anchors in `anchors.h5`: DIII_D_0, DIII_D_1, DIII_D_ITER_Like_0,
  ITER and ITER_reactor. Use their 1000 train samples each (`is_test` = 0); the 200 test samples
  of each device are the source test sets.
- **Arms** (equal data, 5 × 1000 samples, same pretraining settings):
  - **multi-head:** shared body + 5 heads. Every batch mixes the devices, and each sample's loss
    uses its own device's head.
  - **single-head pooled:** the same 5000 samples, one head (the multi-head vs single-head
    control).
  - **individual:** the existing P2a ITER-only arm. Do not rerun it.
- **Archs:** FNO and WNO_DWT, at the P1 resolution. **Seeds:** 0, 1, 42.
- **Targets:**
  - the 6 controlled targets;
  - KSTAR, NSTX and Spheromak. The adaptation pool is the device's 1000 train samples, and
    the test set is its 200 test samples.
  
  For these anchor-pretrained models, interp and fp_shift are not interpolation tasks. Report
  them as targets, not as interpolation results.
- **Existing-head choice (fixed before any evaluation, never from test data):**
  - For each target, use the head of the source anchor nearest to the centroid of the target's
    adaptation pool in (ε, κ, δ).
  - Scale each axis by its ID range width.
  - Commit the target → head table before running the targets.
- **Strategies:** the P1 set with the same N grid, draws and frozen P0b lr rows, with no
  re-tuning:
  - **zero_shot** = the nearest head as is;
  - **head_only** = fine-tune the nearest head;
  - **new_head** = a fresh head on the frozen body;
  - **partial_backbone** and **full_finetune** start from the body + the nearest head;
  - **scratch** = the P1 scratch rows for the 6 controlled targets, not rerun. KSTAR, NSTX and
    Spheromak have no scratch rows yet: run scratch on them (seeds 0, 1, 42; same N grid).
  
  The single-head pooled arm runs the same strategies with its one head.
- **Report:**
  - source error per head on its own device's test set, plus the pooled mean;
  - the P1 tables and curves with multi-head, single-head pooled, individual and the P1 20k
    single-head side by side.
- **Code pattern:** the original `MultiHeadMultiDownstreamTask` in `models_fno.py` and
  `models_mionet.py`. In `train_gs_v2.py` the head becomes a list indexed by device. Adaptation
  picks the head index from the committed table.

**Implementation status (kazuma-validation, 2026-10-10 evening):**
- Code: `train_gs_v2.py --pretrain_source anchors5 [--multi_head]` and targets `anchor:KSTAR|NSTX|Spheromak`.
  - `MultiHeadGSNet` routes each sample to the nearest ID5 head, so pretraining samples use their own
    device's head.
  - Adaptation takes one head from the committed `docs/p2c_head_table.json`
    (`scripts/make_p2c_head_table.py`, committed before any evaluation). The driver recomputes the
    table and refuses to run if it disagrees.
  - Anchor targets use nested N-subsets of one seeded permutation of the device's 1000 train rows.
    N = 1000 is the whole pool, so as in P1 it is run for scratch only.
- Tested on CPU:
  - routing equals the own device for every ID5 anchor;
  - the extracted single head reproduces the routed output exactly;
  - default runs are identical to the previous code.
- Units: `scripts/units/p2c.units` (18). They start on each GPU when its Q1 queue ends.

**Also requested for the P1 tables:**
- A source column for every model (`id_test` rel L2 of the pretrained model). WNO_DWT is
  missing it.
- A compact table per arch: zero_shot vs every strategy at N = 10/30/100, mean ± std over the
  seeds.

**Q7 (owner answer 2026-10-11): yes.** Also adapt the P2a ITER-only arm and the P1 20k arm on
anchor:KSTAR, anchor:NSTX and anchor:Spheromak:
- same strategies, budgets, draws and frozen P0b lr rows as P2c;
- both arms are single-head, so every strategy starts from their one head;
- seeds 0, 1, 42, queued after the P2c units.

## Owner notes on `docs/RESULTS_SUMMARY.md` (2026-10-11)

No new runs. The P2c section is good as revised.

**Framing.** The aim is **one neural operator that works on any geometry for the GS equation**.
- Frame the results around how close each model gets to that: zero-shot first, then the target
  data needed to close the gap.
- Adaptation plateaus are limitations of the model or strategy, and are reported as such.
- Per-device heads take on the geometry dependence. A geometry-general operator needs one head
  trained on varied geometry (P2c).

1. **§2:** state the frozen-body plateau as a limitation.
   - head_only and new_head stop at ~1% and fall below scratch at N = 1000 for FNO and WNO_DWT.
   - The pretrained body does not cover the new geometry by itself; full fine-tuning does.
2. **Statement 3:** the effect comes from small pretraining sets, not from single geometry.
   - WNO_DWT pretrained on 1000 *random* shapes is also worse than scratch at N = 1000 (0.86 vs
     0.45%).
   - Suggested wording: "at equal size, diverse ≫ single geometry; for WNO_DWT, 1000-sample
     pretraining (diverse or not) gives no benefit at N = 1000."
3. **§3:** add the lr-row caveat here as well: the rows were tuned on P1 checkpoints and not
   re-tuned.
4. **Cost:** name CPU single-thread (solver) and GPU (surrogates) wherever the speed-up factors
   appear.

## P0 — Adaptation protocol (blocking for P1–P3 adaptation; pretraining can start now)

The seed-0 MIONet/NOMAD runs show few-shot adaptation ending up **below zero-shot**. The
cause is likely adaptation lr 1e-2, 100 fixed epochs and last-epoch selection. The letter
commits to reporting tuning budgets, so the adaptation hyperparameters may be tuned, provided:
- the tuning uses no `<target>_test` data;
- the tuning procedure and its budget are reported.

- **P0a, done 2026-10-08** (`kazuma-validation` worklog; NOMAD seed 0, adapt lr 1e-2 / 1e-3 /
  1e-4, N = 10/100). It is **diagnostic only**.
  - lr 1e-2 caused the "adaptation worse than zero-shot" result. At 1e-3 the pretrained
    strategies beat zero-shot from N = 10.
  - Scratch needs the high lr and does not train at 1e-4.
  - So **one shared lr would bias the scratch-vs-pretrained comparison**.
  - Its tables are computed on `<target>_test`, so they **must not be used to choose
    anything**.
- **P0b, decided 2026-10-08 (revised; replaces "pick the lr from P0a"):** the adapt lr is
  **chosen per (arch, strategy) on a validation split**, once, then frozen for all runs.
  - **Validation rows:** for each target, rows `perm[1000:1250]` of the draw-0 permutation of
    `<target>_adapt.h5`. That is 250 samples outside every stored N ≤ 1000 subset of draw 0;
    `perm` is the permutation `subset_rows` rebuilds. `<target>_test` is never touched.
  - **Grid:** lr ∈ {1e-2, 3e-3, 1e-3, 3e-4, 1e-4}. Other adapt settings stay at their defaults
    (100 epochs, StepLR(10, 0.5), last epoch).
  - **Tuning runs:** seed 0, draw 0, N ∈ {10, 100}, all 6 targets, every strategy.
  - **Criterion:** mean validation rel L2 over the 6 targets × 2 budgets. The lowest wins; ties go
    to the larger lr.
  - **Frozen choice:** one lr per (arch, strategy), recorded here in a table before any main P1
    adaptation run. Seeds 1 and 42 and draws 1–4 never influence the choice.
  - **Reporting:**
    - the validation rows are extra target data used only for tuning. The manuscript states
      this, together with the tuning budget: 5 lrs × 5 strategies × 2 N × 6 targets = 300 fits
      per arch, plus their wall-clock.
    - The N = 2500 scratch reference uses the whole pool, so it includes the validation rows.
      That is acceptable for a reference point and is stated.
  - ~~**TODO (driver):** a `--tune` mode~~ **done on `kazuma-validation`**: `--tune` (docs/TRAINING_gs_v2.md).
    It writes the `tune` block and prints the table row below.
  - **Optional later robustness check:** inner cross-validation within the N samples. It is not
    needed for the initial results.
  - **Grid-edge choices are kept (decided 2026-10-08).** If the selected lr is at the edge of the
    grid (1e-2 or 1e-4), it stays as selected, and the grid is **not** extended. The manuscript
    reports which (arch, strategy) cells chose an edge value, since their true optimum may lie
    outside the grid. Known so far: MIONet new_head = 1e-2, FNO new_head = 1e-2, MLP new_head = 1e-2,
    MLP head_only = 1e-2, MLP full_finetune = 1e-4.

  | arch | scratch | new_head | head_only | partial_backbone | full_finetune |
  |---|---|---|---|---|---|
  | MIONet | 1e-3 | 1e-2 | 1e-3 | 1e-3 | 3e-4 |
  | NOMAD | 3e-3 | 3e-3 | 1e-3 | 3e-4 | 3e-4 |
  | FNO | 3e-3 | 1e-2 | 3e-3 | 3e-3 | 3e-4 |
  | MLP | 3e-3 | 1e-2 | 1e-2 | 1e-3 | 1e-4 |
  | WNO_DWT | 1e-2 | 1e-2 | 3e-3 | 3e-3 | 3e-4 |
  | POD_MLP | 1e-3 | 1e-2 | 1e-2 | 1e-3 | 3e-4 |

  Filled 2026-10-08 from `--tune` (seed 0; `tune` block of `results/raw/gs_v2/<arch>_seed0.json`;
  logs `logs/tune_<arch>_seed0.log` on Kazuma's machine). Tuning wall-clock: MIONet 598 s,
  NOMAD 459 s, FNO 417 s, MLP 792 s (300 fits each). Grid-edge choices: MIONet new_head = 1e-2,
  FNO new_head = 1e-2, MLP new_head = 1e-2, MLP head_only = 1e-2 (top of the grid);
  MLP full_finetune = 1e-4 (bottom of the grid).

  WNO_DWT row filled from `logs/tune_WNO_DWT_seed0.log`; tuning wall-clock 583 s; grid-edge cells: WNO_DWT scratch = 1e-2, WNO_DWT new_head = 1e-2.

  POD_MLP row filled from `logs/tune_POD_MLP_seed0.log`; tuning wall-clock 128 s; grid-edge cells: POD_MLP new_head = 1e-2, POD_MLP head_only = 1e-2.

## P1 — Core transfer study (§1, §2 strategies, §4 rankings)

| | |
|---|---|
| Archs | MLP baseline = **POD-MLP** (see below), FNO, WNO (standard DWT form, `WNO_DWT`; see below), MIONet, NOMAD |
| Seeds | 0, 1, 42 |
| Pretrain | `id_train` (20k), 33×33 |
| Targets | interp, neg_delta, low_aspect, high_kappa, high_delta, fp_shift |
| Budgets | N = 0 (zero-shot), 10, 30, 100, 300, 1000; 2500 for scratch |
| Draws | 0–4 (fixed nested subsets) |
| Strategies | scratch · **new_head** (fresh head on a frozen backbone, **TODO**) · recycled head (`head_only`) · partial_backbone · full_finetune |
| Also | anchors zero-shot (only KSTAR, NSTX and Spheromak are unseen); physics metrics; training + inference cost |

- **Pretraining is ready now** (`--pretrain_only`): 5 archs × 3 seeds. The checkpoints are reused by every
  adaptation protocol and by P3/P4. The adaptation part waits for P0b.
- **Cost** (RTX 3060 estimates, per seed): MIONet ~0.5 h, NOMAD ~1 h, FNO ~2.3 h,
  coordinate MLP ~4.6 h (dropped, see below). The WNO estimate (~34 h) was for the v3 layer and no longer applies; measure
  `WNO_DWT` before planning its runs. Run it last, and consider WNO with N ≤ 300 if
  time-bound.
- **MLP baseline = POD-MLP; it replaces the conditional coordinate MLP (decided 2026-10-09).**
  The specification is in P3. The driver's pointwise `MLP` (parameters + R, Z) is **dropped**
  from the study:
  - its remaining P1 units are not run;
  - its P0b row, its P1 seed-0 results and its P4 results are not reported.
  
  POD-MLP goes through P0b `--tune` (its own frozen-table row), pretraining on seeds 0/1/42,
  and P1 with every strategy.
- **WNO = the standard DWT wavelet neural operator (decided 2026-10-09).** The v3 layer
  (`WaveConv2dCwt`, from the official repository's unpublished `wavelet_convolution_v3.py`)
  is **not** run: no paper describes it, and with omega = 8, J = 4 it keeps 1×1 Fourier modes
  per spectral convolution. The manuscript states that the submitted WNO was this v3 variant,
  and that the revision uses the published DWT form instead. `WNO_DWT` goes through P0b
  tuning and the frozen-table procedure like every other arch.
- Rankings (§4) are reported per target, budget and strategy with seed dispersion, never as
  one global ranking.
- **Every strategy is shown (decided 2026-10-09).** Tables and the samples-to-threshold
  results report each strategy separately. There is no "best pretrained strategy" column:
  picking the best strategy per cell from the test results is selection on the test set.

## P2 — Does pretraining diversity matter? (§1: does the multi-geometry benefit survive?)

- **P2a, code:** single-geometry vs. multi-geometry pretraining at **equal data size**.
  - Arms:
    - pretrain on one anchor shape (ITER, 1000 train samples from `anchors.h5`);
    - pretrain on 1000 random `id_train` samples;
    - (from P1) pretrain on all 20k.
  - Then the P1 adaptation protocol on all targets.
  - **Normalization (decided 2026-10-09):** every P2a arm uses the P1 input/output statistics
    (first 20000 of `id_train`), so only the pretraining data differ. With its own statistics the
    ITER arm has constant epsilon/kappa/delta (std 0): they cannot be scaled, and the geometry
    branches of MIONet/NOMAD get no gradient (preflight fails).
  - Archs: the two best P1 archs + MIONet. Seeds 0, 1, 42.
- **P2b, ready after P0b:** pretraining size, `--n_train` 20k / 50k / 100k with
  `data/gs_v2_id100k/id_train.h5`. Same archs. Together with P1 this tests whether higher
  source accuracy predicts transferability.

## P3 — Conventional controls and capacity (§2)

All on identical splits, budgets and seeds (0, 1, 42):
- **POD-MLP: the MLP baseline of P1 (procedure decided 2026-10-09)**, **TODO**:
  1. **Encode.** POD of the ψ fields at the original 129×129 resolution, computed on the
     training dataset. Every sample has the same 129×129 node layout, so each field becomes a
     fixed-length coefficient vector, whatever grid the model is later compared on. Retained
     modes r are chosen on the pretraining data by explained variance. Report r, the
     variance kept, and the POD projection error on `<target>_test` (the floor of this model).
  2. **Predict.** An MLP maps the 8 scalars to the r POD coefficients (loss on the coefficients
     or on the decoded field; state which).
  3. **Decode** with the POD basis back to the original 129×129 field. Errors are computed on
     that field. 65/33 comparisons use the exact `::2`/`::4` subsamples. Other P4 grids
     (non-nested, shifted, stretched, scattered points) need interpolation of the decoded
     field, and that interpolation error is reported separately.
  - **Basis = the training dataset (decided 2026-10-09).** The basis is computed once on the
    pretraining training set: the `id_train` samples used for pretraining. For P2 arms,
    it is that arm's own pretraining set. It is fixed during pretraining.
  - **The basis is updated only during fine-tuning / transfer learning (decided 2026-10-09).**
    - **Update = augmentation with exact POD modes (decided 2026-10-09).** The basis is never
      trainable. In the pretrained adaptation arms (new_head, head_only, partial_backbone,
      full_finetune), before training:
      1. project the N target adaptation fields onto the source basis;
      2. take the POD (SVD) of the residuals;
      3. append the leading residual modes, orthonormalized against the source basis, so the
         augmented basis stays exactly orthonormal;
      4. keep the basis fixed during the adaptation itself.
    - **Number of added modes (default):** the same explained-variance criterion as the
      source basis, applied to the residual energy of the N samples, capped at N.
    - **New output units:** each added mode gets one new MLP output unit. Its weights and bias
      start at **zero**, so before training the adapted model equals the pretrained one, and
      they are trained with the head. The head is trainable in every pretrained strategy;
      for new_head the whole head is fresh anyway.
    - **Only the N adaptation samples are used.** `<target>_test` and the P0b validation rows
      are never used to build or augment a basis. The P0b `--tune` fits augment from their own
      N samples, the same way.
    - **Scratch** keeps the training-set basis fixed. It trains a fresh MLP on the N target
      samples in that basis, with no augmentation. The manuscript states this.
    - **Report** per (target, N, draw):
      - the number of added modes;
      - the POD projection error of `<target>_test` onto the source basis and onto the
        augmented basis (measured only, never used to build anything).
- **POD + ridge regression** on gs_v2, characterised by retained modes and explained variance
  (port of `Solovev/campaign_pod.py`), **TODO**. It is deterministic, so seeds don't apply.
- **Capacity sweep:** POD-MLP and MIONet at ~50k, ~250k (≈ the submitted
  single-head MIONet, 249,088 params) and ~1M parameters. `--width` is implemented
  (MIONet/NOMAD/POD_MLP, automatic out_tag `w<width>`); runs **TODO**.
  - MIONet: width 56 / 128 (default) / 256 → 48,720 / 249,600 / 990,720 params.
  - POD-MLP (r = 55 on 20k): width 120 / 280 / 560 → ~51k / ~254k / ~978k params (the default
    512 has 820,791).
- Report for every model: total and trainable parameters, pretraining and adaptation
  wall-clock, **inference time per equilibrium**, and tuning budget. `Solovev/timing_gs_v2.py`
  (implemented; the timing pass needs an idle PRO 4000) writes `results/tables/p3_cost.md`. It
  also times the gs_v2 solver per equilibrium at 129 and 33 (CPU).

## P4 — Discretization transfer (§3), no retraining

The P1 seed checkpoints are evaluated on `resolution.h5`:
- uniform 65/129/257/513 (nested, the same reference);
- non-nested 97/193/385 (directly solved, convergence-checked);
- shifted grids;
- stretched (nonuniform) grids.

Also:
- trained@65 → evaluated at 33/129 (FNO, MIONet; seeds 0, 1, 42; pretraining only).
- Irregular query points for the coordinate models (MIONet, NOMAD; the POD-MLP decoded field
  is interpolated, as in P3). **POD-MLP path implemented and run** (2026-10-09): exact pick on
  129-grid nodes, cubic spline elsewhere, `pod_decode.floor` = the same map applied to the true
  129 solve. The reference is the
  513 solve plus interpolation, and the **interpolation error is reported separately**.
- Boundary-fitted discretization: only where the representation permits (coordinate models).
  Otherwise state that it is not applicable.
- Cross-resolution transfer and arbitrary-mesh evaluation are reported as **separate**
  capabilities. WNO's fixed input size is a reported limitation, not an error to work around.
- New script `Solovev/eval_gs_v2_resolution.py`: ported and CPU-smoke-tested (TODO 3 below).

## P5 — Physical consistency and symmetry (§4)

- Physics metrics on every P1–P4 prediction (already computed): GS residual (use
  `gs_residual_bulk` against the stored `physics_floor`), BC error, B_R/B_Z, magnetic-axis
  location, Shafranov shift.
- **q on interior closed flux surfaces**, with consistent dimensional flux and F profiles,
  **TODO** (driver TODO).
- **Up-down symmetry ablation** (all gs_v2 boundaries are midplane-symmetric):
  - arms: baseline · reflection augmentation · output symmetrization · boundary enforcement ·
    residual-based loss term;
  - FNO and MIONet, seeds 0, 1, 42;
  - pretraining + zero-shot + N = 100 recycled-head;
  - **Driver flag `--symmetry` implemented** (2026-10-09; `scripts/queue_p5_symmetry.sh`) for
    `reflect_aug`, `sym_out` and `bc_mask`; the baseline is the P1 run. Definitions are in
    `train_gs_v2.SYMMETRY_ARMS`. Every gs_v2 equilibrium is itself up-down symmetric, so for a
    coordinate model (MIONet) `reflect_aug` only permutes the query points: it equals the baseline
    up to batch randomness. The residual-loss arm was **dropped by the owner** (Q5). `--residual_loss`
    exists in the driver (default off, tested) but is not run.

## Not collaborator runs

- **G-EQDSK validation** (DIII-D and KSTAR reconstructions, ITER scenarios): depends on
  external files and the ORNL co-author. It is separate from the core experiments.
- **Manuscript text items** (framing, Bai et al. 2025, terminology, ∇·B withdrawal): handled
  by the writing side.

## TODO: code to implement (collaborator side), in priority order

1. ~~`--pretrain_only`, plus reuse of `pretrain.pt` when only the adaptation settings change~~
   **done** (with global and per-strategy adapt lr). P1 pretraining can start now.
2. ~~The `new_head` strategy; N = 30/300/2500~~ **done on `kazuma-validation`** (be9e75c).
   The P0b `--tune` mode is done as well (`kazuma-validation`). Per-strategy lr is
   already on `main`.
3. `eval_gs_v2_resolution.py` (P4): **ported from the WIP branch to `kazuma-validation`**, CPU smoke test
   passed on MIONet/FNO (WNO path untested). Full runs pending (after P1, on GPU).
4. Parameter-to-field MLP, `--width` capacity option, inference timing, POD+ridge for gs_v2
   (P3).
5. ~~Pretraining on an anchor shape / random 1k subset (P2a).~~ **done on `kazuma-validation`**:
   `--pretrain_source anchor:<DEVICE> | id_random:<K>` (automatic out_tag `src-...`; POD_MLP builds its
   basis from that arm's own pretraining set). CPU-tested; default path bit-identical. GPU runs pending.
6. Symmetry-ablation flags, and q on closed flux surfaces (P5).
7. Standard WNO (`WNO_DWT`, Kazuma's `kazuma-wno-std` proposal) in the driver. Then a timing
   check, P0b `--tune`, pretraining on seeds 0/1/42, and P1. The v3 `WNO` runs are dropped.
8. POD-MLP (P1 MLP baseline, spec in P3) in the driver, replacing the coordinate `MLP`. Then
   P0b `--tune`, pretraining on seeds 0/1/42, and P1. Stop any remaining coordinate-MLP P1
   units.
   **Implemented on `kazuma-validation`** as `--arch POD_MLP` (`models_pod_mlp.py`), CPU-tested;
   GPU runs pending. Choices not fixed by the spec (configurable, reported in the JSON `pod`
   block): centred POD; r by explained variance >= 1 - 1e-6 (r ~ 50-54 on id_train, projection
   floor ~0.02% on id_test); MLP 8 -> 4 x 512 -> r (~0.82M params), outputs in units of each
   mode's training-set std; loss = per-sample rel L2 of the decoded field on the training grid
   (as every arch); added modes per fit: the same criterion on the N residuals, capped at N.

## P6 — Items from the owner's manuscript review (2026-10-27)

Items 2 and 3 run on the owner's workstation since 2026-10-27 (status below); items 1 and 4, the
source-set physics metrics, and the WNO re-evaluation on the P1 checkpoints are collaborator runs.
Results go to the usual `results/tables/` layout; the manuscript scripts pick them up.

1. **Prediction dumps for the nonlinear prediction figure** (the counterpart of the Solov'ev
   fields/error-map figure). Write `results/figures_data/nonlinear_predictions.npz` with, per target
   family `<fam>` in {interp, neg_delta, low_aspect, high_kappa, high_delta, fp_shift} (test row 0 of
   `<fam>_test.h5`, 33×33 training grid): `<fam>/R`, `<fam>/Z`, `<fam>/mask`, `<fam>/gt`, and for each
   model in {FNO, WNO_DWT, POD_MLP, NOMAD+bc_mask, MIONet+bc_mask}: `<fam>/<model>/zero_shot` and
   `<fam>/<model>/full_finetune/<N>` for N = 10, 100, 1000 (seed 0, draw 0 = the stored subset of the
   P1 JSON; refit from `pretrain.pt`, as CHECKPOINTS.md describes). Figure script:
   `scripts/make_prediction_figure.py` (main text: neg_delta, low_aspect, fp_shift; appendix: the
   other three). Optional, for the main-figure overlays: `results/figures_data/main_figure_predictions.npz`
   with 10×129×129 zero-shot predictions per device/family (first 10 test rows; see
   `scripts/main_figure/README.md`).
2. **WNO discretization transfer (Table "Discretization transfer").** The owner's position: WNO should
   be as capable as FNO here. The published DWT form sizes its learned weights to the level-J
   wavelet-coefficient grid of the training resolution (`WaveConv2dDWT`: `modes1, modes2` from a dummy
   transform), so other grid sizes fail on shape. Make it resolution-agnostic the way FNO is: at each
   layer truncate (or zero-pad) the level-J approximation/detail coefficients to the trained
   `(modes1, modes2)` before the weight multiplication and pad back before the inverse transform. Then
   evaluate the three P1 WNO_DWT seeds on `resolution.h5` exactly as FNO (uniform 65²–513², non-nested,
   shifted, stretched) and add the rows to `results/tables/p4/`. Report also whether the DWT level has to
   change with resolution (J fixed vs. J scaled) — state the choice in the table note.
3. **Pretraining-set sweep for POD-MLP and NOMAD (Table "Effect of the pretraining set").** Arms as P2b/P2a:
   100k, 50k, 1k random, 1k ITER-only; seeds 0, 1, 42; zero-shot and full fine-tuning at N = 100 and
   1000 on the six families; POD basis from each arm's own pretraining set (as `id_random:<K>` already
   does). Append to `results/tables/p2/p2_summary.csv` (same columns).
4. **POD-MLP in the Solov'ev cost table.** The owner wants POD-MLP in the Solov'ev size/latency table.
   That needs POD-MLP trained in the Solov'ev setting (single-head on the five sources, recycled-head
   transfer) with the same GH200 timing protocol: parameters, training latency (single / multi /
   transfer, ms/it) and inference latency (ms/sample, batch 32). Flag if the Solov'ev pipeline is not
   available on the collaborator side; the nonlinear cost table already has POD-MLP.

### P6 status, 2026-10-27 evening (owner: "do experiments")
- Running on the owner's workstation (RTX 3060, env `noir`), results to `results/raw/gs_v2/`:
  - item 3 (pretraining-set table): POD_MLP and NOMAD, seeds 0/1/42, arms `anchor:ITER` and `id_random:1000`
    (queue `queue_p2a.sh`), then `--n_train 50000/100000` on the regenerated `data/gs_v2_id100k/id_train.h5`
    (`extend_gs_v2_id_train.py --n 100000`; first 20k identical to id_train). Protocol: full fine-tuning at
    N = 100 and 1000, draws 0–4, frozen lr 3e-4; zero-shot evaluated as always. Compile with `scripts/compile_p2.py`.
  - item 2 (WNO discretization transfer): `models_wno_dwt.py` is now resolution-agnostic (class flag
    `WaveConv2dDWT.resolution_agnostic`): J' = J + round(log2(s/s_train)) levels, coefficients cropped /
    zero-padded to the trained grid; bit-identical at 33². `Solovev/make_resolution_set.py` regenerates
    `resolution.h5` from the test splits. WNO_DWT seeds 0/1/42 are being pretrained locally (`--out_tag local`)
    for the evaluation. **Collaborator: please also run `eval_gs_v2_resolution.py` with the patched layer on
    your three P1 WNO_DWT checkpoints**, so the table row uses the same models as the rest of the table.
- Still collaborator-only: item 1 (prediction dumps), item 4 (POD-MLP in the Solov'ev cost table), and the
  source-set (id_test) physics metrics of the pretrained models for the physical-consistency table (compile from
  `eval_sets.id_test.physics` of the P1 JSONs; the owner's machine has no P1 JSONs).

### P6 status, 2026-10-27 night
- `data/gs_v2/resolution.h5` regenerated: 300 samples x 13 grids, 0 solver failures (`make_resolution_set.py`, 52 min).
- `data/gs_v2_id100k/id_train.h5` regenerated (100k, 48 min). The manifest's `prefix_check` now reports
  `identical: false`: the parameters of the first 20k rows are bit-identical to `data/gs_v2/id_train.h5`,
  and the solver outputs differ only at float round-off (psi max |delta| 7e-9 = 3e-8 of max|psi|; q profile 6e-8;
  one row differs by one solver iteration). Different BLAS/threading from the 2026-10-07 generation; the
  50k/100k arms are unaffected.
- Item 3: POD_MLP seed 0 `anchor:ITER` and `id_random:1000` complete (JSONs in `results/raw/gs_v2/`,
  tags `_src-anchor-ITER` / `_src-id_random-1000`); seed 1 running; NOMAD queued after POD_MLP; the 50k/100k
  arms (`_n50k`, `_n100k`) queued after the 1k arms. Local raw JSONs are committed when an arm's three
  seeds are complete.
- Item 2: WNO_DWT seed 0 local pretraining in progress (shares the GPU with the item-3 queue); seeds 1 and 42 follow.
- Nothing new on the collaborator branches since PR #2 (2026-10-12); the P6 items above have not been picked up yet.

### P6 status, 2026-10-28 morning
- Item 3, 1k arms complete (POD_MLP and NOMAD, seeds 0/1/42, `_src-anchor-ITER` and `_src-id_random-1000`); rows merged into
  `results/tables/p2/p2_summary.csv` by `scripts/merge_p2_local.py` (compile_p2.py rewrites the whole CSV and the other
  archs' raw JSONs are on the collaborator's server). Zero-shot / full N=1000 (%): POD_MLP 1k random 2.68 / 0.40,
  1k ITER 18.1 / 0.82; NOMAD 1k random 8.42 / 1.37, 1k ITER 47.4 / 2.00. The 50k/100k arms are running (`queue_p6b.sh`).
- Item 2 done, with a negative result. `eval_gs_v2_resolution.py` on the three local WNO_DWT checkpoints (id_test
  0.17-0.19 %, native-grid 0.64 %, same as the collaborator's P1 models) with the level-scaled layer gives 47-77 % on
  the uniform / non-nested / shifted grids and 75-84 % on stretched grids (`results/tables/p4/`, merged by
  `scripts/merge_p4_local.py`). Diagnosis (scratch tests, 2026-10-28): the coefficient grids align (10x10 at 33/J=3 and
  65/J=4, constant channels scale exactly by 2) and the DWT/IDWT round trip is exact, but the wavelet branch of every
  layer changes by ~60 % between a field at 33^2 and the same field at 65^2. With random weights, level scaling is
  exactly scale-consistent only for Haar + periodization (rel. diff 0.000 at 2x and 4x); db4 gives 0.5-1.5 with either
  boundary mode and the symmetric extension adds 0.2-0.3 even for Haar. So discrete db4 coefficients of a field sampled
  at another rate are different objects, and the published WNO layer is resolution-dependent by construction; FNO-like
  transfer would need a different layer (Haar/periodic, or a prefiltered multiresolution input), i.e. retraining.
  Manuscript: WNO row filled with the measured numbers and the explanation; "n/a" kept only for scattered points.
  The collaborator's re-evaluation on his checkpoints is no longer needed for the table (local models reproduce his).
- Waiters: the earlier `pgrep -f <script>` waits matched their own command lines and never fired; the 50k/100k queue
  therefore idled from 22:13 to 09:41. Replaced by a single sequential queue.

### P6 status, 2026-11-01
- Item 3, 50k/100k arms: the 2026-10-30 relaunch (`queue_p6c.sh`) was OOM-killed by the kernel 60 s into
  POD_MLP seed 0 n100k (15 GB RSS of 30 GB host RAM; `ensure_pod` holds the 100k x 129² field matrix plus
  temporaries, ~20 GB) and nothing else ran; ledger entry closed as `oom`. Relaunched as two queues:
  NOMAD seeds 0/1/42 x n50k/n100k locally (`logs/queue_p6d_nomad_local.sh`, ~1.6 GB RSS), and POD_MLP
  (seed 0 n100k; seeds 1/42 n50k/n100k) on the Martians workstation (martians-ws.npre, RTX 5060 Ti, 64 GB RAM,
  torch 2.13+cu130, `logs/queue_p6d_podmlp_martians.sh` in `/data/martians/jayyoo2/gs-operator-transfer/`;
  same code and the same regenerated `id_train.h5`, sha 94bbd30b verified after transfer; preflight smoke passed
  there). Raw JSONs are copied back to `results/raw/gs_v2/` and merged with `scripts/merge_p2_local.py`.
- Item 1 (nonlinear prediction figure): all P1 seed-0 checkpoints and JSONs are local (`checkpoints/gs_v2/`,
  imported 2026-10-08..11), so the dumps are being produced here (`scripts/dump_nonlinear_predictions.py`,
  refits from `pretrain.pt` with the stored subset and fit seed), then `scripts/make_prediction_figure.py`.
- 2026-11-01 evening: POD_MLP 50k/100k arms complete (martians-ws, 7-12 min each; JSONs and checkpoints pulled
  back, merged with `merge_p2_local.py --archs POD_MLP`). Result: more pretraining data does not help POD-MLP
  transfer: zero-shot 1.98 / 2.01 / 2.11 % and full fine-tuning N = 1000 0.20 / 0.21 / 0.20 % for 20k / 50k / 100k,
  while the source error falls 0.136 -> 0.126 -> 0.114 %. Caveat: the POD basis is refit per arm (r = 55 / 63 / 52
  modes at the 1-1e-6 threshold), so the arms differ in basis as well as in data. Preflight note: the first Martians
  smoke runs reported "health_checks not importable" (the skill directory had not been synced); the checks were
  synced and rerun there afterwards and pass for both archs (the same checks had passed locally on 2026-10-30).
  NOMAD seed 0 n50k takes ~1 h to pretrain on the RTX 3060, so the NOMAD arms were split: 50k seeds 1/42 local
  (`queue_p6e_nomad50k_local.sh`, after seed 0), 100k seeds 0/1/42 on martians-ws (`queue_p6e_nomad100k_martians.sh`).
- Item 1 done: `scripts/dump_nonlinear_predictions.py` -> `results/figures_data/nonlinear_predictions.npz`
  (refits reproduce the stored P1 errors to within 1.8 %, `nonlinear_predictions_check.json`);
  `manuscript/Figures/fig_predictions.pdf` (neg_delta, low_aspect, fp_shift) and `fig_predictions_appendix.pdf`
  (interp, high_kappa, high_delta) are wired into `parts/02_results.tex` (Fig. `fig:predictions_nl`) and the
  appendix (`assemble.py`).
- 2026-11-01 night: NOMAD 100k seeds 0/1/42 complete on martians-ws (pulled); 50k seeds 0/1 complete locally, seed 42
  running. Incident: stopping `queue_p6d_nomad_local.sh` after seed 0 n50k killed only the `setsid` wrapper, so the
  script went on and started a duplicate NOMAD seed 0 n100k locally at 18:04 (sharing the GPU with the 50k runs and
  rewriting `results/raw/gs_v2/NOMAD_seed0_n100k.json` under the pulled Martians file). Killed at 20:20; the Martians
  JSON and checkpoint were re-pulled and verified by sha256. Lesson, as in the 10-28 note: kill the script's own pid
  (`pgrep -f` returns the wrapper first), and never let two queues write the same run name.

### P6 follow-up, 2026-11-02: N = 10 budget for the POD-MLP / NOMAD pretraining-set arms

The owner's P2 arms for POD_MLP and NOMAD (1k ITER, 1k random, 50k, 100k) had been run with `--budgets 100 1000` only.
`logs/queue_p6f_n10_local.sh` resumed all 24 JSONs with `--budgets 10 100 1000` (same lr 3e-4 protocol, id 203044b3);
only the N = 10 units were fitted (720 units, 9 min on the local RTX 3060, ledger `local-queue_p6f_n10`). Table 5 now has
ZS / 10 / 100 / 1000 for every model and arm; `scripts/make_p2_table_pptx.py` writes the editable PowerPoint version
`results/tables/p2/table5_pretraining_set.pptx` (slide 1: all models; slides 2-6: one model each) from `p2_summary.csv`.
N = 10 result: POD-MLP 1.34 / 1.37 / 1.35 % for 100k / 50k / 20k (flat, like ZS and N = 1000); NOMAD 1.74 / 1.82 / 2.30 %
(improves with pretraining size, like the other budgets). The LaTeX table (`tab:p2`) still shows ZS / N = 1000 only.

Figure follow-up (2026-11-02): the nonlinear prediction figure's columns are now labelled GT / ZS / 10 / 100 / 1000
(`scripts/make_prediction_figure.py`, both PDFs regenerated, caption of `fig:predictions_nl` updated, manuscript recompiled).
`scripts/make_prediction_figure_pptx.py` writes an editable PowerPoint version, `manuscript/Figures/fig_predictions.pptx`
(tiles as pictures, labels/titles/colour-bar ticks as text boxes; slides: main families, appendix families, one per family).
`scripts/make_prediction_figure_tight_pptx.py` reproduces the owner's Keynote layout of that figure (geometry measured on
page 1 of `manuscript/Figures/fig_predictions_nonlinear.pdf`, 2026-11-02): slide 1 = main families, slide 2 = appendix
families with identical positions/fonts, slide size cropped to the content (855 x 492 pt) ->
`manuscript/Figures/fig_predictions_nonlinear_v2.pptx` (+ `_v2.pdf`, a LibreOffice render with substitute fonts; export the
final PDF from Keynote/PowerPoint for true Times New Roman / Calibri).

### G-EQDSK validation, 2026-11-05: ITER reference equilibrium (reviewer-plan item "G-EQDSK validation")

First device equilibrium from the ORNL/ITER co-author (`data/GEQDSK/g131041.2403`, IMAS scenario export, 10 MA,
single-null, pedestal profiles; DIII-D and KSTAR reconstructions pending). Reader `Solovev/geqdsk.py`; protocol and
results in `docs/notes/2026-11-05-geqdsk-validation.md`; `scripts/validate_geqdsk.py` -> `results/raw/gs_v2_geqdsk/`,
`scripts/make_geqdsk_table.py` -> `results/tables/geqdsk/`, `scripts/make_geqdsk_figure.py` -> `fig_geqdsk.pdf`;
ledger `local-validate_geqdsk_ITER`. Headline: symmetric Miller + file profiles 4.1 % from the file; double-power
family 6.2-7.7 %; operators (>= 20k shapes, zero-shot, ID-box inputs) 0.5-2.5 % from the solver with the same inputs
and 7.2-7.6 % from the file; the 1k-ITER arm is the worst (4-18 % operator error). Manuscript: `sec:geqdsk`,
`tab:geqdsk`, `fig:geqdsk`, `sec:geqdsk_methods`, Limitations and Conclusion (iv) updated; compiled (44 pages).
