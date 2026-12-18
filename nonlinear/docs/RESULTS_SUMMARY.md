# Validation results: summary for the revision (draft)

Branch `kazuma-validation`. Status: **2026-10-11**. Every RUN_PLAN item and the owner decisions Q1–Q7 are complete. Every compiled table was re-checked against an independent re-computation from the raw JSONs.

Framing (owner, 2026-10-11): the aim is **one neural operator that works on any geometry for the GS equation**. Each result is read as how close a model gets to that: zero-shot first, then the target data needed to close the gap. Adaptation plateaus are limitations of the model or strategy. Per-device heads take on the geometry dependence; a geometry-general operator needs one head trained on varied geometry (P2c).

How to read the numbers:
- Error = relative L2 of ψ on `<target>_test` at the 33×33 training grid (`rel_l2_full`), in %.
- Unless stated otherwise: mean over the 6 controlled targets (interp, neg_delta, low_aspect, high_kappa, high_delta, fp_shift), and over draws 0–4 for N > 0; ± is the std over seeds 0/1/42.
- Every number traces to a result JSON and checkpoint listed in `docs/CHECKPOINTS.md` (also `MANIFEST.md` on the Delta backup).
- Decisions referenced as Q1–Q7 are in issue #1 and `docs/RUN_PLAN.md`.

## 1. Adaptation protocol (P0)

- Adaptation follows the paper's setting: 100 epochs, Adam, StepLR(10, 0.5), batch min(32, N).
- The lr is chosen once per (arch, strategy) on validation rows of the adapt pool. These rows are disjoint from every training subset, and `<target>_test` is never read (P0b). The lr is then frozen (table in RUN_PLAN).
- This fixed the original problem: with lr = 1e-2, few-shot adaptation ended up below zero-shot.
- No best-strategy selection on test data: every strategy is reported.

## 2. Main transfer study (P1): 5 archs × 3 seeds

Source = `id_test` error of the pretrained model. Full table: `results/tables/p1/p1_compact.md`; samples-to-threshold: `p1_threshold.md`.

| arch | params | source | zero-shot | full_finetune N = 10 / 100 / 1000 | head_only N = 100 | scratch N = 100 / 1000 |
|---|---|---|---|---|---|---|
| WNO_DWT | 1.86M | 0.18 | **1.19** ± 0.10 | **0.85** / 0.46 / 0.24 | 1.02 | 3.50 / **0.45** |
| FNO | 2.18M | **0.11** | 1.55 ± 0.10 | 1.06 / **0.42** / **0.16** | 1.28 | 3.45 / 0.56 |
| POD_MLP | 0.82M | 0.14 | 1.98 ± 0.05 | 1.35 / 0.65 / 0.20 | **0.55** | **2.96** / 1.00 |
| NOMAD | 0.27M | 0.49 | 4.15 ± 0.18 | 2.30 / 1.03 / 0.57 | 1.27 | 12.3 / 1.48 |
| MIONet | 0.25M | 1.98 | 12.1 ± 0.4 | 6.37 / 3.53 / 2.07 | 5.81 | 18.7 / 5.74 |
| MIONet + bc_mask (Q6) | 0.25M | 0.42 | 5.86 ± 0.55 | 2.75 / 1.25 / 0.61 | 1.59 | 10.5 / 2.21 |
| NOMAD + bc_mask (Q6) | 0.27M | 0.44 | 3.63 ± 0.11 | 2.05 / 0.94 / 0.53 | 1.11 | 12.4 / 1.31 |

Findings:
- **Transfer beats scratch at every budget for every arch.** The gap is largest at small N. At N = 100, `full_finetune` is ~8× better than scratch for FNO and WNO_DWT (0.42–0.46% vs 3.5%), and POD_MLP `head_only` is ~5× better (0.55% vs 2.96%).
- **The hardest target is neg_delta** (negative triangularity). Zero-shot error there is 3.8% (WNO_DWT) to 11.9% (MIONet).
- **Which strategy is best depends on N and arch:**
  - `full_finetune` is best for FNO/WNO_DWT at N ≥ 30;
  - `head_only` is best for POD_MLP at N ≤ 100;
- **Limitation: adapting a frozen body plateaus for FNO and WNO_DWT.**
  - `head_only` and `new_head` stop at ~1%: FNO 1.06 / 0.99% and WNO_DWT 0.95 / 0.91% at N = 1000. Neither reaches 1% on neg_delta.
  - At N = 1000 both are worse than scratch (0.56% FNO, 0.45% WNO_DWT).
  - The pretrained body does not cover the new geometry by itself. Full fine-tuning does: 0.16% (FNO) and 0.24% (WNO_DWT) at N = 1000.
- **The coordinate models' weakness is mostly the boundary condition, not the operator.** MIONet does not see the plasma mask and must learn ψ = 0 outside the plasma. Enforcing it (u ← u·mask) changes MIONet by 2–4× at every N, *including scratch*; NOMAD changes by ~10%.
  - With bc_mask, MIONet reaches 2% on all 6 targets with ≤ ~150 samples; without it, 5 of 6 targets never reach 2%.
- **POD-MLP scratch has a hard floor:** the projection of `<target>_test` onto the source basis. That floor is 3.59% on neg_delta and 0.90% on high_delta, ≤ 0.04% elsewhere. The transfer arms remove the floor by augmenting the basis with the N target residual modes.

## 3. Pretraining set: size and diversity (P2)

*Complete: MIONet, WNO_DWT and FNO, 3 seeds each.* Tables: `results/tables/p2/`. Figure: `results/figures/p2_pretraining.png`.

| pretraining set | MIONet: zero-shot / full N = 1000 | WNO_DWT: zero-shot / full N = 1000 | FNO: zero-shot / full N = 1000 |
|---|---|---|---|
| 20k random (P1) | 12.09 / 2.07 | 1.19 / 0.24 | 1.55 / 0.16 |
| 50k random | 11.75 / 1.77 | 0.95 / 0.18 | 1.50 / 0.15 |
| 100k random | 11.31 / 1.57 | 0.82 / 0.15 | 1.47 / 0.14 |
| 1000 random | 17.31 / 4.92 | 2.93 / 0.86 | 2.59 / 0.43 |
| 1000 ITER only | 59.23 / 5.91 | 44.28 / 1.13 | 33.74 / 0.57 |
| *scratch N = 1000* | *5.74* | *0.45* | *0.56* |

Findings (relative changes are from 20k to 100k):
- **Data size helps zero-shot transfer in an arch-dependent way.** WNO_DWT improves by 31% (neg_delta 3.8 → 2.5%); FNO by 5% and MIONet by 6%. After adaptation the gains are closer: 38% / 17% / 24% at N = 1000 for WNO_DWT / FNO / MIONet.
- **Diversity beats a single shape** at equal size, for all three archs. Zero-shot is 2.6–17% for 1000 random samples vs 34–59% for 1000 ITER samples.
- **Small pretraining sets can transfer negatively at large N.**
  - At N = 1000, ITER-only WNO_DWT is 2.5× worse than scratch (1.13 vs 0.45%). FNO ends at the scratch level (0.57 vs 0.56%), and MIONet is slightly worse than scratch (5.91 vs 5.74%).
  - The effect comes from the small set, not only from the single geometry. WNO_DWT pretrained on 1000 *random* shapes is also worse than scratch at N = 1000 (0.86 vs 0.45%). For FNO and MIONet, 1000 random samples still beat scratch (0.43 vs 0.56%, 4.92 vs 5.74%).
- **Source accuracy alone does not predict transfer.** The 100k models have the lowest source error for every arch, but only WNO_DWT turns it into a clearly better zero-shot transfer.
- The P2a arms share the P1 normalization, so only the pretraining data differ.
- Caveat: the adaptation lr rows were selected on the P1 checkpoints and not re-tuned for these arms.

## 4. Multi-head pretraining, the paper's device protocol (P2c, with Q7)

*Complete: FNO and WNO_DWT, 3 seeds.* Tables: `results/tables/p2c/`. The design:
- 5 ID-box anchors × 1000 samples;
- multi-head (shared body, one head per device) vs single-head pooled, plus the ITER-only (P2a) and P1 20k arms;
- the 6 controlled targets and KSTAR / NSTX / Spheromak.

Zero-shot and adaptation of the multi-head arm use the nearest-anchor head in the committed `docs/p2c_head_table.json`. Budgets: the two anchors5 arms pretrain on 5000 samples, P1 on 20000 (4×), ITER-only on 1000. Source = mean over the 5 anchors' own test sets (not id_test as in section 2); id_test is given separately.

| arch | arm | source (own devices) | id_test | zero-shot, 6 controlled | full_finetune N = 100, 6 controlled | full_finetune N = 100, KSTAR / NSTX / Spheromak |
|---|---|---|---|---|---|---|
| FNO | multi-head | 0.123 | 8.2 | 12.3 | 1.52 | 0.36 / 0.72 / 0.97 |
| FNO | single pooled | 0.126 | 3.3 | 6.37 | 1.13 | 0.36 / 0.63 / 0.90 |
| FNO | ITER only | 14.1 (trained on ITER only) | 19.5 | 33.7 | 2.93 | 0.64 / 2.13 / 3.67 |
| FNO | P1 20k | **0.098** | **0.11** | **1.55** | **0.42** | **0.19 / 0.40 / 0.59** |
| FNO | *scratch* | | | | *3.45* | *1.92 / 2.89 / 3.68* |
| WNO_DWT | multi-head | 0.257 | 5.1 | 11.3 | 2.08 | 0.60 / 0.79 / 1.29 |
| WNO_DWT | single pooled | 0.287 | 1.9 | 4.70 | 1.32 | 0.58 / 0.85 / 1.32 |
| WNO_DWT | ITER only | 16.1 (trained on ITER only) | 27.6 | 44.3 | 6.16 | 1.74 / 3.35 / 9.57 |
| WNO_DWT | P1 20k | **0.162** | **0.18** | **1.19** | **0.46** | **0.29 / 0.47 / 0.69** |
| WNO_DWT | *scratch* | | | | *3.50* | *2.61 / 2.83 / 3.94* |

Findings (2 archs, 3 seeds, 5 synthetic anchor shapes):
- **Source devices: the head designs are about equal** (within the seed spread). Between the anchors (id_test), the routed multi-head model is 2.5–3× worse than pooled.
- **Controlled targets: multi-head transfers worse than pooled.** Zero-shot ~2× worse (1.5–4× per target). After full fine-tuning: ~2× at N = 10, 35% / 57% (FNO / WNO_DWT) at N = 100, 18% / 42% at N = 300. Per-sample routing or the best head per target (oracle) closes < 10% of the zero-shot gap, and a fresh head on the multi-head body is still ~2× worse, so the difference lies in the shared body.
- **New devices (KSTAR / NSTX / Spheromak): mixed.** With head-level adaptation (head_only, new_head), multi-head beats pooled in 18/18 cells for FNO (by 3–29%) and 9/18 for WNO_DWT; neither head-level strategy beats scratch at N = 100. After full fine-tuning the arms are within ~15% at N = 100.
- **P1 20k is lowest in every cell, but has 4× the data.** Its margin over the best anchor arm is 1.5–2× on the new devices after full fine-tuning (N = 100), 2–4× on the controlled targets at N = 100, and up to ~15× at zero-shot. The size-matched control (P2a, 1000 random ID samples) has a lower zero-shot than pooled anchors5 with 1/5 the data (FNO 2.59 vs 6.37%, WNO_DWT 2.93 vs 4.70%), so diversity drives the zero-shot gap; after fine-tuning that comparison is mixed (N = 100: 1.02 vs 1.13% FNO, 1.51 vs 1.32% WNO_DWT).
- **Anchor pretraining beats scratch on the new devices with full fine-tuning**: 3–8× at N = 10, 3–5× at N = 100.
- **ITER-only fails out of distribution:** zero-shot ~100% or worse on NSTX and Spheromak (99–179%), with 1/5 the data of the anchors5 arms.
- Caveats: each multi-head head sees ~1000 rows; the lr rows were selected on P1 checkpoints and not re-tuned (per the spec); KSTAR and Spheromak nearly tie between two anchors.

## 5. Conventional controls, capacity and cost (P3)

**POD + ridge / KRR** (Q2), same basis as POD-MLP, hyperparameters by CV on the pretraining set only (`results/tables/p3/pod_ridge.md`):
- Linear ridge is too weak: zero-shot 10.5%, 6.2% at N = 1000.
- KRR fits ID very well (interp 0.17%), but the ID-only CV picks the smallest alpha, which extrapolates badly (neg_delta zero-shot 144%). An alpha sweep shows this is systematic, not numerical.
- POD-MLP with the same basis is better at every N.

**Capacity sweep** (Q4: one hyperparameter set, N = 100; `results/tables/p3/width.md`):

| arch | ~50k | ~250k | ~1M |
|---|---|---|---|
| MIONet: zero-shot / full_finetune N = 100 | 14.4 / 4.94 | 12.1 / 3.53 | 10.5 / 2.76 |
| POD_MLP: zero-shot / head_only N = 100 | 2.29 / 0.65 | 2.04 / 0.56 | 2.00 / 0.54 |

- MIONet improves with width but stays far behind at 1M parameters. Capacity does not explain its gap; the boundary condition does (§2).
- POD-MLP saturates at ~250k.

**Cost** (`results/tables/p3_cost.md`): one RTX PRO 4000 Blackwell at a 125 W cap, one job per GPU.
- Pretraining takes 1.5 min (POD_MLP) to 17 min (WNO_DWT).
- P1 adaptation takes 0.25 h (POD_MLP) to 2.2 h (WNO_DWT) per seed.
- Surrogate inference on the GPU (RTX PRO 4000), batch 1 / 32: FNO 0.60 / 0.074 ms, WNO_DWT 2.6 / 0.13 ms, MIONet 0.34 / 0.015 ms per equilibrium.
- The gs_v2 solver (CPU, single thread) stops on a tolerance (relative change < 1e-11, 1–94 Picard iterations). It takes **49 ms per equilibrium at 129×129 and 10 ms at 33×33**; the 33×33 solve has 0.27% error vs 129×129.
- Against a direct solve on the same 33×33 grid (CPU, single thread, 10.3 ms), the surrogates (GPU) are 4–120× faster one at a time and about 78–680× faster batched (WNO_DWT to MIONet; POD_MLP ~25,000×). The 33×33 solve's 0.27% error is comparable to the best surrogates' ID error, so a speed claim should be stated carefully.

## 6. Discretization transfer (P4)

Rel L2 inside the plasma on `resolution.h5` (300 equilibria, of which 125 are OOD target samples, evaluated zero-shot). Table: `results/tables/p4/`.

| model | native | other uniform grids | stretched grids | scattered points |
|---|---|---|---|---|
| FNO trained @33 | 0.79 | 3.5 → 6.2 | **43** | n/a |
| FNO trained @65 | 0.72 (at 65) | 3.5 at 33; 2.0 → 3.1 finer | **45** | n/a |
| WNO_DWT | 0.64 | n/a (fixed input size) | n/a | n/a |
| POD_MLP | 0.85 | 0.87–0.88 | 0.94 | 0.84 |
| NOMAD | 2.22 | 2.24–2.25 | 2.33 | 2.17 |
| MIONet | 6.13 | 6.16–6.17 | 6.44 | 5.97 |
| MIONet + bc_mask | 3.09 | 3.12–3.14 | 3.29 | 2.99 |

- FNO's error grows with the distance from its training grid, in both directions.
- FNO fails on stretched grids whatever the training resolution: it reads the index grid as uniform.
- The coordinate models and POD-MLP are resolution-invariant. POD-MLP's interpolation floor (≤ 0.07%) is reported separately.

## 7. Physical consistency and symmetry (P5)

**Up-down symmetry arms** (`results/tables/p5/`):
- `sym_out` gives exactly zero asymmetry and a small accuracy gain (0.1–0.4 point).
- `reflect_aug` is within the seed spread. For coordinate models it is equivalent to the baseline, because every gs_v2 equilibrium is itself symmetric.
- `bc_mask` is the large effect for MIONet (§2).

**q on closed flux surfaces** (Q3): zero-shot predictions vs the true field on the same grid, x = 0.1–0.8 (`results/tables/q/`):
- FNO / WNO_DWT / POD_MLP: ~0.1% ID and ≤ 2.2% on every target.
- MIONet: 41% on low_aspect, with some non-closed surfaces; with bc_mask, 10%.
- More pretraining data improves WNO_DWT's q too (neg_delta 2.2 → 1.4% at 100k).

The residual-loss arm was dropped (Q5): physics-informed losses are out of scope.

## 8. Candidate statements for the paper (each backed by the tables above)

1. Transfer from a diverse pretraining set reduces the target data needed by large factors, for every architecture tested, under a protocol with no test-set selection.
2. The ranking of operator architectures depends strongly on how the boundary condition is imposed. At N = 1000, MIONet's error relative to FNO / WNO_DWT drops from 9–13× to 2.5–4× once ψ = 0 outside the plasma is enforced.
3. At equal size, diverse pretraining ≫ single geometry, and the benefit of more data is architecture-dependent (large for WNO_DWT, small for FNO and MIONet). For WNO_DWT, 1000-sample pretraining (diverse or not) gives no benefit at N = 1000.
4. Grid operators do not transfer across discretizations without loss, and fail on non-uniform grids. Coordinate-based models and POD decoders are resolution-invariant.
5. Speed-ups of the surrogates (GPU) over a direct solve (CPU, single thread) should be quoted against a solve on the same grid; a coarse direct solve is itself accurate to ~0.3%.
6. In a 5-device synthetic proxy with equal total data, per-device heads give no gain on the source devices and transfer worse than a single pooled head to the controlled targets; on new devices the result is mixed (multi-head is better under head-level adaptation for FNO, equal after full fine-tuning). A single head trained on more diverse random data transfers best (P2c).


