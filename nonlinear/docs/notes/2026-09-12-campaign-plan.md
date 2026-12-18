# Experimental campaign for the revision — protocol on record (2026-09-12)

Execution plan for the experiment rows of `2026-09-07-reviewer-response-plan.md`. Decisions are
written down here *before* compute is spent so a wrong protocol choice — the most expensive kind
of mistake — is visible and correctable. Status column is updated as phases complete.

## Decisions (defaults chosen to match the submitted paper's protocol wherever one exists)

| Item | Decision | Why |
|---|---|---|
| Dataset size | 1,200 nonlinear + 200 exact-Solov'ev reference per device, 8 devices, current-normalized | Restores the paper's 1,000-train / 200-test budget (the pilot was capped at 150/50); reference set kept separate as the "exact controlled reference case" the plan promises, so it's an evaluation set, not mixed into training |
| Native resolution | Every sample solved once at **129×129**; 65 and 33 obtained by exact subsampling (::2, ::4). **Changed from 128/64/32 after the metric self-test** | One underlying field per sample, so "train at 33, evaluate at 129" compares against the *same* equilibrium. Odd because an even-count grid has no point at Z=0 and its ::2 subsample is not mirror-symmetric: the reference field itself showed a spurious 4% (64²) / 12% (32²) up-down asymmetry when subsampled from 128² — that would have contaminated rows 4 and 8. (The paper's own 64→32 convention has the same latent flaw; it didn't matter there because nothing tested symmetry.) Grid sizes are stated explicitly everywhere: 33 is the paper's 32 plus the Z=0 row |
| Query-set ground truth (row 4) | Bicubic interpolation of the 128² field; interpolation error quantified against a direct 256² solve on a test subset | 256² for all samples is too slow; a measured interpolation floor keeps the irregular-grid tests honest |
| Seeds | 3 model-init seeds (torch 50, 51, 52); data split seed 100 fixed | Paper used seed 50; row 10 requires dispersion; 3 is the minimum that gives a std |
| Budgets | Source: 1,000. Transfer: N ∈ {0, 10, 100, 1000} | Identical to the paper |
| Source training modes | Individual, Multi-Head, Single-Head | Identical to the paper (`jay_mlp_baseline.py` structure) |
| Adaptation strategies (row 5) | scratch · new-head (frozen backbone) · recycled-head · partial-backbone (last operator block + head) · full fine-tune — at equal budgets, with trainable-parameter counts and wall-clock | The matched comparison R2.2 asked for |
| Architectures | FNO, MLP, WNO at full protocol. MIONet/NOMAD wired next (their `branch_net_a` takes `branch_dim=1` for the old scalar A; it becomes 6). **SP2GNO deferred** | SP2GNO needs its graph/eigenbasis pipeline (`*_U.pt`, `*_edge_*.pt`) rebuilt for the new grids and torch_geometric; higher error risk than the value it adds to rows 2–10. Disclosed, not hidden |
| Conventional baselines (row 7) | Parameter-matched MLP (exists) + POD reduced-basis with ridge regression from the 9 scalar inputs to POD coefficients (rank by 99% energy, reported) | Closed-form fit → no tuning ambiguity to be accused of; POD is the standard reduced-basis control |
| Physics metrics (row 9) | GS residual (same FD stencil as the solver, normalized by ‖source‖, reported next to the reference field's own residual at that resolution), boundary-condition error, B_R/B_Z relative L2, magnetic-axis location error, Shafranov-shift error; ∇·B reported only to show it is structurally ~0 | Exactly the list committed to in the appeal letter |
| Symmetry (row 8) | Asymmetry ‖ψ̂(R,Z)−ψ̂(R,−Z)‖/‖ψ̂‖ on all predictions; FNO ablation at 3 seeds: none · reflection augmentation · output symmetrization · boundary masking | All Miller boundaries here are up-down symmetric, so the metric is well-defined for every sample |
| Rotation invariance (PI ask) | **Not tested as an invariance** — rotation in the poloidal (R,Z) plane is not a symmetry of Δ* (the −ψ_R/R term singles out R). A model that were rotation-invariant would be wrong. The physical symmetry is Z→−Z reflection (row 8). Flagged for the PI in case something else was meant (e.g. grid shifts, which row 4 covers) | Testing a property the true solution doesn't have would be a mistake |
| PINN timing (row 6) | Re-run on the new dataset over 5 target instances (mean ± std), same disclosed simplification (known ψ_axis) | One instance was a pilot; five is a number |
| Discretization statement | Table of per-device ΔR, ΔZ at 32/64/128 | The appeal letter promises it |

## Phases and status

| Phase | Content | Status |
|---|---|---|
| 0a | Solver: cache per-device operator; dataset regenerated at **129²** (1,200 + 200 per device), current-normalized, split stored in-file | **done** (2d889c7) |
| 0b | Physics-metric module, verified on reference fields (residual ≈ solver's, BC error = 0, asymmetry = 0 exactly at 129/65/33) | **done** |
| 1 | Core benchmark: `campaign_core.py` — FNO/MLP/WNO × {Individual, Multi-Head, Single-Head} × 3 seeds; transfer at 4 budgets × 8 strategies (paper's 4 + `individual_full` + scratch/partial/full); parameter counts + timing; physics metrics on every prediction; checkpoints saved. POD baseline done (`campaign_pod.py`, `results/raw/pod.json`) | **running on 174921e**: FNO ×3, MLP ×3, WNO seed 50 (restarted once after fixing five-way activation memory in `fit_shared`; ~1 h lost). WNO seeds 51/52 queued. Dry-run coverage: FNO/MLP/MIONet/NOMAD full pipeline; WNO only through the Individual stage (dry run hit its 30-min cap under contention) — later WNO stages rely on the shared code paths |
| 2 | Resolution: `campaign_resolution.py` — train@33→eval@65,129 (all archs run without rebuild, incl. WNO via its own depth-adjust logic); train@65→eval@33 (FNO seed 50 65² source models running); shifted / Chebyshev / irregular (coordinate models); 257² calibration of the interpolated truth (floor ≈ 1.5–1.9%) | script validated; waiting on checkpoints |
| 3 | Symmetry ablation: `campaign_symmetry.py` — baseline / augmented / mask-enforced × raw / symmetrized / masked inference (FNO, 3 seeds) | script validated; waiting on checkpoints |
| 4 | MIONet/NOMAD: adapters written (`models_deeponet_adapters.py`), structurally tested; pipeline dry runs launched | in progress |
| 5 | Timing on an idle GPU: `campaign_timing.py` — adaptation wall-clock per strategy/budget + inference ms/sample + PINN over 5 instances. **The wall-clocks inside campaign JSONs were measured under 6–10-way GPU contention: valid relative to each other within a run, not absolute** | script written; runs last |
| 6 | `campaign_compile.py` — every raw JSON → mean ± std tables (source, transfer, ranking w/ separation criterion, cost, zero-shot selection, floors, resolution, symmetry, discretization) + figures + `campaign_summary.md` | validated on dry-run schema |

Protocol note recorded during phase 1: in the submitted paper's protocol the `individual`, `multi_head` and
`single_head_base` strategies evaluate a frozen backbone through a **freshly initialized head** at N=0, so those
zero-shot entries are random-head evaluations, not predictions (they read 300–3900%). Kept for comparability;
`individual_full` (best source model with its own trained head) is the genuine zero-shot prediction and is
reported alongside `single_head_full`. The manuscript's zero-shot claims must be re-stated on that basis.

Every table produced carries: architecture, device, budget, strategy, seed count, mean ± std, grid
resolution. Nothing in the manuscript or response letter cites a number that isn't in one of them.
