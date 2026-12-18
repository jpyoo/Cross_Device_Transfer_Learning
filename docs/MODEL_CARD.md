# Model Card: neural-operator surrogates for fixed-boundary Grad–Shafranov equilibria

Two families of models are released with the paper *Towards Data-Efficient Cross-Geometry
Transfer of Neural Operator Surrogates for Grad–Shafranov Equilibria* (Yoo, Howes, Ghai,
Kobayashi, Chakraborty, Alam; Nature Communications manuscript NCOMMS-26-049166, in revision).

| | Solov'ev study (`cdtl/`) | Nonlinear study (`nonlinear/`) |
|---|---|---|
| Equilibria | analytic Solov'ev family (Cerfon–Freidberg 2010): constant p′ and FF′, one free constant *A* | numerically solved fixed-boundary equilibria with double-power p′(ψ), FF′(ψ) profiles (second-order Shortley–Weller solver, 129² grid) |
| Geometry | eight named device shapes: five pretraining sources (NSTX, ITER, D3D0, D3D1, ITER-Reactor), three held-out targets (SPH, KSTAR, HYB) | continuously sampled Miller boundaries, ε ∈ [0.25, 0.50], κ ∈ [1.0, 2.0], δ ∈ [0, 0.55]; six single-factor target families; the eight device shapes as out-of-box anchors |
| Inputs | (A, ε, κ, δ) and the grid | (ε, κ, δ), profile exponents (α_p, β_p, α_f, β_f), pressure fraction f_p, and the grid |
| Output | poloidal flux ψ(R, Z) on a 32×32 grid | ψ(R, Z) on the 33×33 training grid; coordinate-based models evaluate on any grid |
| Architectures | FNO, WNO, MIONet, NOMAD, Sp²GNO; pointwise MLP baseline | FNO, WNO (discrete-wavelet form), MIONet, NOMAD, POD-MLP (55-mode POD basis); linear ridge and kernel ridge regression on the same basis |
| Parameters | FNO 2.18 M, WNO 1.79 M, Sp²GNO 1.50 M, NOMAD 0.36 M, MIONet 0.25 M | FNO 2.18 M, WNO 1.86 M, POD-MLP 0.82 M, NOMAD 0.27 M, MIONet 0.25 M |
| Pretraining data | 1,000 training + 200 test equilibria per device, A ~ U[−0.2, 1.0] | 20,000 in-distribution equilibria (further arms of 1,000, 50,000 and 100,000) |
| Seeds | single training seed (disclosed in the paper) | 0, 1 and 42 for every run |
| Checkpoints | `checkpoints_solovev_study.tar.gz` (release asset) | `checkpoints_gs_v2_pretrained.tar.gz` (release asset; every pretraining arm of the paper) |

## Intended use

- Fast, amortized forward evaluation of fixed-boundary Grad–Shafranov equilibria for shapes and
  profiles inside, or near, the training ranges, after adaptation to the target family with a
  small number of solver-generated equilibria (the paper reports how many are needed for 1%, 2%
  and 5% relative L2 error per target family, architecture and adaptation strategy).
- Benchmarking transfer strategies and pretraining-set designs for operator surrogates.

**Out of scope:** free-boundary equilibria, coils and diagnostics, equilibrium reconstruction from
measurements, X-point or squareness in the boundary, H-mode pedestals or edge bootstrap peaks,
three-dimensional configurations, uncertainty quantification. Predictions outside the training
ranges without adaptation are not validated (the paper quantifies the degradation on the
extrapolation families and on device G-EQDSK equilibria).

## Training and evaluation protocol (nonlinear study)

- Pretraining: Adam, learning rate 1e-3, weight decay 1e-5, step decay 0.5 every 10 epochs,
  batch 32, 150 epochs, per-sample relative L2 loss. The last epoch is used; no checkpoint is
  selected on test data.
- Adaptation strategies: training from scratch, new head, recycled head, partial (head and last
  body block), full fine-tuning; 100 epochs, batch min(32, N), one learning rate per model and
  strategy chosen beforehand on 250 validation equilibria per family that lie outside every stored
  subset (`--tune`), then frozen.
- Target budgets N = 0, 10, 30, 100, 300, 1,000 (2,500 from scratch), five fixed nested draws per
  family, three seeds. Thresholds of 1%, 2% and 5% were fixed before any result was analysed.
- Test sets (500 per target family, 2,000 in-distribution) never enter training, POD bases or
  model selection; the interpolation family is a contiguous box excluded from pretraining.

## Metrics

- Relative L2 error of ψ against the solver on the same grid (primary).
- Physics diagnostics: Grad–Shafranov residual of the prediction, boundary error, B_R and B_Z
  errors, magnetic-axis position, Shafranov shift, safety factor on closed flux surfaces
  (`nonlinear/Solovev/physics_metrics.py`). The Solov'ev study's original ∇·B metric was withdrawn:
  it is near zero by construction whenever B is derived from ψ under axisymmetry.
- Discretization transfer: error of a 33²-trained model evaluated without retraining on 13 grids
  up to 513², including non-nested, shifted and stretched grids and scattered points.
- Cost: inference throughput on one GPU against the solver on 72 CPU cores, per grid and batch size.

## Results in brief (from the paper; every number traces to a result file in the release)

- Pretraining on 20,000 diverse shapes lowers the target data needed for 1% error from 220–590
  equilibria per family (training from scratch) to 0–71 for FNO and WNO; zero-shot errors of
  1.2–2.0% over the six unseen families for the three best models.
- At equal size, single-geometry pretraining is 3–15 times worse zero-shot; per-device output heads
  give no benefit: the transferable knowledge lies in the shared operator body, and freezing the
  body caps the accuracy near 1%.
- Grid transfer is a property of the architecture: only the coordinate-based (MIONet, NOMAD) and
  reduced-basis (POD-MLP) models keep their error on other grids without retraining.
- On ITER, DIII-D and KSTAR G-EQDSK equilibria, every model pretrained on 20,000 or more diverse
  shapes reproduces the numerical solver's solution with the same inputs to within a fraction of
  the error of the fixed-boundary representation itself; Grad–Shafranov residuals stay 13–75 times
  the solver's zero-shot and 6–48 times after full fine-tuning.
- Batched inference on one GH200 GPU gives 1–6 times the solver's throughput in batches of 32 and
  4–37 times in batches of 256 for the neural operators, 21 and 160 times for POD-MLP.
- Rankings of architectures and strategies depend on the target family, the data budget and the
  strategy; the reduced-basis regressor is a strong baseline throughout. No universal ranking is
  claimed.

## Limitations and biases

- Both families are forward, fixed-boundary and up–down symmetric; Miller boundaries have no
  X-point or squareness; plasma current and major radius are fixed in the nonlinear family.
- The profile distribution is generated, not measured: double-power profiles cannot represent
  pedestals. Derived quantities (β_p, internal inductance, q_0, pressure peaking) are compared with
  documented operating ranges and flagged, not filtered, so some equilibria lie outside them.
- The device-shape targets (KSTAR, NSTX, spheromak) are synthetic Miller boundaries with nominal
  parameters; the G-EQDSK validation covers three equilibria of three devices.
- Small pretraining sets can transfer negatively (WNO pretrained on 1,000 samples ends worse than
  training from scratch at N = 1,000).
- No formal interpretability analysis; where the transferable knowledge resides is inferred from
  controlled ablations (per-device heads, frozen body, pretraining size and composition).
- The Solov'ev study used a single training seed.

## How to use

`README.md` (top level) for installation and the demo; `nonlinear/docs/TRAINING_gs_v2.md` for the
training driver and how a released `pretrain.pt` is reused for adaptation (`--pretrain_only`, then
the adaptation run picks up `checkpoints/gs_v2/<run>/pretrain.pt`); `docs/REPRODUCIBILITY.md` for
the run plan behind every table.
