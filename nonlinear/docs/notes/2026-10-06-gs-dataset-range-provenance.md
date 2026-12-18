# GS dataset: range provenance for profiles, derived diagnostics and shapes (2026-10-06)

Purpose: back the appeal commitment that "profile ranges will be informed by documented
experimental reconstructions and reference scenarios, with their provenance and limitations
stated."

Evidence tags used in every row:
- **[V]** value read in a source I opened this session (PDF/page text) or a DOI whose
  title/volume/year I checked against Crossref.
- **[S]** value seen only in a web-search snippet; source page not read in full. Re-check before citing.
- **[D]** derived by me from other numbers (arithmetic shown).
- **[M]** domain knowledge from memory, no source checked. Do NOT cite in the manuscript until verified.

Honest summary: the shape ranges and the ITER li / q95 values are reasonably sourced. The beta_p,
q0 and pressure-peaking ranges are thinly sourced; no single canonical table of these exists, and I
did not find one. Several rows therefore rest on [M] and are marked for follow-up.

## 0. Verified reference list (DOI checked against Crossref unless noted)

| Key | Reference | DOI | Status |
|---|---|---|---|
| CF2010 | A.J. Cerfon, J.P. Freidberg, "One size fits all" analytic solutions to the Grad-Shafranov equation, Phys. Plasmas 17, 032502 (2010) | 10.1063/1.3328818 | title/journal/vol/year [V]; issue number 032502 from memory |
| SW1938 | G.H. Shortley, R. Weller, The numerical solution of Laplace's equation, J. Appl. Phys. 9, 334-348 (1938) | 10.1063/1.1710426 | [V] (resolves to the AIP page of that title) |
| BH1962 | J.H. Bramble, B.E. Hubbard, On the formulation of finite difference analogues of the Dirichlet problem for Poisson's equation, Numer. Math. 4, 313-327 (1962) | 10.1007/bf01386325 | [V] title/vol/pages; the O(h^2) max-norm claim is from memory [M] |
| SWrev | "A review of the supra-convergences of Shortley-Weller method for Poisson equation", J. KSIAM 18, 51-60 (2014) | 10.12941/jksiam.2014.18.051 | [V] exists; author list not retrieved, contents not read |
| GF2002 | F. Gibou, R. Fedkiw et al., "A second-order-accurate symmetric discretization of the Poisson equation on irregular domains", J. Comput. Phys. 176, 205-227 (2002) | 10.1006/jcph.2001.6977 | [V] bibliographic match only; author list not checked |
| Miller98 | R.L. Miller, M.S. Chu, J.M. Greene, Y.R. Lin-Liu, R.E. Waltz, Noncircular, finite aspect ratio, local equilibrium model, Phys. Plasmas 5, 973 (1998) | 10.1063/1.872666 | [V] (page number from memory) |
| Jeon15 | Y.M. Jeon, Development of a free-boundary tokamak equilibrium solver for advanced study of tokamak equilibria, J. Korean Phys. Soc. 67, 843-853 (2015); arXiv:1503.03135 | 10.3938/jkps.67.843 | [V]. I could not read the full text; profile formula taken from FreeGS source instead |
| FreeGS | `freegs/jtor.py`, classes `ConstrainBetapIp`, `ConstrainPaxisIp` (github.com/freegs-plasma/freegs) | n/a (code) | [V] read this session; docstring says "This is the constraint used in YoungMu Jeon arXiv:1503.03135" |
| EFIT85 | L.L. Lao, H. St. John, R.D. Stambaugh, A.G. Kellman, W. Pfeiffer, Reconstruction of current profile parameters and plasma shapes in tokamaks, Nucl. Fusion 25, 1611 (1985) | 10.1088/0029-5515/25/11/007 | [V] title/vol/year; author list from memory |
| CHEASE | H. Luetjens, A. Bondeson, O. Sauter, The CHEASE code for toroidal MHD equilibria, Comput. Phys. Commun. 97, 219-260 (1996) | 10.1016/0010-4655(96)00046-X | [V] title/vol/pages; author list from memory |
| IPB99 | ITER Physics Basis Editors, Chapter 1: Overview and summary, Nucl. Fusion 39, 2137-2174 (1999) | 10.1088/0029-5515/39/12/301 | [V] |
| IPB07 | M. Shimada et al., Chapter 1: Overview and summary (Progress in the ITER Physics Basis), Nucl. Fusion 47, S1 (2007) | 10.1088/0029-5515/47/6/S01 | [V] |
| Hawryluk09 | R.J. Hawryluk et al., Principal physics developments evaluated in the ITER design review, Nucl. Fusion 49, 065012 (2009) | 10.1088/0029-5515/49/6/065012 | [V] full text read (li, q95 passages) |
| Ono15 | M. Ono, R. Kaita, Recent progress on spherical torus research, Phys. Plasmas 22, 040501 (2015) | 10.1063/1.4915073 | [V] DOI; I read the PPPL preprint of the review (PPPL-5030 manuscript), not the journal version |
| Austin19 | M.E. Austin et al., Achievement of reactor-relevant performance in negative triangularity shape in the DIII-D tokamak, Phys. Rev. Lett. 122, 115001 (2019) | 10.1103/PhysRevLett.122.115001 | [V] |
| Camenen07 | Y. Camenen et al., Impact of plasma triangularity and collisionality on electron heat transport in TCV L-mode plasmas, Nucl. Fusion 47, 510-516 (2007) | 10.1088/0029-5515/47/7/002 | [V] title/vol/pages/year |
| Medvedev15 | S. Yu. Medvedev et al., The negative triangularity tokamak: stability limits and prospects as a fusion energy system, Nucl. Fusion 55, 063013 (2015) | 10.1088/0029-5515/55/6/063013 | [V] title/vol/year; first author from memory |
| Marinoni21 | A. Marinoni, O. Sauter, S. Coda, A brief history of negative triangularity tokamak plasmas, Rev. Mod. Plasma Phys. 5, 6 (2021) | 10.1007/s41614-021-00054-0 | [V] (an earlier DOI I guessed, ...-00037-y, was wrong: 404) |
| Luce10 | T.C. Luce et al. (DIII-D ITER-scenario demonstration; exact author list unverified), Nucl. Fusion 50, 095010 (2010)? | 10.1088/0029-5515/50/9/095010 | **UNVERIFIED match**: Crossref returned a tearing-stability paper on ITER demonstration discharges, not the Luce paper I wanted. Do not cite as Luce. |
| Sips/Joffrin | "Advanced scenarios for ITER operation", arXiv:physics/0410263 | n/a | [S] title only seen in search; authors/contents unchecked. Hybrid-scenario background |

Not found / not verified: a CHEASE or EFIT document giving typical (alpha, beta) exponents (see sec. 2);
JET, ASDEX-U and KSTAR primary papers for beta_p/li/q0 (only search snippets, see sec. 1);
Gates et al., Nucl. Fusion 47, 1376 (2007) (cited inside Ono15 for a kappa~2.8, beta_p~1.8 NSTX
reconstruction); I could not resolve its DOI (my Crossref query returned a different paper).

## 1. Derived diagnostics: documented operating ranges

Definitions (all [M], standard but not source-checked here; pin down in the code docstring):
- beta_p = 2 mu0 <p>_V / Bpa^2, Bpa = mu0 Ip / L_boundary (volume-average pressure; EFIT-style).
- li(1) = <Bp^2>_V / Bpa^2. li(3) = 2 int Bp^2 dV / (mu0^2 Ip^2 R0). ITER material uses **li(3)**
  (Hawryluk09 states li(3) explicitly [V]). li(1) and li(3) differ by a shape-dependent factor; do
  not compare numbers across the two without converting.
- q95 = safety factor at psiN = 0.95; q0 on axis; peaking F_p = p(0)/<p>_V (the symbol NSTX uses in Ono15 [V]).

| Quantity | Range | Device / scenario | Evidence | Caveat |
|---|---|---|---|---|
| li(3) | 0.6 to 1.2 | ITER 15 MA, Q=10 reference scenario, ramp-up and flat-top | [V] Hawryluk09 ("0.6 <= li(3) <= 1.2 is likely to occur"); can rise higher in current decay | li(3) definition. Range is a *predicted/expected* operating range, not a measurement |
| li | < 0.8 (NSTX disruptivity not increased at high betaN); ~0.38 low-li kink-limit regime | NSTX | [V] Ono15 text | Ono15 does not state which li; NSTX analyses typically use EFIT-type li(1) [M] |
| li | up to ~1.5 (high-li steady-state scenario, betaN ~3, qmin ~1); li ~1.2 with betap > 3 for fully non-inductive discharge | KSTAR | [S] APS DPP 2021 PO09.3 abstract and IAEA FEC snippets | Definition unknown; the betap>3 case is a high-betap scenario, outside the range proposed below |
| q95 | ~3 (3.0 to 3.2, up to 3.8 in ELM-control experiments) | ITER baseline; DIII-D ITER-baseline demonstration | [V] Hawryluk09 (q95=3; DIII-D 3.2-3.8, resonant windows to 7.2); [S] betaN~1.8-2.05, q95~3 | DIII-D discharges are scaled-down ITER shape matches |
| q95 | ~4 | JET/ASDEX-U/DIII-D hybrid scenario | [S] search snippet | Hybrid has q0 ~ 1 and low shear |
| q95 | 6.6 to 10 (design points); NSTX/ST "q95 = 8-12" typical | ST (FNSF/Pilot designs; NSTX-U/MAST-U operations) | [V] Ono15 Table III for design points (q95 = 10, 7.3, 6.6, 7.3, 9.0); [S] 8-12 | Design points, not experimental. q* in Ono15 is a different (cylindrical-like) definition from q95 |
| beta_p | ~0.6 | ITER 15 MA baseline | [D] betaN=1.8 [S], Ip=15 MA, a=2.0 m, B=5.3 T -> betat=2.55%; Bpa ~ mu0 Ip/L with L ~ 17.5 m (kappa95~1.7 assumed [M]) -> beta_p = betat (B/Bpa)^2 ~ 0.62 | Derived, with assumed kappa95 and a. Needs a scenario-table source |
| beta_p | 1.4 peak (NSTX); ~1.8 for kappa~2.8 high-beta_p reconstruction | NSTX | [S] 1.4 (IAEA snippet); [V] Ono15 Fig. 41 caption (cites Gates 2007) | Peak values, not typical |
| beta_p | >3 | KSTAR high-beta_p scenario | [S] | Special-purpose scenario, outside recommended range |
| beta_p | ~1.7 | ARIES-ST design, 90% of ideal limit | [V] Ono15 text | Design study |
| q0 | raised 1 -> 1.45, nearly flat q0 and li during NSTX long-pulse high-betaN | NSTX | [V] Ono15 text | q0 ~ 1 sawtooth pinning in conventional tokamaks is [M]; reversed-shear q0 of 2 to 5 is [M] |
| F_p = p0/<p> | no numeric range found | NSTX disruptivity increases at "high Fp"; ST designs trend to lower Fp | [V] qualitative only (Ono15) | I did not find a documented table. Values of 2 to 4 for tokamak H-mode are [M] |

Follow-up needed before the manuscript quotes any beta_p, q0 or F_p range: open one scenario table
(e.g. ITER IPB99 chapter 1 / Hawryluk09 Table, or the DIII-D ITER-baseline papers) and one ST EFIT
reconstruction database paper (NSTX, MAST) and tabulate directly.

## 2. Profile parametrization (alpha, beta)

| Item | Finding | Evidence |
|---|---|---|
| FreeGS `ConstrainBetapIp`, `ConstrainPaxisIp` | jtorshape = (1 - psiN^alpha_m)^alpha_n; Jtor = L [ Beta0 R/Raxis + (1-Beta0) Raxis/R ] jtorshape. Defaults **alpha_m = 1.0, alpha_n = 2.0**. Constraint is on beta_p (or p_axis) and Ip. | [V] source read |
| Same shape for both terms | In FreeGS one jtorshape multiplies *both* the R p' and FF'/R pieces; the balance is the single scalar Beta0. Our independent (alpha, beta) per term goes beyond FreeGS. | [V] |
| Jeon15 | Origin of the beta_p/Ip constraint in FreeGS docstring. Full text not read; no exponent range extracted. | [V] FreeGS docstring |
| CHEASE / EFIT | CHEASE takes tabulated or analytic p' and FF'/ T T' inputs; EFIT uses polynomial (or spline) basis functions for p' and FF'. I did **not** find a documented "typical (alpha, beta) range" in either. | not verified; [M] |

Consequence: no documented range of (alpha, beta) exists for me to cite. Say so in the manuscript:
the exponent range is a stated design choice, and the experimentally informed constraint is imposed
through the beta_p / li / q95 / q0 / F_p acceptance filters, which map back to reconstructions.

## 3. Shape ranges

| Quantity | Range | Device | Evidence | Caveat |
|---|---|---|---|---|
| A = R0/a | ~1.5 (ST definition, A >= 2.5 normal tokamak) | ST vs conventional | [V] Ono15 abstract | |
| A | 1.6 to 1.8 | NSTX-U | [S] | MAST-U and ST40 aspect ratios: not verified, [M] ~1.3-1.5 and ~1.8 (do not cite) |
| A | 1.55 to 1.8 | ST FNSF/Pilot/ARIES-ST designs | [V] Ono15 Table III | designs |
| A | ~3.1 (ITER, R=6.2 m, a=2.0 m), ~2.5-3.5 for DIII-D/JET/ASDEX-U/KSTAR | conventional | [M] | verify from device tables |
| kappa | 1.7 to 3.0 (NSTX, MAST); achieved ~3 in NSTX; ~2.8 high-beta_p reconstruction | ST | [V] Ono15 | vertical stability limits kappa at ~3 in NSTX/NSTX-U |
| kappa | 2.4 to 2.8 for high-performance NSTX-U/MAST-U | ST | [S] | |
| kappa | ~1.7 to 1.9 (ITER), ~1.6 to 1.9 conventional H-mode | conventional | [M] | 95% vs separatrix elongation differ |
| delta | 0.3 to 0.8 (NSTX, MAST); delta~0.8 demonstrated in NSTX, may be limited by inboard PF coils | ST | [V] Ono15 | |
| delta | ~0.4 to 0.5 conventional H-mode, ITER ~0.33 at 95% [M] | conventional | [M] | |
| delta < 0 | to -0.61 (TCV L-mode scans from -0.61 to +0.64) | TCV | [S]; Camenen07 [V] reference for the TCV triangularity scan | the -0.61 figure from a snippet, not read |
| delta < 0 | delta_avg ~ -0.5, kappa ~1.4 to 1.5 in DIII-D NT experiments | DIII-D | [S]; Austin19 [V] for the NT campaign | DIII-D NT shape is not a perfect Miller shape |
| NT reviews | Marinoni21 (review), Medvedev15 (stability limits) | | [V] DOIs | |

Miller validity limits:
- Miller98 [V] defines the parametrization for local flux surfaces; for a *boundary* shape, the
  form R = R0(1 + eps cos(tau + arcsin(delta) sin tau)) is only a convenient family.
- Convexity breaks down at large delta: a search snippet [S, source not pinned] says the shape
  turns bean-like around delta ~ sin(1) = 0.84 and suggests delta <= 0.7 in practice. I did not
  verify that source; **check numerically** (curvature sign and R>0 on the boundary) rather than
  rely on a closed-form threshold.
- Limits also depend on eps and kappa jointly: at eps near 0.7 (A ~ 1.4), kappa=3 and delta=0.7
  the boundary may nearly touch R=0 (inboard R = R0(1-eps) ~ 0.3 R0) and the grid and Shortley-Weller
  cut-cell treatment degrade. Need a hard filter R_min > 0 and a minimum edge-resolution check.
- Real devices have squareness and up-down asymmetry; the Miller family has neither (the
  Turnbull-Miller and MXH extensions add them [S]). Our dataset is up-down symmetric, single-null
  and X-point-free because the boundary is a fixed smooth curve.

## 4. Solver references

- Cerfon-Freidberg analytic Solov'ev solutions: CF2010, DOI 10.1063/1.3328818 [V]. Their solutions
  use the three-parameter (eps, kappa, delta) boundary with the same arcsin(delta) construction, so
  our Solov'ev verification case (Operating rule 6) shares the shape family.
- Shortley-Weller (1938): SW1938, DOI 10.1063/1.1710426 [V]. Second-order convergence: the scheme
  has an O(h) local truncation error at cut cells yet gives O(h^2) global error for the Dirichlet
  problem; the max-norm O(h^2) proof is attributed to Bramble-Hubbard (BH1962 [V] for existence;
  statement itself [M]). The 2014 J. KSIAM review ("supra-convergences", DOI above) is the
  survey to look at; I did not read it. Verify rates empirically on the Solov'ev case (grid
  refinement) rather than relying on citations.

## 5. Recommended sampling / acceptance ranges

Interpolation region = training distribution; extrapolation = held-out regions. All are proposals,
justified by the tags above; items resting on [M] need verification before they go into a paper.

| Quantity | Interpolation (train) | Extrapolation (held-out) | Justification |
|---|---|---|---|
| epsilon = 1/A | 0.25 to 0.50 (A = 2 to 4) | 0.50 to 0.72 (A ~ 1.4 to 2; ST) | Conventional A~2.5-4 [M]; ST A~1.5-1.8 [V] Ono15, Table III; cap 0.72 so R_min stays >0.28 R0 |
| kappa | 1.0 to 2.0 | 2.0 to 3.0 | ITER-class ~1.7-1.9 [M]; NSTX reached ~3.0 [V] Ono15 |
| delta | 0.0 to 0.55 | -0.6 to 0.0 and 0.55 to 0.70 | TCV -0.61 [S], DIII-D NT -0.5 [S]; NSTX 0.8 [V] but Miller convexity suggests capping at 0.70 [S], to be checked numerically |
| beta_p | 0.2 to 1.5 | 1.5 to 2.0 accepted as a tail | ITER ~0.6 [D]; NSTX 1.4-1.8 [S/V]; exclude >2 (KSTAR high-beta_p >3 [S] is a different regime) |
| li(3) | 0.6 to 1.2 | 0.4 to 0.6 and 1.2 to 1.5 | ITER range 0.6-1.2 [V]; low-li NSTX 0.38 [V]; KSTAR high-li ~1.5 [S]. Say li(3); also store li(1) |
| q95 | 2.8 to 6 | 6 to 12 (ST) and 2.5 to 2.8 | ITER/DIII-D ~3-3.8 [V]; hybrids ~4 [S]; ST 6.6-12 [V/S]. Reject q95 < 2.5 (kink limit, [M]) |
| q0 | 0.8 to 1.5 | 1.5 to 2.5 | NSTX 1.0-1.45 [V]; q0 < 0.8 and q0 > 2.5 rejected as unphysical for our no-sawtooth, no-reversed-shear scope [M] |
| p0/<p> | 1.5 to 4 | none held out | **No verified source.** Qualitative only ([V] NSTX: high Fp is bad); proposed range is judgment [M] |
| alpha, beta (each of p', FF') | alpha in [1, 4], beta in [0.5, 3] | none held out | No documented range exists (sec. 2); FreeGS default (1, 2) is the anchor [V]. Filters above do the experimental constraining |
| f_p | sample so that beta_p, li fall in the windows above | | Filters decide acceptance, not f_p itself |

Practical note: Ip is prescribed, and q95/q0 depend also on B0 (F at the edge, i.e. the vacuum
toroidal-field constant). Normalize F_vac per device class or sample it, otherwise q95 filters are
satisfied by an unreported choice. Record the choice.

## 6. Limitations

The strongest evidence is for the shape ranges (NSTX/MAST, ST design tables, NT campaigns), the ITER
li(3) window, and the FreeGS profile form. Beta_p, q0 and pressure-peaking windows are mostly
inferred: a few are derived by arithmetic from scenario numbers, several come from search snippets
I did not read in full, and the pressure-peaking window and the conventional-tokamak aspect ratios
come from memory. Experimental values reported in the literature are peak or best-case achievements
(KSTAR high beta_p, NSTX peak beta_p, DIII-D NT) or design/prediction values (ITER, FNSF), not
typical operating distributions, and li definitions differ between sources, so ranges are not
directly comparable without converting definitions. Fixed-boundary equilibria also omit X-points,
squareness, up-down asymmetry, edge currents, pedestal structure and rotation, so a fixed-boundary
dataset with double-power profiles covers the "shape of the bulk" and not real reconstructed
profile detail; the exponent ranges are a design choice and should be described as such. None of the
numbers here are a measured distribution from an EFIT database; if reviewers require "informed
by documented experimental reconstructions", the strongest step is to pull beta_p, li, q95, q0
histograms from one public reconstruction set (e.g. a published NSTX or DIII-D EFIT dataset) and
overlay the accepted region.

How ours differs (for related-work): FreeGS/Jeon use one shared (alpha_m, alpha_n) shape and a
beta_p/Ip constraint for single-case design; ours uses independent exponents per source term, a
fixed boundary, acceptance filters, and held-out shape regions for operator-transfer learning.
