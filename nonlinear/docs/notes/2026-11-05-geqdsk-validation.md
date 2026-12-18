# G-EQDSK validation, 2026-11-05: ITER reference equilibrium (first file from Y. Ghai)

**Status.** One file so far: `data/GEQDSK/g131041.2403` (IMAS `IMASequilibrium2eqdsk` export, 256 x 257, 89
boundary points; sha256 `689ecd7a3b32f6af…`), sent 2026-10-27 with `data/GEQDSK/yashika_data_explain.txt`. It is
an ITER *scenario* equilibrium (ITER has not operated), not an experimental reconstruction; DIII-D and KSTAR
reconstructions are pending approval of those collaborators. Yashika asked for (i) a GEQDSK reader and (ii) an
evaluation of the Solov'ev-type (our fixed-boundary) equilibrium against it. Both done; every pretrained operator
was evaluated zero-shot as well. Ledger: `2026-11-05_geqdsk-validation-ITER-zero-shot` (job
`local-validate_geqdsk_ITER`, completed). No training; preflight not applicable.

**Code.** `Solovev/geqdsk.py` (reader; code-unit conversion; sign/consistency check against the file's own psi;
extremal and least-squares Miller fits; double-power profile fit; f_p from the file; `solve_tabulated`, a Picard
solve with the file's tabulated A_p(x), A_F(x) on the Miller boundary, regression-checked against
`gs_solver_v2.solve` to 3e-12). `scripts/validate_geqdsk.py` (the protocol below; writes
`results/raw/gs_v2_geqdsk/<tag>.json` and `results/figures_data/geqdsk_<tag>.npz`; refuses to overwrite).
`scripts/make_geqdsk_table.py` -> `results/tables/geqdsk/` (CSV long/summary/solver, `.md`, LaTeX body).
`scripts/make_geqdsk_figure.py` -> `manuscript/Figures/fig_geqdsk.pdf`. Config:
`configs/exp/geqdsk_validation_ITER.json`.

**Conventions (verified, not assumed).** Code units R0 = Miller-fit centre (6.231 m), Z shifted by Z0 (0.514 m),
psihat = (psi - psi_bry)/(mu0 R0 |Ip|) (psi_scale 78.3 Wb/rad; psihat_axis = -0.1156, inside the dataset's range
for eps ~ 0.32), A_p = -R0^3 p'/|Ip|, A_F = -R0 FF'/(mu0 |Ip|), x = psi_N. Delta* of the file's own psi matches
+(R^2 A_p + A_F) to 1.16 % (x < 0.9; the other sign: 200 %); integrated source current 0.9994 Ip.

**What the file is, in dataset terms.**
- Shape: lower single-null, up-down asymmetric. Least-squares symmetric Miller: eps 0.317, kappa 1.789, delta 0.399
  (extremal: 0.323 / 1.796 / delta_up 0.437, delta_low 0.511). Inside the ID box; nearest anchor ITER (0.32, 1.7,
  0.33). Fit mismatch: mean distance 0.034 a, Hausdorff 0.128 a, 4.3 % of the area not shared.
- Profiles: pedestal (|p'| edge / axis = 4.1), FF' changes sign, f_p = 1.47 (ID: <= 1; fp_shift: <= 1.3).
  Double-power fits: A_p (1.00, 0.64) rel RMS 28 %, A_F (4.00, 0.50) rel RMS 79 %, all exponents at bounds.
  q0 = 2.70, q95 = 4.95, Ip = 10 MA, B0 = -5.3 T, p_axis = 1.16 MPa.

**Protocol.** Solver references on the fitted Miller boundary at 129^2: `tabulated` (file profiles, fixed
amplitudes), `fit` (double-power fit, constrained f_p = 1.47), `best_id` (Nelder-Mead over the 5 profile scalars
in the ID box minimizing masked rel-L2 of the 65^2 solve vs the file; oracle projection; result at a box corner:
alpha_p = alpha_f = 1, beta_p = 0.96, beta_f = 3, f_p = 1). Operators: every arm (20k P1; 1k ITER; 1k random;
50k; 100k) x arch x seed, zero-shot on the 33^2 subsample with the `fit` and `best_id` scalars; errors masked
(inside the Miller boundary) against the file and against the solver with the same inputs. Full-grid errors are
meaningless (the file's psi is nonzero outside the fitted boundary).

**Results (rel-L2 inside the Miller boundary, %).**

| reference | 129^2 |
|---|---|
| symmetric Miller + file profiles (boundary floor) | 4.07 (extremal-point Miller: 11.74) |
| + double-power fit, f_p = 1.47 | 6.19 |
| + ID-box projection | 7.73 |

Operators, ID-box inputs, vs file / vs solver with the same inputs (mean of 3 seeds):

| arm | WNO | FNO | POD-MLP | NOMAD | MIONet |
|---|---|---|---|---|---|
| 100k | 7.46 / 0.70 | 7.58 / 0.46 | 7.54 / 0.55 | 7.43 / 1.61 | 7.21 / 1.66 |
| 50k | 7.51 / 0.71 | 7.55 / 0.50 | 7.53 / 0.55 | 7.30 / 1.38 | 7.27 / 1.89 |
| 20k | 7.36 / 1.08 | 7.49 / 0.65 | 7.41 / 0.85 | 7.31 / 2.45 | 7.21 / 2.29 |
| 1k random | 6.56 / 3.47 | 7.02 / 2.36 | 7.13 / 2.35 | 8.13 / 4.63 | 8.92 / 5.69 |
| 1k ITER | 15.4 / 12.0 | 9.78 / 4.22 | 9.26 / 4.37 | 14.2 / 10.4 | 20.1 / 18.2 |

Profile-fit inputs (f_p = 1.47, extrapolation), 20k: 5.5-6.3 vs file / 2.0-4.1 vs solver. Physics vs file (20k,
ID-box inputs): axis 0.04-0.05 a (solver 0.049 a), B_R 15-17 % (solver 16.5 %): set by the boundary
representation. Full tables: `results/tables/geqdsk/ITER_g131041.2403.md`.

**Reading.** (1) The total error of any symmetric fixed-boundary, double-power surrogate on this equilibrium is
bounded below by the representation (4 % boundary, 6-8 % with the profile family), and the operators sit at that
bound (7.2-7.6 % vs 7.7 % for the solver). (2) The operator error (0.5-2.5 % for >= 20k shapes) is 5-10x the ID
test error because the projected inputs lie at the box edge, and it is still a fraction of the representation
error. (3) Pretraining diversity transfers to a device shape: the ITER-only arm, the anchor nearest to this shape,
is the worst (4-18 % operator error, 9-20 % vs file, above the floor). (4) f_p = 1.47 extrapolation costs 2-4 %.

**Manuscript.** `sec:geqdsk` (results, before the cost section) with `tab:geqdsk` and `fig:geqdsk`;
`sec:geqdsk_methods` (Methods); Limitations paragraph updated; one sentence in Conclusion (iv). Wording must stay
"ITER reference scenario (IMAS export)", not "experimental data".

**Next, when DIII-D / KSTAR files arrive.** Run `scripts/validate_geqdsk.py <file> --tag <DEVICE_shot.time>`,
then the table/figure scripts with `--tag`. Ask Yashika for: several time slices or shots per device (a few-shot
adaptation test needs >= 10 equilibria of one device); limited (no X-point) or up-down symmetric cases if
available, which would isolate the profile-family error from the boundary error; the COCOS / psi units of each
file (the consistency check catches the sign, not a 2*pi factor, which would show up as ip_hat far from 1).

---

## Addendum 2026-11-23: second file, DIII-D discharge 178631 (EFIT reconstruction)

**File.** `data/GEQDSK/DIIID_ITER_g178631.01570` (header `EFITD 05/19/2021 #178631 1570ms`, 65 x 65, 79 boundary
points, 117 limiter points; sha256 `6a04d8dcea05bad2…`), received 2026-11-23. Tag `DIIID_g178631.01570`; config
`configs/exp/geqdsk_validation_DIIID.json`; ledger `2026-11-23_geqdsk-validation-DIIID-zero-shot` (completed, 34 s on
the local RTX 3060). Same script, checkpoints and protocol as the ITER run; the ITER JSON was not touched and its
tables regenerate bit-identically. Despite the file name, the fitted boundary is not ITER-like: R0 1.650 m, a 0.631 m,
eps 0.383, kappa 1.17, delta 0.08, nearly up-down symmetric, no X-point, 4.9 cm from the limiter at its closest point
(so not literally limited). Ip 0.89 MA, B0 -1.99 T, q0 1.20, q95 3.73, p_axis 79 kPa. GS consistency 0.40 % (other
sign 200 %), current check 0.9989.

**In dataset terms.** Shape inside the ID box; Miller fit mismatch mean 0.014 a, Hausdorff 0.080 a, 0.7 % of area.
Profiles: A_p centrally peaked (edge/axis ~ 0), f_p = 0.62 (in range), but FF' changes sign at x = 0.06 (and again
near the edge), which the double-power family cannot represent: least-squares fits A_p (1.00, 3.00) rel RMS 22 %,
A_F (4.00, 3.00) rel RMS 70 %, all at bounds. ID-box projection: alpha_p 1.60, alpha_f 1.02, beta_p 3.0 (bound),
beta_f 0.89, f_p 0.51.

**Results (rel-L2 inside the Miller boundary, %).** Boundary floor 0.83 (extremal-point Miller 2.31); double-power
fit 14.13 (axis flux +24.5 %; a representation/input failure, not an extrapolation: every fit input is in range);
ID-box projection 0.89 (axis 0.008 a, axis flux +0.8 %). Operators, >= 20k arms: profile-fit inputs 13.7-14.1 vs
file / 0.24-1.21 vs solver; control inputs 0.86-0.95 vs file (MIONet 0.95-1.29) / 0.08-0.41 vs solver (MIONet
0.37-0.88), 0.9-1.6x the ID test error. 1k random: 0.74-3.15 vs solver (control). 1k ITER-only: 17-49 % vs file on
both input sets (fails on the near-circular shape). 20k -> 100k on control inputs: WNO 0.26 -> 0.13, FNO 0.12 -> 0.11,
POD-MLP 0.13 -> 0.10, NOMAD 0.41 -> 0.30, MIONet 0.37 -> 0.76 (not monotone). Physics (control, 20k): axis
0.006-0.011 a (solver 0.007), B_R 9.4-9.7 % (solver 9.4). Max |error|/psi_axis: control <= 2.6 %, fit ~ 24 %.
Tables: `results/tables/geqdsk/DIIID_g178631.01570.md`; main-text body `tab_geqdsk_main.tex` (both devices).

**Reading.** The two files are the two outcomes: ITER is outside the family and the representation error (4-8 %)
bounds everything; DIII-D is inside it and the zero-shot operators give the file to 1 % with in-range inputs. The
14 % of the fit arm shows that a wrong profile parameterization is passed through exactly (the operators reproduce
the solver run with those inputs to 0.2-1.2 %), so the practical question for a reconstructed profile pair is how its
scalars are chosen, not the operator. A psi-space fit (the ID-box projection) is an oracle here; a non-oracle input
choice (e.g. fitting the family to p', FF' weighted by their contribution to the source, or matching q0/beta_p)
would be the honest next step if a third file arrives.

**Manuscript.** Table 1 now has four blocks (ITER fit/control, DIII-D fit/control) + KSTAR pending;
`make_geqdsk_table.py` takes `--tags TAG=LABEL ...` and writes `tab_geqdsk_main.tex`. New SI items: Supplementary
Table 35 (`tab:geqdsk_full_diiid`), Supplementary Fig. 6 (`fig:geqdsk_diiid`, `manuscript/Figures/fig_geqdsk_DIIID.pdf`,
`make_geqdsk_figure.py --title`). Text: results paragraph "A representable equilibrium: DIII-D", ordering paragraph,
intro paragraph of the G-EQDSK subsection, Methods 3.8, abstract/highlight/conclusion sentences, SI Section 11.
Main 27 pp. / SI 25 pp. Response letter: PENDING markers now refer to KSTAR only; DIII-D sentences added to R1 1.2,
R2 2.1, Part I and the opening box.

## Addendum 2026-12-01: KSTAR validation dropped

The collaborator who was sourcing the KSTAR reconstruction reported (2026-12-01) that the KSTAR point of contact has been
unresponsive, that the equilibrium they used is unpublished and cannot be shared without a KSTAR data-sharing
agreement, and suggested going ahead with ITER (reactor-relevant) and DIII-D (operating experimental device). Adopted.

Changes: `scripts/make_geqdsk_table.py` defaults `--pending` to none and `tab_geqdsk_main.tex` has no pending row;
main-text intro paragraph, Table 1 caption and body no longer mention KSTAR; the response letter's PENDING box and
all six PENDING markers are gone, replaced by one sentence (Part I row for R1/R2.1, responses 1.2 and 2.1) stating
that the KSTAR reconstruction named in the appeal letter is unpublished and could not be released within the revision
period. ITER raw JSON untouched (2026-11-05). Builds: main 27 pp, SI 25 pp, letter 20 pp; zero "pending"/"PENDING".

Addendum 2026-12-01 (letter): the response letter now reproduces every figure/table it cites directly after each
response (`scripts/render_manuscript_items.py` renders each compiled figure/table environment of main.tex and
supplementary.tex standalone with its number and caption; `scripts/make_response_letter.py` embeds them). Items are
reproduced once per reviewer; later responses point to where an item already appears. 48 pages.

## Addendum 2026-12-04: third file, KSTAR shot 29915 (EFIT reconstruction) — KSTAR validation reinstated

**File.** `data/GEQDSK/KSTAR_g029915.07404` (header `EFITD 07/09/2014 # 29915 7404ms`, 129 x 129, 88 boundary points;
sha256 `00dd2a0fa9998fa8…`), received 2026-12-04 after the owner obtained the KSTAR point of contact's approval (the
2026-12-01 "dropped" addendum above is superseded). Tag `KSTAR_g029915.07404`; config `configs/exp/geqdsk_validation_KSTAR.json`;
ledger `2026-12-04_geqdsk-validation-KSTAR-zero-shot` (completed, 30 s on the local RTX 3060). Same script, checkpoints
and protocol; ITER and DIII-D JSONs untouched. Ip 0.58 MA, B0 1.79 T, q0 1.25, q95 4.16, p_axis 76 kPa. GS consistency
0.007 % (other sign 200 %), current check 1.0000.

**In dataset terms.** Least-squares Miller eps 0.261, kappa 1.64, delta 0.48 (inside the ID box); extremal delta_up 0.85 /
delta_low 0.26: upper single-null, the most up-down asymmetric of the three files. Fit mismatch mean 0.054 a, Hausdorff
0.22 a, 7.5 % of area (worst of the three). Profiles: A_p centrally peaked, FF' changes sign, f_p = 1.35 (outside ID <= 1
and fp-shift <= 1.3). Double-power fits A_p (1.00, 2.21) rel RMS 20 %, A_F (1.00, 3.00) 48 %, at bounds. ID-box
projection: alpha_p 1.28, alpha_f 1.0, beta_p 0.95, beta_f 2.98, f_p 1.0 (bound).

**Results (rel-L2 inside the Miller boundary, %).** Boundary floor 6.57 (extremal-point Miller 15.0); ID-box projection
6.56 (axis flux -0.7 %, axis 0.056 a): the profile family adds nothing to the boundary error. Double-power fit 34.2 (axis
flux +52 %): a failed parameterization plus an f_p extrapolation. Operators, >= 20k arms: control inputs 0.32-0.73 vs
solver (FNO, WNO, POD-MLP), 0.98-1.74 (NOMAD), 1.47-1.58 (MIONet); 6.50-6.76 vs file (solver 6.56); every model improves
20k -> 100k. Fit inputs: 1.8-3.1 (FNO, WNO, POD-MLP) / 3.6-5.3 (NOMAD, MIONet) vs solver; 32.7-40.6 vs file (solver 34.2).
1k random: 2.1-6.9 vs solver (control). 1k ITER-only: 8-58 vs solver on both input sets. Physics (control, 20k): axis
0.050-0.057 a (solver 0.053), B_R 12.3-13.2 % (solver 12.2). Tables: `results/tables/geqdsk/KSTAR_g029915.07404.md`;
figure `manuscript/Figures/fig_geqdsk_KSTAR.pdf`.

**Reading.** KSTAR is the boundary-limited case: ITER's 7.7 % floor was partly profile family (4.1 -> 7.7), DIII-D's 0.9 %
was representable, KSTAR's 6.6 % is entirely the symmetric fit of a strongly asymmetric diverted shape and the operators
add <= 0.2 points to it. The three files give floors 0.9 / 6.6 / 7.7 (ID-box inputs) and the operator error on in-range
inputs is a fraction of the floor in every case.

**Manuscript.** Table 1 now six blocks (ITER, DIII-D, KSTAR x fit/control); new paragraph "A boundary-limited
equilibrium: KSTAR"; intro paragraph, ordering paragraph, Fig. 8 caption, abstract, highlight, Conclusion, Methods 3.8;
SI section renamed "Validation Against G-EQDSK Equilibria" with Supplementary Table 36 (`tab:geqdsk_full_kstar`) and
Supplementary Fig. 7 (`fig:geqdsk_kstar`). Main 28 pp / SI 27 pp. Response letter: the three KSTAR-unavailable
sentences replaced by the KSTAR results (Part I row, 1.2, 2.1); ST36 and SF7 attached under 1.2 and 2.1.

Addendum 2026-12-04 (letter, redundancy): per the owner, each display item is now reproduced once in the whole letter
(first response that cites it) and later responses carry an automatic italic pointer "Reproduced earlier: ... under
Response x.y", the convention of Kazuma's TRON/MIMONet response letters (one embedded copy per figure, referred to by
name afterwards). `attach(specs, where, note=None, refer=())` in scripts/make_response_letter.py keeps a global SHOWN map;
`refer` lists items cited but not re-shown; `note` is for forward pointers only. 43 images, 41 pages (was 52).

## Addendum 2026-12-06: final check of manuscript, SI, response letter and appeal

Two read-only reviewer passes (manuscript+SI; letter+appeal vs manuscript) plus mechanical checks. Fixed:
placeholder bib entry `farcas2026fusion` replaced by Farcaș & Jenko, Nat. Phys. 22, 1711-1713 (2026), doi
10.1038/s41567-026-03485-z (owner to confirm it is the intended paper); data-availability sentence on the three
G-EQDSK files; duplicate bib entries (MIONet, Sp2GNO) unified; "every exponent at a bound" -> "three of the four" for
ITER and KSTAR (DIII-D has all four); KSTAR paragraph heading renamed (a "limited" plasma means limiter-bounded);
"all pretrained models ... indistinguishable" qualified to models pretrained on >= 20k shapes (abstract, highlight,
conclusion); abstract 40x -> 37x; Conclusion ITER-only zero-shot 34-59 -> 18-59 %; FNO and MIONet (not FNO only)
trained at 65^2 in SI Fig. 5 caption and letter; future-work and Limitations sentences updated for the three
reconstructions; SI Table 1 width; 33^2 clause in the Fig. 8 / SI Figs. 6-7 captions; KSTAR figure title made
consistent. Letter: three wrong Supplementary-table numbers (24, 25, 29), page counts, header line and a date,
"released to us after our appeal" clause removed, Fig. 5 / Fig. 4 / ST5 / ST6 reproduction order, MIONet
parentheticals, "a device equilibrium" -> three, Part III relabel, code-availability wording.
Open for the owner: confirm the Farcaș reference; appeal promised a parameter-to-field MLP / conditional coordinate
MLP (POD-MLP, ridge, KRR delivered instead), a boundary-fitted discretization (not done) and nonlinear-study
training/adaptation cost (only inference cost reported) -- the letter does not acknowledge these substitutions;
cover letter and tracked-changes manuscript for the resubmission package do not exist yet; Figs. 3-4 panels still
carry SPHER / D3D-ITER labels (captions map them).

## Addendum 2026-12-11: Fig. 3 redrawn with the names of the text

Owner request: remove the SPHER / D3D-ITER vs SPH / HYB confusion in the figures. Findings and actions:

- Main-text Fig. 3 (`manuscript/Figures/result_figures.pdf`) was an Illustrator composite; panels (b) and (c)
  were 300-dpi CMYK rasters made by `figures_working_original/figures-working/table_to_figures.ipynb`, so
  the labels could not be edited in place. Fig. 4 (`target_vis.pdf`) carries no device labels; only its
  caption mapped the names.
- New script `scripts/make_results_figure.py` draws the three panels as vectors from the SI tables
  (`tab:unconstrained_full` for (a), `tab:transfer_combined` for (b) and (c)) with the names of the text
  (SPH, KSTAR, HYB; ITER-R). The submitted PDF is kept as
  `manuscript/references/result_figures_submitted_2026-03-31.pdf` (identical copy also in
  `figures_working_original/PDF/`).
- Discrepancy found while tracing the data: the submitted panel (c) plotted, at each N, the best of the four
  adaptation strategies of the submission's strategy tables (e.g. Sp2GNO KSTAR 42.45 / 12.56 / 3.87), not the
  single-head-pretraining + recycled-head column (48.73 / 19.70 / 10.71) that the caption, the main text
  (means 9.7 / 11.3 / 15.9 / 43.5 % at N = 10) and SI Table 5 describe. The redrawn panel uses the SI table,
  so Sp2GNO now ends at 10-12 % instead of ~4 % at N = 1,000; the zero-shot column was already consistent.
- Typo fixed in SI Table 4: FNO, Shared Single-Head, D3D1 was 0.018 (submitted manuscript had the same);
  the notebook data and the figure bar give 0.18, and the text says "below 0.20 %".
- Captions of Figs. 3 and 4 no longer carry the label-mapping sentences; the response letter (Changes under
  Minor comment 1) now says Fig. 3 was redrawn and names the panel (c) correction.
- Supplementary similarity figure (`manuscript/Figures/similarity_figure.pdf`, matplotlib PDF, no script in the
  repo) labelled the geometries DIIID0/DIIID1/DIIID-ITER/SPHER. `scripts/relabel_similarity_figure.py IN OUT`
  (PyMuPDF, base anaconda python) redacts those labels character by character and rewrites them as
  D3D0/D3D1/HYB/SPH in the same font, size and rotation; the submitted file is
  `manuscript/references/similarity_figure_submitted.pdf`. Caption mapping sentence removed.

## Addendum 2026-12-11 (evening): owner's working LaTeX copy

The owner keeps a working copy of main.tex / supplementary.tex (Overleaf-style, assembled files, with their own
edits: abbreviations in the abstract, italics in the introduction, "We construct", "outperform", no "(Picard)",
etc.) and replaces only the figures. Their copy was edited directly (not the repo parts) and delivered as
scratchpad `owner_delivery_2026-12-11.zip`: Fig. 3 / Fig. 4 / SI similarity caption mapping sentences removed,
`farcaș2026fusion` -> `farcas2026fusion`, abbreviations defined at first use (abstract, intro, Methods: MHD, PDE,
KRR, LOBPCG, KNN, db4, IMAS, G-EQDSK), X-point defined in Section 2.3.3, the "Representation and operator errors
separate" paragraph rewritten around its main observation with fewer numbers, a sentence in the Conclusion
acknowledging that such pretraining corpora do not exist in traditional plasma studies, SI abbreviation note,
and xref_main.tex / xref_supp.tex regenerated from a compile of their files (their old xref_supp lacked the
KSTAR/DIII-D labels, hence the broken references). Their copy compiles to 28 + 27 pages with no undefined
references. The repo parts/ were NOT updated with these prose edits; if the repo build is ever used again,
port them (or treat the owner's copy as the source from now on).
