# 2026-12-03: clarifying how the two equilibrium families' profiles are generated

Owner questions (2026-12-03): (1) if the realistic nonlinear profiles of the G-EQDSK files are not
used for training, how are the nonlinear p'(ψ) and FF'(ψ) data created? State it clearly. (2) The two
kinds of surrogate, one trained on equilibria with constant p' and FF' (Solov'ev) and one trained on
equilibria with nonlinear profiles, should be highlighted, preferably in the abstract.

Answer from the manuscript (all facts were already in Methods; the edits surface them):
- Solov'ev family: p and F^2 linear in ψ, i.e. p' and FF' constant across the plasma, one constant A
  (Cerfon–Freidberg), sampled uniformly in [-0.2, 1.0]; closed-form solution.
- Nonlinear family: synthetic double-power profiles A_p = c_p (1-x^αp)^βp, A_F = c_f (1-x^αf)^βf,
  x = 1 - ψ/ψ_axis; exponents αp, αf ∈ [1,4], βp, βf ∈ [0.5,3] and f_p sampled jointly with (ε,κ,δ) from
  a scrambled Sobol sequence; amplitudes fixed by I_p and f_p at every Picard iteration; solved with the
  Shortley–Weller solver at 129^2. No experimental profile enters training/adaptation/test sets; the
  G-EQDSK profiles (ITER, DIII-D) are used only for zero-shot testing (Section "physics", Table 1, Fig. 8).

Minimal edits (12 sentences; patch in manuscript/references/diff_2026-12-03_profile_clarification.patch):
- Abstract: new two-sentence statement of the two surrogate types (constant p', FF' vs flux-dependent
  double-power profiles); G-EQDSK sentence now says "whose tabulated profiles lie outside this parametric family".
- Introduction ("Here we..."): "(constant p' and FF')" and "synthetic, flux-dependent ... double-power form".
- Results, Solov'ev paragraph: "so that p' and FF' are constant across the plasma".
- Results, nonlinear paragraph: two new sentences, exponents/ranges/Sobol, "generated, not measured",
  G-EQDSK profiles used only for testing.
- Fig. 1 caption (a): profiles "sampled from the double-power family of Eq. (profiles)".
- Methods: Solov'ev "so that p' and FF' are constants"; Nonlinear dataset lead sentence "generated, not measured".
- Limitations: "constant p' and FF' with a single free constant"; Conclusion: both families qualified.

Before-update version kept for reference:
- manuscript/references/main_2026-12-03_before_profile_clarification.pdf, supplementary_..._before_....pdf
- manuscript/references/parts_2026-12-03_pre_profile_clarification/ (parts/, main.tex, supplementary.tex, xref files)

Builds: main 27 pp, SI 25 pp, no undefined refs. Response letter regenerated (Fig. 1 caption is embedded under
Response 2.2) with scripts/render_manuscript_items.py then scripts/make_response_letter.py.
