"""Tables of the G-EQDSK validation (scripts/validate_geqdsk.py) from results/raw/gs_v2_geqdsk/<tag>.json.

Per equilibrium (one --tags entry TAG=LABEL each): results/tables/geqdsk/<tag>_models.csv (one row per model, seed
and input set), <tag>_summary.csv (mean/std over seeds), <tag>_solver.csv, <tag>.md, tab_<tag>.tex (the two row
blocks of this equilibrium alone) and tab_<tag>_full.tex (SI table body, manuscript/parts/07_si_nonlinear.tex).
Across equilibria: tab_geqdsk_main.tex, the main-text table body of tab:geqdsk (manuscript/parts/02_results.tex):
the two row blocks of every equilibrium in the order given (optionally one 'pending' row per device still awaited).

Primary arm (owner, 2026-11-13): the profile-fit inputs (double-power fit of the file's profiles, f_p from the file).
Control arm: the ID-box projection (nearest in-range inputs, found with the file).
    python scripts/make_geqdsk_table.py \
        --tags "ITER_g131041.2403=ITER reference scenario" "DIIID_g178631.01570=DIII-D discharge 178631" \
"""
import argparse, csv, json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/tables/geqdsk"
ARMS = [("100k", "100{,}000 random shapes"), ("50k", "50{,}000 random shapes"), ("20k", "20{,}000 random shapes"),
        ("1k_random", "1{,}000 random shapes"), ("1k_ITER", "1{,}000 ITER shapes only")]
ARCHS = [("WNO_DWT", "WNO"), ("FNO", "FNO"), ("POD_MLP", "POD-MLP"), ("NOMAD", "NOMAD"), ("MIONet", "MIONet")]
PRIMARY, CONTROL = "fit", "best_id"
NCOL = 4 + len(ARCHS)


def fmt(x):
    return f"{100*x:.2f}" if x < 0.0995 else f"{100*x:.1f}"


class Eq:
    """One validated equilibrium: the raw JSON, the long rows and the seed-averaged summary."""

    def __init__(self, tag, label):
        self.tag, self.label = tag, label
        self.d = d = json.load(open(ROOT / "results/raw/gs_v2_geqdsk" / f"{tag}.json"))
        self.fp = d["profiles"]["f_p"]
        self.inputs = [("fit", f"profile fit (f_p = {self.fp:.2f})"), ("best_id", "ID-box projection")]
        self.rows = rows = []
        for m in d["models"]:
            for inp, e in m["inputs"].items():
                ph = e["physics_vs_geqdsk"]
                rows.append(dict(arm=m["arm"], arch=m["arch"], seed=m["seed"], run=m["run"], inputs=inp,
                                 rel_l2_mask_vs_file=e["rel_l2_mask"], rel_l2_mask_vs_solver=e["rel_l2_mask_vs_solver"],
                                 max_abs_over_psi_axis=e["max_abs_over_psi_axis"], axis_err_a=ph["axis_err_a"],
                                 B_R_rel_l2=ph["B_R_rel_l2"], B_Z_rel_l2=ph["B_Z_rel_l2"], gs_residual_bulk=ph["gs_residual_bulk"],
                                 bc_error=ph["bc_error"], id_test_rel_l2_mask=m["id_test_rel_l2_mask"],
                                 anchor_ITER_rel_l2_mask=m["anchor_ITER_rel_l2_mask"]))
        self.summ = summ = []
        for arm, _ in ARMS:
            for arch, _ in ARCHS:
                for inp, _ in self.inputs:
                    sel = [r for r in rows if r["arm"] == arm and r["arch"] == arch and r["inputs"] == inp]
                    if not sel:
                        continue
                    rec = dict(arm=arm, arch=arch, inputs=inp, n_seeds=len(sel))
                    for k in ("rel_l2_mask_vs_file", "rel_l2_mask_vs_solver", "max_abs_over_psi_axis", "axis_err_a", "B_R_rel_l2",
                              "B_Z_rel_l2", "gs_residual_bulk", "id_test_rel_l2_mask"):
                        v = np.array([r[k] for r in sel], float)
                        rec[k + "_mean"], rec[k + "_std"] = float(v.mean()), float(v.std())
                    summ.append(rec)
        self.S = d["solver"]
        self.best_op = {(inp, arch): min(self.g(arm, arch, inp, "rel_l2_mask_vs_solver")[0] for arm, _ in ARMS)
                        for inp, _ in self.inputs for arch, _ in ARCHS}

    def g(self, arm, arch, inp, k):
        r = next(x for x in self.summ if x["arm"] == arm and x["arch"] == arch and x["inputs"] == inp)
        return r[k + "_mean"], r[k + "_std"]

    def fit_note(self):
        """How the profile-fit inputs relate to the training ranges (for block titles)."""
        if self.fp > 1.0:
            return f"$f_p = {self.fp:.2f}$, outside the training range"
        if self.d["profiles"]["in_id_box"]["fits_at_bound"]:
            return f"$f_p = {self.fp:.2f}$, in range; fitted exponents at the bounds"
        return f"$f_p = {self.fp:.2f}$, in range"

    def block_rows(self, inp, short, skey):
        """The five pretraining-set rows of one input set for the main-text layout (floors in the first row)."""
        out = []
        for k, (arm, al) in enumerate(ARMS):
            vf = [100 * self.g(arm, arch, inp, "rel_l2_mask_vs_file")[0] for arch, _ in ARCHS]
            cells = []
            for arch, _ in ARCHS:
                c2 = fmt(self.g(arm, arch, inp, "rel_l2_mask_vs_solver")[0])
                if fmt(self.best_op[(inp, arch)]) == c2:
                    c2 = r"\textbf{" + c2 + "}"
                cells.append(c2)
            floors = (fmt(self.S["tabulated"]["rel_l2_mask_129"]), fmt(self.S[skey]["rel_l2_mask_129"])) if k == 0 else ("", "")
            rng = f"{min(vf):.2f}--{max(vf):.2f}" if max(vf) < 2.0 else f"{min(vf):.1f}--{max(vf):.1f}"
            lead = (r"\multirow{" + str(len(ARMS)) + r"}{*}{\textbf{" + short + "}}") if k == 0 else ""
            out.append(f"{lead} & {al} & {floors[0]} & {floors[1]} & {rng} & " + " & ".join(cells) + r" \\")
        return out

    def blocks(self):
        return [(PRIMARY, "Profile fit", f"profile-fit inputs ({self.fit_note()})", "fit"),
                (CONTROL, "Control", "ID-box projection (nearest in-range inputs, selected with the file)", "best_id")]


def main_header():
    return [r"\begin{tabular}{@{}llccc" + "c" * len(ARCHS) + "@{}}", r"\toprule",
            r"& & \multicolumn{2}{c}{\textbf{Representation floor}} & \textbf{Total error} & \multicolumn{" + str(len(ARCHS)) + r"}{c}{\textbf{Operator error}} \\",
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-5}\cmidrule(lr){6-" + str(NCOL + 1) + "}",
            r"\textbf{Equilibrium} & \textbf{Pretraining set} & Boundary & Profiles & Five models & " + " & ".join(l for _, l in ARCHS) + r" \\"]


def main_body(eqs, pending):
    tex = main_header()
    groups = [(PRIMARY, "Profile-fit inputs: double-power fit of the file's profiles with the file's $f_p$", "fit", True),
              (CONTROL, "Control inputs: ID-box projection (nearest in-range inputs, selected with the file)", "best_id", False)]
    for inp, gtitle, skey, note in groups:
        tex += [r"\midrule", f"\\multicolumn{{{NCOL + 1}}}{{@{{}}l}}{{\\textbf{{{gtitle}}}}} \\\\[1pt]"]
        for e, eq in enumerate(eqs):
            if e:
                tex.append(r"\cmidrule(lr){1-" + str(NCOL + 1) + "}")
            if note:
                tex.append(f"\\multicolumn{{{NCOL + 1}}}{{@{{}}l}}{{\\emph{{{eq.label}: {eq.fit_note()}}}}} \\\\[1pt]")
            tex += eq.block_rows(inp, eq.label.split()[0], skey)
    if pending:
        tex.append(r"\midrule")
    for dev in pending:
        tex.append(f"{dev} & \\multicolumn{{{NCOL}}}{{c}}{{pending}} \\\\")
    return tex + [r"\bottomrule", r"\end{tabular}"]


def write_per_tag(eq):
    d, S, rows, summ, a_tag, fp = eq.d, eq.S, eq.rows, eq.summ, eq.tag, eq.fp
    with open(OUT / f"{a_tag}_models.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(OUT / f"{a_tag}_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(summ[0])); w.writeheader(); w.writerows(summ)
    srows = [dict(reference=k, rel_l2_mask_129=v["rel_l2_mask_129"], rel_l2_mask_33=v.get("rel_l2_mask_33", ""),
                  psi_axis_rel_err=v["psi_axis_rel_err"], axis_err_a=v["axis_err_a"], ip_hat=v["ip_hat"],
                  min_source=v["min_source"], converged=v["converged"], iterations=v["iterations"]) for k, v in S.items()]
    with open(OUT / f"{a_tag}_solver.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(srows[0])); w.writeheader(); w.writerows(srows)

    # ---- markdown ----
    edge_axis = d["profiles"]["A_p_edge"] / d["profiles"]["A_p_axis"]
    md = [f"# G-EQDSK validation: {a_tag}", "", f"File: `{d['identity']['file']}` ({d['identity']['description']}), sha256 {d['identity']['sha256'][:16]}; "
          f"R0 = {d['geqdsk']['R0_m']:.3f} m, a = {d['geqdsk']['a_m']:.3f} m, Ip = {d['geqdsk']['Ip_A']/1e6:.1f} MA, B0 = {d['geqdsk']['B0_T']} T, "
          f"q0 = {d['geqdsk']['q0']:.2f}, q95 = {d['geqdsk']['q95']:.2f}.", "",
          f"Miller fit (least squares): eps = {d['shape']['lsq']['epsilon']:.4f}, kappa = {d['shape']['lsq']['kappa']:.3f}, delta = {d['shape']['lsq']['delta']:.3f} "
          f"(extremal definition: {d['shape']['extremal']['epsilon']:.4f} / {d['shape']['extremal']['kappa']:.3f} / {d['shape']['extremal']['delta_up']:.3f} upper, {d['shape']['extremal']['delta_low']:.3f} lower). "
          f"Boundary mismatch of the fit: mean distance {d['shape']['mismatch_lsq']['mean_dist_a']:.3f} a, Hausdorff {d['shape']['mismatch_lsq']['hausdorff_a']:.3f} a, "
          f"symmetric-difference area {100*d['shape']['mismatch_lsq']['sym_diff_area_frac']:.1f} %.", "",
          f"Profiles: f_p = {fp:.3f} (pressure term carries {100*fp:.0f} % of Ip; FF' changes sign: {d['profiles']['A_F_sign_change']}); "
          f"A_p edge/axis = {edge_axis:.2f}{' (pedestal)' if edge_axis > 1 else ' (centrally peaked)'}. Double-power fits: A_p (alpha, beta) = ({d['profiles']['fit_A_p']['alpha']:.2f}, {d['profiles']['fit_A_p']['beta']:.2f}), "
          f"rel RMS {100*d['profiles']['fit_A_p']['rel_rms']:.0f} %; A_F = ({d['profiles']['fit_A_F']['alpha']:.2f}, {d['profiles']['fit_A_F']['beta']:.2f}), rel RMS {100*d['profiles']['fit_A_F']['rel_rms']:.0f} %.",
          f"GS self-consistency of the file (Delta* psi vs. profile source, x < 0.9): {100*d['consistency']['rel_residual_sign+1']:.2f} %; current check {d['consistency']['ip_hat']:.4f}.", "",
          "## Solver references (relative L2 inside the Miller boundary, %)", "", "| reference | 129^2 | 33^2 | psi_axis err | axis err (a) |", "|---|---|---|---|---|"]
    names = {"tabulated": "Miller boundary + file profiles (boundary floor)", "fit": f"+ double-power fit, f_p = {fp:.2f}",
             "best_id": "+ ID-box projection (oracle)", "tabulated_extremal_shape": "extremal-point Miller + file profiles"}
    for k, v in S.items():
        md.append(f"| {names[k]} | {100*v['rel_l2_mask_129']:.2f} | {100*v['rel_l2_mask_33']:.2f} | {100*v['psi_axis_rel_err']:+.2f} % | {v['axis_err_a']:.3f} |" if "rel_l2_mask_33" in v
                  else f"| {names[k]} | {100*v['rel_l2_mask_129']:.2f} | – | {100*v['psi_axis_rel_err']:+.2f} % | {v['axis_err_a']:.3f} |")
    for inp, lab in eq.inputs:
        md += ["", f"## Operators, zero-shot, inputs = {lab}: error vs file / vs solver with the same inputs (%, mean ± std over 3 seeds)", "",
               "| pretraining set | " + " | ".join(l for _, l in ARCHS) + " |", "|---|" + "---|" * len(ARCHS)]
        for arm, al in ARMS:
            cells = []
            for arch, _ in ARCHS:
                (m1, s1), (m2, s2) = eq.g(arm, arch, inp, "rel_l2_mask_vs_file"), eq.g(arm, arch, inp, "rel_l2_mask_vs_solver")
                cells.append(f"{100*m1:.2f} ± {100*s1:.2f} / {100*m2:.2f} ± {100*s2:.2f}")
            md.append(f"| {al.replace('{,}', ',')} | " + " | ".join(cells) + " |")
    for inp, lab in eq.inputs:
        md += ["", f"## Physics vs file ({lab}, 20k arm): axis error (a), B_R, B_Z rel L2 (%)", ""]
        for arch, l in ARCHS:
            r = next(x for x in summ if x["arm"] == "20k" and x["arch"] == arch and x["inputs"] == inp)
            md.append(f"- {l}: axis {r['axis_err_a_mean']:.3f} a, B_R {100*r['B_R_rel_l2_mean']:.1f} %, B_Z {100*r['B_Z_rel_l2_mean']:.1f} %, GS residual (bulk) {r['gs_residual_bulk_mean']:.3f}")
        v = S[inp]["physics_33_vs_geqdsk"]
        md.append(f"- solver ({lab}): axis {v['axis_err_a']:.3f} a, B_R {100*v['B_R_rel_l2']:.1f} %, B_Z {100*v['B_Z_rel_l2']:.1f} %, GS residual (bulk) {v['gs_residual_bulk']:.4f}")
    (OUT / f"{a_tag}.md").write_text("\n".join(md) + "\n")

    # ---- LaTeX bodies ----
    (OUT / f"tab_{a_tag}.tex").write_text("\n".join(main_body([eq], [])) + "\n")
    full = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
            r"\textbf{Reference / pretraining set} & \textbf{WNO} & \textbf{FNO} & \textbf{POD-MLP} & \textbf{NOMAD} & \textbf{MIONet} \\",
            r"\midrule",
            r"\multicolumn{6}{@{}l}{\emph{Solver on the fitted Miller boundary ($129^2$), error against the file}} \\",
            f"Boundary floor: file profiles & \\multicolumn{{5}}{{c}}{{{fmt(S['tabulated']['rel_l2_mask_129'])}}} \\\\",
            f"Profile family: double-power fit, $f_p = {fp:.2f}$ & \\multicolumn{{5}}{{c}}{{{fmt(S['fit']['rel_l2_mask_129'])}}} \\\\",
            f"Profile family: ID-box projection & \\multicolumn{{5}}{{c}}{{{fmt(S['best_id']['rel_l2_mask_129'])}}} \\\\"]
    for inp, title in ((PRIMARY, f"Operators, zero-shot, profile-fit inputs ($f_p = {fp:.2f}$; $33^2$): error against the file / against the solver with the same inputs"),
                       (CONTROL, "Control: ID-box projection inputs ($33^2$): error against the file / against the solver with the same inputs")):
        full += [r"\midrule", f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\"]
        for arm, al in ARMS:
            cells = []
            for arch, _ in ARCHS:
                m1 = eq.g(arm, arch, inp, "rel_l2_mask_vs_file")[0]; m2 = eq.g(arm, arch, inp, "rel_l2_mask_vs_solver")[0]
                c2 = fmt(m2)
                if fmt(eq.best_op[(inp, arch)]) == c2:
                    c2 = r"\textbf{" + c2 + "}"
                cells.append(f"{fmt(m1)} / {c2}")
            full.append(f"{al} & " + " & ".join(cells) + r" \\")
    full += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"tab_{a_tag}_full.tex").write_text("\n".join(full) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["ITER_g131041.2403=ITER reference scenario", "DIIID_g178631.01570=DIII-D discharge 178631"],
                    help="TAG=row label, in the order of the main-text table")
    ap.add_argument("--pending", nargs="*", default=[],
                    help="device equilibria not yet received: one 'pending' row each at the end of the main-text table")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    eqs = [Eq(*t.split("=", 1)) for t in a.tags]
    for eq in eqs:
        write_per_tag(eq)
    (OUT / "tab_geqdsk_main.tex").write_text("\n".join(main_body(eqs, a.pending)) + "\n")
    print("\nwrote", OUT, "(per-tag files and tab_geqdsk_main.tex)")


if __name__ == "__main__":
    main()
