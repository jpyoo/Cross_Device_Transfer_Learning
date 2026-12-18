"""Main-text cost table (tab:cost): (a) Solov'ev study inference latency on the GH200 node of the submitted version,
(b) nonlinear study inference latency and solver throughput from Solovev/timing_gs_v2.py result files.

    python scripts/make_cost_table.py [--timing results/raw/timing/timing_gs_v2_deltaai_gh200.json]
                                      [--solver_parallel results/raw/timing/solver_gs_v2_deltaai_grace_72cores.json]
                                      [--batches 32 256] [--single_thread results/raw/timing/solver_gs_v2_deltaai_grace_n100.json]
Writes results/tables/tab_cost.tex (the whole table environment, pasted into manuscript/parts/02_results.tex) and
prints the numbers quoted in the cost paragraph. Owner (2026-11-16): the table shows batched inference only and the
solver on the 72 cores of the Grace CPU only; the one-thread solver row is optional (--single_thread).
"""
import argparse, json, math, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# (a) Solov'ev study, single projection head, batch 32, one GH200 GPU: manuscript/main_submitted.tex,
#     table tab:model-size-latency (also Supplementary Table tab:model-size-latency of the revision).
SOLOVEV = [("FNO", 2180737, 0.073), ("MIONet", 249088, 0.043), ("NOMAD", 364289, 0.047), ("Sp$^2$GNO", 1497053, 136.35), ("WNO", 1787521, 3.2752)]
SOLOVEV_SOLVER_MS = 48          # analytic solution, 64^2 grid, 72 Grace CPU cores in parallel (same table)
ARCHS = [("FNO", "FNO"), ("WNO_DWT", "WNO"), ("POD_MLP", "POD-MLP"), ("NOMAD", "NOMAD"), ("MIONet", "MIONet")]


def ms(x):
    if x >= 10:
        return f"{x:.1f}"
    if x >= 1:
        return f"{x:.2f}"
    return f"{x:.{max(0, 1 - math.floor(math.log10(x)))}f}"


def num(n):
    return f"{n:,}".replace(",", "{,}")


def gpu_name(s):
    return re.sub(r"\s*\(UUID.*$", "", s or "").strip()


def pick(block, grid, tol=1e-11):
    return next(v for v in block.values() if v["grid"] == grid and v["tol"] == tol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", default="results/raw/timing/timing_gs_v2_deltaai_gh200.json")
    ap.add_argument("--solver_parallel", default="results/raw/timing/solver_gs_v2_deltaai_grace_72cores.json",
                    help="timing JSON with a solver_parallel block (pool of single-threaded workers)")
    ap.add_argument("--single_thread", default=None, help="optional timing JSON whose one-thread solver block adds a row")
    ap.add_argument("--batches", nargs="+", default=["32", "256"])
    ap.add_argument("--out", default="results/tables/tab_cost.tex")
    a = ap.parse_args()
    D = json.load(open(ROOT / a.timing))
    inf = D["inference"]
    gpu = gpu_name(inf["FNO"]["gpu"])
    cpu = D.get("host", {}).get("cpu", "CPU")
    PAR = json.load(open(ROOT / a.solver_parallel))["solver_parallel"]
    p33, p129 = pick(PAR, 33), pick(PAR, 129)
    assert p33["workers"] == p129["workers"]
    W = p33["workers"]
    ST = json.load(open(ROOT / a.single_thread))["solver"] if a.single_thread else None
    B = a.batches
    rows = [f"{lab} & {num(inf[k]['n_params'])} & " + " / ".join(ms(inf[k]["ms_per_equilibrium"][b]) for b in B) + r" \\" for k, lab in ARCHS]
    n_inf = num(inf["FNO"].get("n", 2000))
    batches_txt = ("in batches of " + " and ".join(B)) if len(B) > 1 else f"in batches of {B[0]}"
    solver_txt = (f"the Picard solve of the dataset as {W} single-threaded processes on the {W} cores of the {cpu} CPU of the same node, "
                  f"at the surrogates' $33^2$ grid and at the dataset's $129^2$ grid, tolerance $10^{{-11}}$ "
                  f"(wall time of {num(p33['n'])} equilibria divided by their number, median of {p33['repeats']} passes)")
    if ST:
        solver_txt += f"; the one-thread rows are medians over {ST['33@tol1e-11']['n']} equilibria"
    tex = r"""\begin{table}[h!]
\centering
\caption{Cost of the surrogates and of the reference solvers: inference latency per equilibrium (ms). \textbf{(a)} Solov'ev study: one NVIDIA GH200 GPU at batch size 32 (CUDA event timing over the 200-sample test set after a 10-pass warm-up; single projection head), against the analytic Solov'ev solution (seven basis functions and a $12 \times 12$ linear system) evaluated on a $64^2$ grid in parallel over 72 cores of an NVIDIA Grace CPU. Training latencies and the multi-head models are in Supplementary Table~\Sref{tab:model-size-latency}. \textbf{(b)} Nonlinear study: forward pass only, inputs on one """ + gpu + r""" GPU, """ + n_inf + r""" test equilibria on the $33^2$ training grid, median of five passes, """ + batches_txt + r"""; solver: """ + solver_txt + r""". The two blocks use different grids and reference solutions and are not comparable with each other.}
\label{tab:cost}
\small
\textbf{(a)} Solov'ev study\\[2pt]
\begin{tabular}{@{}lrc@{}}
\toprule
\textbf{Model} & \textbf{Params} & \textbf{Inference, batch 32 (ms)} \\
\midrule
""" + "\n".join(f"{n} & {num(p)} & {ms(t)} \\\\" for n, p, t in SOLOVEV) + r"""
\midrule
Analytic solution, $64^2$ (72 CPU cores) & & """ + str(SOLOVEV_SOLVER_MS) + r""" \\
\bottomrule
\end{tabular}
\\[8pt]
\textbf{(b)} Nonlinear study\\[2pt]
\begin{tabular}{@{}lrc@{}}
\toprule
\textbf{Model} & \textbf{Params} & \textbf{Inference, batch """ + " / ".join(B) + r""" (ms)} \\
\midrule
""" + "\n".join(rows) + r"""
\midrule
""" + (f"Solver, $33^2$ / $129^2$ (one CPU thread) & & {ms(ST['33@tol1e-11']['ms_per_equilibrium'])} / {ms(ST['129@tol1e-11']['ms_per_equilibrium'])} \\\\\n" if ST else "") + \
f"Solver, $33^2$ / $129^2$ ({W} CPU cores) & & {ms(p33['ms_per_equilibrium'])} / {ms(p129['ms_per_equilibrium'])}" + r""" \\
\bottomrule
\end{tabular}
\end{table}
"""
    (ROOT / a.out).write_text(tex)
    ops = [i for i, (k, _) in enumerate(ARCHS) if k != "POD_MLP"]
    pod = [i for i, (k, _) in enumerate(ARCHS) if k == "POD_MLP"][0]
    print("wrote", a.out, "| GPU:", gpu, "| CPU:", cpu, f"| solver on {W} cores: {p33['ms_per_equilibrium']:.3f} ms at 33^2, "
          f"{p129['ms_per_equilibrium']:.3f} ms at 129^2, {p33['iterations_median']:g} iterations, n = {p33['n']}")
    for b in B:
        lat = [inf[k]["ms_per_equilibrium"][b] for k, _ in ARCHS]
        r = [p33["ms_per_equilibrium"] / lat[i] for i in ops]
        print(f"batch {b}: forward {min(lat):.2g}-{max(lat):.2g} ms/eq; vs {W}-core 33^2 solve: neural operators "
              f"{min(r):.2g}-{max(r):.2g}x, POD-MLP {p33['ms_per_equilibrium'] / lat[pod]:.2g}x; "
              f"vs 129^2 solve: {min(r) * p129['ms_per_equilibrium'] / p33['ms_per_equilibrium']:.2g}-"
              f"{max(r) * p129['ms_per_equilibrium'] / p33['ms_per_equilibrium']:.2g}x")
    print(f"129^2 / 33^2 solver ratio: {p129['ms_per_equilibrium'] / p33['ms_per_equilibrium']:.1f}")


if __name__ == "__main__":
    main()
