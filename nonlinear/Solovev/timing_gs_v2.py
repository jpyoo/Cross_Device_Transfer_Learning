#!/usr/bin/env python3
"""
RUN_PLAN P3 cost report on gs_v2: inference time per equilibrium, the numerical solver's cost per
equilibrium, and the training / adaptation / tuning cost recorded in the P1 JSONs.

    python Solovev/timing_gs_v2.py                          # all P1 archs, seed 0, on the visible GPU
    python Solovev/timing_gs_v2.py --archs FNO MIONet --n_solver 10
    python Solovev/timing_gs_v2.py --skip_inference --skip_solver    # only the cost table from the JSONs

Output: results/raw/timing_gs_v2.json (atomic) and results/tables/p3_cost.md.

1. INFERENCE (needs an otherwise idle GPU: the script refuses to run while another process uses the
   visible GPU, unless --force, which is recorded). The P1 pretraining checkpoint of each arch is
   loaded and run on the first --n_infer id_test samples at the training grid (33x33). Inputs are
   built on the device beforehand: the time is the model forward only (torch.no_grad, eval mode,
   float32, CUDA-synchronized), per equilibrium, at batch sizes 1, 32 and 256. Each batch size is
   warmed up, then timed over --repeats passes; the median pass is reported.
2. SOLVER (CPU): gs_solver_v2 (GSOperator + constrained Picard solve, as the dataset generator,
   diagnostics excluded) on --n_solver id_test equilibria, at 129x129 (the dataset resolution) and at
   33x33 (the surrogates' grid). The 33x33 solve is also scored against the stored 129 solve on its
   nodes (rel L2), so its speed comes with its accuracy.
3. COST TABLE from results/raw/gs_v2/<arch>_seed<S>.json (seeds 0, 1, 42): parameters, pretraining
   wall-clock, adaptation wall-clock per fit (training + its test evaluation, as recorded by the driver)
   by strategy and N, P1 total, and the P0b tuning budget. All on one RTX PRO 4000 Blackwell capped at
   125 W (see docs/worklog/2026-10-09.md), one job per GPU.
"""
import argparse
import json
import os
import platform
import statistics as st
import subprocess
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool

import h5py
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import train_gs_v2 as T  # noqa: E402
from gs_solver_v2 import MillerShape, GSOperator, uniform_grid, solve  # noqa: E402

P1_ARCHS = ["FNO", "WNO_DWT", "POD_MLP", "NOMAD", "MIONet"]
SEEDS = [0, 1, 42]
BATCHES = [1, 32, 256]
STRATS = ["scratch", "new_head", "head_only", "partial_backbone", "full_finetune"]
log = T.log


def other_gpu_users():
    """PIDs other than this one that hold a context on the visible GPU (by UUID)."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout
    me = os.getpid()
    out = []
    for line in q.strip().splitlines():
        uuid, pid = [x.strip() for x in line.split(",")]
        if int(pid) != me and (not vis or vis.split(",")[0] in uuid):
            out.append(int(pid))
    return out


def cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            if line.startswith("Model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def gpu_power_limit():
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    q = subprocess.run(["nvidia-smi", "--query-gpu=uuid,power.limit", "--format=csv,noheader"], capture_output=True, text=True).stdout
    for line in q.strip().splitlines():
        uuid, lim = [x.strip() for x in line.split(",")]
        if vis and vis.split(",")[0] in uuid:
            return lim
    return "?"


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


# =============================================================================== 1. inference
@torch.no_grad()
def time_inference(arch, seed, device, n, repeats):
    ck_dir = os.path.join(T.ROOT, "checkpoints", "gs_v2", f"{arch}_seed{seed}")
    ck = torch.load(os.path.join(ck_dir, "pretrain.pt"), map_location="cpu", weights_only=False)
    if arch == "POD_MLP":
        T.POD_STATE["pod"] = torch.load(os.path.join(ck_dir, "pod.pt"), map_location="cpu", weights_only=False)
    norm = T.Norm(ck["norm"])
    S = T.read_split(os.path.join(T.ROOT, "data", "gs_v2", "id_test.h5"), ck["subsample"], n=n)
    T.to_device(S, device)
    s = S.s
    net = T.build_net(arch, s).to(device)
    net.load_state_dict(ck["model"])
    net.eval()
    nt = norm.tensors(S.on)
    x_all = T.build_input(S, np.arange(S.n), norm, nt).to(device)
    out = dict(checkpoint=os.path.relpath(os.path.join(ck_dir, "pretrain.pt"), T.ROOT), grid=s, n_samples=S.n,
               n_params=sum(p.numel() for p in net.parameters()), ms_per_equilibrium={}, ms_per_batch={})
    for B in BATCHES:
        nb = max(1, min(S.n, 200 if B == 1 else S.n) // B)      # batch 1: 200 single forwards per pass
        xs = [x_all[i * B:(i + 1) * B] for i in range(nb)]
        for _ in range(3):                                       # warm-up (cuDNN/cuFFT plans, allocator)
            for xb in xs:
                net(xb)
        sync(device)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            for xb in xs:
                net(xb)
            sync(device)
            times.append(time.perf_counter() - t0)
        med = st.median(times)
        out["ms_per_equilibrium"][str(B)] = 1e3 * med / (nb * B)
        out["ms_per_batch"][str(B)] = 1e3 * med / nb
    return out


# =============================================================================== 2. solver
def time_solver(n, grids, tol):
    f = h5py.File(os.path.join(T.ROOT, "data", "gs_v2", "id_test.h5"), "r")
    P = {k: f["params/" + k][:n] for k in ("epsilon", "kappa", "delta", "alpha_p", "beta_p_exponent",
                                         "alpha_f", "beta_f", "f_p")}
    psi129 = f["psi"][:n].astype(np.float64)
    res = {}
    for s in grids:
        walls, iters, errs, fails = [], [], [], 0
        for i in range(n):
            shape = MillerShape(P["epsilon"][i], P["kappa"][i], P["delta"][i])
            prof = dict(alpha_p=P["alpha_p"][i], beta_p=P["beta_p_exponent"][i], alpha_f=P["alpha_f"][i], beta_f=P["beta_f"][i])
            t0 = time.perf_counter()
            R, Z = uniform_grid(shape, s)
            op = GSOperator(shape, R, Z)
            sol = solve(op, prof, ip=1.0, f_p=P["f_p"][i], tol=tol)
            walls.append(time.perf_counter() - t0)
            if not sol["converged"]:
                fails += 1
                continue
            iters.append(sol["iterations"])
            k = (129 - 1) // (s - 1)
            ref = psi129[i][::k, ::k]
            errs.append(float(np.linalg.norm(sol["psi"] - ref) / np.linalg.norm(ref)))
        res[f"{s}@tol{tol:g}"] = dict(grid=s, tol=tol, n=n, n_not_converged=fails, wall_s_median=st.median(walls),
                           wall_s_mean=st.mean(walls), ms_per_equilibrium=1e3 * st.median(walls),
                           iterations_median=st.median(iters) if iters else None,
                           iterations_min=min(iters) if iters else None, iterations_max=max(iters) if iters else None,
                           stopping_rule=f"Picard until the relative change of psi < {tol:g} (max 500 iterations); "
                                         "gs_solver_v2.solve, the dataset generator uses tol = 1e-11",
                           rel_l2_vs_stored_129_on_nodes=T.summ(errs) if errs else None)
        log(f"solver {s}x{s} tol {tol:g}: median {1e3 * st.median(walls):.1f} ms/equilibrium, {fails} not converged, "
            f"rel L2 vs 129 {np.mean(errs) if errs else float('nan'):.2e}")
    return res


def _load_params(n):
    f = h5py.File(os.path.join(T.ROOT, "data", "gs_v2", "id_test.h5"), "r")
    return {k: f["params/" + k][:n] for k in ("epsilon", "kappa", "delta", "alpha_p", "beta_p_exponent",
                                              "alpha_f", "beta_f", "f_p")}


def _solve_job(job):
    """one equilibrium in a worker process (one CPU thread each; OMP_NUM_THREADS=1 is set by the caller)"""
    s, eps, kap, dlt, prof, fp, tol = job
    t0 = time.perf_counter()
    shape = MillerShape(eps, kap, dlt)
    R, Z = uniform_grid(shape, s)
    sol = solve(GSOperator(shape, R, Z), prof, ip=1.0, f_p=fp, tol=tol)
    return time.perf_counter() - t0, bool(sol["converged"]), sol["iterations"]


def time_solver_parallel(n, grids, tol, workers, repeats):
    """Throughput of the solver when n equilibria are spread over `workers` single-threaded processes (the way the
    dataset generator and the Solov'ev 72-core baseline run): wall time of the whole batch divided by n. The pool is
    started and warmed (one solve per worker) before the clock runs; the median over `repeats` passes is reported."""
    P = _load_params(n)
    res = {}
    with Pool(workers) as pool:
        for s in grids:
            jobs = [(s, float(P["epsilon"][i]), float(P["kappa"][i]), float(P["delta"][i]),
                     dict(alpha_p=float(P["alpha_p"][i]), beta_p=float(P["beta_p_exponent"][i]),
                          alpha_f=float(P["alpha_f"][i]), beta_f=float(P["beta_f"][i])), float(P["f_p"][i]), tol)
                    for i in range(n)]
            chunk = max(1, n // (4 * workers))
            pool.map(_solve_job, jobs[:workers], chunksize=1)  # warm-up, not timed
            walls, out = [], None
            for _ in range(repeats):
                t0 = time.perf_counter()
                out = pool.map(_solve_job, jobs, chunksize=chunk)
                walls.append(time.perf_counter() - t0)
            per = [o[0] for o in out]
            iters = [o[2] for o in out if o[1]]
            fails = sum(not o[1] for o in out)
            res[f"{s}@tol{tol:g}@{workers}workers"] = dict(
                grid=s, tol=tol, n=n, workers=workers, repeats=repeats, chunksize=chunk,
                cpus_available=len(os.sched_getaffinity(0)), batch_wall_s=walls, batch_wall_s_median=st.median(walls),
                ms_per_equilibrium=1e3 * st.median(walls) / n, per_solve_ms_median_in_workers=1e3 * st.median(per),
                per_solve_ms_mean_in_workers=1e3 * st.mean(per), n_not_converged=fails,
                iterations_median=st.median(iters) if iters else None,
                stopping_rule=f"Picard until the relative change of psi < {tol:g} (max 500 iterations); "
                              "gs_solver_v2.solve, the dataset generator uses tol = 1e-11",
                note="throughput: wall time of the whole batch over all workers divided by n; per_solve = median wall of "
                     "one solve inside a worker (contended cores)")
            log(f"solver {s}x{s} tol {tol:g} x{workers} workers: {n} equilibria in {st.median(walls):.2f} s "
                f"= {1e3 * st.median(walls) / n:.3f} ms/equilibrium (per solve {1e3 * st.median(per):.1f} ms), {fails} not converged")
    return res


# =============================================================================== 3. cost table
def cost_from_json(arch):
    rows = []
    for sd in SEEDS:
        p = os.path.join(T.ROOT, "results", "raw", "gs_v2", f"{arch}_seed{sd}.json")
        if os.path.exists(p):
            rows.append(json.load(open(p)))
    if not rows:
        return None
    d0 = rows[0]
    fits = [f for d in rows for k, f in d["fits"].items() if "@" in k]
    by = {}
    for f in fits:
        by.setdefault((f["strategy"], f["N"]), []).append(f["wall_s"])
    trainable = {}
    for f in fits:
        if f["N"] == 10:
            trainable.setdefault(f["strategy"], []).append(f["n_trainable"])
    tune = d0.get("tune", {}).get("budget", {})
    return dict(
        n_seeds=len(rows), n_params=d0["pretrain"]["n_params"],
        n_trainable_at_N10={k: int(st.median(v)) for k, v in trainable.items()},
        pretrain_wall_s=dict(mean=st.mean(d["pretrain"]["wall_s"] for d in rows),
                             values=[d["pretrain"]["wall_s"] for d in rows]),
        adapt_wall_s_per_fit={f"{s_}/N{N}": st.mean(v) for (s_, N), v in sorted(by.items())},
        p1_adapt_total_s_per_seed=st.mean(sum(f["wall_s"] for k, f in d["fits"].items() if "@" in k) for d in rows),
        p1_fits_per_seed=st.mean(sum(1 for k in d["fits"] if "@" in k) for d in rows),
        tune=dict(n_fits=tune.get("n_fits"), fit_wall_s=tune.get("fit_wall_s")),
    )


def write_table(D, path):
    L = ["# P3: cost per arch (gs_v2, RUN_PLAN P3)", "",
         "Generated by `Solovev/timing_gs_v2.py`. Training and adaptation times come from the P1 JSONs (mean over "
         "seeds 0/1/42). Every timed run used one RTX PRO 4000 Blackwell capped at 125 W, one job per GPU. A fit's "
         "time includes its test evaluation. Inference is the model forward only, at the 33x33 training grid; the "
         "inputs are already on the GPU.", ""]
    L += ["| arch | params | pretrain (min) | P1 adaptation per seed (h) | P0b tuning (min, fits) | "
          "fit time N=10 / 100 / 1000, full_finetune (s) | inference ms/equilibrium, batch 1 / 32 / 256 |",
          "|---|---|---|---|---|---|---|"]
    for a, c in D.get("cost", {}).items():
        if c is None:
            continue
        inf = D["inference"].get(a, {}).get("ms_per_equilibrium", {})
        ft = [c["adapt_wall_s_per_fit"].get(f"full_finetune/N{N}") for N in (10, 100, 1000)]
        tu = c["tune"]
        L.append(f"| {a} | {c['n_params']:,} | {c['pretrain_wall_s']['mean'] / 60:.1f} | "
                 f"{c['p1_adapt_total_s_per_seed'] / 3600:.2f} | "
                 + (f"{tu['fit_wall_s'] / 60:.1f}, {tu['n_fits']}" if tu.get("fit_wall_s") else "–") + " | "
                 + " / ".join(f"{v:.1f}" if v is not None else "–" for v in ft) + " | "
                 + (" / ".join(f"{inf[str(B)]:.3g}" for B in BATCHES) if inf else "not measured") + " |")
    L += ["", "Trainable parameters per strategy (at N = 10; POD_MLP transfer arms grow with the added modes):", "",
          "| arch | " + " | ".join(STRATS) + " |", "|---|" + "---|" * len(STRATS)]
    for a, c in D.get("cost", {}).items():
        if c is not None:
            L.append(f"| {a} | " + " | ".join(f"{c['n_trainable_at_N10'].get(s_, 0):,}" for s_ in STRATS) + " |")
    if D.get("solver"):
        L += ["", "Numerical solver (`gs_solver_v2`, CPU, same constrained Picard solve as the dataset generator, "
              "diagnostics excluded), median per equilibrium. The solve stops on a TOLERANCE, not a fixed iteration "
              "count: Picard iterations until the relative change of psi is below tol (max 500); the dataset generator "
              "uses tol = 1e-11. A looser tol is timed for reference.", "",
              "| grid | tol | ms/equilibrium | Picard iterations median (min–max) | rel L2 vs stored 129 solve (on its nodes) |",
              "|---|---|---|---|---|"]
        for s_, r in D["solver"].items():
            e = r["rel_l2_vs_stored_129_on_nodes"]
            L.append(f"| {r['grid']}x{r['grid']} | {r['tol']:g} | {r['ms_per_equilibrium']:.1f} | {r['iterations_median']:g} "
                     f"({r['iterations_min']}–{r['iterations_max']}) | " + (f"{100 * e['mean']:.4f}% (mean) |" if e else "– |"))
        L.append(f"\nCPU: {D['host']['cpu']}, torch threads {D['host']['torch_threads']}.")
    if D.get("solver_parallel"):
        L += ["", "Solver throughput with several single-threaded worker processes (wall time of the whole batch / n):", "",
              "| grid | tol | workers | n | ms/equilibrium (throughput) | per solve in a worker (ms, median) | not converged |",
              "|---|---|---|---|---|---|---|"]
        for s_, r in D["solver_parallel"].items():
            L.append(f"| {r['grid']}x{r['grid']} | {r['tol']:g} | {r['workers']} (of {r['cpus_available']} cpus) | {r['n']} | "
                     f"{r['ms_per_equilibrium']:.3f} | {r['per_solve_ms_median_in_workers']:.1f} | {r['n_not_converged']} |")
    if D.get("inference"):
        gpus = sorted({v.get("gpu", "?") for v in D["inference"].values()})
        L.append(f"\nInference GPU: {', '.join(gpus)}; forced despite other GPU users: {D.get('forced', False)}.")
    T.atomic_write(path, lambda fh: fh.write(("\n".join(L) + "\n").encode()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--archs", nargs="+", default=P1_ARCHS)
    ap.add_argument("--seed", type=int, default=0, help="checkpoint used for the inference timing")
    ap.add_argument("--n_infer", type=int, default=2000)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--n_solver", type=int, default=20)
    ap.add_argument("--solver_grids", type=int, nargs="+", default=[129, 33])
    ap.add_argument("--solver_tols", type=float, nargs="+", default=[1e-11, 1e-6],
                    help="Picard tolerances to time (1e-11 = the dataset generator's)")
    ap.add_argument("--solver_workers", type=int, default=0,
                    help="also time the solver as a pool of this many single-threaded processes (throughput; 0 = skip)")
    ap.add_argument("--solver_repeats", type=int, default=5, help="passes over the n equilibria for --solver_workers")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true", help="time inference even if another process uses the GPU (recorded)")
    ap.add_argument("--skip_inference", action="store_true")
    ap.add_argument("--skip_solver", action="store_true", help="skip the single-thread solver timing")
    ap.add_argument("--skip_cost", action="store_true", help="do not read the P1 result JSONs (e.g. on a cluster that only has the checkpoints)")
    ap.add_argument("--out", default=None, help="output JSON (default results/raw/timing_gs_v2.json); the markdown table goes next to it unless --table is given")
    ap.add_argument("--table", default=None)
    args = ap.parse_args(argv)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    out_json = os.path.abspath(args.out) if args.out else os.path.join(T.ROOT, "results", "raw", "timing_gs_v2.json")
    D = json.load(open(out_json)) if os.path.exists(out_json) else {}
    D.update(schema="timing_gs_v2/1", updated=datetime.now(timezone.utc).isoformat(timespec="seconds"), **T.git_info())
    D.setdefault("inference", {})
    D["host"] = dict(hostname=platform.node(), cpu=cpu_model(), torch_threads=torch.get_num_threads(), torch=torch.__version__,
                     cuda=torch.version.cuda, python=platform.python_version(), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                     slurm_partition=os.environ.get("SLURM_JOB_PARTITION"), slurm_cpus=os.environ.get("SLURM_CPUS_PER_TASK"),
                     gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    if not args.skip_inference:
        if device.type == "cuda":
            busy = other_gpu_users()
            if busy and not args.force:
                sys.exit(f"other processes use the visible GPU (pids {busy}); timings would be contaminated (--force to override)")
            D["forced"] = bool(busy)
        for a in args.archs:
            r = time_inference(a, args.seed, device, args.n_infer, args.repeats)
            r["device"] = str(device)
            r["gpu"] = (f"{torch.cuda.get_device_name(0)} (UUID {os.environ.get('CUDA_VISIBLE_DEVICES', '?')}, "
                        f"power limit {gpu_power_limit()})") if device.type == "cuda" else "cpu"
            D["inference"][a] = r
            log(f"{a}: " + ", ".join(f"B={B} {r['ms_per_equilibrium'][str(B)]:.3f} ms/eq" for B in BATCHES))
    if not args.skip_solver:
        D["solver"] = {}
        for tol in args.solver_tols:
            D["solver"].update(time_solver(args.n_solver, args.solver_grids, tol))
    if args.solver_workers:
        D.setdefault("solver_parallel", {})
        for tol in args.solver_tols:
            D["solver_parallel"].update(time_solver_parallel(args.n_solver, args.solver_grids, tol, args.solver_workers, args.solver_repeats))
    if not args.skip_cost:
        D["cost"] = {a: cost_from_json(a) for a in P1_ARCHS}
    blob = json.dumps(T.clean(D), indent=1, allow_nan=False).encode()
    T.atomic_write(out_json, lambda fh: fh.write(blob))
    table = args.table or (os.path.join(T.ROOT, "results", "tables", "p3_cost.md") if args.out is None else os.path.splitext(out_json)[0] + ".md")
    write_table(D, table)
    log(f"wrote {out_json} and {table}")


if __name__ == "__main__":
    main()
