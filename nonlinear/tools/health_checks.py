#!/usr/bin/env python3
"""
Model health checks. Import and call in the L1 smoke test, or run standalone
against a checkpoint.

    from health_checks import preflight, grad_report, dead_layer_report

    ok = preflight(model, batch, loss_fn, targets)
    if not ok:
        raise SystemExit("preflight failed -- do not submit to the cluster")

Every check returns (passed: bool, message: str) and prints a PASS/FAIL line,
so an agent can read the transcript and act without parsing tensors.
"""
from __future__ import annotations

import math

import torch


# --------------------------------------------------------------------------- #
# individual checks
# --------------------------------------------------------------------------- #

def check_output_not_constant(pred: torch.Tensor, tol: float = 1e-6):
    """A constant output is the signature of a dead layer upstream."""
    s = pred.float().std().item()
    ok = s > tol
    return ok, f"output std = {s:.3e} (want >> {tol:g})"


def check_loss_not_at_chance(loss: float, n_classes: int = 2, tol: float = 1e-4):
    """
    BCE pinned at ln(2), or CE at ln(n_classes), means the model is emitting a
    constant and only the output bias is training.
    """
    chance = math.log(n_classes)
    delta = abs(loss - chance)
    ok = delta > tol
    return ok, (f"loss = {loss:.6f}, chance = {chance:.6f}, |delta| = {delta:.2e} "
                f"({'OK' if ok else 'PINNED AT CHANCE -- output is constant'})")


def grad_report(model: torch.nn.Module, ratio_floor: float = 1e-6, verbose=True):
    """
    Report parameters with no gradient or a grad/param ratio so small they are
    effectively frozen. Call AFTER loss.backward().
    """
    missing, frozen, rows = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            missing.append(name)
            rows.append((name, None, p.norm().item(), None))
            continue
        gn, pn = p.grad.norm().item(), p.norm().item()
        ratio = gn / pn if pn > 0 else float("inf")
        rows.append((name, gn, pn, ratio))
        if ratio < ratio_floor:
            frozen.append((name, ratio))

    if verbose:
        print(f"{'parameter':<52} {'|grad|':>11} {'|param|':>11} {'ratio':>10}")
        print("-" * 88)
        for name, gn, pn, ratio in rows:
            g = "NO GRAD" if gn is None else f"{gn:.3e}"
            r = "   --   " if ratio is None else f"{ratio:.2e}"
            flag = ""
            if gn is None:
                flag = "  <-- NOT IN GRAPH"
            elif ratio is not None and ratio < ratio_floor:
                flag = "  <-- FROZEN"
            print(f"{name:<52} {g:>11} {pn:>11.3e} {r:>10}{flag}")

    ok = not missing and not frozen
    msg = []
    if missing:
        msg.append(f"{len(missing)} params NOT IN GRAPH: {missing[:5]}")
    if frozen:
        msg.append(f"{len(frozen)} params effectively FROZEN (ratio<{ratio_floor:g}): "
                   f"{[n for n, _ in frozen[:5]]}")
    return ok, "; ".join(msg) if msg else "all parameters receive usable gradient"


def dead_layer_report(model: torch.nn.Module, x, peak_floor=0.1, dead_ceiling=0.05):
    """
    Call .stats(x) on every submodule that defines it. Any custom layer with an
    exp() envelope should expose stats() -- see the training-diagnostics SKILL.
    """
    results, all_ok = {}, True
    for name, mod in model.named_modules():
        fn = getattr(mod, "stats", None)
        if not callable(fn):
            continue
        try:
            s = fn(x)
        except Exception as e:                       # noqa: BLE001
            print(f"  {name}: stats() raised {type(e).__name__}: {e}")
            all_ok = False
            continue
        results[name] = s
        peak = s.get("peak_mean")
        dead = s.get("dead_frac")
        bad = []
        if peak is not None and peak < peak_floor:
            bad.append(f"peak_mean={peak:.3e} < {peak_floor}")
        if dead is not None and dead > dead_ceiling:
            bad.append(f"dead_frac={dead:.1%} > {dead_ceiling:.0%}")
        if "exponent_min" in s and s["exponent_min"] < -80:
            bad.append(f"exponent_min={s['exponent_min']:.1f} -- exp() UNDERFLOWS in fp32")
        # scale mismatch: two norms that should agree
        if "x_norm" in s and "mu_norm" in s and s["x_norm"] > 0:
            r = s["mu_norm"] / s["x_norm"]
            if not (0.2 < r < 5.0):
                bad.append(f"SCALE MISMATCH mu_norm/x_norm = {r:.2f} (want ~1)")
        status = "FAIL " + "; ".join(bad) if bad else "ok"
        if bad:
            all_ok = False
        print(f"  [{status}] {name}: " +
              ", ".join(f"{k}={v:.4g}" if isinstance(v, (int, float)) else f"{k}={v}"
                        for k, v in s.items()))
    if not results:
        print("  (no submodule exposes stats(); add one to custom layers -- see SKILL.md)")
    return all_ok, f"{len(results)} instrumented layer(s) checked"


def check_amp_safety(model: torch.nn.Module):
    """
    Flag modules whose forward uses sin/cos or large quadratic forms without an
    explicit fp32 region. Heuristic source scan -- advisory, not authoritative.
    """
    import inspect
    risky = []
    for name, mod in model.named_modules():
        try:
            src = inspect.getsource(type(mod).forward)
        except (OSError, TypeError, AttributeError):
            continue
        uses_trig = ("torch.cos" in src) or ("torch.sin" in src)
        guarded = "autocast" in src
        if uses_trig and not guarded:
            risky.append(name)
    ok = not risky
    return ok, ("fp32 guard present where needed" if ok else
                f"sin/cos without autocast(enabled=False) in: {risky[:5]} "
                "-- fp16 has ~3 decimal digits, cos(60.) is noise")


# --------------------------------------------------------------------------- #
# orchestration
# --------------------------------------------------------------------------- #

def preflight(model, batch, loss_fn, targets, n_classes=2, verbose=True):
    """
    Full L1 smoke test. Returns True only if every check passes.
    Run this before ANY cluster submission.
    """
    print("=" * 78)
    print("PREFLIGHT")
    print("=" * 78)
    checks = []

    model.train()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    pred = model(batch) if not isinstance(batch, (tuple, list)) else model(*batch)
    loss = loss_fn(pred, targets)

    checks.append(("finite loss", (torch.isfinite(loss).item(),
                                   f"loss = {loss.item():.6f}")))
    checks.append(("output not constant", check_output_not_constant(pred)))
    checks.append(("loss not at chance", check_loss_not_at_chance(loss.item(), n_classes)))

    print("\n-- dead-layer scan --")
    checks.append(("no dead layers", dead_layer_report(model, batch)))

    loss.backward()
    print("\n-- gradient scan --")
    checks.append(("gradients usable", grad_report(model, verbose=verbose)))

    print("\n-- amp safety --")
    checks.append(("fp32 where required", check_amp_safety(model)))

    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"\n-- peak GPU memory: {peak:.2f} GB (compare to compute-placement estimate)")

    print("\n" + "=" * 78)
    all_ok = True
    for label, (ok, msg) in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {label:<24} {msg}")
        all_ok &= bool(ok)
    print("=" * 78)
    print("PREFLIGHT " + ("PASSED -- safe to submit" if all_ok else
                          "FAILED -- fix before spending cluster allocation"))
    return all_ok


if __name__ == "__main__":
    print(__doc__)
