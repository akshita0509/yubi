"""Throughput / latency benchmark. (Step 12)

    make bench                                   # inside the Docker image
    PYTHONPATH=src python benchmarks/bench.py    # locally
    options: --n 20000 --seed 12345 --repeats 20 --json results.json

What is measured (all on the same deterministic book of random term sheets):

  scalar   one bond at a time through the public scalar API
             cold = build the schedule, then price + risk      (what a first call costs)
             warm = schedule already built, price + risk       (re-marking a static book)
             solve = yield from clean price (Newton, Brent fallback)
  batch    the NumPy engine on the whole book
             pack cold = generate every schedule + pack        (Python, per bond)
             pack warm = pack from cached schedules            (the daily re-mark)
             kernels   = price / risk / yield solve over the packed book
  scaling  kernel latency vs batch size (1 ... N): p50 / p99 over repeated calls
  solver   Newton iteration counts (batch and scalar), fallback / failure counts
  check    batch vs scalar agreement on this book, so a fast wrong answer cannot pass

Per-bond latencies (scalar) are timed bond by bond; batch latencies are per call over `--repeats`
repeats (p99 of 20 repeats is effectively the max: raise --repeats for a tighter tail).
Garbage collection is paused inside timed sections. Wall-clock numbers depend on the machine:
the header records it, so quote the numbers together with it.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import platform
import random
import sys
import time
from datetime import date, timedelta

import numpy as np

try:
    import bondengine  # noqa: F401
except ImportError:                                   # running from a checkout without PYTHONPATH
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from bondengine.batch import (FAILED, FALLBACK_OK, NEWTON_OK, pack_bonds, price_batch,   # noqa: E402
                              risk_batch, solve_yield_batch)
from bondengine.models import Bond                                                       # noqa: E402
from bondengine.pricing import price                                                     # noqa: E402
from bondengine.risk import risk                                                         # noqa: E402
from bondengine.yield_solver import YieldSolverError, solve_yield                        # noqa: E402

SETTLEMENT = date(2026, 12, 7)        # the whole book is valued on one date, like a daily mark
DEFAULT_SEED = 12345


# --------------------------------------------------------------------------- dataset
def make_sheets(n: int, seed: int = DEFAULT_SEED) -> list[dict]:
    """Random but reproducible term sheets: same (n, seed) -> same book on any machine."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        f = rng.choice([1, 2, 2, 2, 4, 12])
        issue = date(rng.randint(2016, 2026), rng.randint(1, 12), rng.randint(1, 28))
        if issue >= SETTLEMENT:
            issue = SETTLEMENT - timedelta(days=rng.randint(30, 400))
        maturity = SETTLEMENT + timedelta(days=rng.randint(60, 365 * 30))
        out.append(dict(
            id=f"S{i}", face=100.0, frequency=f,
            coupon=0.0 if rng.random() < 0.1 else round(rng.uniform(0.01, 0.12), 4),
            issue=issue.isoformat(), maturity=maturity.isoformat(),
            day_count=rng.choices(["30/360US", "ACT/365F", "ACT/ACT_ICMA", "ACT/360"], [4, 3, 3, 1])[0],
            bdc=rng.choice(["ModifiedFollowing", "Following", "Unadjusted"]),
            eom=rng.random() < 0.2, stub=rng.choice(["short", "short", "long"]),
            settlement=SETTLEMENT.isoformat(), **{"yield": round(rng.uniform(-0.005, 0.15), 6)}))
    return out


# --------------------------------------------------------------------------- helpers
@contextlib.contextmanager
def no_gc():
    was = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        if was:
            gc.enable()


def ns() -> int:
    return time.perf_counter_ns()


def pcts(values_ns) -> dict:
    a = np.asarray(values_ns, dtype=float)
    return {"p50": float(np.percentile(a, 50)), "p99": float(np.percentile(a, 99)),
            "mean": float(a.mean()), "max": float(a.max()), "n": int(a.size)}


def fmt_t(x_ns: float) -> str:
    if x_ns >= 1e9:
        return f"{x_ns / 1e9:7.2f} s "
    if x_ns >= 1e6:
        return f"{x_ns / 1e6:7.2f} ms"
    if x_ns >= 1e3:
        return f"{x_ns / 1e3:7.1f} us"
    return f"{x_ns:7.0f} ns"


def environment() -> dict:
    cpu = platform.processor() or platform.machine()
    ram = None
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal"):
                    ram = int(line.split()[1]) / 1024 / 1024
                    break
    except OSError:
        pass
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:
        cores = os.cpu_count()
    import scipy
    return {"cpu": cpu, "cores_available": cores, "ram_gib": None if ram is None else round(ram, 1),
            "os": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "blas": _blas_name()}


def _blas_name() -> str:
    try:
        cfg = np.show_config(mode="dicts")
        return cfg["Build Dependencies"]["blas"]["name"]
    except Exception:
        return "n/a"


def timed_calls(fn, repeats: int) -> dict:
    fn()                                              # warm-up
    samples = []
    with no_gc():
        for _ in range(repeats):
            t0 = ns()
            fn()
            samples.append(ns() - t0)
    return pcts(samples)


# --------------------------------------------------------------------------- benchmark
def run(n: int, seed: int, repeats: int) -> dict:
    res: dict = {"env": environment(), "dataset": {"n": n, "seed": seed, "settlement": SETTLEMENT.isoformat()}}
    sheets = make_sheets(n, seed)
    bonds = [Bond.from_dict(s) for s in sheets]
    comp = [b.frequency for b in bonds]
    yld = np.array([s["yield"] for s in sheets])
    ds = res["dataset"]
    ds["frequency_mix"] = {str(f): comp.count(f) for f in (1, 2, 4, 12)}
    ds["zero_coupon_pct"] = round(100 * sum(b.coupon == 0 for b in bonds) / n, 1)

    # ---- scalar, per bond
    cold, flows_all = [], []
    r_price, r_mod, r_conv = [], [], []
    with no_gc():
        for b, y in zip(bonds, yld):
            t0 = ns()
            fl = b.cash_flows()
            pr = price(fl, SETTLEMENT, float(y), b.day_count, b.frequency)
            rk = risk(fl, SETTLEMENT, float(y), b.day_count, b.frequency)
            cold.append(ns() - t0)
            flows_all.append(fl)
            r_price.append(pr.dirty); r_mod.append(rk.modified); r_conv.append(rk.convexity)
    ds["mean_cash_flows_per_bond"] = round(float(np.mean([len(f) for f in flows_all])), 1)
    warm = []
    with no_gc():
        for b, fl, y in zip(bonds, flows_all, yld):
            t0 = ns()
            price(fl, SETTLEMENT, float(y), b.day_count, b.frequency)
            risk(fl, SETTLEMENT, float(y), b.day_count, b.frequency)
            warm.append(ns() - t0)
    scalar_clean = np.array([price(fl, SETTLEMENT, float(y), b.day_count, b.frequency).clean
                             for b, fl, y in zip(bonds, flows_all, yld)])
    solve_lat, s_iters, s_methods, s_ytm, s_failed = [], [], {"newton": 0, "brent": 0}, np.full(n, np.nan), 0
    with no_gc():
        for i, (b, fl) in enumerate(zip(bonds, flows_all)):
            t0 = ns()
            try:
                r = solve_yield(fl, SETTLEMENT, float(scalar_clean[i]), b.day_count, b.frequency)
            except YieldSolverError:
                s_failed += 1
                continue
            solve_lat.append(ns() - t0)
            s_iters.append(r.iterations); s_methods[r.method] += 1; s_ytm[i] = r.ytm
    res["scalar"] = {"cold_price_risk": pcts(cold), "warm_price_risk": pcts(warm), "solve": pcts(solve_lat),
                     "cold_total_s": sum(cold) / 1e9, "warm_total_s": sum(warm) / 1e9,
                     "solve_total_s": sum(solve_lat) / 1e9}

    # ---- batch
    t_pack_cold = timed_calls(lambda: pack_bonds(bonds, SETTLEMENT, comp), max(3, repeats // 5))
    t_pack_warm = timed_calls(lambda: pack_bonds(bonds, SETTLEMENT, comp, schedules=flows_all), repeats)
    P = pack_bonds(bonds, SETTLEMENT, comp, schedules=flows_all)
    t_price = timed_calls(lambda: price_batch(P, yld), repeats)
    t_risk = timed_calls(lambda: risk_batch(P, yld), repeats)
    clean = price_batch(P, yld).clean
    t_solve = timed_calls(lambda: solve_yield_batch(P, clean), max(3, repeats // 2))
    sb = solve_yield_batch(P, clean)
    res["batch"] = {"pack_cold": t_pack_cold, "pack_warm": t_pack_warm, "price": t_price,
                    "risk": t_risk, "solve": t_solve, "flows_total": int(P.amounts.size)}

    # ---- latency vs batch size (kernels: price + risk on prepacked slices)
    sizes = sorted({s for s in (1, 10, 100, 1_000, 10_000, n) if s <= n})
    scaling = {}
    for size in sizes:
        sub, ys = P.slice(0, size), yld[:size]
        reps = max(repeats, min(2000, 200_000 // size))
        scaling[size] = timed_calls(lambda: (price_batch(sub, ys), risk_batch(sub, ys)), reps)
    res["scaling"] = scaling

    # ---- solver iterations
    it_b = sb.iterations[sb.status == NEWTON_OK]
    res["solver"] = {
        "batch_newton_iters": {"mean": float(it_b.mean()), "p50": float(np.percentile(it_b, 50)),
                               "p99": float(np.percentile(it_b, 99)), "max": int(it_b.max())},
        "batch_status": {"newton": int((sb.status == NEWTON_OK).sum()),
                         "fallback": int((sb.status == FALLBACK_OK).sum()),
                         "failed": int((sb.status == FAILED).sum())},
        "scalar_iters": {"mean": float(np.mean(s_iters)), "p50": float(np.percentile(s_iters, 50)),
                         "p99": float(np.percentile(s_iters, 99)), "max": int(np.max(s_iters))},
        "scalar_methods": s_methods, "scalar_failed": s_failed,
    }

    # ---- agreement
    rb = risk_batch(P, yld)
    ok = sb.status != FAILED
    res["agreement"] = {
        "max_rel_diff_dirty": float(np.max(np.abs(price_batch(P, yld).dirty - np.array(r_price)) / np.abs(r_price))),
        "max_rel_diff_modified": float(np.max(np.abs(rb.modified - np.array(r_mod)) / np.abs(r_mod))),
        "max_rel_diff_convexity": float(np.max(np.abs(rb.convexity - np.array(r_conv)) / np.abs(r_conv))),
        "max_abs_diff_ytm_vs_scalar": float(np.nanmax(np.abs(sb.ytm[ok] - s_ytm[ok]))) if ok.any() else math.nan,
        "max_abs_ytm_roundtrip_error": float(np.nanmax(np.abs(sb.ytm[ok] - yld[ok]))) if ok.any() else math.nan,
    }
    return res


# --------------------------------------------------------------------------- report
def bps(n_bonds: int, t_ns: float) -> str:
    return f"{n_bonds / (t_ns / 1e9):>12,.0f}"


def report(r: dict) -> str:
    e, d, n = r["env"], r["dataset"], r["dataset"]["n"]
    sc, ba, so, ag = r["scalar"], r["batch"], r["solver"], r["agreement"]
    L = []
    L += ["=" * 86, "Bond engine benchmark", "=" * 86,
          f"CPU      : {e['cpu']}  ({e['cores_available']} core(s) available)",
          f"RAM / OS : {e['ram_gib']} GiB / {e['os']}",
          f"Software : Python {e['python']}, NumPy {e['numpy']} (BLAS: {e['blas']}), SciPy {e['scipy']}",
          f"Dataset  : {n:,} random term sheets, seed {d['seed']}, all valued on {d['settlement']};",
          f"           frequency mix {d['frequency_mix']}, {d['zero_coupon_pct']}% zero-coupon, "
          f"{d['mean_cash_flows_per_bond']} cash flows/bond on average ({ba['flows_total']:,} total)",
          "", "Throughput (single core, bonds per second)", "-" * 86,
          f"{'path':<46}{'bonds/s':>12}{'p50':>12}{'p99':>12}   (latency per bond)"]
    s_cold, s_warm, s_sol = sc["cold_price_risk"], sc["warm_price_risk"], sc["solve"]
    L.append(f"{'scalar  schedule+price+risk   (cold)':<46}{bps(n, sc['cold_total_s'] * 1e9)}"
             f"{fmt_t(s_cold['p50']):>12}{fmt_t(s_cold['p99']):>12}")
    L.append(f"{'scalar  price+risk, schedules cached (warm)':<46}{bps(n, sc['warm_total_s'] * 1e9)}"
             f"{fmt_t(s_warm['p50']):>12}{fmt_t(s_warm['p99']):>12}")
    L.append(f"{'scalar  yield solve from clean price':<46}{bps(s_sol['n'], sc['solve_total_s'] * 1e9)}"
             f"{fmt_t(s_sol['p50']):>12}{fmt_t(s_sol['p99']):>12}")
    L.append("")
    L.append(f"{'path':<46}{'bonds/s':>12}{'p50':>12}{'p99':>12}   (latency per call, whole book)")
    cold_e2e = ba["pack_cold"]["p50"] + ba["price"]["p50"] + ba["risk"]["p50"]
    warm_e2e = ba["pack_warm"]["p50"] + ba["price"]["p50"] + ba["risk"]["p50"]
    L.append(f"{'batch   pack, schedules generated (cold)':<46}{bps(n, ba['pack_cold']['p50'])}"
             f"{fmt_t(ba['pack_cold']['p50']):>12}{fmt_t(ba['pack_cold']['p99']):>12}")
    L.append(f"{'batch   pack, schedules cached (warm)':<46}{bps(n, ba['pack_warm']['p50'])}"
             f"{fmt_t(ba['pack_warm']['p50']):>12}{fmt_t(ba['pack_warm']['p99']):>12}")
    for name, key in (("batch   kernel: price", "price"), ("batch   kernel: risk (dur/convexity/DV01)", "risk"),
                      ("batch   kernel: yield solve", "solve")):
        L.append(f"{name:<46}{bps(n, ba[key]['p50'])}{fmt_t(ba[key]['p50']):>12}{fmt_t(ba[key]['p99']):>12}")
    L.append(f"{'batch   END-TO-END cold  (pack+price+risk)':<46}{bps(n, cold_e2e)}{fmt_t(cold_e2e):>12}")
    L.append(f"{'batch   END-TO-END warm  (pack+price+risk)':<46}{bps(n, warm_e2e)}{fmt_t(warm_e2e):>12}")
    L += ["", "Speed-up vs scalar", "-" * 86,
          f"  price+risk kernel   {sc['warm_total_s'] * 1e9 / (ba['price']['p50'] + ba['risk']['p50']):6.1f}x   "
          f"(scalar warm vs batch price+risk kernels)",
          f"  end-to-end, warm    {sc['warm_total_s'] * 1e9 / warm_e2e:6.1f}x   (scalar warm vs batch warm)",
          f"  end-to-end, cold    {sc['cold_total_s'] * 1e9 / cold_e2e:6.1f}x   "
          f"(schedule generation dominates: ~{100 * (1 - sc['warm_total_s'] / sc['cold_total_s']):.0f}% of the cold scalar cost)",
          f"  yield solve         {sc['solve_total_s'] * 1e9 / ba['solve']['p50']:6.1f}x",
          "", "Kernel latency vs batch size (price + risk, prepacked)", "-" * 86,
          f"{'size':>9}{'p50':>12}{'p99':>12}{'bonds/s @p50':>16}{'calls timed':>14}"]
    for size, s in r["scaling"].items():
        L.append(f"{int(size):>9,}{fmt_t(s['p50']):>12}{fmt_t(s['p99']):>12}{bps(int(size), s['p50']):>16}{s['n']:>14,}")
    nb, sb_ = so["batch_newton_iters"], so["scalar_iters"]
    L += ["", "Solver iterations", "-" * 86,
          f"  batch Newton   mean {nb['mean']:.2f}  p50 {nb['p50']:.0f}  p99 {nb['p99']:.0f}  max {nb['max']}   "
          f"status {so['batch_status']}",
          f"  scalar solver  mean {sb_['mean']:.2f}  p50 {sb_['p50']:.0f}  p99 {sb_['p99']:.0f}  max {sb_['max']}   "
          f"methods {so['scalar_methods']}, no-yield cases {so['scalar_failed']}",
          "", "Agreement (batch vs scalar on this book)", "-" * 86,
          f"  dirty price   max rel diff {ag['max_rel_diff_dirty']:.2e}",
          f"  mod. duration max rel diff {ag['max_rel_diff_modified']:.2e}   "
          f"convexity max rel diff {ag['max_rel_diff_convexity']:.2e}",
          f"  yield         max abs diff vs scalar {ag['max_abs_diff_ytm_vs_scalar']:.2e}   "
          f"max round-trip error {ag['max_abs_ytm_roundtrip_error']:.2e}",
          "", "How to read this", "-" * 86,
          "  * The kernels (price / risk / solve over a packed book) are NumPy and run at millions of",
          "    bonds/s; they are what you pay for each extra yield scenario on an already-packed book.",
          "  * End-to-end, building the inputs is plain Python (schedule generation, then per-bond times",
          "    and accrued interest) and dominates, so the batch path is only modestly faster than scalar",
          "    there. Reuse schedules and packed books across scenarios to get the kernel speed.",
          "  * Throughput is one core. NumPy releases the GIL, so kernels can be sliced across threads.",
          "=" * 86]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=20_000, help="number of bonds (default 20000)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--repeats", type=int, default=20, help="repeats per batch timing (default 20)")
    ap.add_argument("--json", metavar="PATH", help="also write all numbers to this JSON file")
    a = ap.parse_args(argv)
    if a.n < 10 or a.repeats < 2:
        ap.error("need --n >= 10 and --repeats >= 2")
    res = run(a.n, a.seed, a.repeats)
    print(report(res))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
