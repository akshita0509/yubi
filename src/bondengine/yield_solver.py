"""Yield-to-maturity solver: Newton-Raphson with a Brent (bracketed) fallback.

Formulation
-----------
Given a clean price, dirty target = clean + accrued. Substitute z = ln(1 + y/m)
(m = compounding frequency, y = yield). Then::

    P(z)  = sum_j CF_j * exp(-m * t_j * z)          # dirty price
    P'(z) = -m * sum_j t_j * CF_j * exp(-m t_j z)   # = -m * D_mac * P
    y     = m * (exp(z) - 1)

Why z instead of y?
* The domain is the whole real line (no y > -m boundary to guard).
* P is strictly decreasing and convex in z, so a root exists iff the target
  exceeds the cash due at t = 0, and it is unique.

Why Newton starts safely
------------------------
Let T = sum(CF), tbar = sum(CF_j t_j)/T. Jensen's inequality gives
P(z) >= T * exp(-m*tbar*z). The starting point z0 = ln(T/P_target)/(m*tbar) therefore
has P(z0) >= target, i.e. it lies LEFT of the root. For a convex decreasing function
Newton iterates from the left rise monotonically to the root and never overshoot.

Brent fallback (bracket + inverse quadratic/secant/bisection) is used if Newton
produces a non-finite value, hits a zero derivative, or exceeds its iteration cap.
It is guaranteed to converge because the bracket always contains the root.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Callable

from .daycount import DayCount
from .pricing import (
    VALID_COMPOUNDING, accrued_interest, cashflow_times, dirty_price_from_times,
)
from .schedule import CashFlow

_EPS = 2.220446049250313e-16


class YieldSolverError(ValueError):
    """Raised when no yield exists or the solver cannot converge."""


@dataclass(frozen=True)
class YieldResult:
    ytm: float          # decimal, e.g. 0.065
    iterations: int
    method: str         # "newton" | "brent"
    residual: float     # price(ytm) - target, in price units


# --------------------------------------------------------------------------- Brent
def _brent(f: Callable[[float], float], a: float, b: float, fa: float, fb: float,
           xtol: float, maxiter: int) -> tuple[float, int]:
    """Brent-Dekker root finder on a sign-changing bracket [a, b]."""
    if (fa < 0) == (fb < 0) and fa != 0.0 and fb != 0.0:
        raise YieldSolverError("Brent: root is not bracketed")
    if abs(fa) < abs(fb):
        a, b, fa, fb = b, a, fb, fa
    c, fc = a, fa
    d = c
    mflag = True
    for i in range(1, maxiter + 1):
        if fb == 0.0 or abs(b - a) <= xtol + 4 * _EPS * abs(b):
            return b, i
        if fa != fc and fb != fc:      # inverse quadratic interpolation
            s = (a * fb * fc / ((fa - fb) * (fa - fc))
                 + b * fa * fc / ((fb - fa) * (fb - fc))
                 + c * fa * fb / ((fc - fa) * (fc - fb)))
        else:                          # secant
            s = b - fb * (b - a) / (fb - fa)
        lo, hi = sorted(((3 * a + b) / 4, b))
        if (not (lo < s < hi)
                or (mflag and abs(s - b) >= abs(b - c) / 2)
                or (not mflag and abs(s - b) >= abs(c - d) / 2)
                or (mflag and abs(b - c) < xtol)
                or (not mflag and abs(c - d) < xtol)):
            s = (a + b) / 2            # bisection
            mflag = True
        else:
            mflag = False
        fs = f(s)
        d, c, fc = c, b, fb
        if (fa < 0) != (fs < 0):
            b, fb = s, fs
        else:
            a, fa = s, fs
        if abs(fa) < abs(fb):
            a, b, fa, fb = b, a, fb, fa
    raise YieldSolverError(f"Brent did not converge in {maxiter} iterations")


def _bracket(g: Callable[[float], float], z0: float) -> tuple[float, float, float, float]:
    """Find [a, b] with g(a) >= 0 >= g(b); g is decreasing."""
    a, fa = z0, g(z0)
    if not math.isfinite(fa):
        raise YieldSolverError("price overflow while bracketing the yield")
    step = 0.05
    if fa < 0:                          # too far right: walk left
        b, fb = a, fa
        for _ in range(200):
            a = b - step
            fa = g(a)
            if not math.isfinite(fa):
                raise YieldSolverError("price overflow while bracketing the yield")
            if fa >= 0:
                return a, b, fa, fb
            b, fb = a, fa
            step *= 2
        raise YieldSolverError("could not bracket the yield (lower side)")
    for _ in range(200):                # walk right
        b = a + step
        fb = g(b)
        if fb <= 0:
            return a, b, fa, fb
        a, fa = b, fb
        step *= 2
    raise YieldSolverError("could not bracket the yield (upper side)")


# --------------------------------------------------------------------------- solver
def solve_yield_from_times(times: list[tuple[float, float]], dirty_target: float,
                           compounding: int, *, tol: float = 1e-13,
                           max_newton_iter: int = 50, max_brent_iter: int = 300,
                           method: str = "auto") -> YieldResult:
    """Solve for the yield given [(amount, t_years)] and a dirty price.

    method: "auto" (Newton, then Brent), "newton" (no fallback), "brent" (bracket only).
    """
    if compounding not in VALID_COMPOUNDING:
        raise ValueError(f"compounding must be one of {VALID_COMPOUNDING}; got {compounding}")
    if method not in ("auto", "newton", "brent"):
        raise ValueError("method must be 'auto', 'newton' or 'brent'")
    if not math.isfinite(dirty_target) or dirty_target <= 0:
        raise YieldSolverError(f"dirty price must be positive and finite; got {dirty_target}")

    m = compounding
    amounts = [a for a, _ in times]
    mt = [m * t for _, t in times]
    total = math.fsum(amounts)
    due_now = math.fsum(a for a, t in times if t == 0.0)
    if all(t == 0.0 for _, t in times):
        raise YieldSolverError("all cash flows are due at settlement: yield is undefined")
    if dirty_target <= due_now:
        raise YieldSolverError(
            f"dirty price {dirty_target} <= cash due at settlement {due_now}: "
            "no finite yield exists")

    def g(z: float) -> float:
        try:
            return math.fsum(a * math.exp(-k * z) for a, k in zip(amounts, mt)) - dirty_target
        except OverflowError:
            return math.inf

    def g_dg(z: float) -> tuple[float, float]:
        try:
            terms = [a * math.exp(-k * z) for a, k in zip(amounts, mt)]
        except OverflowError:
            return math.inf, math.nan
        return (math.fsum(terms) - dirty_target,
                -math.fsum(k * x for k, x in zip(mt, terms)))

    # Jensen starting point (always left of the root)
    tbar = math.fsum(a * t for a, t in times) / total
    z0 = math.log(total / dirty_target) / (m * tbar)

    z, iters, used = None, 0, ""
    if method in ("auto", "newton"):
        zz = z0
        for i in range(1, max_newton_iter + 1):
            gv, dg = g_dg(zz)
            if not (math.isfinite(gv) and math.isfinite(dg)) or dg == 0.0:
                break
            step = gv / dg
            zz -= step
            if not math.isfinite(zz):
                break
            if abs(step) <= tol + 4 * _EPS * abs(zz):
                z, iters, used = zz, i, "newton"
                break
        if z is None and method == "newton":
            raise YieldSolverError("Newton-Raphson did not converge")
    if z is None:
        a, b, fa, fb = _bracket(g, z0)
        z, iters = _brent(g, a, b, fa, fb, xtol=1e-15, maxiter=max_brent_iter)
        used = "brent"

    y = m * math.expm1(z)
    if not math.isfinite(y):
        raise YieldSolverError("yield is not representable (price too close to cash due now)")
    residual = dirty_price_from_times(times, y, m) - dirty_target
    if abs(residual) > 1e-8 * max(1.0, dirty_target):
        raise YieldSolverError(f"solver stopped with price residual {residual:.3e}")
    return YieldResult(ytm=y, iterations=iters, method=used, residual=residual)


def solve_yield(flows: list[CashFlow], settlement: date, clean_price: float,
                day_count: "DayCount | str", compounding: int, **kw) -> YieldResult:
    """Yield to maturity from a clean price."""
    dirty = clean_price + accrued_interest(flows, settlement, day_count)
    times = cashflow_times(flows, settlement, day_count)
    return solve_yield_from_times(times, dirty, compounding, **kw)
