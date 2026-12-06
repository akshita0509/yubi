"""Macaulay/modified duration, convexity, DV01. (Step 6)

Formulation
-----------
Same substitution as the yield solver: z = ln(1 + y/m), k_j = m * t_j, so that::

    PV_j = CF_j * exp(-k_j z)        P(z) = sum_j PV_j          (dirty price)

and the solver's derivative machinery gives the sums directly::

    S1 = sum k_j   PV_j   = -dP/dz
    S2 = sum k_j^2 PV_j   =  d2P/dz2

Chain rule with dz/dy = 1/(m + y) turns those into yield-space measures::

    Macaulay  D_mac = S1 / (m P)                      (years; PV-weighted mean time)
    Modified  D_mod = -(1/P) dP/dy = S1 / (P (m + y)) = D_mac / (1 + y/m)
    Convexity C     =  (1/P) d2P/dy2 = (S2 + S1) / (P (m + y)^2)      (years^2)
    DV01            = -dP/dy * 1e-4 = D_mod * P * 1e-4

Conventions
-----------
* Everything is evaluated at the *dirty* price. Accrued interest does not depend
  on the yield, so dP/dy is identical for clean and dirty, and DV01 is the same
  either way. D_mod and convexity are ratios to the dirty price (street convention).
* ``y`` is the yield compounded ``compounding`` times a year, as in ``pricing``.
* DV01 is the price fall for a +1bp parallel yield move, in the units of the cash
  flows (face 100 -> per 100 face). It is positive for a long position.
* Second-order estimate: dP ~ -D_mod * P * dy + 0.5 * C * P * dy^2.

``fd_risk_from_times`` computes the same quantities by central-difference bumping of
the price function. It is the independent check for the analytic formulas, and is
the right tool for any future instrument that has no closed-form derivative.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from .daycount import DayCount
from .pricing import _check_rate, cashflow_times, dirty_price_from_times
from .schedule import CashFlow
from .yield_solver import solve_yield

BP = 1e-4


@dataclass(frozen=True)
class RiskResult:
    dirty: float
    macaulay: float      # years
    modified: float      # years
    convexity: float     # years^2
    dv01: float          # price units per +1bp

    def price_change(self, dy: float) -> float:
        """Second-order (duration + convexity) estimate of the dirty price change for a yield shift dy."""
        return -self.modified * self.dirty * dy + 0.5 * self.convexity * self.dirty * dy * dy


def risk_from_times(times: list[tuple[float, float]], y: float, compounding: int) -> RiskResult:
    """Risk measures for [(amount, t_years)] at yield ``y``."""
    _check_rate(y, compounding)
    if not times:
        raise ValueError("no cash flows")
    m = compounding
    z = math.log1p(y / m)
    pv = [a * math.exp(-m * t * z) for a, t in times]
    k = [m * t for _, t in times]
    p = math.fsum(pv)
    if not (math.isfinite(p) and p > 0.0):
        raise ValueError(f"price is not positive and finite at yield {y}")
    s1 = math.fsum(kj * x for kj, x in zip(k, pv))
    s2 = math.fsum(kj * kj * x for kj, x in zip(k, pv))
    d_mac = s1 / (m * p)
    d_mod = s1 / (p * (m + y))
    conv = (s2 + s1) / (p * (m + y) ** 2)
    return RiskResult(dirty=p, macaulay=d_mac, modified=d_mod, convexity=conv,
                      dv01=d_mod * p * BP)


def risk(flows: list[CashFlow], settlement: date, y: float, day_count: "DayCount | str",
         compounding: int) -> RiskResult:
    """Risk measures of a bond at yield ``y`` for the given settlement date."""
    return risk_from_times(cashflow_times(flows, settlement, day_count), y, compounding)


def risk_from_clean(flows: list[CashFlow], settlement: date, clean_price: float,
                    day_count: "DayCount | str", compounding: int) -> RiskResult:
    """Risk measures at the yield implied by a clean price (solves YTM first)."""
    y = solve_yield(flows, settlement, clean_price, day_count, compounding).ytm
    return risk(flows, settlement, y, day_count, compounding)


def fd_risk_from_times(times: list[tuple[float, float]], y: float, compounding: int,
                       h: float = BP) -> RiskResult:
    """Same measures by central-difference bumping of the yield by +/- h.

    D_eff = (P- - P+) / (2 h P),  C_eff = (P+ + P- - 2P) / (h^2 P).
    Macaulay is recovered as D_mod * (1 + y/m). Error is O(h^2) truncation plus
    O(eps / h^2) rounding; the default h = 1bp balances them near 1e-8 relative.
    """
    if not h > 0.0:
        raise ValueError("bump size h must be positive")
    p0 = dirty_price_from_times(times, y, compounding)
    pu = dirty_price_from_times(times, y + h, compounding)
    pd = dirty_price_from_times(times, y - h, compounding)
    d_mod = (pd - pu) / (2.0 * h * p0)
    conv = (pu + pd - 2.0 * p0) / (h * h * p0)
    return RiskResult(dirty=p0, macaulay=d_mod * (1.0 + y / compounding), modified=d_mod,
                      convexity=conv, dv01=(pd - pu) / (2.0 * h) * BP)
