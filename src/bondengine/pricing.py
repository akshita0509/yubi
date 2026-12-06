"""Dirty price, accrued interest, clean price.

Formulation
-----------
For settlement S inside the coupon period [a_k, a_{k+1}) the remaining cash flows
are CF_k, CF_{k+1}, ... with time-to-cash-flow (in years, on the bond's day-count)::

    t_k     = accrual_fraction_k * (1 - elapsed_ratio)     # rest of current period
    t_{j+1} = t_j + accrual_fraction_{j+1}

    dirty(y) = sum_j CF_j * (1 + y/m) ** (-m * t_j)         # m = compounding freq
    accrued  = coupon_k * elapsed_ratio
    clean    = dirty - accrued

For regular periods ``accrual_fraction = 1/f`` so the exponents are ``w, w+1, ...``
-- exactly the ICMA/street convention. Stubs are discounted over their true length.

Conventions & assumptions (state these in SUBMISSION.md):
* A settlement date equal to a coupon (accrual-end) date means that coupon has
  been paid: accrued = 0 and that flow is excluded.
* Discounting uses accrual (unadjusted) time; the delay of a holiday-adjusted
  payment date is ignored.
* ``elapsed_ratio`` for ACT/ACT_ICMA is actual days elapsed / actual days in the
  period (exact for regular periods and short stubs; day-proportional for long stubs).
* ``price_decimal`` is the reference path: the same cash flows and times, but
  discounting and summation at 50 significant digits. It isolates floating-point
  error; day-count logic is verified separately by exact textbook tests.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext

from .daycount import DayCount, days_actual, year_fraction
from .schedule import CashFlow

VALID_COMPOUNDING = (1, 2, 4, 12)
DECIMAL_PRECISION = 50


@dataclass(frozen=True)
class PriceResult:
    dirty: float
    accrued: float
    clean: float


@dataclass(frozen=True)
class PriceResultDecimal:
    dirty: Decimal
    accrued: Decimal
    clean: Decimal


# --------------------------------------------------------------------------- periods
def locate_period(flows: list[CashFlow], settlement: date) -> int:
    """Index of the coupon period containing ``settlement`` (accrual_start <= S < accrual_end)."""
    if not flows:
        raise ValueError("empty cash-flow schedule")
    if settlement < flows[0].accrual_start:
        raise ValueError(f"settlement {settlement} is before issue {flows[0].accrual_start}")
    if settlement >= flows[-1].accrual_end:
        raise ValueError(f"settlement {settlement} is on or after maturity {flows[-1].accrual_end}")
    for i, cf in enumerate(flows):
        if settlement < cf.accrual_end:
            return i
    raise AssertionError("unreachable")  # pragma: no cover


def elapsed_ratio(cf: CashFlow, settlement: date, day_count: "DayCount | str") -> float:
    """Fraction (0..1) of cf's accrual period elapsed at settlement."""
    dc = DayCount.parse(day_count)
    if settlement <= cf.accrual_start:
        return 0.0
    if dc is DayCount.ACT_ACT_ICMA:
        return days_actual(cf.accrual_start, settlement) / days_actual(cf.accrual_start, cf.accrual_end)
    if cf.accrual_fraction == 0:
        return 0.0
    r = year_fraction(cf.accrual_start, settlement, dc) / cf.accrual_fraction
    return min(max(r, 0.0), 1.0)


def accrued_interest(flows: list[CashFlow], settlement: date,
                     day_count: "DayCount | str") -> float:
    i = locate_period(flows, settlement)
    return flows[i].coupon * elapsed_ratio(flows[i], settlement, day_count)


def cashflow_times(flows: list[CashFlow], settlement: date,
                   day_count: "DayCount | str") -> list[tuple[float, float]]:
    """[(amount, t_years)] for every cash flow still to be received at settlement."""
    i = locate_period(flows, settlement)
    ratio = elapsed_ratio(flows[i], settlement, day_count)
    t = flows[i].accrual_fraction * (1.0 - ratio)
    out = [(flows[i].total, t)]
    for cf in flows[i + 1:]:
        t += cf.accrual_fraction
        out.append((cf.total, t))
    return out


# --------------------------------------------------------------------------- discounting
def _check_rate(y: float, compounding: int) -> None:
    if compounding not in VALID_COMPOUNDING:
        raise ValueError(f"compounding must be one of {VALID_COMPOUNDING}; got {compounding}")
    if not math.isfinite(y):
        raise ValueError("yield must be finite")
    if 1.0 + y / compounding <= 0.0:
        raise ValueError(f"yield {y} too negative for compounding {compounding} (needs y > -{compounding})")


def dirty_price_from_times(times: list[tuple[float, float]], y: float, compounding: int) -> float:
    _check_rate(y, compounding)
    base = 1.0 + y / compounding
    return math.fsum(amount * base ** (-compounding * t) for amount, t in times)


def dirty_price_decimal_from_times(times: list[tuple[float, float]], y: float,
                                   compounding: int) -> Decimal:
    _check_rate(y, compounding)
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        m = Decimal(compounding)
        base = Decimal(1) + Decimal(y) / m
        total = Decimal(0)
        for amount, t in times:
            total += Decimal(amount) * base ** (-(m * Decimal(t)))
        return +total


# --------------------------------------------------------------------------- public API
def price(flows: list[CashFlow], settlement: date, y: float, day_count: "DayCount | str",
          compounding: int) -> PriceResult:
    """Float path: dirty, accrued and clean price for yield ``y`` (decimal, e.g. 0.065)."""
    times = cashflow_times(flows, settlement, day_count)
    dirty = dirty_price_from_times(times, y, compounding)
    accrued = accrued_interest(flows, settlement, day_count)
    return PriceResult(dirty=dirty, accrued=accrued, clean=dirty - accrued)


def price_decimal(flows: list[CashFlow], settlement: date, y: float,
                  day_count: "DayCount | str", compounding: int) -> PriceResultDecimal:
    """Reference path: same inputs, 50-digit Decimal discounting and summation."""
    times = cashflow_times(flows, settlement, day_count)
    dirty = dirty_price_decimal_from_times(times, y, compounding)
    i = locate_period(flows, settlement)
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        accrued = Decimal(flows[i].coupon) * Decimal(elapsed_ratio(flows[i], settlement, day_count))
        return PriceResultDecimal(dirty=dirty, accrued=accrued, clean=dirty - accrued)
