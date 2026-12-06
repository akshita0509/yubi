"""Cash-flow schedule generator.

Rules (documented because they are the usual interview questions):

* Dates are generated **backward from maturity**, each one computed directly from
  maturity (``maturity - k*step months``), never iteratively, so there is no drift.
* The anchor day is maturity's day-of-month, clamped to month length. With
  ``eom=True`` and a month-end maturity, the anchor is "last day of month".
* If the last regular date before issue is not the issue date, the first period is
  a stub. ``stub="short"`` (default) keeps it as its own short period;
  ``stub="long"`` merges it into the following period.
* **Accrual periods use unadjusted dates** (coupon amounts do not change when a
  payment date rolls). Only the *payment date* is business-day adjusted.
* ACT/ACT_ICMA stubs use the notional regular period as reference.
* ``accrual_fraction`` is a float; the Decimal reference path in pricing rebuilds
  coupons from it.
"""
from __future__ import annotations

import calendar as _stdcal
import math
from dataclasses import dataclass
from datetime import date

from .calendars import BusinessDayConvention, Calendar
from .daycount import DayCount, year_fraction

VALID_FREQUENCIES = (1, 2, 4, 12)


@dataclass(frozen=True)
class CashFlow:
    payment_date: date      # business-day adjusted
    accrual_start: date     # unadjusted
    accrual_end: date       # unadjusted
    accrual_fraction: float
    coupon: float
    principal: float

    @property
    def total(self) -> float:
        return self.coupon + self.principal


def _is_last_day_of_month(d: date) -> bool:
    return d.day == _stdcal.monthrange(d.year, d.month)[1]


def _shift_months(anchor_date: date, months: int, anchor_day: int) -> date:
    total = anchor_date.year * 12 + (anchor_date.month - 1) + months
    y, m = divmod(total, 12)
    m += 1
    return date(y, m, min(anchor_day, _stdcal.monthrange(y, m)[1]))


def generate_schedule(
    issue: date,
    maturity: date,
    coupon: float,
    frequency: int,
    day_count: "DayCount | str",
    *,
    face: float = 100.0,
    calendar: "Calendar | None" = None,
    bdc: "BusinessDayConvention | str" = BusinessDayConvention.MODIFIED_FOLLOWING,
    eom: bool = False,
    stub: str = "short",
) -> list[CashFlow]:
    # ---- validation -------------------------------------------------------
    if not issue < maturity:
        raise ValueError(f"maturity ({maturity}) must be after issue ({issue})")
    # written as "not (finite and in range)" so NaN is rejected too (NaN < 0 is False)
    if not (math.isfinite(coupon) and coupon >= 0):
        raise ValueError(f"coupon rate must be finite and >= 0; got {coupon}")
    if not (math.isfinite(face) and face > 0):
        raise ValueError(f"face value must be finite and > 0; got {face}")
    if frequency not in VALID_FREQUENCIES:
        raise ValueError(f"frequency must be one of {VALID_FREQUENCIES}; got {frequency}")
    if stub not in ("short", "long"):
        raise ValueError("stub must be 'short' or 'long'")
    dc = DayCount.parse(day_count)
    bdc = BusinessDayConvention.parse(bdc)
    calendar = calendar or Calendar()

    # ---- unadjusted dates, backward from maturity -------------------------
    step = 12 // frequency
    anchor_day = 31 if (eom and _is_last_day_of_month(maturity)) else maturity.day
    regular = [maturity]            # descending, all > issue
    k = 1
    while True:
        d = _shift_months(maturity, -k * step, anchor_day)
        if d <= issue:
            prev = d                # last regular date on/before issue
            break
        regular.append(d)
        k += 1
    regular.reverse()               # ascending

    has_stub = prev != issue
    long_stub = has_stub and stub == "long" and len(regular) >= 2
    boundaries = [issue] + (regular[1:] if long_stub else regular)

    # ---- build cash flows --------------------------------------------------
    flows: list[CashFlow] = []
    n = len(boundaries) - 1
    for i in range(n):
        s, e = boundaries[i], boundaries[i + 1]
        first = i == 0
        if dc is DayCount.ACT_ACT_ICMA:
            if first and has_stub and long_stub:
                frac = (year_fraction(s, regular[0], dc, ref_start=prev,
                                      ref_end=regular[0], frequency=frequency)
                        + 1.0 / frequency)
            elif first and has_stub:
                frac = year_fraction(s, e, dc, ref_start=prev, ref_end=e,
                                     frequency=frequency)
            else:
                frac = year_fraction(s, e, dc, ref_start=s, ref_end=e,
                                     frequency=frequency)
        else:
            frac = year_fraction(s, e, dc)
        flows.append(CashFlow(
            payment_date=calendar.adjust(e, bdc),
            accrual_start=s,
            accrual_end=e,
            accrual_fraction=frac,
            coupon=face * coupon * frac,
            principal=face if i == n - 1 else 0.0,
        ))
    return flows
