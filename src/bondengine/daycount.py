"""Day-count conventions.

Public API
----------
``days(start, end, dc)``         -> accrual day count (int)
``year_fraction(start, end, dc)`` -> year fraction (float)

Conventions
-----------
30/360BOND   30/360 Bond Basis (ISDA 2006 "30/360"): no February rules.
30/360US     30U/360 (NASD/US): adds the end-of-February rules.
30E/360      Eurobond basis: both days capped at 30.
ACT/360      actual days / 360
ACT/365F     actual days / 365 (fixed, ignores leap years)
ACT/ACT_ISDA actual days, split across calendar years, each over 365 or 366.
ACT/ACT_ICMA actual days / (frequency * actual days in the coupon period).
             Needs the reference coupon period and frequency.

All functions are pure and deterministic. ``start <= end`` is required.
"""
from __future__ import annotations

from datetime import date, timedelta
from enum import Enum


class DayCount(str, Enum):
    THIRTY_360_BOND = "30/360BOND"
    THIRTY_360_US = "30/360US"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"

    @classmethod
    def parse(cls, name: "str | DayCount") -> "DayCount":
        """Parse a user string (case/spacing tolerant, common aliases)."""
        if isinstance(name, cls):
            return name
        key = str(name).strip().upper().replace(" ", "")
        key = _ALIASES.get(key, key)
        try:
            return cls(key)
        except ValueError:
            raise ValueError(
                f"Unknown day-count convention {name!r}. "
                f"Valid: {[m.value for m in cls]}"
            ) from None


_ALIASES = {
    "30/360": "30/360BOND",
    "30U/360": "30/360US",
    "30/360US": "30/360US",
    "BONDBASIS": "30/360BOND",
    "30E/360ISDA": "30E/360",
    "ACT/365": "ACT/365F",
    "ACT/365FIXED": "ACT/365F",
    "ACT/ACT": "ACT/ACT_ISDA",
    "ACT/ACTISDA": "ACT/ACT_ISDA",
    "ACT/ACTICMA": "ACT/ACT_ICMA",
    "ACT/ACT_ISMA": "ACT/ACT_ICMA",
}


# --------------------------------------------------------------------------- helpers
def _check(start: date, end: date) -> None:
    if end < start:
        raise ValueError(f"end ({end}) must not be before start ({start})")


def _is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and (d + timedelta(days=1)).month == 3


def _is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def _days_in_year(year: int) -> int:
    return 366 if _is_leap(year) else 365


def _d360(y1: int, m1: int, d1: int, y2: int, m2: int, d2: int) -> int:
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


# --------------------------------------------------------------------------- day counts
def days_30_360_bond(start: date, end: date) -> int:
    _check(start, end)
    d1 = min(start.day, 30)
    d2 = end.day
    if d1 == 30:  # only after D1 was capped/was 30
        d2 = min(d2, 30)
    return _d360(start.year, start.month, d1, end.year, end.month, d2)


def days_30_360_us(start: date, end: date) -> int:
    """30U/360 with end-of-February rules, applied in this order:
    1. D1 and D2 both last day of Feb -> D2 = 30
    2. D1 last day of Feb             -> D1 = 30
    3. D2 = 31 and D1 >= 30           -> D2 = 30
    4. D1 = 31                        -> D1 = 30
    """
    _check(start, end)
    d1, d2 = start.day, end.day
    if _is_last_day_of_feb(start) and _is_last_day_of_feb(end):
        d2 = 30
    if _is_last_day_of_feb(start):
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30
    return _d360(start.year, start.month, d1, end.year, end.month, d2)


def days_30e_360(start: date, end: date) -> int:
    _check(start, end)
    return _d360(start.year, start.month, min(start.day, 30),
                 end.year, end.month, min(end.day, 30))


def days_actual(start: date, end: date) -> int:
    _check(start, end)
    return (end - start).days


# --------------------------------------------------------------------------- year fractions
def yf_act_act_isda(start: date, end: date) -> float:
    """Split the interval at calendar-year boundaries; each piece / 365 or 366.
    Additive: yf(a,c) == yf(a,b) + yf(b,c)."""
    _check(start, end)
    if start == end:
        return 0.0
    if start.year == end.year:
        return (end - start).days / _days_in_year(start.year)
    first = (date(start.year + 1, 1, 1) - start).days / _days_in_year(start.year)
    whole_years = end.year - start.year - 1
    last = (end - date(end.year, 1, 1)).days / _days_in_year(end.year)
    return first + whole_years + last


def yf_act_act_icma(start: date, end: date, ref_start: date, ref_end: date,
                    frequency: int) -> float:
    """days(start,end) / (frequency * days(ref_start, ref_end)).

    [start, end] must lie inside the reference coupon period. For intervals that
    span several periods, sum this function over each period (done in schedule/pricing).
    """
    _check(start, end)
    if frequency not in (1, 2, 4, 12):
        raise ValueError(f"frequency must be one of 1, 2, 4, 12; got {frequency}")
    if not ref_start < ref_end:
        raise ValueError("reference period must have ref_start < ref_end")
    if not (ref_start <= start and end <= ref_end):
        raise ValueError(
            "ACT/ACT_ICMA: [start, end] must lie within the reference coupon period"
        )
    return (end - start).days / (frequency * (ref_end - ref_start).days)


# --------------------------------------------------------------------------- public API
_DAYS = {
    DayCount.THIRTY_360_BOND: days_30_360_bond,
    DayCount.THIRTY_360_US: days_30_360_us,
    DayCount.THIRTY_E_360: days_30e_360,
}
_DENOM = {
    DayCount.THIRTY_360_BOND: 360,
    DayCount.THIRTY_360_US: 360,
    DayCount.THIRTY_E_360: 360,
    DayCount.ACT_360: 360,
    DayCount.ACT_365F: 365,
}


def days(start: date, end: date, dc: "DayCount | str") -> int:
    """Day count between two dates under convention ``dc``."""
    dc = DayCount.parse(dc)
    if dc in _DAYS:
        return _DAYS[dc](start, end)
    return days_actual(start, end)


def year_fraction(start: date, end: date, dc: "DayCount | str", *,
                  ref_start: "date | None" = None, ref_end: "date | None" = None,
                  frequency: "int | None" = None) -> float:
    """Year fraction between ``start`` and ``end`` under convention ``dc``.

    ``ref_start``, ``ref_end`` and ``frequency`` are only used (and required)
    for ACT/ACT_ICMA.
    """
    dc = DayCount.parse(dc)
    if dc is DayCount.ACT_ACT_ISDA:
        return yf_act_act_isda(start, end)
    if dc is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or frequency is None:
            raise ValueError(
                "ACT/ACT_ICMA requires ref_start, ref_end and frequency"
            )
        return yf_act_act_icma(start, end, ref_start, ref_end, frequency)
    return days(start, end, dc) / _DENOM[dc]
