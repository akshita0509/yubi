"""Business-day calendars and adjustment conventions.

Holidays are *input data*, never hardcoded: pass any set of dates to ``Calendar``.
The default calendar treats only Saturday/Sunday as non-business days.
"""
from __future__ import annotations

from datetime import date, timedelta
from enum import Enum
from typing import Iterable

_MAX_ROLL_DAYS = 366  # guard against calendars with no business days


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "Unadjusted"
    FOLLOWING = "Following"
    MODIFIED_FOLLOWING = "ModifiedFollowing"
    PRECEDING = "Preceding"

    @classmethod
    def parse(cls, name: "str | BusinessDayConvention") -> "BusinessDayConvention":
        if isinstance(name, cls):
            return name
        key = str(name).strip().lower().replace(" ", "").replace("_", "")
        for member in cls:
            if member.value.lower() == key:
                return member
        if key in ("none", ""):
            return cls.UNADJUSTED
        raise ValueError(
            f"Unknown business-day convention {name!r}. Valid: {[m.value for m in cls]}"
        )


class Calendar:
    """Weekend + explicit holiday set."""

    def __init__(self, holidays: Iterable[date] = (), weekend: Iterable[int] = (5, 6)):
        self.holidays = frozenset(holidays)
        self.weekend = frozenset(weekend)  # Monday=0 ... Sunday=6

    @classmethod
    def from_iso(cls, holidays: Iterable[str], weekend: Iterable[int] = (5, 6)) -> "Calendar":
        return cls((date.fromisoformat(h) for h in holidays), weekend)

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def _roll(self, d: date, step: int) -> date:
        for _ in range(_MAX_ROLL_DAYS + 1):
            if self.is_business_day(d):
                return d
            d += timedelta(days=step)
        raise ValueError("Calendar has no business day within a year of the given date")

    def adjust(self, d: date, bdc: "BusinessDayConvention | str") -> date:
        bdc = BusinessDayConvention.parse(bdc)
        if bdc is BusinessDayConvention.UNADJUSTED:
            return d
        if bdc is BusinessDayConvention.FOLLOWING:
            return self._roll(d, +1)
        if bdc is BusinessDayConvention.PRECEDING:
            return self._roll(d, -1)
        # Modified Following: roll forward unless that crosses into the next month,
        # in which case roll backward instead.
        fwd = self._roll(d, +1)
        return fwd if fwd.month == d.month else self._roll(d, -1)
