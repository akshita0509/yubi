"""Term-sheet model.

``Bond`` is a plain frozen dataclass: dates are parsed from ISO strings, the
day-count / business-day conventions are parsed from names, and the schedule
generator performs the remaining validation. (A pydantic wrapper can be layered on
for the HTTP API without changing the core.)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .calendars import BusinessDayConvention, Calendar
from .daycount import DayCount
from .schedule import CashFlow, generate_schedule


def _as_date(x: "date | str") -> date:
    return x if isinstance(x, date) else date.fromisoformat(x)


@dataclass(frozen=True)
class Bond:
    issue: date
    maturity: date
    coupon: float                     # annual rate, e.g. 0.06
    frequency: int                    # coupons per year: 1, 2, 4, 12
    day_count: DayCount
    face: float = 100.0
    bdc: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    eom: bool = False
    stub: str = "short"
    id: str = ""
    calendar: "Calendar | None" = None

    @classmethod
    def from_dict(cls, d: dict, calendar: "Calendar | None" = None) -> "Bond":
        """Build from a term-sheet dict. Extra keys (settlement, yield...) are ignored."""
        return cls(
            id=str(d.get("id", "")),
            issue=_as_date(d["issue"]),
            maturity=_as_date(d["maturity"]),
            coupon=float(d["coupon"]),
            frequency=int(d["frequency"]),
            day_count=DayCount.parse(d["day_count"]),
            face=float(d.get("face", 100.0)),
            bdc=BusinessDayConvention.parse(d.get("bdc", "ModifiedFollowing")),
            eom=bool(d.get("eom", False)),
            stub=d.get("stub", "short"),
            calendar=calendar,
        )

    def cash_flows(self) -> list[CashFlow]:
        return generate_schedule(
            self.issue, self.maturity, self.coupon, self.frequency, self.day_count,
            face=self.face, calendar=self.calendar, bdc=self.bdc, eom=self.eom,
            stub=self.stub,
        )
