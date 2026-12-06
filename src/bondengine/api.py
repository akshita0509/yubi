"""FastAPI app: POST /price, POST /price/batch. (Step 9, optional)

Endpoints
---------
GET  /health        liveness probe.
POST /price         one term sheet -> price, accrued, YTM and risk (scalar engine).
POST /price/batch   up to MAX_BATCH term sheets -> ordered results (vectorized engine).

A term sheet carries the bond terms, a settlement date and exactly one of ``yield``
(price it) or ``clean_price`` (solve its yield). Optional ``compounding`` (default: the
coupon frequency) and ``holidays`` (ISO dates used for payment-date adjustment).

Error model
-----------
* Malformed input (unknown field, bad enum, issue >= maturity, settlement outside the
  bond's life, both/neither of yield and clean_price, ...) is rejected by validation with
  HTTP 422 before any maths runs. For a batch this is all-or-nothing: fix the request.
* Failures that depend on the numbers (no yield exists for the price, a schedule that
  cannot be built) are *per item*: ``/price`` answers 422 with the reason; ``/price/batch``
  answers 200 with ``ok=false`` and an ``error`` on that item only, so one bad row never
  sinks the rest. Results keep request order.

Concurrency: the handlers are plain ``def`` (run in FastAPI's threadpool) and hold no
shared mutable state, so concurrent requests cannot interfere.
"""
from datetime import date as Date
from typing import Literal, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import __version__
from .batch import pack_times, price_batch, risk_batch, solve_yield_batch
from .calendars import BusinessDayConvention, Calendar
from .daycount import DayCount
from .models import Bond
from .pricing import accrued_interest, cashflow_times, price
from .risk import risk
from .yield_solver import solve_yield

MAX_BATCH = 10_000

Freq = Literal[1, 2, 4, 12]


class TermSheet(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    id: str = ""
    face: float = Field(100.0, gt=0, allow_inf_nan=False)
    coupon: float = Field(..., ge=0, allow_inf_nan=False, description="annual rate, e.g. 0.06")
    frequency: Freq
    issue: Date
    maturity: Date
    day_count: str
    bdc: str = "ModifiedFollowing"
    eom: bool = False
    stub: Literal["short", "long"] = "short"
    holidays: list[Date] = Field(default_factory=list, max_length=5000)
    settlement: Date
    yield_: Optional[float] = Field(None, alias="yield", allow_inf_nan=False)
    clean_price: Optional[float] = Field(None, gt=0, allow_inf_nan=False)
    compounding: Optional[Freq] = None

    @field_validator("day_count")
    @classmethod
    def _day_count(cls, v: str) -> str:
        return DayCount.parse(v).value

    @field_validator("bdc")
    @classmethod
    def _bdc(cls, v: str) -> str:
        return BusinessDayConvention.parse(v).value

    @model_validator(mode="after")
    def _consistent(self) -> "TermSheet":
        if (self.yield_ is None) == (self.clean_price is None):
            raise ValueError("provide exactly one of 'yield' and 'clean_price'")
        if not self.issue < self.maturity:
            raise ValueError("issue must be before maturity")
        if not self.issue <= self.settlement < self.maturity:
            raise ValueError("settlement must satisfy issue <= settlement < maturity")
        if self.yield_ is not None and self.yield_ <= -self.m:
            raise ValueError(f"yield must be greater than -{self.m} for compounding {self.m}")
        return self

    @property
    def m(self) -> int:
        return self.compounding or self.frequency

    def to_bond(self) -> Bond:
        return Bond.from_dict(
            dict(id=self.id, issue=self.issue, maturity=self.maturity, coupon=self.coupon,
                 frequency=self.frequency, day_count=self.day_count, face=self.face,
                 bdc=self.bdc, eom=self.eom, stub=self.stub),
            calendar=Calendar(self.holidays) if self.holidays else None)


class BondResult(BaseModel):
    id: str = ""
    ok: bool = True
    error: Optional[str] = None
    ytm: Optional[float] = None
    dirty: Optional[float] = None
    accrued: Optional[float] = None
    clean: Optional[float] = None
    macaulay: Optional[float] = None
    modified: Optional[float] = None
    convexity: Optional[float] = None
    dv01: Optional[float] = None
    remaining_flows: Optional[int] = None


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bonds: list[TermSheet] = Field(..., min_length=1, max_length=MAX_BATCH)


class BatchResponse(BaseModel):
    count: int
    failed: int
    results: list[BondResult]


NO_YIELD = ("no yield exists for this price: either every remaining cash flow is due at settlement "
            "in day-count time, or the price is at or below the cash due at settlement")


def _failure(ts: TermSheet, msg: str) -> BondResult:
    return BondResult(id=ts.id, ok=False, error=msg)


def _remaining(flows, settlement: Date) -> int:
    return sum(1 for cf in flows if cf.accrual_end > settlement)


# --------------------------------------------------------------------------- single (scalar engine)
def price_one(ts: TermSheet) -> BondResult:
    """Raises ValueError (incl. YieldSolverError) if the sheet cannot be priced."""
    bond = ts.to_bond()
    flows = bond.cash_flows()
    m = ts.m
    y = ts.yield_ if ts.yield_ is not None else solve_yield(
        flows, ts.settlement, ts.clean_price, bond.day_count, m).ytm
    pr = price(flows, ts.settlement, y, bond.day_count, m)
    rk = risk(flows, ts.settlement, y, bond.day_count, m)
    return BondResult(id=ts.id, ytm=y, dirty=pr.dirty, accrued=pr.accrued, clean=pr.clean,
                      macaulay=rk.macaulay, modified=rk.modified, convexity=rk.convexity,
                      dv01=rk.dv01, remaining_flows=_remaining(flows, ts.settlement))


# --------------------------------------------------------------------------- batch (vectorized engine)
def price_many(sheets: list[TermSheet]) -> list[BondResult]:
    out: list[Optional[BondResult]] = [None] * len(sheets)
    ok, times, acc, comp, rem = [], [], [], [], []
    for i, ts in enumerate(sheets):
        try:
            bond = ts.to_bond()
            flows = bond.cash_flows()
            t = cashflow_times(flows, ts.settlement, bond.day_count)
            a = accrued_interest(flows, ts.settlement, bond.day_count)
        except ValueError as e:
            out[i] = _failure(ts, str(e))
            continue
        ok.append(i); times.append(t); acc.append(a); comp.append(ts.m)
        rem.append(_remaining(flows, ts.settlement))
    if ok:
        pack = pack_times(times, comp, acc)
        y = np.full(len(ok), np.nan)
        given = np.array([sheets[i].yield_ is not None for i in ok])
        y[given] = [sheets[i].yield_ for i, g in zip(ok, given) if g]
        solve_rows = np.flatnonzero(~given)
        if solve_rows.size:
            targets = [sheets[ok[j]].clean_price for j in solve_rows]
            y[solve_rows] = solve_yield_batch(pack.take(solve_rows), targets).ytm
        for j in np.flatnonzero(~np.isfinite(y)):
            out[ok[j]] = _failure(sheets[ok[j]], NO_YIELD)
        good = np.flatnonzero(np.isfinite(y))
        if good.size:
            dirty = price_batch(pack.take(good), y[good]).dirty
            usable = np.isfinite(dirty) & (dirty > 0.0)
            for j in good[~usable]:
                out[ok[j]] = _failure(sheets[ok[j]], "price underflows or overflows at this yield")
            good = good[usable]
        if good.size:
            sub = pack.take(good)
            rk = risk_batch(sub, y[good])
            for pos, j in enumerate(good):
                ts = sheets[ok[j]]
                out[ok[j]] = BondResult(
                    id=ts.id, ytm=float(y[j]), dirty=float(rk.dirty[pos]),
                    accrued=float(sub.accrued[pos]), clean=float(rk.dirty[pos] - sub.accrued[pos]),
                    macaulay=float(rk.macaulay[pos]), modified=float(rk.modified[pos]),
                    convexity=float(rk.convexity[pos]), dv01=float(rk.dv01[pos]),
                    remaining_flows=rem[j])
    return out  # type: ignore[return-value]


# --------------------------------------------------------------------------- app
app = FastAPI(title="Bond pricing engine", version=__version__)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/price", response_model=BondResult)
def post_price(ts: TermSheet) -> BondResult:
    try:
        return price_one(ts)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


@app.post("/price/batch", response_model=BatchResponse)
def post_price_batch(req: BatchRequest) -> BatchResponse:
    results = price_many(req.bonds)
    return BatchResponse(count=len(results), failed=sum(not r.ok for r in results), results=results)
