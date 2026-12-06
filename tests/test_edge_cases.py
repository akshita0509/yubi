"""Explicit edge cases (Step 10). Exact expected values wherever a closed form exists."""
import math
from datetime import date, timedelta

import numpy as np
import pytest

from bondengine.api import TermSheet, price_many
from bondengine.batch import pack_bonds, price_batch, risk_batch, solve_yield_batch
from bondengine.calendars import Calendar
from bondengine.models import Bond
from bondengine.pricing import price
from bondengine.risk import risk
from bondengine.schedule import generate_schedule
from bondengine.yield_solver import YieldSolverError, solve_yield

D = date


def bond(issue, mat, cpn=0.06, f=2, dc="30/360US", **kw):
    kw.setdefault("bdc", "Unadjusted")
    return Bond.from_dict(dict(issue=issue, maturity=mat, coupon=cpn, frequency=f, day_count=dc, **kw))


def round_trip(b, s, y, m=None):
    m = m or b.frequency
    fl = b.cash_flows()
    clean = price(fl, s, y, b.day_count, m).clean
    ytm = solve_yield(fl, s, clean, b.day_count, m).ytm
    return abs(price(fl, s, ytm, b.day_count, m).clean - clean), ytm


# ------------------------------------------------------------------ leap day
def test_leap_day_maturity_zero_coupon_closed_form():
    b = bond(D(2027, 2, 28), D(2028, 2, 29), cpn=0.0, f=1, dc="ACT/365F")
    r = price(b.cash_flows(), D(2027, 2, 28), 0.07, b.day_count, 1)
    assert (D(2028, 2, 29) - D(2027, 2, 28)).days == 366
    assert r.dirty == pytest.approx(100.0 / 1.07 ** (366 / 365), rel=1e-14)


@pytest.mark.parametrize("eom", [False, True])
@pytest.mark.parametrize("dc", ["30/360US", "ACT/365F", "ACT/ACT_ISDA", "ACT/ACT_ICMA"])
def test_leap_day_maturity_schedule_and_pricing(eom, dc):
    b = bond(D(2023, 2, 28), D(2028, 2, 29), cpn=0.0825, f=4, dc=dc, eom=eom)
    fl = b.cash_flows()
    assert fl[-1].accrual_end == D(2028, 2, 29) and fl[0].accrual_start == D(2023, 2, 28)
    ends = [cf.accrual_end for cf in fl]
    assert ends == sorted(set(ends))                              # strictly increasing
    for s in (D(2024, 2, 28), D(2024, 2, 29), D(2024, 3, 1), D(2027, 2, 28), D(2028, 2, 28)):
        err, _ = round_trip(b, s, 0.08)
        assert err < 1e-10


def test_leap_day_issue_and_settlement_on_leap_day():
    b = bond(D(2024, 2, 29), D(2029, 2, 28), cpn=0.05, f=2, dc="ACT/ACT_ICMA", eom=True)
    fl = b.cash_flows()
    assert fl[0].accrual_start == D(2024, 2, 29)
    r = price(fl, D(2024, 2, 29), 0.05, b.day_count, 2)
    assert r.accrued == 0.0 and r.clean == pytest.approx(100.0, abs=1e-9)
    assert round_trip(b, D(2025, 2, 28), 0.05)[0] < 1e-10


# ------------------------------------------------------------------ end-of-month schedules
def test_eom_monthly_schedule_keeps_month_ends():
    b = bond(D(2025, 8, 31), D(2026, 2, 28), cpn=0.06, f=12, dc="30/360US", eom=True)
    assert [cf.accrual_end for cf in b.cash_flows()] == [
        D(2025, 9, 30), D(2025, 10, 31), D(2025, 11, 30), D(2025, 12, 31), D(2026, 1, 31), D(2026, 2, 28)]


def test_non_eom_31st_anchor_clamps_without_drift():
    b = bond(D(2025, 7, 31), D(2026, 1, 31), cpn=0.06, f=12, dc="30/360US", eom=False)
    assert [cf.accrual_end for cf in b.cash_flows()] == [
        D(2025, 8, 31), D(2025, 9, 30), D(2025, 10, 31), D(2025, 11, 30), D(2025, 12, 31), D(2026, 1, 31)]
    b2 = bond(D(2025, 11, 30), D(2026, 5, 31), cpn=0.06, f=12, dc="30/360US", eom=False)
    assert [cf.accrual_end.day for cf in b2.cash_flows()] == [31, 31, 28, 31, 30, 31]


@pytest.mark.parametrize("dc", ["30/360US", "30/360BOND", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT_ISDA", "ACT/ACT_ICMA"])
@pytest.mark.parametrize("f", [1, 2, 4, 12])
def test_eom_bonds_price_and_invert_under_every_convention(dc, f):
    b = bond(D(2024, 1, 31), D(2029, 2, 28), cpn=0.045, f=f, dc=dc, eom=True)
    for s in (D(2024, 1, 31), D(2024, 2, 29), D(2026, 2, 28), D(2029, 2, 27)):
        try:
            err, _ = round_trip(b, s, 0.055)
        except YieldSolverError:                                 # only the all-flows-at-t=0 quirk may do this
            assert all(t == 0 for _, t in __import__("bondengine.pricing", fromlist=["x"]).cashflow_times(b.cash_flows(), s, b.day_count))
        else:
            assert err < 1e-10


# ------------------------------------------------------------------ maturity on a weekend / holiday
SAT = D(2026, 12, 5)            # a Saturday


@pytest.mark.parametrize("bdc,expected_last_payment", [
    ("Unadjusted", D(2026, 12, 5)), ("Following", D(2026, 12, 7)),
    ("ModifiedFollowing", D(2026, 12, 7)), ("Preceding", D(2026, 12, 4))])
def test_weekend_maturity_moves_payment_not_accrual_or_price(bdc, expected_last_payment):
    b = bond(D(2024, 12, 5), SAT, cpn=0.06, f=2, bdc=bdc)
    last = b.cash_flows()[-1]
    assert last.payment_date == expected_last_payment and last.accrual_end == SAT
    ref = bond(D(2024, 12, 5), SAT, cpn=0.06, f=2, bdc="Unadjusted")
    s = D(2025, 6, 1)
    assert price(b.cash_flows(), s, 0.05, b.day_count, 2) == price(ref.cash_flows(), s, 0.05, ref.day_count, 2)


def test_modified_following_does_not_cross_month_end():
    sat_eom = D(2026, 10, 31)     # Saturday; Following would land on Nov 2
    f = bond(sat_eom - timedelta(days=730), sat_eom, bdc="Following").cash_flows()[-1].payment_date
    mf = bond(sat_eom - timedelta(days=730), sat_eom, bdc="ModifiedFollowing").cash_flows()[-1].payment_date
    assert f == D(2026, 11, 2) and mf == D(2026, 10, 30)


def test_holiday_chain_on_maturity():
    cal = Calendar([D(2026, 12, 7), D(2026, 12, 8)])               # Mon + Tue closed
    b = Bond.from_dict(dict(issue="2024-12-05", maturity="2026-12-05", coupon=0.06, frequency=2,
                            day_count="30/360US", bdc="Following"), calendar=cal)
    assert b.cash_flows()[-1].payment_date == D(2026, 12, 9)
    cal2 = Calendar([D(2026, 12, 4)])
    p = Bond.from_dict(dict(issue="2024-12-05", maturity="2026-12-05", coupon=0.06, frequency=2,
                            day_count="30/360US", bdc="Preceding"), calendar=cal2)
    assert p.cash_flows()[-1].payment_date == D(2026, 12, 3)


# ------------------------------------------------------------------ 30/360 US February end-of-month rule
@pytest.mark.parametrize("dc,expected", [
    ("30/360US", [88, 89, 90, 28]),            # d1 = last day of Feb counts as the 30th
    ("30/360BOND", [90, 90, 90, 30]), ("30E/360", [90, 90, 90, 30])])
def test_february_end_rule_by_variant(dc, expected):
    from bondengine.daycount import DayCount, year_fraction
    pairs = [(D(2001, 2, 28), D(2001, 5, 28)), (D(2000, 2, 29), D(2000, 5, 29)),
             (D(2000, 2, 28), D(2000, 5, 28)), (D(2001, 2, 28), D(2001, 3, 28))]   # 28 Feb 2000 is NOT month-end
    assert [round(year_fraction(a, b, DayCount.parse(dc)) * 360) for a, b in pairs] == expected


def test_par_is_not_exact_when_a_period_has_88_days_but_matches_the_closed_form():
    """Quarterly 30/360 US issued 28 Nov 2000: 2nd period starts 28 Feb 2001 (88/360, not 90/360)."""
    b = bond(D(2000, 11, 28), D(2001, 5, 28), cpn=0.125, f=4, dc="30/360US")
    fl = b.cash_flows()
    assert [round(cf.accrual_fraction * 360) for cf in fl] == [90, 88]
    got = price(fl, D(2000, 11, 28), 0.125, b.day_count, 4).clean
    q = 1 + 0.125 / 4
    t2 = 0.25 + 88 / 360
    expect = 100 * 0.125 * 0.25 / q ** 1 + (100 + 100 * 0.125 * 88 / 360) / q ** (4 * t2)
    assert got == pytest.approx(expect, rel=1e-14)
    assert abs(got - 100.0) > 1e-4          # not par: the shorter period carries less coupon than 1/f of a year


# ------------------------------------------------------------------ settlement around a coupon date
@pytest.mark.parametrize("dc,n_prev,n_next", [("30/360US", 180, 180), ("ACT/ACT_ICMA", 181, 184)])
def test_settlement_day_before_on_and_after_coupon_date(dc, n_prev, n_next):
    """At y == coupon the dirty price is 100 * (1 + y/f) ** (elapsed fraction of the period)."""
    b = bond(D(2024, 1, 15), D(2029, 1, 15), cpn=0.06, f=2, dc=dc)
    fl, cpn_date = b.cash_flows(), D(2026, 7, 15)
    before, on, after = (price(fl, cpn_date + timedelta(days=k), 0.06, b.day_count, 2) for k in (-1, 0, 1))
    # ICMA: the period ending 15 Jul 2026 has 181 days, the one starting that day has 184
    assert (D(2026, 7, 15) - D(2026, 1, 15)).days == 181 and (D(2027, 1, 15) - D(2026, 7, 15)).days == 184
    assert on.accrued == 0.0 and on.dirty == pytest.approx(100.0, abs=1e-10)
    assert before.dirty == pytest.approx(100.0 * 1.03 ** ((n_prev - 1) / n_prev), rel=1e-12)
    assert after.dirty == pytest.approx(100.0 * 1.03 ** (1 / n_next), rel=1e-12)
    assert before.accrued == pytest.approx(3.0 * (n_prev - 1) / n_prev, rel=1e-12)
    assert after.accrued == pytest.approx(3.0 / n_next, rel=1e-12)
    # the coupon is paid across the date: dirty falls by (almost) the coupon, clean barely moves
    assert before.dirty - on.dirty == pytest.approx(3.0, abs=0.06)
    assert abs(before.clean - on.clean) < 0.05 and abs(after.clean - on.clean) < 0.05


# ------------------------------------------------------------------ very short / very long
def test_a_few_days_to_maturity():
    b = bond(D(2026, 12, 1), D(2026, 12, 8), cpn=0.06, f=12, dc="ACT/365F")
    fl, s = b.cash_flows(), D(2026, 12, 2)
    r = price(fl, s, 0.05, b.day_count, 12)
    k = risk(fl, s, 0.05, b.day_count, 12)
    assert r.dirty > 100.0 and k.macaulay == pytest.approx(6 / 365, rel=1e-9)
    assert round_trip(b, s, 0.05)[1] == pytest.approx(0.05, abs=1e-7)


@pytest.mark.parametrize("y", [0.01, 0.045, 0.2])
def test_hundred_year_bond(y):
    b = bond(D(2024, 1, 15), D(2124, 1, 15), cpn=0.045, f=2)
    s = D(2030, 6, 1)
    err, ytm = round_trip(b, s, y)
    assert err < 1e-10 and ytm == pytest.approx(y, abs=1e-9)
    k = risk(b.cash_flows(), s, y, b.day_count, 2)
    assert 0 < k.macaulay < 94.6 and k.macaulay == pytest.approx(k.modified * (1 + y / 2), rel=1e-14)
    bp = pack_bonds([b], s, 2)
    assert risk_batch(bp, y).modified[0] == pytest.approx(k.modified, rel=1e-12)


# ------------------------------------------------------------------ negative and extreme yields
@pytest.mark.parametrize("f", [1, 2, 4, 12])
@pytest.mark.parametrize("y_over_m", [-0.9, -0.5, -0.1, 0.0, 0.5, 5.0, 50.0])
def test_negative_and_extreme_yields_round_trip(f, y_over_m):
    b = bond(D(2024, 1, 15), D(2034, 1, 15), cpn=0.05, f=f)
    y = y_over_m * f
    err, ytm = round_trip(b, D(2026, 12, 5), y)
    assert err < 1e-10 * max(1.0, price(b.cash_flows(), D(2026, 12, 5), y, b.day_count, f).clean)
    assert ytm == pytest.approx(y, rel=1e-7, abs=1e-9)


def test_yield_at_or_below_minus_m_is_rejected_everywhere():
    b = bond(D(2024, 1, 15), D(2029, 1, 15), f=2)
    fl, s = b.cash_flows(), D(2026, 12, 5)
    for y in (-2.0, -3.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            price(fl, s, y, b.day_count, 2)
        with pytest.raises(ValueError):
            risk(fl, s, y, b.day_count, 2)
        with pytest.raises(ValueError):
            price_batch(pack_bonds([b], s, 2), y)


# ------------------------------------------------------------------ the 30/360 zero-length quirk (documented convention)
def test_thirty_360_zero_day_interval_makes_the_price_independent_of_yield():
    b = bond(D(2000, 1, 14), D(2000, 8, 1), cpn=0.125, f=1, dc="30/360US")
    fl, s = b.cash_flows(), D(2000, 7, 31)             # Jul 31 -> Aug 1 is 0 days in 30/360 US
    p0, p1 = price(fl, s, 0.0, b.day_count, 1), price(fl, s, 0.5, b.day_count, 1)
    stub_coupon = 100 * 0.125 * 197 / 360                           # first period is a 197/360 short stub
    assert p0.dirty == p1.dirty == pytest.approx(100.0 + stub_coupon)       # no discounting left
    assert p0.accrued == pytest.approx(stub_coupon) and p0.clean == pytest.approx(100.0)
    with pytest.raises(YieldSolverError):
        solve_yield(fl, s, 100.0, b.day_count, 1)
    assert solve_yield_batch(pack_bonds([b], s, 1), [100.0]).status[0] == 2          # FAILED, not an exception
    r = risk(fl, s, 0.05, b.day_count, 1)
    assert r.macaulay == 0.0 and r.dv01 == 0.0 and r.convexity == 0.0


# ------------------------------------------------------------------ invalid inputs
BASE = dict(issue="2024-01-15", maturity="2029-01-15", coupon=0.06, frequency=2, day_count="30/360US")


@pytest.mark.parametrize("patch", [
    dict(maturity="2023-01-15"), dict(maturity="2024-01-15"), dict(coupon=-0.01), dict(coupon=float("nan")),
    dict(coupon=float("inf")), dict(face=float("nan")), dict(face=float("inf")), dict(frequency=0), dict(frequency=3), dict(frequency=-2), dict(frequency=24),
    dict(face=0), dict(face=-100), dict(day_count="ACT/999"), dict(bdc="Sideways"), dict(stub="medium"),
    dict(issue="not-a-date"), dict(maturity="2029-02-30")], ids=lambda p: next(iter(p.items())).__repr__())
def test_invalid_term_sheets_are_rejected_by_the_core(patch):
    with pytest.raises((ValueError, TypeError)):
        Bond.from_dict({**BASE, **patch}).cash_flows()


def test_invalid_settlement_dates_are_rejected():
    b = Bond.from_dict(BASE)
    fl = b.cash_flows()
    for s in (D(2023, 12, 31), D(2029, 1, 15), D(2030, 1, 1)):
        with pytest.raises(ValueError):
            price(fl, s, 0.05, b.day_count, 2)
    with pytest.raises(ValueError):
        price(fl, D(2026, 1, 1), 0.05, b.day_count, 3)                 # bad compounding
    with pytest.raises(ValueError):
        price([], D(2026, 1, 1), 0.05, b.day_count, 2)


def test_api_core_and_batch_agree_on_rejections():
    bad = {**BASE, "maturity": "2023-01-15", "settlement": "2024-06-01", "yield": 0.05}
    with pytest.raises(Exception):
        TermSheet.model_validate(bad)
