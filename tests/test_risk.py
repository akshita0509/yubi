import math
from datetime import date
from decimal import Decimal, localcontext

import pytest
from hypothesis import given, settings, strategies as st

from bondengine.models import Bond
from bondengine.pricing import cashflow_times, dirty_price_from_times, price
from bondengine.risk import (
    RiskResult, fd_risk_from_times, risk, risk_from_clean, risk_from_times,
)

D = date


def bond(issue, mat, cpn=0.06, f=2, dc="30/360US", **kw):
    kw.setdefault("bdc", "Unadjusted")
    return Bond.from_dict(dict(issue=issue, maturity=mat, coupon=cpn, frequency=f,
                               day_count=dc, **kw))


B5 = bond(D(2024, 1, 15), D(2029, 1, 15))

# (bond, settlement, compounding): regular, mid-period, stub, ACT/ACT, monthly, zero, m != f
CASES = [
    (B5, D(2024, 1, 15), 2),
    (B5, D(2026, 12, 5), 2),
    (B5, D(2026, 12, 5), 1),
    (bond(D(2024, 1, 15), D(2029, 1, 15), f=4, dc="ACT/ACT_ICMA"), D(2025, 6, 20), 4),
    (bond(D(2024, 2, 10), D(2027, 8, 15), f=2, dc="ACT/360"), D(2025, 3, 3), 2),   # short stub
    (bond(D(2025, 3, 31), D(2030, 3, 31), cpn=0.0, f=1, dc="ACT/365F"), D(2026, 12, 5), 1),
    (bond(D(2024, 1, 1), D(2026, 1, 1), cpn=0.09, f=12, dc="30/360US"), D(2024, 7, 17), 12),
    (bond(D(2020, 1, 15), D(2060, 1, 15), cpn=0.04, f=2), D(2026, 12, 5), 2),       # long
]
YIELDS = [-0.02, 0.0, 0.01, 0.065, 0.12, 0.3]


def fd_tol(r, base):
    """Central-difference truncation error is O((h*D)^2): scale the tolerance with duration."""
    return base + (1e-4 * (r.macaulay + 1.0)) ** 2


def times_of(b, settle):
    return cashflow_times(b.cash_flows(), settle, b.day_count)


# ------------------------------------------------------------------ closed forms
@pytest.mark.parametrize("y", [0.0, 0.03, 0.07, 0.25])
@pytest.mark.parametrize("m", [1, 2, 4, 12])
def test_zero_coupon_closed_form(y, m):
    T = 3.75
    r = risk_from_times([(100.0, T)], y, m)
    q = 1.0 + y / m
    assert r.macaulay == pytest.approx(T, rel=1e-14)
    assert r.modified == pytest.approx(T / q, rel=1e-14)
    assert r.convexity == pytest.approx(T * (T + 1.0 / m) / q ** 2, rel=1e-13)
    assert r.dirty == pytest.approx(100.0 * q ** (-m * T), rel=1e-13)


@pytest.mark.parametrize("cpn,y", [(0.06, 0.065), (0.06, 0.03), (0.0825, 0.08), (0.02, 0.15)])
@pytest.mark.parametrize("f,years", [(1, 5), (2, 5), (4, 3), (12, 2)])
def test_macaulay_closed_form_level_coupon_on_coupon_date(cpn, y, f, years):
    """Macaulay's formula, in periods: D = (1+r)/r - (1+r+n(c-r)) / (c((1+r)^n-1)+r)."""
    b = bond(D(2024, 1, 15), D(2024 + years, 1, 15), cpn=cpn, f=f)
    r = risk(b.cash_flows(), D(2024, 1, 15), y, b.day_count, f)
    rr, c, n = y / f, cpn / f, f * years
    d_periods = (1 + rr) / rr - (1 + rr + n * (c - rr)) / (c * ((1 + rr) ** n - 1) + rr)
    assert r.macaulay == pytest.approx(d_periods / f, rel=1e-12)


@pytest.mark.parametrize("y", [0.02, 0.06, 0.11])
@pytest.mark.parametrize("f,years", [(1, 7), (2, 10), (4, 4)])
def test_par_bond_modified_duration_closed_form(y, f, years):
    """At par (coupon == yield): D_mod = (1 - (1+y/m)^-n) / y."""
    b = bond(D(2024, 1, 15), D(2024 + years, 1, 15), cpn=y, f=f)
    r = risk(b.cash_flows(), D(2024, 1, 15), y, b.day_count, f)
    assert r.dirty == pytest.approx(100.0, abs=1e-10)
    assert r.modified == pytest.approx((1 - (1 + y / f) ** (-f * years)) / y, rel=1e-12)


def test_sample_values_pinned():
    # B2 of the sample set is a zero: Macaulay duration is exactly its remaining life
    b = bond(D(2025, 3, 31), D(2030, 3, 31), cpn=0.0, f=1, dc="ACT/365F", bdc="Following", eom=True)
    r = risk(b.cash_flows(), D(2026, 12, 5), 0.07, b.day_count, 1)
    assert r.macaulay == pytest.approx((D(2030, 3, 31) - D(2026, 12, 5)).days / 365, rel=1e-14)
    assert r.dirty == pytest.approx(79.878474, abs=1e-6)


# ------------------------------------------------------------------ finite-difference bumping (float)
@pytest.mark.parametrize("b,settle,m", CASES)
@pytest.mark.parametrize("y", YIELDS)
def test_analytic_matches_float_bumping(b, settle, m, y):
    t = times_of(b, settle)
    a, f = risk_from_times(t, y, m), fd_risk_from_times(t, y, m)
    assert a.dirty == pytest.approx(f.dirty, rel=1e-14)
    tol = fd_tol(a, 1e-7)
    assert a.modified == pytest.approx(f.modified, rel=tol)
    assert a.macaulay == pytest.approx(f.macaulay, rel=tol)
    assert a.convexity == pytest.approx(f.convexity, rel=fd_tol(a, 1e-6), abs=1e-6)
    assert a.dv01 == pytest.approx(f.dv01, rel=tol)


# ------------------------------------------------------------------ 50-digit reference
def _dec_price(times, y: Decimal, m: int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 60
        base = Decimal(1) + y / Decimal(m)
        return sum((Decimal(a) * base ** (-(Decimal(m) * Decimal(t))) for a, t in times), Decimal(0))


def _dec_risk(times, y: float, m: int):
    """Central differences at h = 1e-12 in 60-digit arithmetic: truncation ~1e-24, effectively exact."""
    with localcontext() as ctx:
        ctx.prec = 60
        h, yd = Decimal("1e-12"), Decimal(y)
        p0, pu, pd = _dec_price(times, yd, m), _dec_price(times, yd + h, m), _dec_price(times, yd - h, m)
        d_mod = (pd - pu) / (2 * h * p0)
        conv = (pu + pd - 2 * p0) / (h * h * p0)
        return float(d_mod), float(conv), float(d_mod * p0 * Decimal("1e-4"))


@pytest.mark.parametrize("b,settle,m", CASES)
@pytest.mark.parametrize("y", [-0.02, 0.065, 0.3])
def test_analytic_matches_decimal_reference(b, settle, m, y):
    t = times_of(b, settle)
    a = risk_from_times(t, y, m)
    d_mod, conv, dv01 = _dec_risk(t, y, m)
    assert a.modified == pytest.approx(d_mod, rel=1e-12)
    assert a.convexity == pytest.approx(conv, rel=1e-12)
    assert a.dv01 == pytest.approx(dv01, rel=1e-12)


# ------------------------------------------------------------------ identities
@pytest.mark.parametrize("b,settle,m", CASES)
@pytest.mark.parametrize("y", YIELDS)
def test_identities(b, settle, m, y):
    t = times_of(b, settle)
    r = risk_from_times(t, y, m)
    assert r.modified == pytest.approx(r.macaulay / (1 + y / m), rel=1e-14)
    assert r.dv01 == pytest.approx(r.modified * r.dirty * 1e-4, rel=1e-14)
    assert t[0][1] * (1 - 1e-13) <= r.macaulay <= t[-1][1] * (1 + 1e-13)   # PV-weighted mean time
    assert r.convexity > r.modified ** 2                     # PV-weighted variance of time is >= 0


def test_dv01_is_the_same_for_clean_and_dirty():
    fl, st_, y, h = B5.cash_flows(), D(2026, 12, 5), 0.065, 1e-6
    up, dn = price(fl, st_, y + h, B5.day_count, 2), price(fl, st_, y - h, B5.day_count, 2)
    dv01_clean = (dn.clean - up.clean) / (2 * h) * 1e-4
    dv01_dirty = (dn.dirty - up.dirty) / (2 * h) * 1e-4
    r = risk(fl, st_, y, B5.day_count, 2)
    assert dv01_clean == pytest.approx(r.dv01, rel=1e-6)
    assert dv01_dirty == pytest.approx(r.dv01, rel=1e-6)


@pytest.mark.parametrize("b,settle,m", CASES)
def test_taylor_error_is_third_order(b, settle, m):
    """Duration+convexity estimate: error should scale like dy^3 (doubling dy -> ~8x error)."""
    t = times_of(b, settle)
    y0 = 0.05
    r = risk_from_times(t, y0, m)
    p0 = r.dirty

    def err(dy):
        return abs(dirty_price_from_times(t, y0 + dy, m) - p0 - r.price_change(dy))

    e1, e2 = err(2e-3), err(4e-3)
    assert e2 > 0 and 7.0 < e2 / e1 < 9.0
    # and first-order alone is clearly worse
    dy = 4e-3
    first_order = abs(dirty_price_from_times(t, y0 + dy, m) - p0 + r.modified * p0 * dy)
    assert e2 < first_order / 5


# ------------------------------------------------------------------ properties
@settings(max_examples=200, deadline=None)
@given(y=st.floats(-0.9, 2.0), dy=st.floats(1e-4, 0.05), m=st.sampled_from([1, 2, 4, 12]),
       idx=st.integers(0, len(CASES) - 1))
def test_duration_falls_as_yield_rises(y, dy, m, idx):
    b, settle, _ = CASES[idx]
    t = times_of(b, settle)
    lo, hi = risk_from_times(t, y, m), risk_from_times(t, y + dy, m)
    assert hi.macaulay <= lo.macaulay + 1e-12
    assert hi.dirty < lo.dirty
    assert lo.modified > 0 and lo.convexity > 0 and lo.dv01 > 0


@settings(max_examples=200, deadline=None)
@given(y=st.floats(-0.5, 1.0), idx=st.integers(0, len(CASES) - 1))
def test_hypothesis_matches_bumping(y, idx):
    b, settle, m = CASES[idx]
    t = times_of(b, settle)
    a, f = risk_from_times(t, y, m), fd_risk_from_times(t, y, m)
    assert a.modified == pytest.approx(f.modified, rel=fd_tol(a, 1e-6))
    assert a.convexity == pytest.approx(f.convexity, rel=fd_tol(a, 1e-5), abs=1e-5)


# ------------------------------------------------------------------ edges & API
def test_negative_yield_and_extreme_yield_are_finite():
    t = times_of(B5, D(2026, 12, 5))
    for y in (-1.9, -0.5, 50.0):
        r = risk_from_times(t, y, 2)
        assert all(math.isfinite(v) for v in (r.dirty, r.macaulay, r.modified, r.convexity, r.dv01))


def test_one_day_before_maturity_duration_is_the_remaining_life():
    b = bond(D(2024, 1, 15), D(2026, 1, 15))
    r = risk(b.cash_flows(), D(2026, 1, 14), 0.05, b.day_count, 2)
    assert r.macaulay == pytest.approx(1 / 360, rel=1e-9)
    assert r.convexity == pytest.approx(r.macaulay * (r.macaulay + 0.5) / (1 + 0.025) ** 2, rel=1e-6)


def test_risk_from_clean_round_trips_through_the_solver():
    fl = B5.cash_flows()
    st_, y = D(2026, 12, 5), 0.0777
    clean = price(fl, st_, y, B5.day_count, 2).clean
    a, b = risk_from_clean(fl, st_, clean, B5.day_count, 2), risk(fl, st_, y, B5.day_count, 2)
    for field in ("dirty", "macaulay", "modified", "convexity", "dv01"):
        assert getattr(a, field) == pytest.approx(getattr(b, field), rel=1e-11)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -2.0, -2.5])
def test_invalid_yield_rejected(bad):
    with pytest.raises(ValueError):
        risk_from_times([(100.0, 1.0)], bad, 2)


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        risk_from_times([], 0.05, 2)
    with pytest.raises(ValueError):
        risk_from_times([(100.0, 1.0)], 0.05, 3)           # bad compounding
    with pytest.raises(ValueError):
        fd_risk_from_times([(100.0, 1.0)], 0.05, 2, h=0.0)
    with pytest.raises(ValueError):
        risk(B5.cash_flows(), D(2030, 1, 1), 0.05, B5.day_count, 2)   # after maturity


def test_result_is_frozen_and_price_change_sign():
    r = risk(B5.cash_flows(), D(2026, 12, 5), 0.065, B5.day_count, 2)
    assert isinstance(r, RiskResult)
    with pytest.raises(Exception):
        r.dv01 = 0.0
    assert r.price_change(0.001) < 0 < r.price_change(-0.001)
    assert r.price_change(0.0) == 0.0
