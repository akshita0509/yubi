import math
from datetime import date, timedelta

import pytest
from hypothesis import given, settings, strategies as st

from bondengine.models import Bond
from bondengine.pricing import cashflow_times, dirty_price_from_times, price
from bondengine.yield_solver import (
    YieldSolverError, solve_yield, solve_yield_from_times,
)

D = date


def bond(issue, mat, cpn=0.06, f=2, dc="30/360US", **kw):
    kw.setdefault("bdc", "Unadjusted")
    return Bond.from_dict(dict(issue=issue, maturity=mat, coupon=cpn, frequency=f,
                               day_count=dc, **kw))


B5 = bond(D(2024, 1, 15), D(2029, 1, 15))
FL5 = B5.cash_flows()


def roundtrip(b, settle, y, m=None):
    m = m or b.frequency
    fl = b.cash_flows()
    clean = price(fl, settle, y, b.day_count, m).clean
    return solve_yield(fl, settle, clean, b.day_count, m), clean


# ------------------------------------------------------------------ known values
def test_par_price_gives_coupon_yield():
    r = solve_yield(FL5, D(2025, 1, 15), 100.0, B5.day_count, 2)
    assert r.ytm == pytest.approx(0.06, abs=1e-12)


def test_textbook_two_year_bond():
    b = bond(D(2024, 1, 15), D(2026, 1, 15), cpn=0.05)
    r = solve_yield(b.cash_flows(), D(2024, 1, 15), 98.1414507985948, b.day_count, 2)
    assert r.ytm == pytest.approx(0.06, abs=1e-12)


def test_zero_coupon_closed_form():
    b = bond(D(2025, 3, 31), D(2030, 3, 31), cpn=0.0, f=1)
    r = solve_yield(b.cash_flows(), D(2025, 3, 31), 100 / 1.07 ** 5, b.day_count, 1)
    assert r.ytm == pytest.approx(0.07, abs=1e-12)


# ------------------------------------------------------------------ round trips
@pytest.mark.parametrize("y", [-1.9, -0.5, -0.05, -0.01, 0.0, 0.0001, 0.03, 0.0654321,
                               0.12, 0.5, 1.0, 5.0, 50.0])
@pytest.mark.parametrize("settle", [D(2024, 1, 15), D(2025, 4, 15), D(2025, 1, 14), D(2028, 12, 31)])
def test_price_yield_price_round_trip(y, settle):
    r, clean = roundtrip(B5, settle, y)
    p2 = price(FL5, settle, r.ytm, B5.day_count, 2).clean
    assert abs(p2 - clean) < 1e-10
    assert r.ytm == pytest.approx(y, abs=1e-8, rel=1e-8) or abs(clean) < 1e-6


def test_very_long_and_very_short_bonds():
    long_ = bond(D(2024, 1, 15), D(2124, 1, 15))
    r, clean = roundtrip(long_, D(2024, 1, 15), 0.045)
    assert r.ytm == pytest.approx(0.045, abs=1e-10)
    short = bond(D(2024, 1, 1), D(2024, 1, 8), f=12, dc="ACT/365F")
    r, clean = roundtrip(short, D(2024, 1, 2), 0.05)
    assert r.ytm == pytest.approx(0.05, abs=1e-8)


@pytest.mark.parametrize("m", [1, 2, 4, 12])
def test_all_compounding_frequencies(m):
    r, _ = roundtrip(B5, D(2025, 4, 15), 0.07, m=m)
    assert r.ytm == pytest.approx(0.07, abs=1e-11)


def test_deterministic():
    a, _ = roundtrip(B5, D(2025, 4, 15), 0.0654321)
    b, _ = roundtrip(B5, D(2025, 4, 15), 0.0654321)
    assert a == b


# ------------------------------------------------------------------ Newton vs Brent
def test_newton_and_brent_agree():
    clean = price(FL5, D(2025, 4, 15), 0.0777, B5.day_count, 2).clean
    n = solve_yield(FL5, D(2025, 4, 15), clean, B5.day_count, 2, method="newton")
    b = solve_yield(FL5, D(2025, 4, 15), clean, B5.day_count, 2, method="brent")
    assert (n.method, b.method) == ("newton", "brent")
    assert n.ytm == pytest.approx(b.ytm, abs=1e-11)


def test_fallback_to_brent_when_newton_is_starved():
    clean = price(FL5, D(2025, 4, 15), 0.0777, B5.day_count, 2).clean
    r = solve_yield(FL5, D(2025, 4, 15), clean, B5.day_count, 2, max_newton_iter=1)
    assert r.method == "brent" and r.ytm == pytest.approx(0.0777, abs=1e-11)


def test_newton_only_raises_when_it_cannot_converge():
    clean = price(FL5, D(2025, 4, 15), 0.0777, B5.day_count, 2).clean
    with pytest.raises(YieldSolverError):
        solve_yield(FL5, D(2025, 4, 15), clean, B5.day_count, 2, method="newton", max_newton_iter=1)


def test_newton_converges_in_few_iterations():
    worst = 0
    for y in (-0.5, -0.01, 0.0, 0.03, 0.08, 0.3, 1.0, 5.0):
        r, _ = roundtrip(B5, D(2025, 4, 15), y)
        assert r.method == "newton"
        worst = max(worst, r.iterations)
    assert worst <= 15


# ------------------------------------------------------------------ failure modes
@pytest.mark.parametrize("clean", [0.0, -5.0, float("nan"), float("inf")])
def test_bad_prices_raise(clean):
    with pytest.raises(YieldSolverError):
        solve_yield(FL5, D(2025, 1, 15), clean, B5.day_count, 2)


def test_price_at_or_below_cash_due_now_raises():
    times = [(5.0, 0.0), (105.0, 0.5)]
    for target in (5.0, 4.0):
        with pytest.raises(YieldSolverError):
            solve_yield_from_times(times, target, 2)


def test_all_cash_at_settlement_raises():
    with pytest.raises(YieldSolverError):
        solve_yield_from_times([(100.5, 0.0)], 100.0, 12)


def test_cash_due_now_is_handled_when_price_is_above_it():
    times = [(5.0, 0.0), (105.0, 0.5)]
    r = solve_yield_from_times(times, 108.0, 2)
    assert dirty_price_from_times(times, r.ytm, 2) == pytest.approx(108.0, abs=1e-10)


def test_settlement_after_maturity_raises():
    with pytest.raises(ValueError):
        solve_yield(FL5, D(2029, 1, 15), 100.0, B5.day_count, 2)


def test_invalid_compounding_and_method():
    with pytest.raises(ValueError):
        solve_yield(FL5, D(2025, 1, 15), 100.0, B5.day_count, 3)
    with pytest.raises(ValueError):
        solve_yield(FL5, D(2025, 1, 15), 100.0, B5.day_count, 2, method="secant")


# ------------------------------------------------------------------ properties
dates = st.dates(min_value=date(2000, 1, 1), max_value=date(2060, 12, 31))
DCS = ["30/360US", "30/360BOND", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT_ISDA", "ACT/ACT_ICMA"]


@settings(max_examples=300, deadline=None)
@given(issue=dates, n=st.integers(2, 365 * 40), f=st.sampled_from([1, 2, 4, 12]),
       dc=st.sampled_from(DCS), eom=st.booleans(), cpn=st.floats(0.0, 0.25),
       frac=st.floats(0.0, 0.999), y=st.floats(-0.02, 0.60),
       stub=st.sampled_from(["short", "long"]))
def test_round_trip_property(issue, n, f, dc, eom, cpn, frac, y, stub):
    b = bond(issue, issue + timedelta(days=n), cpn=cpn, f=f, dc=dc, eom=eom, stub=stub)
    fl = b.cash_flows()
    s = issue + timedelta(days=int(frac * n))
    times = cashflow_times(fl, s, b.day_count)
    if times[-1][1] <= 1e-6:      # final flow at t=0 (30/360 quirk): yield undefined
        return
    p = price(fl, s, y, b.day_count, f)
    r = solve_yield(fl, s, p.clean, b.day_count, f)
    p2 = price(fl, s, r.ytm, b.day_count, f)
    assert abs(p2.clean - p.clean) <= 1e-9 * max(1.0, p.clean)
    assert r.ytm > -f
    brent = solve_yield(fl, s, p.clean, b.day_count, f, method="brent")
    assert abs(price(fl, s, brent.ytm, b.day_count, f).clean - p.clean) <= 1e-9 * max(1.0, p.clean)
