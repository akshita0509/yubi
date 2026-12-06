from datetime import date, timedelta

import pytest
from hypothesis import given, settings, strategies as st

from bondengine.models import Bond
from bondengine.pricing import (
    accrued_interest, cashflow_times, locate_period, price, price_decimal,
)

D = date


def bond(issue, mat, cpn=0.06, f=2, dc="30/360US", **kw):
    kw.setdefault("bdc", "Unadjusted")
    return Bond.from_dict(dict(issue=issue, maturity=mat, coupon=cpn, frequency=f,
                               day_count=dc, **kw))


def px(b, settle, y, m=None):
    return price(b.cash_flows(), settle, y, b.day_count, m or b.frequency)


B5 = bond(D(2024, 1, 15), D(2029, 1, 15))  # 6% semi, 5y, 30/360US


# ------------------------------------------------------------------ known values
def test_textbook_two_year_5pct_at_6pct():
    b = bond(D(2024, 1, 15), D(2026, 1, 15), cpn=0.05)
    r = px(b, D(2024, 1, 15), 0.06)
    assert r.dirty == pytest.approx(98.1414507985948, abs=1e-10)
    assert r.accrued == 0.0 and r.clean == r.dirty


def test_par_bond_on_coupon_date():
    for settle in (D(2025, 1, 15), D(2024, 7, 15), D(2024, 1, 15)):
        r = px(B5, settle, 0.06)
        assert r.dirty == pytest.approx(100.0, abs=1e-10)
        assert r.clean == pytest.approx(100.0, abs=1e-10)


def test_mid_period_dirty_at_par_yield_grows_by_elapsed_fraction():
    r = px(B5, D(2025, 4, 15), 0.06)  # exactly half way through the period
    assert r.dirty == pytest.approx(100 * 1.03 ** 0.5, abs=1e-10)
    assert r.accrued == pytest.approx(1.5)
    assert r.clean == pytest.approx(100 * 1.03 ** 0.5 - 1.5, abs=1e-10)


def test_zero_coupon_matches_closed_form():
    b = bond(D(2025, 3, 31), D(2030, 3, 31), cpn=0.0, f=1)
    r = px(b, D(2025, 3, 31), 0.07)
    assert r.dirty == pytest.approx(100 / 1.07 ** 5, abs=1e-10)
    assert r.accrued == 0.0


def test_compounding_override():
    b = bond(D(2025, 3, 31), D(2030, 3, 31), cpn=0.0, f=1)
    assert px(b, D(2025, 3, 31), 0.07, m=2).dirty == pytest.approx(100 / 1.035 ** 10, abs=1e-10)


# ------------------------------------------------------------------ settlement edge cases
def test_accrued_around_coupon_date():
    fl = B5.cash_flows()
    dc = B5.day_count
    assert accrued_interest(fl, D(2025, 1, 15), dc) == 0.0                       # on coupon date
    assert accrued_interest(fl, D(2025, 1, 14), dc) == pytest.approx(3 * 179 / 180)  # day before
    assert accrued_interest(fl, D(2025, 1, 16), dc) == pytest.approx(3 / 180)        # day after


def test_coupon_date_excludes_paid_coupon():
    fl = B5.cash_flows()
    assert locate_period(fl, D(2025, 1, 15)) == 2          # period starting that day (flows 0,1 already paid)
    assert len(cashflow_times(fl, D(2025, 1, 15), B5.day_count)) == 8


def test_settlement_on_issue_date_allowed():
    assert px(B5, D(2024, 1, 15), 0.05).accrued == 0.0


def test_settlement_on_or_after_maturity_raises():
    for s in (D(2029, 1, 15), D(2030, 1, 1)):
        with pytest.raises(ValueError):
            px(B5, s, 0.05)


def test_settlement_before_issue_raises():
    with pytest.raises(ValueError):
        px(B5, D(2023, 12, 31), 0.05)


def test_settlement_inside_short_first_stub():
    b = bond(D(2024, 3, 10), D(2026, 1, 15))
    fl = b.cash_flows()
    # stub 10 Mar..15 Jul 2024 (125 days 30/360), 60 days elapsed at 10 May
    assert accrued_interest(fl, D(2024, 5, 10), b.day_count) == pytest.approx(100 * 0.06 * 60 / 360)
    t0 = cashflow_times(fl, D(2024, 5, 10), b.day_count)[0][1]
    assert t0 == pytest.approx(65 / 360)  # remaining stub time on the day-count basis


def test_icma_accrued_is_actual_days_over_actual_period():
    b = bond(D(2024, 1, 15), D(2029, 1, 15), dc="ACT/ACT_ICMA")
    # period 15 Jan..15 Jul 2025 = 181 days; 10 Mar is 54 days in
    a = accrued_interest(b.cash_flows(), D(2025, 3, 10), b.day_count)
    assert a == pytest.approx(3.0 * 54 / 181)


# ------------------------------------------------------------------ rates
def test_price_strictly_decreasing_in_yield():
    ys = [-0.02 + 0.005 * i for i in range(60)]
    ps = [px(B5, D(2025, 4, 15), y).dirty for y in ys]
    assert all(a > b for a, b in zip(ps, ps[1:]))


def test_negative_yield_gives_premium():
    assert px(B5, D(2025, 1, 15), -0.01).clean > 100.0


def test_zero_yield_is_sum_of_cash_flows():
    r = px(B5, D(2025, 1, 15), 0.0)
    assert r.dirty == pytest.approx(8 * 3.0 + 100.0, abs=1e-12)


@pytest.mark.parametrize("y,m", [(-2.0, 2), (-3.0, 2), (-1.0, 1), (float("nan"), 2), (float("inf"), 2)])
def test_invalid_yield_raises(y, m):
    with pytest.raises(ValueError):
        px(B5, D(2025, 1, 15), y, m=m)


def test_invalid_compounding_raises():
    with pytest.raises(ValueError):
        px(B5, D(2025, 1, 15), 0.05, m=3)


def test_extreme_yields_stay_finite_and_positive():
    for y in (5.0, 50.0, -1.9):
        r = px(B5, D(2025, 4, 15), y)
        assert r.dirty > 0 and r.dirty == r.dirty


def test_very_short_and_very_long_maturities():
    short = bond(D(2024, 1, 1), D(2024, 1, 8), f=12)
    assert px(short, D(2024, 1, 2), 0.05).dirty == pytest.approx(100.0, rel=1e-2)
    long_ = bond(D(2024, 1, 15), D(2124, 1, 15), f=2)
    assert px(long_, D(2024, 1, 15), 0.06).dirty == pytest.approx(100.0, abs=1e-8)


def test_30_360_day_before_a_31st_has_zero_time_left():
    # 30/360 treats 30 Mar and 31 Mar as the same day, so the final cash flow is at t=0
    # and the price is (correctly, by convention) insensitive to yield.
    b = bond(D(2024, 1, 1), D(2024, 3, 31), f=12)
    fl, s = b.cash_flows(), D(2024, 3, 30)
    assert cashflow_times(fl, s, b.day_count) == [(pytest.approx(100.5), 0.0)]
    assert px(b, s, 0.0).dirty == px(b, s, 0.6, m=12).dirty


# ------------------------------------------------------------------ Decimal reference parity
def test_decimal_reference_matches_float_on_known_bond():
    fl = B5.cash_flows()
    s = D(2025, 4, 15)
    f = price(fl, s, 0.0654321, B5.day_count, 2)
    d = price_decimal(fl, s, 0.0654321, B5.day_count, 2)
    assert abs(float(d.dirty) - f.dirty) < 1e-11
    assert abs(float(d.clean) - f.clean) < 1e-11
    assert abs(float(d.accrued) - f.accrued) < 1e-14


def test_determinism_bit_identical():
    a = px(B5, D(2025, 4, 15), 0.0654321)
    b = px(B5, D(2025, 4, 15), 0.0654321)
    assert a == b


# ------------------------------------------------------------------ properties
dates = st.dates(min_value=date(2000, 1, 1), max_value=date(2060, 12, 31))
DCS = ["30/360US", "30/360BOND", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT_ISDA", "ACT/ACT_ICMA"]


@settings(max_examples=250, deadline=None)
@given(issue=dates, n=st.integers(2, 365 * 40), f=st.sampled_from([1, 2, 4, 12]),
       dc=st.sampled_from(DCS), eom=st.booleans(), cpn=st.floats(0.0, 0.25),
       frac=st.floats(0.0, 0.999), y=st.floats(-0.02, 0.60),
       stub=st.sampled_from(["short", "long"]))
def test_pricing_invariants(issue, n, f, dc, eom, cpn, frac, y, stub):
    mat = issue + timedelta(days=n)
    b = bond(issue, mat, cpn=cpn, f=f, dc=dc, eom=eom, stub=stub)
    fl = b.cash_flows()
    s = issue + timedelta(days=int(frac * n))
    r = price(fl, s, y, b.day_count, f)
    i = locate_period(fl, s)

    assert r.dirty > 0
    assert 0.0 <= r.accrued <= fl[i].coupon * (1 + 1e-12) + 1e-12
    assert r.clean == pytest.approx(r.dirty - r.accrued, abs=1e-12)

    times = cashflow_times(fl, s, b.day_count)
    ts = [t for _, t in times]
    assert all(t > 0 for t in ts) or ts[0] >= 0
    assert all(a < c for a, c in zip(ts, ts[1:]))

    # y = 0 -> price is the plain sum of remaining cash flows
    assert price(fl, s, 0.0, b.day_count, f).dirty == pytest.approx(sum(a for a, _ in times), rel=1e-12)

    # float path agrees with 50-digit reference
    d = price_decimal(fl, s, y, b.day_count, f)
    assert abs(float(d.dirty) - r.dirty) < 1e-9
    assert abs(float(d.clean) - r.clean) < 1e-9

    # monotone in yield (strict unless every cash flow is at t=0, see test below)
    bumped = price(fl, s, y + 0.001, b.day_count, f).dirty
    assert bumped <= r.dirty
    if ts[-1] > 1e-6:
        assert bumped < r.dirty
