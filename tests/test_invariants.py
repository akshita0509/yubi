"""Property-based invariants over random valid term sheets (Step 10).

Each property draws a random bond (any frequency, day count, business-day convention,
stub rule, EOM flag, coupon incl. zero, tenor from weeks to 40 years) and a settlement
date anywhere inside its life, then asserts one invariant from the brief.
"""
import math
from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import assume, given, strategies as st

from bondengine.batch import pack_bonds, price_batch, risk_batch, solve_yield_batch
from bondengine.models import Bond
from bondengine.pricing import cashflow_times, price, price_decimal
from bondengine.risk import fd_risk_from_times, risk, risk_from_times
from bondengine.yield_solver import solve_yield

FREQS = [1, 2, 4, 12]
DCS = ["30/360US", "30/360BOND", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT_ISDA", "ACT/ACT_ICMA"]
PAR_DCS = ["30/360US", "30/360BOND", "30E/360", "ACT/ACT_ICMA"]    # accrual fraction == 1/f on regular periods
BDCS = ["Unadjusted", "Following", "ModifiedFollowing", "Preceding"]


def make(issue, maturity, cpn, f, dc, bdc="Unadjusted", eom=False, stub="short"):
    return Bond.from_dict(dict(issue=issue, maturity=maturity, coupon=cpn, frequency=f, day_count=dc,
                               bdc=bdc, eom=eom, stub=stub))


def add_months(d: date, months: int) -> date:
    y, m = divmod(d.year * 12 + d.month - 1 + months, 12)
    return date(y, m + 1, d.day)


@st.composite
def bond_and_settlement(draw, day_counts=DCS, max_years=40, min_days=20, zero_ok=True):
    f = draw(st.sampled_from(FREQS))
    issue = draw(st.dates(date(2000, 1, 1), date(2035, 12, 31)))
    span = draw(st.integers(min_days, 365 * max_years))
    cpn = draw(st.one_of(st.just(0.0), st.floats(0.001, 0.15)) if zero_ok else st.floats(0.001, 0.15))
    b = make(issue, issue + timedelta(days=span), cpn, f, draw(st.sampled_from(day_counts)),
             draw(st.sampled_from(BDCS)), draw(st.booleans()), draw(st.sampled_from(["short", "long"])))
    return b, issue + timedelta(days=draw(st.integers(0, span - 1)))


@st.composite
def regular_bond(draw, max_years=30):
    """Whole number of regular periods, day-of-month <= 27: par must be exact.

    Day 28 is excluded on purpose: 28 Feb is the last day of February in non-leap years, and 30/360 US
    then counts it as the 30th, so 28 Feb -> 28 May is 88 days, not 90 (pinned in test_edge_cases).
    Found by the 'hunt' profile."""
    f = draw(st.sampled_from(FREQS))
    issue = date(draw(st.integers(2000, 2030)), draw(st.integers(1, 12)), draw(st.integers(1, 27)))
    n = draw(st.integers(1, max_years * f))
    step = 12 // f
    b = make(issue, add_months(issue, n * step), draw(st.floats(0.001, 0.15)), f, draw(st.sampled_from(PAR_DCS)))
    return b, [add_months(issue, k * step) for k in range(n)]      # every coupon date, issue first


def live_times(b, s):
    """Cash-flow times at settlement; skip the one genuinely undefined case (all flows at t = 0)."""
    t = cashflow_times(b.cash_flows(), s, b.day_count)
    assume(any(tt > 0 for _, tt in t))
    return t


YIELD = st.floats(-0.02, 0.5)


# ------------------------------------------------------------------ the invariants from the brief
@given(rb=regular_bond(), data=st.data())
def test_par_on_a_coupon_date(rb, data):
    """yield == coupon rate on a coupon date  =>  clean price is exactly the face value."""
    b, dates = rb
    s = data.draw(st.sampled_from(dates))
    r = price(b.cash_flows(), s, b.coupon, b.day_count, b.frequency)
    assert r.accrued == 0.0
    assert r.clean == pytest.approx(100.0, abs=1e-9)


@given(bs=bond_and_settlement(), y=YIELD)
def test_price_yield_price_round_trip(bs, y):
    b, s = bs
    live_times(b, s)
    fl = b.cash_flows()
    clean = price(fl, s, y, b.day_count, b.frequency).clean
    solved = solve_yield(fl, s, clean, b.day_count, b.frequency).ytm
    assert abs(price(fl, s, solved, b.day_count, b.frequency).clean - clean) < 1e-10 * max(1.0, abs(clean))


@given(bs=bond_and_settlement(), y=YIELD, dy=st.floats(1e-3, 0.3))
def test_price_strictly_decreasing_in_yield(bs, y, dy):
    """Holds whenever some cash flow is due after settlement in day-count time. (If every remaining
    flow has t == 0 -- 30/360 treats Jul 31 -> Aug 1 as zero days -- the price cannot depend on y;
    that convention is pinned in test_edge_cases.)"""
    b, s = bs
    live_times(b, s)
    fl = b.cash_flows()
    lo = price(fl, s, y, b.day_count, b.frequency)
    hi = price(fl, s, y + dy, b.day_count, b.frequency)
    assert hi.dirty < lo.dirty and hi.clean < lo.clean


@given(bs=bond_and_settlement(zero_ok=False), y=YIELD)
def test_price_decreasing_in_yield_even_for_tiny_steps(bs, y):
    b, s = bs
    live_times(b, s)
    fl = b.cash_flows()
    p = [price(fl, s, y + i * 1e-6, b.day_count, b.frequency).dirty for i in range(4)]
    assert p[0] > p[1] > p[2] > p[3]


@given(bs=bond_and_settlement(), y=YIELD)
def test_zero_coupon_macaulay_duration_is_time_to_maturity(bs, y):
    b, s = bs
    z = make(b.issue, b.maturity, 0.0, b.frequency, b.day_count.value, b.bdc.value, b.eom, b.stub)
    t = live_times(z, s)
    r = risk(z.cash_flows(), s, y, z.day_count, z.frequency)
    assert r.macaulay == pytest.approx(t[-1][1], rel=1e-12)
    assert r.modified == pytest.approx(t[-1][1] / (1 + y / z.frequency), rel=1e-12)


@given(bs=bond_and_settlement(), y=YIELD)
def test_analytic_risk_matches_finite_difference(bs, y):
    b, s = bs
    t = live_times(b, s)
    a, f = risk_from_times(t, y, b.frequency), fd_risk_from_times(t, y, b.frequency)
    tol = (1e-4 * (a.macaulay + 1.0)) ** 2          # central-difference truncation ~ (h D)^2
    assert a.modified == pytest.approx(f.modified, rel=1e-6 + tol)
    assert a.dv01 == pytest.approx(f.dv01, rel=1e-6 + tol)
    assert a.convexity == pytest.approx(f.convexity, rel=1e-5 + tol, abs=1e-5)


@given(bs=bond_and_settlement(), y=YIELD)
def test_decimal_reference_matches_float_path(bs, y):
    b, s = bs
    fl = b.cash_flows()
    f, d = price(fl, s, y, b.day_count, b.frequency), price_decimal(fl, s, y, b.day_count, b.frequency)
    assert f.dirty == pytest.approx(float(d.dirty), rel=1e-12)
    assert f.clean == pytest.approx(float(d.clean), rel=1e-12, abs=1e-11)


@given(st.lists(st.tuples(bond_and_settlement(), YIELD), min_size=1, max_size=12))
def test_batch_equals_scalar_for_every_bond(book):
    book = [((b, s), y) for (b, s), y in book]
    for (b, s), _ in book:
        live_times(b, s)
    bonds, sett = [b for (b, _), _ in book], [s for (_, s), _ in book]
    ys = np.array([y for _, y in book])
    comp = [b.frequency for b in bonds]
    p = pack_bonds(bonds, sett, comp)
    pb, rb = price_batch(p, ys), risk_batch(p, ys)
    sb = solve_yield_batch(p, pb.clean)
    for i, (b, s) in enumerate(zip(bonds, sett)):
        fl, m = b.cash_flows(), b.frequency
        pr, rk = price(fl, s, ys[i], b.day_count, m), risk(fl, s, ys[i], b.day_count, m)
        assert pb.dirty[i] == pytest.approx(pr.dirty, rel=1e-12)
        assert pb.clean[i] == pytest.approx(pr.clean, rel=1e-12, abs=1e-10)
        assert rb.modified[i] == pytest.approx(rk.modified, rel=1e-11)
        assert rb.convexity[i] == pytest.approx(rk.convexity, rel=1e-11)
        if sb.status[i] != 2:
            ref = solve_yield(fl, s, float(pb.clean[i]), b.day_count, m).ytm
            assert sb.ytm[i] == pytest.approx(ref, rel=1e-9, abs=1e-11)


@given(bs=bond_and_settlement(), y=YIELD)
def test_same_input_gives_bit_identical_output(bs, y):
    b, s = bs
    t = live_times(b, s)
    runs = []
    for _ in range(3):
        fl = b.cash_flows()
        pr = price(fl, s, y, b.day_count, b.frequency)
        rk = risk(fl, s, y, b.day_count, b.frequency)
        ytm = solve_yield(fl, s, pr.clean, b.day_count, b.frequency).ytm
        runs.append((pr, rk, ytm, cashflow_times(fl, s, b.day_count)))
    assert runs[0] == runs[1] == runs[2]


@given(st.lists(st.tuples(bond_and_settlement(), YIELD), min_size=2, max_size=12), st.randoms(use_true_random=False))
def test_batch_is_bit_identical_across_runs_and_row_order(book, rnd):
    for (b, s), _ in book:
        live_times(b, s)
    bonds, sett = [b for (b, _), _ in book], [s for (_, s), _ in book]
    ys = np.array([y for _, y in book])
    comp = [b.frequency for b in bonds]

    def run(order):
        p = pack_bonds([bonds[i] for i in order], [sett[i] for i in order], [comp[i] for i in order])
        pr, rk = price_batch(p, ys[order]), risk_batch(p, ys[order])
        return pr.dirty, rk.macaulay, rk.convexity, solve_yield_batch(p, pr.clean).ytm

    idx = list(range(len(bonds)))
    base = run(idx)
    again = run(idx)
    perm = idx[:]
    rnd.shuffle(perm)
    shuffled = run(perm)
    for a, b2, c in zip(base, again, shuffled):
        np.testing.assert_array_equal(a, b2)                          # run to run
        np.testing.assert_array_equal(a[perm], c)                     # independent of row position / neighbours
