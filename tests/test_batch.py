import math
import random
from datetime import date

import numpy as np
import pytest

from bondengine.batch import (
    FAILED, FALLBACK_OK, NEWTON_OK, PackedBonds, pack_bonds, pack_times, price_batch,
    risk_batch, solve_yield_batch,
)
from bondengine.models import Bond
from bondengine.pricing import cashflow_times, price
from bondengine.risk import risk
from bondengine.yield_solver import YieldSolverError, solve_yield
from bondengine.yield_solver import solve_yield_from_times as solve_yield_from_times_ref

D = date


def mk(issue, mat, cpn, f, dc, **kw):
    kw.setdefault("bdc", "Unadjusted")
    return Bond.from_dict(dict(issue=issue, maturity=mat, coupon=cpn, frequency=f, day_count=dc, **kw))


def random_book(n, seed=1):
    rng, out = random.Random(seed), []
    for _ in range(n):
        f = rng.choice([1, 2, 4, 12])
        issue = D(rng.randint(2015, 2024), rng.randint(1, 12), rng.randint(1, 28))
        mat = D(issue.year + rng.randint(1, 30), rng.randint(1, 12), rng.randint(1, 28))
        b = mk(issue, mat, rng.choice([0.0, rng.uniform(0.005, 0.12)]), f,
               rng.choice(["30/360US", "ACT/365F", "ACT/360", "ACT/ACT_ICMA"]),
               stub=rng.choice(["short", "long"]))
        span = (mat - issue).days
        settle = issue + (mat - issue) * 0 + __import__("datetime").timedelta(days=rng.randint(0, span - 1))
        out.append((b, settle, rng.choice([f, f, 1, 2]), rng.uniform(-0.01, 0.2)))
    return out


BOOK = random_book(250)
BONDS = [b for b, _, _, _ in BOOK]
SETTLE = [s for _, s, _, _ in BOOK]
COMP = [m for _, _, m, _ in BOOK]
YLD = np.array([y for *_, y in BOOK])
PACK = pack_bonds(BONDS, SETTLE, COMP)


# ------------------------------------------------------------------ packing
def test_pack_layout_is_flat_and_readonly():
    assert len(PACK) == 250
    T = int(PACK.lengths.sum())
    assert PACK.amounts.shape == PACK.k.shape == PACK.row.shape == (T,)      # no padding
    assert PACK.lengths.min() >= 1 and PACK.lengths.max() > PACK.lengths.min()   # ragged on purpose
    np.testing.assert_array_equal(PACK.offsets, np.cumsum(PACK.lengths) - PACK.lengths)
    np.testing.assert_array_equal(np.bincount(PACK.row, minlength=250), PACK.lengths)
    for arr in (PACK.amounts, PACK.k, PACK.m, PACK.accrued, PACK.lengths, PACK.offsets, PACK.row):
        assert not arr.flags.writeable
        with pytest.raises(ValueError):
            arr[...] = 0


def test_times_round_trip_matches_scalar_times():
    for i in (0, 17, 99, 249):
        ref = cashflow_times(BONDS[i].cash_flows(), SETTLE[i], BONDS[i].day_count)
        got = PACK.times(i)
        assert len(got) == len(ref)
        for (a, t), (a2, t2) in zip(ref, got):
            assert a2 == a and t2 == pytest.approx(t, rel=1e-15, abs=0)


def test_slice_is_independent_and_consistent():
    s = PACK.slice(10, 20)
    assert len(s) == 10
    np.testing.assert_allclose(price_batch(s, YLD[10:20]).dirty, price_batch(PACK, YLD).dirty[10:20], rtol=1e-14)
    last = PACK.slice(240, 999)
    assert len(last) == 10 and len(PACK.slice(5, 5)) == 0
    np.testing.assert_allclose(risk_batch(last, YLD[240:]).dv01, risk_batch(PACK, YLD).dv01[240:], rtol=1e-13)


def test_pack_validation():
    with pytest.raises(ValueError):
        pack_times([[(100.0, 1.0)], []], 2)
    with pytest.raises(ValueError):
        pack_times([[(100.0, 1.0)]], 3)
    with pytest.raises(ValueError):
        pack_times([[(100.0, 1.0)]], [2, 2])
    with pytest.raises(ValueError):
        pack_times([[(float("nan"), 1.0)]], 2)
    with pytest.raises(ValueError):
        pack_bonds(BONDS[:2], [D(2025, 1, 1)])
    e = pack_times([], 2)
    assert len(e) == 0 and price_batch(e, 0.05).dirty.shape == (0,)


# ------------------------------------------------------------------ equals the scalar engine
def test_price_batch_matches_scalar():
    got = price_batch(PACK, YLD)
    for i, (b, s, m, y) in enumerate(BOOK):
        ref = price(b.cash_flows(), s, y, b.day_count, m)
        assert got.dirty[i] == pytest.approx(ref.dirty, rel=1e-13)
        assert got.accrued[i] == pytest.approx(ref.accrued, rel=1e-15, abs=1e-15)
        assert got.clean[i] == pytest.approx(ref.clean, rel=1e-12, abs=1e-11)


def test_risk_batch_matches_scalar():
    got = risk_batch(PACK, YLD)
    for i, (b, s, m, y) in enumerate(BOOK):
        ref = risk(b.cash_flows(), s, y, b.day_count, m)
        for f in ("dirty", "macaulay", "modified", "convexity", "dv01"):
            assert getattr(got, f)[i] == pytest.approx(getattr(ref, f), rel=1e-12)


def test_solve_yield_batch_matches_scalar_and_round_trips():
    clean = price_batch(PACK, YLD).clean
    got = solve_yield_batch(PACK, clean)
    assert np.all(got.status != FAILED)
    assert np.all(got.iterations[got.status == NEWTON_OK] > 0)
    for i, (b, s, m, y) in enumerate(BOOK):
        ref = solve_yield(b.cash_flows(), s, float(clean[i]), b.day_count, m)
        assert got.ytm[i] == pytest.approx(ref.ytm, rel=1e-10, abs=1e-12)
        assert got.ytm[i] == pytest.approx(y, abs=1e-7, rel=1e-7)


def test_scalar_yield_broadcasts():
    a = price_batch(PACK, 0.05).dirty
    b = price_batch(PACK, np.full(250, 0.05)).dirty
    np.testing.assert_array_equal(a, b)


def test_batch_has_no_cross_talk_between_bonds():
    clean = price_batch(PACK, YLD).clean
    perm = np.random.default_rng(0).permutation(250)
    sub = pack_bonds([BONDS[i] for i in perm], [SETTLE[i] for i in perm], [COMP[i] for i in perm])
    np.testing.assert_allclose(price_batch(sub, YLD[perm]).clean, clean[perm], rtol=1e-13, atol=1e-11)
    np.testing.assert_allclose(solve_yield_batch(sub, clean[perm]).ytm,
                               solve_yield_batch(PACK, clean).ytm[perm], rtol=1e-11, atol=1e-13)


# ------------------------------------------------------------------ robustness
def test_fallback_path_gives_same_answers():
    clean = price_batch(PACK, YLD).clean
    forced = solve_yield_batch(PACK, clean, max_iter=1)      # Newton can't finish -> scalar solver
    assert np.all(forced.status != FAILED)
    assert np.sum(forced.status == FALLBACK_OK) > 50      # rows Newton cannot finish in 1 step (some are exact in 1)
    base = solve_yield_batch(PACK, clean)
    np.testing.assert_allclose(forced.ytm, base.ytm, rtol=1e-9, atol=1e-11)


def test_bad_prices_fail_per_element_without_sinking_the_batch():
    b = mk(D(2024, 1, 15), D(2029, 1, 15), 0.06, 2, "30/360US")
    p = pack_bonds([b] * 5, D(2026, 12, 5))
    good = price(b.cash_flows(), D(2026, 12, 5), 0.05, b.day_count, 2).clean
    clean = np.array([good, -5.0, -1e3, float("nan"), good])   # dirty <= 0 -> no yield
    r = solve_yield_batch(p, clean)
    assert list(r.status) == [NEWTON_OK, FAILED, FAILED, FAILED, NEWTON_OK]
    assert np.isnan(r.ytm[1:4]).all() and r.ytm[0] == pytest.approx(0.05, abs=1e-11)
    assert r.ytm[0] == r.ytm[4]
    with pytest.raises(YieldSolverError):
        solve_yield_batch(p, clean, strict=True)


def test_bond_with_everything_due_at_settlement_fails_like_the_scalar_solver():
    p = pack_times([[(105.0, 0.0)], [(105.0, 1.0)]], 1)
    r = solve_yield_batch(p, [100.0, 100.0])
    assert r.status[0] == FAILED and r.status[1] == NEWTON_OK
    with pytest.raises(YieldSolverError):
        solve_yield_from_times_ref([(105.0, 0.0)], 100.0, 1)


def test_price_below_cash_due_now_has_no_yield():
    p = pack_times([[(100.0, 0.0), (5.0, 1.0)], [(105.0, 1.0)]], 1)
    r = solve_yield_batch(p, [90.0, 100.0])         # first: dirty 90 <= 100 due now
    assert r.status[0] == FAILED and r.status[1] != FAILED
    assert r.ytm[1] == pytest.approx(0.05, abs=1e-12)


@pytest.mark.parametrize("y", [-1.9, -0.5, 0.0, 2.0, 50.0])
def test_extreme_yields_match_scalar(y):
    sub = pack_bonds(BONDS[:40], SETTLE[:40], 2)
    got = price_batch(sub, y).dirty
    for i in range(40):
        b = BONDS[i]
        ref = price(b.cash_flows(), SETTLE[i], y, b.day_count, 2).dirty
        assert got[i] == pytest.approx(ref, rel=1e-12)


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        price_batch(PACK, YLD[:10])                     # wrong shape
    bad = YLD.copy()
    bad[3] = float("nan")
    with pytest.raises(ValueError):
        price_batch(PACK, bad)
    bad[3] = -3.0                                       # y/m <= -1
    with pytest.raises(ValueError):
        risk_batch(PACK, bad)
    with pytest.raises(ValueError):
        solve_yield_batch(PACK, np.ones(7))


def test_sample_termsheets_end_to_end():
    import json, pathlib
    sheets = json.loads((pathlib.Path(__file__).parent.parent / "data" / "sample_termsheets.json").read_text())
    bonds = [Bond.from_dict(s) for s in sheets]
    p = pack_bonds(bonds, [date.fromisoformat(s["settlement"]) for s in sheets])
    ys = np.array([s["yield"] for s in sheets])
    assert price_batch(p, ys).clean == pytest.approx([99.020002, 79.878474, 100.290407], abs=1e-6)
    np.testing.assert_allclose(solve_yield_batch(p, price_batch(p, ys).clean).ytm, ys, atol=1e-12)


def test_take_selects_reorders_and_repeats():
    idx = [7, 0, 7, 249, 3]
    sub = PACK.take(idx)
    assert len(sub) == 5
    full = price_batch(PACK, YLD).dirty
    np.testing.assert_allclose(price_batch(sub, YLD[idx]).dirty, full[idx], rtol=1e-14)
    assert [sub.times(j) for j in range(5)] == [PACK.times(i) for i in idx]
    assert len(PACK.take([])) == 0
    np.testing.assert_array_equal(PACK.take(np.arange(250)).amounts, PACK.amounts)
    for bad in ([250], [-1]):
        with pytest.raises(IndexError):
            PACK.take(bad)


def test_cached_schedules_give_bit_identical_packing():
    sched = [b.cash_flows() for b in BONDS]
    cached = pack_bonds(BONDS, SETTLE, COMP, schedules=sched)
    for f in ("amounts", "k", "m", "accrued", "lengths", "offsets", "row"):
        np.testing.assert_array_equal(getattr(cached, f), getattr(PACK, f))
    # same schedules, a different settlement date: still agrees with building from scratch
    later = [max(s, b.issue) for b, s in zip(BONDS, SETTLE)]
    np.testing.assert_array_equal(pack_bonds(BONDS, later, COMP, schedules=sched).amounts,
                                  pack_bonds(BONDS, later, COMP).amounts)
    with pytest.raises(ValueError):
        pack_bonds(BONDS, SETTLE, COMP, schedules=sched[:10])
