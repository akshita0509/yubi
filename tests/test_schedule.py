from datetime import date, timedelta

import pytest
from hypothesis import given, settings, strategies as st

from bondengine.calendars import Calendar
from bondengine.schedule import generate_schedule

D = date


def sched(issue, mat, cpn=0.06, f=2, dc="30/360US", **kw):
    kw.setdefault("bdc", "Unadjusted")
    return generate_schedule(issue, mat, cpn, f, dc, **kw)


def ends(flows):
    return [cf.accrual_end for cf in flows]


# ------------------------------------------------------------------ regular
def test_regular_semiannual_five_year():
    fl = sched(D(2024, 1, 15), D(2029, 1, 15))
    assert len(fl) == 10
    assert ends(fl)[0] == D(2024, 7, 15) and ends(fl)[-1] == D(2029, 1, 15)
    assert all(cf.coupon == pytest.approx(3.0) for cf in fl)
    assert sum(cf.principal for cf in fl) == 100.0 and fl[-1].principal == 100.0


def test_zero_coupon():
    fl = sched(D(2025, 3, 31), D(2030, 3, 31), cpn=0.0, f=1)
    assert all(cf.coupon == 0.0 for cf in fl) and fl[-1].total == 100.0


def test_icma_regular_coupon_is_exactly_rate_over_f():
    fl = sched(D(2023, 2, 28), D(2028, 2, 29), cpn=0.0825, f=4, dc="ACT/ACT_ICMA", eom=True)
    assert all(cf.accrual_fraction == 0.25 for cf in fl)
    assert all(cf.coupon == pytest.approx(100 * 0.0825 / 4) for cf in fl)


# ------------------------------------------------------------------ end of month
def test_eom_rule_keeps_month_ends():
    fl = sched(D(2022, 8, 31), D(2024, 2, 29), eom=True)
    assert ends(fl) == [D(2023, 2, 28), D(2023, 8, 31), D(2024, 2, 29)]
    assert fl[0].accrual_start == D(2022, 8, 31)


def test_without_eom_day_is_anchored_to_maturity_day():
    fl = sched(D(2022, 8, 29), D(2024, 2, 29), eom=False)
    assert ends(fl) == [D(2023, 2, 28), D(2023, 8, 29), D(2024, 2, 29)]


def test_no_drift_on_monthly_31st():
    fl = sched(D(2023, 12, 31), D(2024, 5, 31), f=12)
    assert ends(fl) == [D(2024, 1, 31), D(2024, 2, 29), D(2024, 3, 31), D(2024, 4, 30), D(2024, 5, 31)]


def test_issue_on_leap_day():
    fl = sched(D(2024, 2, 29), D(2026, 2, 28), eom=True)
    assert len(fl) == 4 and fl[0].accrual_start == D(2024, 2, 29)
    assert ends(fl) == [D(2024, 8, 31), D(2025, 2, 28), D(2025, 8, 31), D(2026, 2, 28)]
    fl2 = sched(D(2024, 2, 29), D(2026, 2, 28), eom=False)  # 1-day-ish stub, no crash
    assert fl2[0].accrual_start == D(2024, 2, 29) and len(fl2) == 4


# ------------------------------------------------------------------ stubs
def test_short_first_stub_30_360():
    fl = sched(D(2024, 3, 10), D(2026, 1, 15))
    assert ends(fl) == [D(2024, 7, 15), D(2025, 1, 15), D(2025, 7, 15), D(2026, 1, 15)]
    assert fl[0].accrual_fraction == pytest.approx(125 / 360)
    assert fl[0].coupon == pytest.approx(100 * 0.06 * 125 / 360)


def test_short_first_stub_icma_uses_notional_period():
    fl = sched(D(2024, 3, 10), D(2026, 1, 15), dc="ACT/ACT_ICMA")
    assert fl[0].accrual_fraction == pytest.approx(127 / (2 * 182))  # ref 15 Jan-15 Jul 2024


def test_long_first_stub():
    fl = sched(D(2024, 3, 10), D(2026, 1, 15), stub="long")
    assert ends(fl) == [D(2025, 1, 15), D(2025, 7, 15), D(2026, 1, 15)]
    assert fl[0].accrual_fraction == pytest.approx(305 / 360)
    fl = sched(D(2024, 3, 10), D(2026, 1, 15), dc="ACT/ACT_ICMA", stub="long")
    assert fl[0].accrual_fraction == pytest.approx(127 / (2 * 182) + 0.5)


def test_single_period_bond_with_stub_request_long():
    fl = sched(D(2024, 3, 10), D(2024, 6, 15), stub="long")
    assert len(fl) == 1 and fl[0].principal == 100.0


# ------------------------------------------------------------------ business days
def test_payment_adjusted_accrual_unadjusted():
    # 15 Jun 2024 is a Saturday
    fl = sched(D(2023, 12, 15), D(2024, 6, 15), bdc="Following")
    assert fl[-1].accrual_end == D(2024, 6, 15)
    assert fl[-1].payment_date == D(2024, 6, 17)
    assert fl[-1].coupon == pytest.approx(3.0)  # unaffected by the roll


def test_holiday_calendar_used():
    cal = Calendar([D(2024, 6, 17)])
    fl = sched(D(2023, 12, 15), D(2024, 6, 15), bdc="Following", calendar=cal)
    assert fl[-1].payment_date == D(2024, 6, 18)


# ------------------------------------------------------------------ validation
@pytest.mark.parametrize("kw", [
    dict(issue=D(2024, 1, 1), mat=D(2024, 1, 1)),
    dict(issue=D(2024, 2, 1), mat=D(2024, 1, 1)),
    dict(cpn=-0.01),
    dict(f=3),
    dict(f=0),
    dict(face=0),
    dict(stub="medium"),
    dict(dc="ACT/999"),
])
def test_invalid_inputs_raise(kw):
    args = dict(issue=D(2024, 1, 1), mat=D(2026, 1, 1))
    args.update(kw)
    with pytest.raises(ValueError):
        sched(args.pop("issue"), args.pop("mat"), **args)


def test_30_360_one_day_period_has_zero_accrual():
    # 30 Jan -> 31 Jan is the same day under 30/360: zero accrual, zero coupon (by convention)
    fl = sched(D(2000, 1, 30), D(2000, 1, 31), f=1)
    assert len(fl) == 1 and fl[0].accrual_fraction == 0.0 and fl[0].coupon == 0.0
    assert fl[0].principal == 100.0


def test_deterministic():
    a = sched(D(2024, 3, 10), D(2034, 1, 31), f=4, dc="ACT/ACT_ICMA", eom=True, bdc="ModifiedFollowing")
    b = sched(D(2024, 3, 10), D(2034, 1, 31), f=4, dc="ACT/ACT_ICMA", eom=True, bdc="ModifiedFollowing")
    assert a == b


# ------------------------------------------------------------------ properties
dates = st.dates(min_value=date(2000, 1, 1), max_value=date(2060, 12, 31))


@settings(max_examples=300, deadline=None)
@given(issue=dates, days_to_mat=st.integers(1, 365 * 40), f=st.sampled_from([1, 2, 4, 12]),
       eom=st.booleans(), stub=st.sampled_from(["short", "long"]),
       bdc=st.sampled_from(["Unadjusted", "Following", "ModifiedFollowing", "Preceding"]),
       dc=st.sampled_from(["30/360US", "30/360BOND", "30E/360", "ACT/360", "ACT/365F",
                           "ACT/ACT_ISDA", "ACT/ACT_ICMA"]))
def test_schedule_invariants(issue, days_to_mat, f, eom, stub, bdc, dc):
    mat = issue + timedelta(days=days_to_mat)
    fl = generate_schedule(issue, mat, 0.05, f, dc, bdc=bdc, eom=eom, stub=stub)
    step = 12 // f
    # contiguous, covers [issue, maturity]
    assert fl[0].accrual_start == issue and fl[-1].accrual_end == mat
    for a, b in zip(fl, fl[1:]):
        assert a.accrual_end == b.accrual_start
        assert a.payment_date < b.payment_date
    # principal exactly once, at the end
    assert sum(cf.principal for cf in fl) == 100.0 and fl[-1].principal == 100.0
    assert all(cf.coupon >= 0 and cf.accrual_fraction >= 0 for cf in fl)
    # strictly positive except the 30/360 quirk where e.g. 30 Jan -> 31 Jan counts as 0 days
    assert all(cf.accrual_fraction > 0 for cf in fl if (cf.accrual_end - cf.accrual_start).days >= 3)
    # regular periods are ~ step months long
    for cf in fl[1:]:
        assert 28 * step <= (cf.accrual_end - cf.accrual_start).days <= 31 * step
    # adjusted payment dates are business days
    if bdc != "Unadjusted":
        assert all(cf.payment_date.weekday() < 5 for cf in fl)
    # EOM rule
    if eom and (mat + timedelta(days=1)).day == 1:
        assert all((cf.accrual_end + timedelta(days=1)).day == 1 for cf in fl)
