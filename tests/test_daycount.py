from datetime import date, timedelta

import pytest
from hypothesis import given, strategies as st

from bondengine.daycount import DayCount, days, year_fraction

D = date
dates = st.dates(min_value=date(1990, 1, 1), max_value=date(2090, 12, 31))


# ---------------------------------------------------------------- 30/360 family
def test_30_360_month_end_31st():
    # 31 Jan -> 31 Mar: both 31 capped to 30 => 60 days
    for dc in ("30/360BOND", "30/360US", "30E/360"):
        assert days(D(2024, 1, 31), D(2024, 3, 31), dc) == 60


def test_feb_end_rule_distinguishes_us_from_bond():
    s, e = D(2023, 2, 28), D(2023, 3, 31)  # 28 Feb 2023 is last day of Feb
    assert days(s, e, "30/360US") == 30    # D1 -> 30, D2 -> 30
    assert days(s, e, "30/360BOND") == 33  # no Feb rule


def test_both_dates_end_of_feb():
    s, e = D(2023, 2, 28), D(2024, 2, 29)
    assert days(s, e, "30/360US") == 360   # both become 30
    assert days(s, e, "30/360BOND") == 361
    assert days(s, e, "30E/360") == 361


def test_30e_vs_bond_when_d1_below_30():
    s, e = D(2024, 1, 15), D(2024, 3, 31)
    assert days(s, e, "30/360BOND") == 76  # D2 stays 31
    assert days(s, e, "30E/360") == 75     # D2 capped to 30


def test_full_year_is_360():
    for dc in ("30/360BOND", "30/360US", "30E/360"):
        assert year_fraction(D(2023, 5, 17), D(2024, 5, 17), dc) == 1.0


# ---------------------------------------------------------------- ACT/360, ACT/365F
def test_act_360_leap_year():
    assert days(D(2024, 1, 1), D(2024, 7, 1), "ACT/360") == 182
    assert year_fraction(D(2024, 1, 1), D(2024, 7, 1), "ACT/360") == pytest.approx(182 / 360)


def test_act_365f_ignores_leap_year():
    assert year_fraction(D(2024, 1, 1), D(2025, 1, 1), "ACT/365F") == pytest.approx(366 / 365)


# ---------------------------------------------------------------- ACT/ACT ISDA
def test_isda_textbook_example():
    # 1 Nov 2003 -> 1 May 2004: 61/365 + 121/366 = 0.497724...
    assert year_fraction(D(2003, 11, 1), D(2004, 5, 1), "ACT/ACT_ISDA") == pytest.approx(
        61 / 365 + 121 / 366, abs=1e-15)
    assert year_fraction(D(2003, 11, 1), D(2004, 5, 1), "ACT/ACT_ISDA") == pytest.approx(0.497724, abs=1e-6)


def test_isda_same_year_and_whole_years():
    assert year_fraction(D(2024, 1, 1), D(2024, 12, 31), "ACT/ACT_ISDA") == pytest.approx(365 / 366)
    assert year_fraction(D(2020, 1, 1), D(2025, 1, 1), "ACT/ACT_ISDA") == pytest.approx(5.0)


# ---------------------------------------------------------------- ACT/ACT ICMA
def test_icma_semiannual_period():
    ref_s, ref_e = D(2023, 7, 1), D(2024, 1, 1)  # 184 days
    assert year_fraction(ref_s, ref_e, "ACT/ACT_ICMA", ref_start=ref_s, ref_end=ref_e,
                         frequency=2) == pytest.approx(0.5)  # a full period is exactly 1/f
    assert year_fraction(ref_s, D(2023, 10, 1), "ACT/ACT_ICMA", ref_start=ref_s,
                         ref_end=ref_e, frequency=2) == pytest.approx(92 / 368)


def test_icma_full_period_is_exact_1_over_f_for_any_length():
    # Feb quarterly period (short) and Jul-Oct (long) both give exactly 0.25
    for s, e in [(D(2023, 11, 30), D(2024, 2, 29)), (D(2023, 7, 1), D(2023, 10, 1))]:
        assert year_fraction(s, e, "ACT/ACT_ICMA", ref_start=s, ref_end=e,
                             frequency=4) == pytest.approx(0.25, abs=1e-15)


def test_icma_requires_reference_period():
    with pytest.raises(ValueError):
        year_fraction(D(2024, 1, 1), D(2024, 2, 1), "ACT/ACT_ICMA")


def test_icma_rejects_interval_outside_period():
    with pytest.raises(ValueError):
        year_fraction(D(2024, 1, 1), D(2024, 8, 1), "ACT/ACT_ICMA",
                      ref_start=D(2024, 1, 1), ref_end=D(2024, 7, 1), frequency=2)


def test_icma_rejects_bad_frequency():
    with pytest.raises(ValueError):
        year_fraction(D(2024, 1, 1), D(2024, 2, 1), "ACT/ACT_ICMA",
                      ref_start=D(2024, 1, 1), ref_end=D(2024, 7, 1), frequency=3)


# ---------------------------------------------------------------- generic edge cases
ALL_SIMPLE = ["30/360BOND", "30/360US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT_ISDA"]


@pytest.mark.parametrize("dc", ALL_SIMPLE)
def test_zero_length_is_zero(dc):
    assert year_fraction(D(2024, 2, 29), D(2024, 2, 29), dc) == 0.0


@pytest.mark.parametrize("dc", ALL_SIMPLE)
def test_end_before_start_raises(dc):
    with pytest.raises(ValueError):
        year_fraction(D(2024, 3, 1), D(2024, 2, 1), dc)


def test_parse_aliases_and_errors():
    assert DayCount.parse("act/365") is DayCount.ACT_365F
    assert DayCount.parse("30/360") is DayCount.THIRTY_360_BOND
    assert DayCount.parse(" ACT/ACT ") is DayCount.ACT_ACT_ISDA
    with pytest.raises(ValueError):
        DayCount.parse("ACT/999")


def test_leap_day_dates_accepted():
    assert days(D(2024, 2, 29), D(2025, 2, 28), "30/360US") == 360
    assert days(D(2024, 2, 29), D(2025, 2, 28), "ACT/365F") == 365


# ---------------------------------------------------------------- property-based invariants
@given(dates, st.integers(0, 4000), st.integers(0, 4000))
def test_isda_is_additive(a, n1, n2):
    b = a + timedelta(days=n1)
    c = b + timedelta(days=n2)
    assert year_fraction(a, c, "ACT/ACT_ISDA") == pytest.approx(
        year_fraction(a, b, "ACT/ACT_ISDA") + year_fraction(b, c, "ACT/ACT_ISDA"), abs=1e-12)


@given(dates, st.integers(0, 4000), st.integers(0, 4000), st.sampled_from(["ACT/360", "ACT/365F"]))
def test_actual_conventions_additive(a, n1, n2, dc):
    b = a + timedelta(days=n1)
    c = b + timedelta(days=n2)
    assert year_fraction(a, c, dc) == pytest.approx(
        year_fraction(a, b, dc) + year_fraction(b, c, dc), abs=1e-12)


@given(dates, st.integers(0, 40000), st.sampled_from(ALL_SIMPLE))
def test_year_fraction_nonnegative_and_deterministic(a, n, dc):
    b = a + timedelta(days=n)
    x = year_fraction(a, b, dc)
    assert x >= 0
    assert x == year_fraction(a, b, dc)


@given(dates, st.integers(0, 40000))
def test_30_360_variants_stay_close_to_actual(a, n):
    b = a + timedelta(days=n)
    for dc in ("30/360BOND", "30/360US", "30E/360"):
        # 30/360 undercounts ~5 days per 365 (~1.4%), plus a few days of month-end noise
        assert abs(days(a, b, dc) - n) <= 0.015 * n + 4
