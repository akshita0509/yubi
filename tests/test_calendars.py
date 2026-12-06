from datetime import date

import pytest

from bondengine.calendars import BusinessDayConvention as B, Calendar

D = date
SAT_JUN1 = D(2024, 6, 1)
SAT_AUG31 = D(2024, 8, 31)


def test_business_day_is_unchanged():
    assert Calendar().adjust(D(2024, 6, 4), B.FOLLOWING) == D(2024, 6, 4)


def test_following_and_preceding_over_weekend():
    c = Calendar()
    assert c.adjust(SAT_JUN1, B.FOLLOWING) == D(2024, 6, 3)
    assert c.adjust(SAT_JUN1, B.PRECEDING) == D(2024, 5, 31)
    assert c.adjust(SAT_JUN1, B.UNADJUSTED) == SAT_JUN1


def test_modified_following_does_not_cross_month():
    c = Calendar()
    assert c.adjust(SAT_AUG31, B.FOLLOWING) == D(2024, 9, 2)
    assert c.adjust(SAT_AUG31, B.MODIFIED_FOLLOWING) == D(2024, 8, 30)
    assert c.adjust(SAT_JUN1, B.MODIFIED_FOLLOWING) == D(2024, 6, 3)  # same month: forward


def test_holidays_are_input_not_hardcoded():
    c = Calendar([D(2024, 6, 3)])
    assert c.adjust(SAT_JUN1, B.FOLLOWING) == D(2024, 6, 4)
    assert Calendar().adjust(SAT_JUN1, B.FOLLOWING) == D(2024, 6, 3)


def test_consecutive_holidays_chain():
    c = Calendar.from_iso(["2024-06-03", "2024-06-04"])
    assert c.adjust(D(2024, 6, 3), "Following") == D(2024, 6, 5)
    assert c.adjust(D(2024, 6, 3), "Preceding") == D(2024, 5, 31)


def test_parse_strings():
    assert B.parse("modified following") is B.MODIFIED_FOLLOWING
    assert B.parse("None") is B.UNADJUSTED
    with pytest.raises(ValueError):
        B.parse("Sideways")


def test_calendar_with_no_business_days_raises():
    c = Calendar(weekend=range(7))
    with pytest.raises(ValueError):
        c.adjust(D(2024, 6, 3), "Following")
