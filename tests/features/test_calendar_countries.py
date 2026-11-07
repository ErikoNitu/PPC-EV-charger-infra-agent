"""Country holiday calendars (GRI-30 follow-up): US/California for Palo Alto, Romania for Bucharest."""
from __future__ import annotations

import pandas as pd
import pytest

from gridsight.features.calendar import calendar_features, is_holiday


def test_us_movable_holiday_on_local_date():
    # Thanksgiving 2019 is Thu 2019-11-28 and California also observes Fri 2019-11-29.
    # 07:00 UTC on Sat 2019-11-30 is still Friday in California; 09:00 UTC is Saturday there.
    ts = pd.DatetimeIndex(["2019-11-28 18:00", "2019-11-30 07:00", "2019-11-30 09:00"], tz="UTC")
    assert is_holiday(ts, "US").tolist() == [True, True, False]


def test_romanian_calendar_includes_orthodox_easter():
    ts = pd.DatetimeIndex(["2025-04-20 10:00", "2025-04-23 10:00"], tz="UTC")   # Orthodox Easter Sunday 2025
    assert is_holiday(ts, "RO").tolist() == [True, False]


def test_legacy_calendar_unchanged():
    ts = pd.DatetimeIndex(["2020-08-15 05:00", "2020-08-16 05:00"], tz="UTC")
    assert is_holiday(ts).tolist() == [True, False]
    f = calendar_features(ts)
    assert f["is_holiday"].tolist() == [1, 0] and f["is_post_holiday"].tolist() == [0, 1]


def test_unknown_country_rejected():
    with pytest.raises(ValueError, match="unknown holiday calendar"):
        is_holiday(pd.DatetimeIndex(["2020-01-01"], tz="UTC"), "XX")
