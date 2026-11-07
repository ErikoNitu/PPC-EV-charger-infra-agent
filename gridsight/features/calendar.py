"""Holiday calendar features (GRI-30 fix). Pure functions of the timestamp: known in advance, no leakage.

`country` selects the calendar:
  True       legacy fixed-date Romanian holidays on the UTC date. The SYNTHETIC frames inject their holiday
             effect on exactly these dates, so synthetic results are unchanged.
  "US", "RO" public holidays from the `holidays` package (incl. movable ones such as Easter or
             Thanksgiving), evaluated on the LOCAL date of the data's time zone (US = California, the
             Palo Alto data; RO = Bucharest).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

FIXED_HOLIDAYS = {(1, 1), (1, 2), (1, 24), (5, 1), (6, 1), (8, 15), (11, 30), (12, 1), (12, 25), (12, 26)}
CALENDAR_COLUMNS = ["is_holiday", "is_pre_holiday", "is_post_holiday"]
COUNTRIES = {"US": ("US", "CA", "America/Los_Angeles"), "RO": ("RO", None, "Europe/Bucharest")}


@lru_cache(maxsize=None)
def _country_days(country: str, year: int) -> frozenset:
    import holidays

    code, subdiv, _ = COUNTRIES[country]
    return frozenset(holidays.country_holidays(code, subdiv=subdiv, years=year))


def _local_dates(ts: pd.DatetimeIndex, country) -> pd.DatetimeIndex:
    ts = pd.DatetimeIndex(ts)
    if country is True or ts.tz is None:
        return ts
    return ts.tz_convert(COUNTRIES[country][2])


def is_holiday(ts: pd.DatetimeIndex, country=True) -> np.ndarray:
    if country is not True and country not in COUNTRIES:
        raise ValueError(f"unknown holiday calendar {country!r}; known: True, {sorted(COUNTRIES)}")
    ts = _local_dates(ts, country)
    if country is True:
        return np.array([(t.month, t.day) in FIXED_HOLIDAYS for t in ts], dtype=bool)
    return np.array([t.date() in _country_days(country, t.year) for t in ts], dtype=bool)


def calendar_features(ts: pd.DatetimeIndex, country=True) -> dict[str, np.ndarray]:
    day = pd.DatetimeIndex(ts)
    one = pd.Timedelta(days=1)
    return {"is_holiday": is_holiday(day, country).astype(int),
            "is_pre_holiday": is_holiday(day + one, country).astype(int),
            "is_post_holiday": is_holiday(day - one, country).astype(int)}
