"""Holiday calendar features (GRI-30 fix). Pure functions of the timestamp: known in advance, no leakage.

Fixed-date public holidays only (Romania, the project city); movable ones (Easter) are not modelled.
On the SYNTHETIC frames used so far these dates carry the injected holiday effect; on real data the
calendar must be revisited for the data's country (ACN is US), see the GRI-30 report.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FIXED_HOLIDAYS = {(1, 1), (1, 2), (1, 24), (5, 1), (6, 1), (8, 15), (11, 30), (12, 1), (12, 25), (12, 26)}
CALENDAR_COLUMNS = ["is_holiday", "is_pre_holiday", "is_post_holiday"]


def is_holiday(ts: pd.DatetimeIndex) -> np.ndarray:
    return np.array([(t.month, t.day) in FIXED_HOLIDAYS for t in ts], dtype=bool)


def calendar_features(ts: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    day = pd.DatetimeIndex(ts).floor("D")
    one = pd.Timedelta(days=1)
    return {"is_holiday": is_holiday(day).astype(int),
            "is_pre_holiday": is_holiday(day + one).astype(int),
            "is_post_holiday": is_holiday(day - one).astype(int)}
