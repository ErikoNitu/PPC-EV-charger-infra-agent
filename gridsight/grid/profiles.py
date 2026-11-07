"""Base-load profiles per grid zone (fraction of transformer rating, by hour of day)."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Typical normalised shapes (peak = 1.0). Synthetic stand-ins, not measured data.
_HOURLY_SHAPES: dict[str, list[float]] = {
    "synthetic_residential": [0.45, 0.40, 0.37, 0.35, 0.36, 0.42, 0.55, 0.68, 0.65, 0.58, 0.55, 0.55,
                              0.57, 0.55, 0.54, 0.58, 0.70, 0.88, 1.00, 0.98, 0.92, 0.80, 0.65, 0.52],
    "synthetic_commercial": [0.35, 0.33, 0.32, 0.32, 0.34, 0.40, 0.55, 0.75, 0.92, 1.00, 1.00, 0.98,
                             0.95, 0.97, 0.98, 0.95, 0.88, 0.75, 0.62, 0.52, 0.46, 0.42, 0.38, 0.36],
    "synthetic_mixed": [0.40, 0.37, 0.35, 0.34, 0.35, 0.41, 0.55, 0.72, 0.80, 0.80, 0.78, 0.77,
                        0.77, 0.77, 0.77, 0.78, 0.82, 0.90, 0.95, 0.88, 0.80, 0.70, 0.55, 0.46],
}
DEFAULT_PEAK_FRACTION = 0.6  # base-load peak as a share of transformer rating
POWER_FACTOR = 0.95


def profile_ids() -> list[str]:
    return sorted(_HOURLY_SHAPES)


def base_load_kw(profile_id: str, rated_kva: float, ts: pd.DatetimeIndex,
                 peak_fraction: float = DEFAULT_PEAK_FRACTION) -> pd.Series:
    """Base load in kW at each timestamp for one transformer. Weekends are 10% lower."""
    if profile_id not in _HOURLY_SHAPES:
        raise KeyError(f"unknown base_load_profile_id {profile_id!r}; known: {profile_ids()}")
    ts = pd.DatetimeIndex(ts)
    shape = np.asarray(_HOURLY_SHAPES[profile_id])
    factor = np.where(ts.dayofweek >= 5, 0.9, 1.0)
    kw = shape[ts.hour] * factor * peak_fraction * rated_kva * POWER_FACTOR
    return pd.Series(kw, index=ts, name="base_load_kw")
