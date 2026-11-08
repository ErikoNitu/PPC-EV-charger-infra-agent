"""Model A feature pipeline (site-level hourly demand).

Leakage rule: for a forecast issued at `start`, only rows with ts < start from
`site_hourly` may be used. Lag features whose source hour is >= start are NaN.
Weather for target hours is treated as a (perfect) weather forecast, which is
available at forecast time in operation; this is stated as a limitation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gridsight.features.calendar import CALENDAR_COLUMNS, calendar_features

FEATURE_COLUMNS = ["hour", "dow", "is_weekend", "lag_24h", "lag_168h", "mean_same_hour_7d",
                   "recent_24h_mean", "temp_c", "precip_mm"]
# GRI-30 fix: baseline features plus holiday-calendar features (known in advance, no leakage).
EXTENDED_FEATURE_COLUMNS = FEATURE_COLUMNS + CALENDAR_COLUMNS
FEATURE_SETS = {"base": FEATURE_COLUMNS, "calendar": EXTENDED_FEATURE_COLUMNS,
                "calendar_us": EXTENDED_FEATURE_COLUMNS, "calendar_ro": EXTENDED_FEATURE_COLUMNS}
# holiday calendar per feature set (gridsight.features.calendar): legacy fixed dates, or a country
CALENDAR_OF = {"base": False, "calendar": True, "calendar_us": "US", "calendar_ro": "RO"}


def build_features(site_hourly: pd.DataFrame, weather: pd.DataFrame | None, site_ids: list[str],
                   start: pd.Timestamp, horizon_h: int = 24, calendar: bool | str = False) -> pd.DataFrame:
    """One row per (entity_id, ts) for ts in [start, start + horizon_h), using only ts < start."""
    start = pd.Timestamp(start)
    hist = site_hourly[site_hourly.ts < start]
    targets = pd.date_range(start, periods=horizon_h, freq="h")
    wx = None
    if weather is not None:
        wx = weather.drop_duplicates("ts").set_index("ts")
    parts = []
    for sid in site_ids:
        s = hist[hist.site_id == sid].drop_duplicates("ts").set_index("ts").energy_kwh
        f = pd.DataFrame({"entity_id": sid, "ts": targets})
        f["hour"] = f.ts.dt.hour
        f["dow"] = f.ts.dt.day_of_week
        f["is_weekend"] = (f.dow >= 5).astype(int)
        for c, v in (calendar_features(pd.DatetimeIndex(f.ts), calendar) if calendar else {}).items():
            f[c] = v
        f["lag_24h"] = s.reindex(f.ts - pd.Timedelta(hours=24)).to_numpy()
        f["lag_168h"] = s.reindex(f.ts - pd.Timedelta(hours=168)).to_numpy()
        same = np.vstack([s.reindex(f.ts - pd.Timedelta(days=d)).to_numpy() for d in range(1, 8)])
        with np.errstate(all="ignore"):
            if np.isfinite(same).any():
                counts = (~np.isnan(same)).sum(axis=0)
                f["mean_same_hour_7d"] = np.divide(np.nansum(same, axis=0), counts,
                                                  out=np.full(len(f), np.nan), where=counts > 0)
            else:
                f["mean_same_hour_7d"] = np.nan
        recent = s[s.index >= start - pd.Timedelta(hours=24)]
        f["recent_24h_mean"] = recent.mean() if len(recent) else np.nan
        f["temp_c"] = wx.temp_c.reindex(f.ts).to_numpy() if wx is not None else np.nan
        f["precip_mm"] = wx.precip_mm.reindex(f.ts).to_numpy() if wx is not None else np.nan
        parts.append(f)
    return pd.concat(parts, ignore_index=True)


def build_training_frame(site_hourly: pd.DataFrame, weather: pd.DataFrame | None, issue_times,
                         horizon_h: int = 24, calendar: bool | str = False) -> pd.DataFrame:
    """Features for each issue time (each using data strictly before it) plus the `y` target.

    One row per (entity_id, ts, issue time). The `site_hourly` contract does not guarantee unique
    (site_id, ts); duplicates are resolved by keeping the first row, the same rule `build_features`
    applies to history, so features and target agree and `y` is never ambiguous.
    """
    sites = sorted(site_hourly.site_id.unique())
    truth = site_hourly.rename(columns={"site_id": "entity_id", "energy_kwh": "y"})[["entity_id", "ts", "y"]]
    truth = truth.drop_duplicates(["entity_id", "ts"], keep="first")
    frames = [build_features(site_hourly, weather, sites, t, horizon_h, calendar) for t in issue_times]
    return pd.concat(frames, ignore_index=True).merge(truth, on=["entity_id", "ts"], how="left")
