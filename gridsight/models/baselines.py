"""Model A baselines: seasonal naive and hour-of-week mean. Output: `forecast` contract.

Both predict only from history with ts < start (leakage guard in `predict`).
Quantiles are empirical and sorted, so p10 <= p50 <= p90. No test split is read.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gridsight.contracts.schemas import validate

WEEK_H = 168


class _Base:
    version = "base"
    description = ""

    def __init__(self) -> None:
        self._hist: pd.DataFrame | None = None

    def fit(self, site_hourly: pd.DataFrame, weather: pd.DataFrame | None = None) -> None:
        self._hist = site_hourly[["site_id", "ts", "energy_kwh"]].drop_duplicates(["site_id", "ts"]).copy()

    def _history(self, sid: str, start: pd.Timestamp) -> pd.Series:
        if self._hist is None:
            raise RuntimeError("fit() first")
        h = self._hist
        return h[(h.site_id == sid) & (h.ts < start)].set_index("ts").energy_kwh.sort_index()

    def _site(self, s: pd.Series, targets: pd.DatetimeIndex) -> np.ndarray:
        """Return an (n, 3) array of p10/p50/p90 candidates."""
        raise NotImplementedError

    def predict(self, site_ids: list[str], start: pd.Timestamp, horizon_h: int = 24) -> pd.DataFrame:
        start = pd.Timestamp(start)
        targets = pd.date_range(start, periods=horizon_h, freq="h")
        out = []
        for sid in site_ids:
            q = np.sort(self._site(self._history(sid, start), targets), axis=1)
            out.append(pd.DataFrame({"entity_id": sid, "ts": targets, "p10": q[:, 0], "p50": q[:, 1],
                                     "p90": q[:, 2], "model_version": self.version, "is_fallback": True}))
        return validate("forecast", pd.concat(out, ignore_index=True))

    def explain(self, forecast: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"entity_id": forecast.entity_id, "ts": forecast.ts,
                             "driver": self.version, "detail": self.description})


class SeasonalNaive(_Base):
    """Value one week earlier (walking back whole weeks until a value before `start` exists)."""
    version = "seasonal_naive_168h_v1"
    description = "Same hour one week earlier; interval from in-sample week-over-week errors."

    def _site(self, s: pd.Series, targets: pd.DatetimeIndex) -> np.ndarray:
        if s.empty:
            return np.zeros((len(targets), 3))
        week = pd.Timedelta(hours=WEEK_H)
        med = np.full(len(targets), np.nan)
        for k in range(1, 9):
            med = np.where(np.isnan(med), s.reindex(targets - k * week).to_numpy(), med)
        med = np.where(np.isnan(med), s.mean(), med)
        err = (s - s.copy().set_axis(s.index + week).reindex(s.index)).dropna()
        lo, hi = (err.quantile(0.1), err.quantile(0.9)) if len(err) >= 10 else (0.0, 0.0)
        # Keep p50 == the seasonal value: a one-sided error band (trending history) must not move the
        # median via the quantile sort in `predict`, so clip the offsets to lo <= 0 <= hi.
        lo, hi = min(lo, 0.0), max(hi, 0.0)
        return np.column_stack([np.clip(med + lo, 0, None), np.clip(med, 0, None), np.clip(med + hi, 0, None)])


class HourOfWeekMean(_Base):
    """Mean of the same hour-of-week in history; p10/p90 are empirical quantiles of that bucket."""
    version = "hour_of_week_mean_v1"
    description = "Mean of the same hour-of-week over history; empirical p10/p90 of that bucket."

    def _site(self, s: pd.Series, targets: pd.DatetimeIndex) -> np.ndarray:
        if s.empty:
            return np.zeros((len(targets), 3))
        g = s.groupby(s.index.day_of_week * 24 + s.index.hour)
        key = targets.day_of_week * 24 + targets.hour
        fill = s.mean()
        m = g.mean().reindex(key).fillna(fill).to_numpy()
        lo = g.quantile(0.1).reindex(key).fillna(fill).to_numpy()
        hi = g.quantile(0.9).reindex(key).fillna(fill).to_numpy()
        return np.column_stack([np.minimum(lo, m), m, np.maximum(hi, m)])
