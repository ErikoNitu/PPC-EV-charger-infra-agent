"""Operations KPIs for one hub simulation (GRI-20, plan item O2).

Pure functions over contract-shaped DataFrames. Definitions follow GridSight_revised.md section 5b.
Each function reads only the contract columns it needs and never mutates its inputs.
Ratios return NaN when their denominator is zero or empty.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

# `schedule` rows are 15-minute steps (contracts/README.md).
SCHEDULE_STEP_H = 0.25

# The fixed KPI list from GridSight_revised.md section 5b, in spec order.
KPI_NAMES = (
    "energy_delivered_kwh",
    "requests_fully_met_share",
    "energy_cost_eur",
    "peak_demand_kw",
    "pv_self_consumption_share",
    "transformer_overload_hours",
    "voltage_violation_hours",
)


def energy_delivered_kwh(sessions: pd.DataFrame) -> float:
    """Total energy delivered over all sessions (`sessions.kwh_delivered`)."""
    return float(sessions["kwh_delivered"].sum())


def requests_fully_met_share(sessions: pd.DataFrame) -> float:
    """Share of sessions with a positive request whose delivered energy covers the request.

    Sessions without `kwh_requested` (null) or with a non-positive request are left out of both
    numerator and denominator.
    """
    req = sessions.dropna(subset=["kwh_requested"])
    req = req[req["kwh_requested"] > 0]
    if req.empty:
        return math.nan
    return float((req["kwh_delivered"] >= req["kwh_requested"]).mean())


def energy_cost_eur(schedule: pd.DataFrame, prices: pd.DataFrame, step_h: float = SCHEDULE_STEP_H) -> float:
    """Energy cost of the schedule: each row's energy priced at the price of its hour.

    `prices.eur_per_mwh` is converted to EUR/kWh. Raises ValueError if a schedule hour has no price,
    or if `prices.ts` contains duplicate timestamps (the error names them).
    """
    dup_ts = prices.loc[prices["ts"].duplicated(keep=False), "ts"].drop_duplicates()
    if not dup_ts.empty:
        names = ", ".join(str(t) for t in dup_ts)
        raise ValueError(f"energy_cost_eur: duplicate price timestamps: {names}")
    hour = schedule["ts"].dt.floor("h")
    price = prices.set_index("ts")["eur_per_mwh"]
    if not hour.isin(price.index).all():
        raise ValueError("energy_cost_eur: schedule has hours without a price")
    eur_per_kwh = hour.map(price) / 1000.0
    return float((schedule["power_kw"] * step_h * eur_per_kwh).sum())


def peak_demand_kw(schedule: pd.DataFrame) -> float:
    """Highest total hub power in any single step (sum over chargers per `ts`)."""
    return float(schedule.groupby("ts")["power_kw"].sum().max())


def pv_self_consumption_share(
    schedule: pd.DataFrame,
    pv_profile: pd.DataFrame,
    pv_kwp: float,
    step_h: float = SCHEDULE_STEP_H,
    *,
    window=None,
) -> float:
    """Share of PV generation used on site, compared hour by hour over the schedule window.

    Charging load is summed to hourly kWh. PV hourly kWh is `pv_kw_per_kwp * pv_kwp`.
    Self-consumed energy per hour is `min(load, pv)`. The result is self-consumed / generated.
    Only the scheduled charging load is counted; base load is not part of the schedule.
    Raises ValueError if PV is missing for a scheduled hour.

    With ``window`` (the complete, equally spaced evaluation-step timestamps),
    include PV generation during idle steps and compare load/PV in each step.
    This gives controllers the same denominator and accounts for partial hours.
    Without a window, retain the hourly calculation over scheduled hours.
    """
    if pv_kwp < 0:
        raise ValueError("pv_self_consumption_share: pv_kwp must be >= 0")
    if window is not None:
        index = pd.DatetimeIndex(window)
        if index.tz is None or index.hasnans or not index.is_unique or not index.is_monotonic_increasing:
            raise ValueError("pv_self_consumption_share: window must have sorted, unique timezone-aware timestamps")
        if not np.isfinite(step_h) or step_h <= 0:
            raise ValueError("pv_self_consumption_share: step_h must be finite and positive")
        if len(index) > 1 and not (index[1:] - index[:-1] == pd.Timedelta(hours=step_h)).all():
            raise ValueError("pv_self_consumption_share: window must include every evaluation step")
        if not schedule.ts.isin(index).all():
            raise ValueError("pv_self_consumption_share: window does not cover all schedule steps")
        load_kw = schedule.groupby("ts").power_kw.sum().reindex(index, fill_value=0.0)
        pv_kw = pv_profile.set_index("ts").pv_kw_per_kwp.reindex(index.floor("h")) * pv_kwp
        if pv_kw.isna().any():
            raise ValueError("pv_self_consumption_share: pv_profile misses evaluation hours")
        generated = float(pv_kw.sum() * step_h)
        if generated <= 0:
            return math.nan
        self_used = float(np.minimum(load_kw.to_numpy(), pv_kw.to_numpy()).sum() * step_h)
        return self_used / generated
    hour = schedule["ts"].dt.floor("h")
    load_kwh = (schedule["power_kw"] * step_h).groupby(hour).sum()
    pv = pv_profile.set_index("ts")["pv_kw_per_kwp"] * pv_kwp
    pv_kwh = pv.reindex(load_kwh.index)
    if pv_kwh.isna().any():
        raise ValueError("pv_self_consumption_share: pv_profile misses scheduled hours")
    generated = float(pv_kwh.sum())
    if generated <= 0:
        return math.nan
    self_used = float(np.minimum(load_kwh.to_numpy(), pv_kwh.to_numpy()).sum())
    return self_used / generated


def transformer_overload_hours(grid_check: pd.DataFrame, step_h: float) -> float:
    """Transformer-hours above rating: count of `overload` rows times `step_h` (hours per row)."""
    return float(grid_check["overload"].sum() * step_h)


def voltage_violation_hours(grid_check: pd.DataFrame, step_h: float) -> float:
    """Transformer-hours with a voltage violation: count of `voltage_violation` rows times `step_h`."""
    return float(grid_check["voltage_violation"].sum() * step_h)
