"""Data sources for Model A training/evaluation.

`load_data(source)` is the single swap point: "synthetic" builds a labelled-synthetic multi-year
hourly history covering the config split range; any other value is a directory holding
`site_hourly.parquet` (+ optional `weather.parquet`) in the contract schemas (real ACN-Data).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from gridsight.contracts.schemas import validate


def synthetic_history(start: str, end: str, seed: int = 42, n_sites: int = 3) -> dict[str, pd.DataFrame]:
    """SYNTHETIC hourly demand with daily/weekly seasonality, weather dependence and noise."""
    rng = np.random.default_rng(seed)
    hours = pd.date_range(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC") + pd.Timedelta(hours=23), freq="h")
    n = len(hours)
    hod, dow, doy = hours.hour.values, hours.dayofweek.values, hours.dayofyear.values
    temp = 12 + 10 * np.sin((doy - 110) / 365 * 2 * np.pi) + 3 * np.sin((hod - 9) / 24 * 2 * np.pi) + rng.normal(0, 1.5, n)
    precip = rng.exponential(0.1, n) * (rng.random(n) < 0.2)
    weather = pd.DataFrame(dict(ts=hours, temp_c=temp, precip_mm=precip))
    rows = []
    for i in range(n_sites):
        scale = rng.uniform(15, 40)
        peak = rng.uniform(9, 17)
        daily = np.exp(-0.5 * ((hod - peak) / 3.0) ** 2)
        weekly = np.where(dow >= 5, rng.uniform(0.3, 0.6), 1.0)
        growth = 1 + 0.3 * np.arange(n) / n
        lam = scale * daily * weekly * growth * (1 - 0.01 * np.clip(temp - 25, 0, None)) * (1 - 0.3 * (precip > 0.5))
        energy = np.clip(lam * rng.gamma(8, 1 / 8, n), 0, None)
        rows.append(pd.DataFrame(dict(site_id=f"synth_site{i}", ts=hours, energy_kwh=energy,
                                      n_sessions=np.round(energy / 15).astype(int), data_quality_flag="ok")))
    sh = pd.concat(rows, ignore_index=True)
    validate("site_hourly", sh)
    validate("weather", weather)
    return dict(site_hourly=sh, weather=weather)


def synthetic_stress_history(start: str, end: str, seed: int = 42,
                             opening: str = "2019-12-01") -> dict[str, pd.DataFrame]:
    """SYNTHETIC history with INJECTED effects, for GRI-30 error analysis (the base generator has none).

    Injected (all artificial, none observed): holiday demand x0.3 on fixed holidays; a low-traffic
    site (~4% volume, sparse); a ramp-up site opening at `opening` (linear 5%->100% over 90 days;
    `load_data` puts it 30 days before the val split so the ramp is visible in val);
    data gaps (6-36h of rows removed, 6 per site).
    """
    from gridsight.features.calendar import is_holiday

    d = synthetic_history(start, end, seed=seed)
    sh, weather = d["site_hourly"], d["weather"]
    rng = np.random.default_rng(seed + 1)
    s0 = sh[sh.site_id == "synth_site0"].reset_index(drop=True)
    s1 = sh[sh.site_id == "synth_site1"].reset_index(drop=True)
    low = s0.assign(site_id="synth_low_traffic")
    low["energy_kwh"] = low.energy_kwh * 0.04 * (rng.random(len(low)) < 0.5) * rng.gamma(1, 1, len(low))
    opening = pd.Timestamp(opening, tz="UTC")
    ramp = s1.assign(site_id="synth_ramp_up")
    ramp = ramp[ramp.ts >= opening].copy()
    ramp["energy_kwh"] *= np.clip(0.05 + 0.95 * (ramp.ts - opening) / pd.Timedelta(days=90), 0, 1).to_numpy()
    sh = pd.concat([sh, low, ramp], ignore_index=True)
    sh.loc[is_holiday(pd.DatetimeIndex(sh.ts.dt.floor("D"))), "energy_kwh"] *= 0.3
    sh["n_sessions"] = np.round(sh.energy_kwh / 15).astype(int)
    keep = np.ones(len(sh), dtype=bool)
    for _, g in sh.groupby("site_id"):
        for _ in range(6):
            i = rng.integers(0, len(g) - 40)
            keep[g.index[i:i + rng.integers(6, 37)]] = False
    sh = sh[keep].reset_index(drop=True)
    validate("site_hourly", sh)
    return dict(site_hourly=sh, weather=weather)


def load_data(source: str, splits: dict, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Return {"site_hourly", "weather"}. `source` is "synthetic" or a directory of parquet files."""
    if source == "synthetic":
        return synthetic_history(splits["train"][0], max(v[1] for v in splits.values()), seed=seed)
    if source == "synthetic_stress":
        opening = (pd.Timestamp(splits["val"][0]) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        return synthetic_stress_history(splits["train"][0], max(v[1] for v in splits.values()), seed=seed,
                                        opening=opening)
    d = Path(source)
    sh = pd.read_parquet(d / "site_hourly.parquet")
    wp = d / "weather.parquet"
    weather = pd.read_parquet(wp) if wp.exists() else None
    validate("site_hourly", sh)
    return dict(site_hourly=sh, weather=weather)
