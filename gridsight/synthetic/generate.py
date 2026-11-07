"""Tiny but valid synthetic instance of every contract. Labelled synthetic everywhere."""
from __future__ import annotations

import numpy as np
import pandas as pd

from gridsight.contracts.schemas import validate


def generate(seed: int = 42, n_sites: int = 3, days: int = 14, n_cells: int = 12) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2025-05-20", tz="UTC")
    hours = pd.date_range(start, periods=days * 24, freq="h")
    sites = [f"site{i}" for i in range(n_sites)]

    rows = []
    for s in sites:
        for d in range(days):
            for _ in range(rng.poisson(12)):
                c = start + pd.Timedelta(days=d, hours=float(np.clip(rng.normal(14, 4), 0, 22)))
                dur = pd.Timedelta(hours=float(rng.uniform(0.5, 6)))
                kwh = float(rng.uniform(3, 35))
                rows.append(dict(session_id=f"{s}-{len(rows)}", source="synthetic", city="bucharest",
                                 site_id=s, station_id=f"{s}-st{rng.integers(0, 4)}", connect_ts=c,
                                 disconnect_ts=c + dur, done_charging_ts=c + dur * 0.8,
                                 kwh_delivered=kwh, kwh_requested=kwh * 1.05,
                                 requested_departure_ts=c + dur))
    sessions = pd.DataFrame(rows)
    sessions["hour"] = sessions.connect_ts.dt.floor("h")
    agg = sessions.groupby(["site_id", "hour"]).agg(energy_kwh=("kwh_delivered", "sum"),
                                                    n_sessions=("session_id", "count")).reset_index()
    full = pd.MultiIndex.from_product([sites, hours], names=["site_id", "ts"]).to_frame(index=False)
    site_hourly = full.merge(agg.rename(columns={"hour": "ts"}), how="left", on=["site_id", "ts"])
    site_hourly["energy_kwh"] = site_hourly.energy_kwh.fillna(0.0)
    site_hourly["n_sessions"] = site_hourly.n_sessions.fillna(0).astype(int)
    site_hourly["data_quality_flag"] = "ok"
    sessions = sessions.drop(columns="hour")

    h3 = [f"synthcell{i:02d}" for i in range(n_cells)]
    stations = pd.DataFrame(dict(
        station_id=[f"ex{i}" for i in range(5)], city="bucharest",
        lat=44.4 + rng.random(5) * 0.1, lon=26.05 + rng.random(5) * 0.1,
        max_power_kw=rng.choice([22.0, 50.0], 5), n_connectors=rng.integers(1, 5, 5),
        operator="synthetic", source="synthetic"))
    cells = pd.DataFrame(dict(
        h3_id=h3, city="bucharest", population=rng.uniform(500, 20000, n_cells),
        poi_retail=rng.integers(0, 30, n_cells).astype(float), poi_office=rng.integers(0, 30, n_cells).astype(float),
        poi_restaurant=rng.integers(0, 30, n_cells).astype(float), poi_parking=rng.integers(0, 10, n_cells).astype(float),
        road_density=rng.uniform(1, 15, n_cells), dist_main_road_m=rng.uniform(10, 2000, n_cells),
        existing_chargers=rng.integers(0, 5, n_cells), existing_power_kw=rng.uniform(0, 200, n_cells),
        label_kwh=rng.uniform(1e4, 2e5, n_cells)))
    weather = pd.DataFrame(dict(ts=hours, temp_c=15 + 8 * np.sin(np.arange(len(hours)) / 24 * 2 * np.pi / 1) * 0.3 + rng.normal(0, 1, len(hours)),
                                precip_mm=rng.exponential(0.1, len(hours))))
    prices = pd.DataFrame(dict(ts=hours, eur_per_mwh=90 + 40 * np.sin((hours.hour.values - 6) / 24 * 2 * np.pi)))
    pv = pd.DataFrame(dict(ts=hours, pv_kw_per_kwp=np.clip(np.sin((hours.hour.values - 6) / 12 * np.pi), 0, None) * 0.8))
    grid_zones = pd.DataFrame(dict(h3_id=h3, transformer_id=[f"T{i % 3}" for i in range(n_cells)],
                                   rated_kva=[630.0, 400.0, 1000.0][0:1] * n_cells,
                                   base_load_profile_id="synthetic_residential"))
    d = dict(sessions=sessions, site_hourly=site_hourly, stations=stations, cells=cells, weather=weather,
             prices=prices, pv_profile=pv, grid_zones=grid_zones)
    for k, v in d.items():
        validate(k, v)
    return d
