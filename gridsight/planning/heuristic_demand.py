"""Transparent site-demand heuristic (Model B fallback, GRI-24; approved 2026-11-07).

Why a heuristic: a learned site-demand model needs several cities with both stations and session
data for leave-one-city-out validation. Only Palo Alto (11 sites) is available (ACN Pasadena is
token-gated), which is too little for an honest transfer estimate. The scope doc (section 3, Model B
fallback) allows a transparent weighted score instead; this module is that score.

    activity   = sum(WEIGHTS[k] * cell[k])                       (POI counts, road density, population)
    competition = 1 / (1 + COMPETITION_PER_CHARGER * existing_chargers)
    label_kwh  = anchor_kwh * sqrt(activity / ref) * competition, clipped to [0, MAX_MULTIPLE * anchor_kwh]
    ref        = the REF_QUANTILE (90th percentile) of activity over the city's cells

`anchor_kwh` is the median annual energy of a real Palo Alto site (from `site_hourly`), so the scale
is grounded in observed charging, not invented. The Palo Alto sites are busy downtown garages, so the
anchor is matched to a busy cell (90th percentile of activity), and the square root gives diminishing
returns (activity is very skewed: in Bucharest the max is ~4x the 90th percentile). The weights are
judgement calls, stated here and in the investment report; they are not fitted.
"""
from __future__ import annotations

import h3
import numpy as np
import pandas as pd

from gridsight.contracts.schemas import validate
from gridsight.data.fetch_stations import DEFAULT_CONNECTOR_KW

WEIGHTS = {"poi_retail": 1.0, "poi_office": 1.5, "poi_restaurant": 1.0, "poi_parking": 2.0,
           "road_density": 0.2, "population_k": 0.5}   # population_k = residents / 1000
COMPETITION_PER_CHARGER = 0.5
MAX_MULTIPLE = 3.0
REF_QUANTILE = 0.9
DEFAULT_ANCHOR_KWH = 40_000.0   # used only when no site_hourly is available
MODEL_VERSION = "heuristic-site-demand-v1"


def anchor_kwh(site_hourly: pd.DataFrame | None) -> float:
    """Median annual kWh per site from observed hourly demand (mean kWh/h x 8760)."""
    if site_hourly is None or site_hourly.empty:
        return DEFAULT_ANCHOR_KWH
    per_site = site_hourly.groupby("site_id").energy_kwh.mean() * 8760.0
    return float(per_site.median())


def existing_chargers(cells: pd.DataFrame, stations: pd.DataFrame | None, res: int) -> pd.DataFrame:
    """Count stations and their total power per H3 cell."""
    if stations is None or stations.empty:
        return cells.assign(existing_chargers=0, existing_power_kw=0.0)
    # A charger of unknown power (0 or NaN, e.g. a stale table) still competes: count it at the typical
    # per-connector power rather than as 0 kW.
    power = stations.max_power_kw.where(stations.max_power_kw > 0, DEFAULT_CONNECTOR_KW)
    st = stations.assign(max_power_kw=power,
                         h3_id=[h3.latlng_to_cell(a, b, res) for a, b in zip(stations.lat, stations.lon)])
    agg = st.groupby("h3_id").agg(existing_chargers=("n_connectors", "sum"),
                                  existing_power_kw=("max_power_kw", "sum"))
    out = cells.drop(columns=[c for c in ("existing_chargers", "existing_power_kw") if c in cells], errors="ignore")
    out = out.merge(agg, left_on="h3_id", right_index=True, how="left")
    out["existing_chargers"] = out.existing_chargers.fillna(0).astype(int)
    out["existing_power_kw"] = out.existing_power_kw.fillna(0.0).astype(float)
    return out


def activity_index(cells: pd.DataFrame) -> pd.Series:
    x = cells.assign(population_k=cells.population.fillna(0.0) / 1000.0)
    return sum(w * x[k].fillna(0.0) for k, w in WEIGHTS.items())


def label_cells(cells: pd.DataFrame, anchor: float) -> pd.DataFrame:
    """Fill `label_kwh` with the heuristic annual demand; returns a `cells` contract table."""
    act = activity_index(cells)
    ref = float(act.quantile(REF_QUANTILE))
    ref = ref if ref > 0 else 1.0
    comp = 1.0 / (1.0 + COMPETITION_PER_CHARGER * cells.existing_chargers)
    label = np.clip(anchor * np.sqrt(act.clip(lower=0.0) / ref) * comp, 0.0, MAX_MULTIPLE * anchor)
    return validate("cells", cells.assign(label_kwh=label.astype(float)))


def build_cells(poi_roads: pd.DataFrame, stations: pd.DataFrame | None, population: pd.DataFrame | None,
                res: int, anchor: float) -> pd.DataFrame:
    """POI/road features + population + existing stations -> labelled `cells`."""
    cells = poi_roads.copy()
    if population is not None and not population.empty:
        cells = cells.merge(population[["h3_id", "population"]], on="h3_id", how="left")
    else:
        cells["population"] = np.nan
    cells["population"] = cells.population.fillna(0.0).astype(float)
    cells = existing_chargers(cells, stations, res)
    return label_cells(cells, anchor)
