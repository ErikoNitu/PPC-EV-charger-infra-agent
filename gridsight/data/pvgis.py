"""PVGIS hourly PV output fetcher -> `pv_profile` contract (ts, pv_kw_per_kwp).

Source: PVGIS non-interactive service, https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis/getting-started-pvgis/api-non-interactive-service_en
Endpoint: https://re.jrc.ec.europa.eu/api/v5_3/seriescalc (PVGIS 5.3, pvcalculation=1, outputformat=csv)
Licence: PVGIS data follows the Commission reuse policy (Decision 2011/833/EU, see
https://joint-research-centre.ec.europa.eu/about-us/service-standards-and-principles/data-policy_en).
Attribution "PVGIS (c) European Union" is kept in the raw file footer. The exact licence string
was not stated on the pages checked; flagged for human confirmation in data/manifest.yaml.

Units: with `peakpower` in kW the `P` column is PV system power in W, so kW per kWp is P / 1000 / peakpower_kw.
Time: the `time` column is read as UTC (checked on the 2020 sample: irradiance starts about 06:10 UTC,
which matches Bucharest sunrise in UTC; local time would put it before sunrise). Stamps are at hh:10
and are floored to the hour start.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from gridsight.contracts.schemas import ContractError, validate
from gridsight.data._http import build_url, cached_get

SERIESCALC_URL = "https://re.jrc.ec.europa.eu/api/v5_3/seriescalc"
_ROW = re.compile(r"^\d{8}:\d{4},")


def request_params(
    lat: float, lon: float, start_year: int, end_year: int, peakpower_kw: float = 1.0, loss_pct: float = 14.0
) -> dict[str, object]:
    return {
        "lat": lat,
        "lon": lon,
        "startyear": start_year,
        "endyear": end_year,
        "pvcalculation": 1,
        "peakpower": peakpower_kw,
        "loss": loss_pct,
        "outputformat": "csv",
    }


def parse_seriescalc_csv(text: str, peakpower_kw: float = 1.0) -> pd.DataFrame:
    """Parse the seriescalc CSV (metadata block, `time,P,...` header, hourly rows, footer)."""
    lines = text.splitlines()
    header_idx = next((i for i, line in enumerate(lines) if line.startswith("time,")), None)
    if header_idx is None:
        raise ContractError("pvgis: no 'time,' header line in response")
    columns = lines[header_idx].split(",")
    if "P" not in columns:
        raise ContractError("pvgis: no 'P' column in response")
    p_index = columns.index("P")

    stamps: list[str] = []
    watts: list[float] = []
    for line in lines[header_idx + 1 :]:
        if not _ROW.match(line):
            if stamps:  # first non-data line after the block ends the data
                break
            continue
        fields = line.split(",")
        stamps.append(fields[0])
        watts.append(float(fields[p_index]))
    if not stamps:
        raise ContractError("pvgis: no hourly rows in response")

    # PVGIS stamps each hourly value at hh:10; the contract needs the hour start, so floor to the hour.
    ts = pd.to_datetime(stamps, format="%Y%m%d:%H%M", utc=True).floor("h")
    df = pd.DataFrame({"ts": ts, "pv_kw_per_kwp": [w / 1000.0 / peakpower_kw for w in watts]})
    return validate("pv_profile", df.sort_values("ts").reset_index(drop=True))


def fetch_pv_profile(
    lat: float,
    lon: float,
    start_year: int,
    end_year: int,
    peakpower_kw: float = 1.0,
    loss_pct: float = 14.0,
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """Download (or read from cache) hourly PV output per kWp and return the `pv_profile` table."""
    url = build_url(SERIESCALC_URL, request_params(lat, lon, start_year, end_year, peakpower_kw, loss_pct))
    cache_path = None
    if cache_dir is not None:
        cache_path = cache_dir / f"pvgis_seriescalc_{lat}_{lon}_{start_year}_{end_year}_{peakpower_kw}kW.csv"
    text = cached_get(url, cache_path).decode("utf-8", errors="replace")
    return parse_seriescalc_csv(text, peakpower_kw)
