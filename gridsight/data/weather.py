"""Open-Meteo historical weather fetcher -> `weather` contract (ts, temp_c, precip_mm).

Source: Open-Meteo Historical Weather API, https://open-meteo.com/en/docs/historical-weather-api
Endpoint: https://archive-api.open-meteo.com/v1/archive
Licence: CC BY 4.0 (https://open-meteo.com/en/terms); attribution required. Free non-commercial
API limits apply. Open-Meteo asks for the statement "Generated using Copernicus Climate Change
Service information 2022" when ERA5 data is shown.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from gridsight.contracts.schemas import validate
from gridsight.data._http import build_url, cached_get

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARIABLES = ("temperature_2m", "precipitation")


def request_params(lat: float, lon: float, start_date: str, end_date: str) -> dict[str, object]:
    """Query parameters. `timezone=GMT` makes the returned hour stamps UTC, as the contracts require."""
    return {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": "GMT",
    }


def parse_archive_json(payload: dict) -> pd.DataFrame:
    """Turn an Open-Meteo archive JSON payload into a `weather` contract table."""
    hourly = payload["hourly"]
    df = pd.DataFrame(
        {
            "ts": pd.to_datetime(hourly["time"], utc=True),
            "temp_c": pd.to_numeric(pd.Series(hourly["temperature_2m"]), errors="coerce").astype(float),
            "precip_mm": pd.to_numeric(pd.Series(hourly["precipitation"]), errors="coerce").astype(float),
        }
    )
    return validate("weather", df.sort_values("ts").reset_index(drop=True))


def fetch_weather(
    lat: float, lon: float, start_date: str, end_date: str, cache_dir: Path | None = None
) -> pd.DataFrame:
    """Download (or read from cache) hourly weather for one point and return the `weather` table."""
    url = build_url(ARCHIVE_URL, request_params(lat, lon, start_date, end_date))
    cache_path = None
    if cache_dir is not None:
        cache_path = cache_dir / f"open_meteo_archive_{lat}_{lon}_{start_date}_{end_date}.json"
    payload = json.loads(cached_get(url, cache_path))
    return parse_archive_json(payload)
