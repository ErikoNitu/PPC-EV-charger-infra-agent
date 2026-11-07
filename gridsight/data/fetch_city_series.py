"""D7: city time series -> `weather`, `pv_profile` and (opt-in) `prices` parquet files.

Thin CLI over the existing source modules, so `scripts/fetch_all.sh` picks them up:
  weather     Open-Meteo archive          (gridsight/data/weather.py)  -> DIR/weather_<city>.parquet
  pv_profile  PVGIS seriescalc, 1 kWp     (gridsight/data/pvgis.py)    -> DIR/pv_profile_<city>.parquet
  prices      OPCOM day-ahead, Romania    (gridsight/data/prices.py)   -> DIR/prices_opcom.parquet

OPCOM prices are written only with `--with-opcom`: the OPCOM disclaimer allows internal non-commercial
use but not public redistribution, and `fetch_all.sh` output becomes a public data-vN release
(data/manifest.yaml, status licence-review). Local runs may pass the flag; the release workflow must not.

The point used for weather and PV is the centre of the config bbox.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

from gridsight.data.prices import fetch_opcom_day_ahead
from gridsight.data.pvgis import fetch_pv_profile
from gridsight.data.weather import fetch_weather

OPCOM_ENV = "GRIDSIGHT_WITH_OPCOM"  # set by `make data FETCH=1` (WITH_OPCOM, default 1); the release workflow sets 0
PVGIS_LAST_YEAR = 2023  # last full year in the PVGIS-SARAH3 radiation database used by API v5.3


def bbox_centre(bbox) -> tuple[float, float]:
    south, west, north, east = bbox
    return round((south + north) / 2, 3), round((west + east) / 2, 3)


def _write(df: pd.DataFrame, path: Path) -> str:
    df.to_parquet(path, index=False)
    return f"{path.name}: {len(df)} rows, sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--config", default="configs/default.yaml", type=Path)
    ap.add_argument("--cache-dir", default=Path("data/raw/series"), type=Path)
    ap.add_argument("--start", default="2024-01-01", help="weather and prices start date")
    ap.add_argument("--end", default="2025-12-31", help="weather and prices end date (inclusive)")
    ap.add_argument("--pv-year", type=int, default=PVGIS_LAST_YEAR)
    ap.add_argument("--with-opcom", action="store_true", default=os.environ.get(OPCOM_ENV, "0") == "1",
                    help=f"also fetch OPCOM prices (internal use only; default on when {OPCOM_ENV}=1)")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text())
    city = cfg["city"]
    lat, lon = bbox_centre(cfg["bbox"])
    a.out.mkdir(parents=True, exist_ok=True)

    wx = fetch_weather(lat, lon, a.start, a.end, cache_dir=a.cache_dir)
    print(_write(wx, a.out / f"weather_{city}.parquet"))
    pv = fetch_pv_profile(lat, lon, a.pv_year, a.pv_year, cache_dir=a.cache_dir)
    print(_write(pv, a.out / f"pv_profile_{city}.parquet"))
    if a.with_opcom:
        px = fetch_opcom_day_ahead(date.fromisoformat(a.start), date.fromisoformat(a.end),
                                   cache_dir=a.cache_dir / "opcom")
        print(_write(px, a.out / "prices_opcom.parquet"))
    else:
        print("prices: OPCOM skipped (pass --with-opcom for internal use; not for public releases)")


if __name__ == "__main__":
    main()
