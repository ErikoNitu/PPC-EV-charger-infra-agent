"""D2: City of Palo Alto EV charging sessions -> `sessions` contract (source = "palo_alto").

Source: City of Palo Alto Open Data, "Electric Vehicle Charging Station Usage (July 2011 - Dec 2020)"
  page:     https://data.paloalto.gov/datasets/194693/electric-vehicle-charging-station-usage-july-2011-dec-2020/
  download: https://data.paloalto.gov/datasets/194693-electric-vehicle-charging-station-usage-july-2011-dec-2020.download/
  mirror:   https://openenergyhub.ornl.gov/explore/dataset/electric-vehicle-charging-station-usage-july-2011-dec-2020/
Licence: the portal footer marks its material as open data under the Open Data Commons PDDL
(http://opendatacommons.org/licenses/pddl/); the dataset page itself states no separate licence.
No key needed. Recorded in data/manifest.yaml.

Mapping
  site_id     "pa_" + slug of `Address 1` (one parking location = one site; several stations each)
  station_id  `Station Name` + port number
  connect_ts / disconnect_ts   `Start Date` / `End Date`, local wall time with a PDT/PST/UTC label
                               -> converted to UTC with the labelled offset
  kwh_delivered  `Energy (kWh)`; kwh_requested / requested_departure_ts are not in the source (null)
  session_id  MAC address + port + start stamp (the source `Plug In Event Id` is per-station only)

Outputs (`--out DIR`):
  DIR/sessions_palo_alto.parquet                  contract-valid sessions (all years)
  DIR/palo_alto/{site_hourly,weather}.parquet     Model A input (`make train SOURCE=DIR/palo_alto`)
  DIR/palo_alto/data_quality_report.md            cleaning counts for this source
The raw CSV (~85 MB) is cached under `--cache-dir` (git-ignored).
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import re
from pathlib import Path

import pandas as pd

from gridsight.contracts.schemas import validate
from gridsight.data._http import cached_get
from gridsight.data.harmonise import (
    build_report,
    build_site_hourly,
    clean_sessions,
    clean_weather,
    harmonise_sessions,
)

LOG = logging.getLogger(__name__)

DOWNLOAD_URL = ("https://data.paloalto.gov/datasets/"
                "194693-electric-vehicle-charging-station-usage-july-2011-dec-2020.download/")
RAW_NAME = "palo_alto_ev_sessions_2011_2020.csv"
SOURCE = "palo_alto"
CITY = "Palo Alto"
LAT, LON = 37.444, -122.161   # downtown Palo Alto, used for the weather series
TZ_OFFSET_H = {"PDT": -7, "PST": -8, "UTC": 0}
OUT_NAME = "sessions_palo_alto.parquet"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def _labelled_to_utc(local: pd.Series, label: pd.Series) -> pd.Series:
    """Naive local wall time + a PDT/PST/UTC label -> tz-aware UTC. Unknown labels give NaT."""
    ts = pd.to_datetime(local, format="mixed", errors="coerce")
    offset = label.map(TZ_OFFSET_H)
    return (ts - pd.to_timedelta(offset, unit="h")).dt.tz_localize("UTC")


def parse_csv(raw: pd.DataFrame) -> pd.DataFrame:
    """Map the source columns to the `sessions` contract. Values are not judged here (see clean_sessions)."""
    connect = _labelled_to_utc(raw["Start Date"], raw["Start Time Zone"])
    disconnect = _labelled_to_utc(raw["End Date"], raw["End Time Zone"])
    port = raw["Port Number"].astype("Int64").astype(str)
    out = pd.DataFrame({
        "session_id": raw["MAC Address"].astype(str) + "_" + port + "_" + connect.dt.strftime("%Y%m%dT%H%M"),
        "source": SOURCE,
        "city": CITY,
        "site_id": "pa_" + raw["Address 1"].map(_slug),
        "station_id": raw["Station Name"].astype(str) + "#p" + port,
        "connect_ts": connect,
        "disconnect_ts": disconnect,
        "done_charging_ts": pd.NaT,
        "kwh_delivered": pd.to_numeric(raw["Energy (kWh)"], errors="coerce").astype(float),
        "kwh_requested": float("nan"),
        "requested_departure_ts": pd.NaT,
    })
    out.loc[raw["Address 1"].isna(), "site_id"] = None
    out.loc[connect.isna(), "session_id"] = None
    for c in ("done_charging_ts", "requested_departure_ts"):
        out[c] = pd.to_datetime(out[c], utc=True)
    return out


def download(cache_dir: Path) -> Path:
    path = cache_dir / RAW_NAME
    cached_get(DOWNLOAD_URL, path)
    return path


def build(raw_csv: Path, out: Path, since: str, until: str, cache_dir: Path) -> dict:
    """Sessions -> cleaned sessions -> site_hourly (+ weather) for Model A. Returns a small summary."""
    from gridsight.data.weather import fetch_weather

    raw = pd.read_csv(raw_csv, encoding="utf-8-sig", low_memory=False)
    cleaned = clean_sessions(harmonise_sessions({SOURCE: parse_csv(raw)}))
    sessions = validate("sessions", cleaned.sessions)
    out.mkdir(parents=True, exist_ok=True)
    sessions.to_parquet(out / OUT_NAME, index=False)

    lo, hi = pd.Timestamp(since, tz="UTC"), pd.Timestamp(until, tz="UTC")
    win = sessions[(sessions.connect_ts >= lo) & (sessions.connect_ts < hi)]
    flagged = cleaned.flagged[(cleaned.flagged.connect_ts >= lo) & (cleaned.flagged.connect_ts < hi)]
    weather = fetch_weather(LAT, LON, lo.strftime("%Y-%m-%d"), (hi - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                            cache_dir=cache_dir)
    sh = build_site_hourly(win, flagged, weather)

    model_dir = out / SOURCE
    model_dir.mkdir(parents=True, exist_ok=True)
    sh.to_parquet(model_dir / "site_hourly.parquet", index=False)
    weather.to_parquet(model_dir / "weather.parquet", index=False)
    wc = clean_weather(weather, win.connect_ts.min().floor("h"), win.connect_ts.max().floor("h"))
    note = (f"Generated by `python -m gridsight.data.fetch_palo_alto` from REAL City of Palo Alto sessions "
            f"(site_hourly window {since} to {until}).")
    (model_dir / "data_quality_report.md").write_text(build_report(cleaned, sh, wc, note))
    return {"raw_rows": len(raw), "sessions": len(sessions), "flagged": len(cleaned.flagged),
            "site_hourly_rows": len(sh), "sites": int(sh.site_id.nunique()),
            "raw_sha256": hashlib.sha256(raw_csv.read_bytes()).hexdigest()}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cache-dir", default=Path("data/raw/palo_alto"), type=Path)
    ap.add_argument("--since", default="2017-10-01", help="site_hourly start (lags need history before train)")
    ap.add_argument("--until", default="2021-01-01")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    print(build(download(a.cache_dir), a.out, a.since, a.until, a.cache_dir))


if __name__ == "__main__":
    main()
