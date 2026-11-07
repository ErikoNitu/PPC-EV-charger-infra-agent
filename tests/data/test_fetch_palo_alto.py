"""Palo Alto session fetcher tests. Inline CSV fixture in the source's column layout; no network."""
from __future__ import annotations

import io

import pandas as pd
import pytest

from gridsight.contracts.schemas import validate
from gridsight.data import fetch_palo_alto as pa
from gridsight.data import weather as weather_mod

HEADER = ("Station Name,MAC Address,Start Date,Start Time Zone,End Date,End Time Zone,"
          "Energy (kWh),Port Number,Address 1")
ROWS = [
    # summer (PDT, UTC-7), winter (PST, UTC-8), an explicit UTC row, an exact duplicate, a missing address
    "PALO ALTO CA / HAMILTON #1,AA:01,7/29/2019 20:17,PDT,7/29/2019 23:20,PDT,6.25,1,250 Hamilton Ave",
    "PALO ALTO CA / HAMILTON #1,AA:01,1/15/2019 08:00,PST,1/15/2019 10:30,PST,10.0,2,250 Hamilton Ave",
    "PALO ALTO CA / BRYANT # 1,BB:02,1/15/2019 16:05,UTC,1/15/2019 18:00,UTC,4.5,1,445 Bryant St",
    "PALO ALTO CA / BRYANT # 1,BB:02,1/15/2019 16:05,UTC,1/15/2019 18:00,UTC,4.5,1,445 Bryant St",
    "PALO ALTO CA / NOWHERE #1,CC:03,1/16/2019 09:00,PST,1/16/2019 09:30,PST,1.0,1,",
]


def _raw() -> pd.DataFrame:
    return pd.read_csv(io.StringIO("\n".join([HEADER, *ROWS])))


def test_labelled_local_times_convert_to_utc():
    s = pa.parse_csv(_raw())
    assert s.connect_ts[0] == pd.Timestamp("2019-07-30 03:17", tz="UTC")   # 20:17 PDT
    assert s.connect_ts[1] == pd.Timestamp("2019-01-15 16:00", tz="UTC")   # 08:00 PST
    assert s.connect_ts[2] == pd.Timestamp("2019-01-15 16:05", tz="UTC")   # already UTC
    assert s.disconnect_ts[1] == pd.Timestamp("2019-01-15 18:30", tz="UTC")


def test_unknown_timezone_label_gives_nat():
    raw = _raw().head(1).assign(**{"Start Time Zone": "CEST"})
    assert pa.parse_csv(raw).connect_ts.isna().all()


def test_mapping_ids_and_nullable_fields():
    s = pa.parse_csv(_raw())
    assert s.site_id[0] == "pa_250_hamilton_ave" and s.site_id[2] == "pa_445_bryant_st"
    assert s.station_id[1] == "PALO ALTO CA / HAMILTON #1#p2"
    assert s.session_id[0] != s.session_id[1]            # same MAC, different port/start
    assert s.site_id[4] is None                          # missing address -> flagged later
    assert s.kwh_requested.isna().all() and s.requested_departure_ts.isna().all()
    assert (s.source == "palo_alto").all() and (s.city == "Palo Alto").all()


def test_cleaning_flags_duplicates_and_missing_site():
    from gridsight.data.harmonise import clean_sessions, harmonise_sessions

    c = clean_sessions(harmonise_sessions({pa.SOURCE: pa.parse_csv(_raw())}))
    validate("sessions", c.sessions)
    assert len(c.sessions) == 3
    assert sorted(c.flagged.dq_flag) == ["duplicate_session", "missing_required_field"]


def test_build_writes_model_a_inputs(tmp_path, monkeypatch):
    csv = tmp_path / "raw.csv"
    csv.write_text("\n".join([HEADER, *ROWS]))

    def fake_weather(lat, lon, start, end, cache_dir=None):
        ts = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h", tz="UTC")
        return validate("weather", pd.DataFrame({"ts": ts, "temp_c": 15.0, "precip_mm": 0.0}))

    monkeypatch.setattr(weather_mod, "fetch_weather", fake_weather)
    summary = pa.build(csv, tmp_path / "out", "2019-01-01", "2019-08-01", tmp_path / "cache")
    assert summary["sessions"] == 3 and summary["flagged"] == 2 and summary["sites"] == 2
    model_dir = tmp_path / "out" / "palo_alto"
    sh = validate("site_hourly", pd.read_parquet(model_dir / "site_hourly.parquet"))
    assert sh.energy_kwh.sum() == pytest.approx(6.25 + 10.0 + 4.5)
    assert (model_dir / "weather.parquet").exists() and (model_dir / "data_quality_report.md").exists()
    validate("sessions", pd.read_parquet(tmp_path / "out" / pa.OUT_NAME))
