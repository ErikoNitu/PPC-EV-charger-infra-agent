"""Source reads exclude held-out rows before pandas receives any charging labels.

These parquet files are tiny artificial fixtures, not the project's held-out data.
Invalid future labels make an accidentally broad read visible at the I/O boundary.
"""
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import pytest

from gridsight.agent import real_data as rd
from gridsight.contracts.config import load_config

VALIDATION_STOP = pd.Timestamp("2019-10-01", tz="UTC")


def _processed(directory: Path, raw_issue: pd.Timestamp):
    source = directory / "processed"
    (source / "palo_alto").mkdir(parents=True)
    pd.DataFrame({
        "site_id": rd.HUB_SITE,
        "ts": [raw_issue - pd.Timedelta(hours=1), raw_issue, VALIDATION_STOP,
               VALIDATION_STOP + pd.Timedelta(days=1)],
        "energy_kwh": [4.0, np.inf, np.inf, np.inf], "n_sessions": [1, 1, 1, 1], "data_quality_flag": "ok",
    }).to_parquet(source / "palo_alto" / "site_hourly.parquet", index=False)
    raw_end = raw_issue + pd.Timedelta(days=1)
    starts = [raw_issue + pd.Timedelta(hours=1), raw_issue - pd.Timedelta(seconds=1), raw_end,
              raw_issue + pd.Timedelta(hours=2), raw_issue + pd.Timedelta(hours=3),
              raw_issue + pd.Timedelta(hours=1), VALIDATION_STOP]
    stops = [raw_issue + pd.Timedelta(hours=4), raw_issue + pd.Timedelta(hours=1),
             raw_end + pd.Timedelta(hours=1), VALIDATION_STOP + pd.Timedelta(hours=1), VALIDATION_STOP,
             raw_issue + pd.Timedelta(hours=2), VALIDATION_STOP + pd.Timedelta(hours=1)]
    sessions = pd.DataFrame({
        "session_id": ["safe", "too_early", "too_late", "crosses_cutoff", "ends_at_cutoff", "other_site", "future"],
        "source": "palo_alto", "city": "Palo Alto", "site_id": [rd.HUB_SITE] * 5 + ["pa_other", rd.HUB_SITE],
        "station_id": "station", "connect_ts": starts, "disconnect_ts": stops,
        "done_charging_ts": pd.NaT, "kwh_delivered": [2.0] + [np.inf] * 6,
        "kwh_requested": np.nan, "requested_departure_ts": pd.NaT,
    })
    for column in ("done_charging_ts", "requested_departure_ts"):
        sessions[column] = pd.to_datetime(sessions[column], utc=True)
    sessions.to_parquet(source / "sessions_palo_alto.parquet", index=False)
    weather_stop = min(raw_issue + pd.Timedelta(days=2), VALIDATION_STOP)
    pd.DataFrame({"ts": [raw_issue - pd.Timedelta(hours=1), weather_stop - pd.Timedelta(hours=1),
                          weather_stop, VALIDATION_STOP + pd.Timedelta(days=1)],
                  "temp_c": [20.0, 21.0, np.inf, np.inf], "precip_mm": [0.0, 0.0, np.inf, np.inf]}).to_parquet(
        source / "palo_alto" / "weather.parquet", index=False)
    cell = h3.latlng_to_cell(44.4268, 26.1025, 8)
    pd.DataFrame({"h3_id": [cell], "city": "bucharest", "poi_retail": 1.0, "poi_office": 1.0,
                  "poi_restaurant": 1.0, "poi_parking": 1.0, "road_density": 5.0,
                  "dist_main_road_m": 100.0}).to_parquet(source / "osm_poi_roads.parquet", index=False)
    return source


def _capture_reads(monkeypatch):
    original = pd.read_parquet
    captured = {}

    def read(path, *args, **kwargs):
        frame = original(path, *args, **kwargs)
        if Path(path).name in {"site_hourly.parquet", "sessions_palo_alto.parquet", "weather.parquet"}:
            captured[Path(path).name] = {"filters": kwargs.get("filters"), "frame": frame.copy(deep=True)}
        return frame

    monkeypatch.setattr(pd, "read_parquet", read)
    return captured


@pytest.mark.parametrize("date,raw_issue,analogue", [
    ("2025-06-12", "2019-09-26T10:00:00Z", "2019-09-26T00:00:00Z"),
    # The last validation Monday's translated UTC window would cross October 1.
    ("2025-09-29", "2019-09-23T10:00:00Z", "2019-09-23T00:00:00Z"),
])
def test_charging_labels_are_filtered_before_materialization(tmp_path, monkeypatch, date, raw_issue, analogue):
    issue = pd.Timestamp(raw_issue)
    source = _processed(tmp_path, issue)
    captured = _capture_reads(monkeypatch)
    result = rd.load_real_inputs(source, date, config=load_config())
    history = captured["site_hourly.parquet"]
    assert history["filters"] == [("ts", "<", issue)]
    assert history["frame"].energy_kwh.tolist() == [4.0]
    assert (history["frame"].ts < issue).all()
    sessions = captured["sessions_palo_alto.parquet"]
    assert sessions["filters"] == [
        ("site_id", "==", rd.HUB_SITE), ("connect_ts", ">=", issue),
        ("connect_ts", "<", issue + pd.Timedelta(days=1)), ("disconnect_ts", "<", VALIDATION_STOP),
    ]
    assert sessions["frame"].session_id.tolist() == ["safe"]
    assert np.isfinite(sessions["frame"].kwh_delivered).all()
    assert (sessions["frame"].disconnect_ts < VALIDATION_STOP).all()
    assert result["sessions"].session_id.tolist() == ["safe"]
    assert (result["sessions"].connect_ts >= pd.Timestamp(date, tz="UTC")).all()
    assert (result["site_hourly"].ts < pd.Timestamp(date, tz="UTC")).all()
    assert result["ops"].analogue_date == pd.Timestamp(analogue)
    assert result["ops"].transformer_kva == 80.0
    assert any("cutoff are excluded before loading" in note for note in result["notes"])
    adjusted = any("analogue moved" in note for note in result["notes"])
    assert adjusted is (date == "2025-09-29")


def test_weather_upper_bound_is_also_pushed_down_and_clamped_to_validation(tmp_path, monkeypatch):
    issue = pd.Timestamp("2019-09-29T10:00:00Z")
    source = _processed(tmp_path, issue)
    captured = _capture_reads(monkeypatch)
    result = rd.load_real_inputs(source, "2025-09-28")
    weather = captured["weather.parquet"]
    assert weather["filters"] == [("ts", "<", VALIDATION_STOP)]
    assert np.isfinite(weather["frame"][["temp_c", "precip_mm"]].to_numpy()).all()
    assert (weather["frame"].ts < VALIDATION_STOP).all()
    assert len(result["weather"]) == 2
    assert result["ops"].analogue_date == pd.Timestamp("2019-09-29", tz="UTC")


def test_absent_optional_weather_still_works_with_bounded_reads(tmp_path):
    issue = pd.Timestamp("2019-09-26T10:00:00Z")
    source = _processed(tmp_path, issue)
    (source / "palo_alto" / "weather.parquet").unlink()
    result = rd.load_real_inputs(source, "2025-06-12")
    assert result["weather"] is None
    assert len(result["sessions"]) == 1
