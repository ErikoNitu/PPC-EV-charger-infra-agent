"""Weather fetcher tests (GRI-14). Run on inline fixtures only; no network access."""
from __future__ import annotations

import json

import pytest

from gridsight.contracts.schemas import ContractError, validate
from gridsight.data import _http
from gridsight.data.weather import ARCHIVE_URL, fetch_weather, parse_archive_json, request_params

FIXTURE = {
    "latitude": 44.5,
    "longitude": 26.0,
    "timezone": "GMT",
    "hourly": {
        "time": ["2099-01-01T00:00", "2099-01-01T01:00", "2099-01-01T02:00"],
        "temperature_2m": [1.5, -0.25, 3.0],
        "precipitation": [0.0, 0.4, 0.0],
    },
}


def test_request_params_ask_for_utc_hours():
    params = request_params(44.44, 26.1, "2099-01-01", "2099-01-02")
    assert params["timezone"] == "GMT"
    assert params["hourly"] == "temperature_2m,precipitation"
    assert params["latitude"] == 44.44 and params["start_date"] == "2099-01-01"


def test_parse_fixture_matches_weather_contract():
    df = parse_archive_json(FIXTURE)
    assert list(df.columns) == ["ts", "temp_c", "precip_mm"]
    assert len(df) == 3
    assert str(df["ts"].dt.tz) == "UTC"
    assert df["temp_c"].tolist() == [1.5, -0.25, 3.0]
    validate("weather", df)


def test_parse_rejects_null_values():
    bad = {"hourly": {**FIXTURE["hourly"], "temperature_2m": [1.0, None, 2.0]}}
    with pytest.raises(ContractError):
        parse_archive_json(bad)


def test_fetch_uses_cache_and_never_touches_network(tmp_path, monkeypatch):
    def no_network(*_args, **_kwargs):
        raise AssertionError("network must not be used when the cache exists")

    monkeypatch.setattr(_http.urllib.request, "urlopen", no_network)
    # the cache key is derived from the request; write the fixture where fetch_weather looks
    cache = tmp_path / "open_meteo_archive_44.44_26.1_2099-01-01_2099-01-02.json"
    cache.write_text(json.dumps(FIXTURE))
    df = fetch_weather(44.44, 26.1, "2099-01-01", "2099-01-02", cache_dir=tmp_path)
    assert len(df) == 3


def test_url_is_the_documented_archive_endpoint():
    url = _http.build_url(ARCHIVE_URL, request_params(44.44, 26.1, "2099-01-01", "2099-01-02"))
    assert url.startswith("https://archive-api.open-meteo.com/v1/archive?")
