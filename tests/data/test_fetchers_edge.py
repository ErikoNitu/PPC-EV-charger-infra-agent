"""Edge-case tests for the shared HTTP helper and the Phase 1 fetchers (GRI-29).

Everything runs offline: `urlopen` and `cached_get` are patched to fail or to return fixed bytes, and disk
access stays under tmp_path. Inline fixtures only.
"""
from __future__ import annotations

import json
from datetime import date

import pandas as pd
import pytest

from gridsight.data import _http, prices, pvgis, weather
from gridsight.data._http import build_url, cached_get, sha256_hex


class _FakeResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _no_network(*args, **kwargs):
    raise AssertionError("network access attempted in an offline test")


# --- _http ------------------------------------------------------------------------------------

def test_build_url_percent_encodes_query_values():
    url = build_url("https://example.test/api", {"a": "1 2", "b": "c&d", "n": 3})
    assert url == "https://example.test/api?a=1+2&b=c%26d&n=3"


def test_sha256_of_empty_body_is_the_known_digest():
    assert sha256_hex(b"") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_cached_get_reads_existing_cache_without_network(tmp_path, monkeypatch):
    cache = tmp_path / "x.json"
    cache.write_bytes(b'{"cached": true}')
    monkeypatch.setattr(_http.urllib.request, "urlopen", _no_network)
    assert cached_get("https://example.test/unused", cache) == b'{"cached": true}'


def test_cached_get_downloads_once_and_creates_cache_directory(tmp_path, monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen["ua"] = request.get_header("User-agent")
        seen["timeout"] = timeout
        return _FakeResponse(b"payload")

    monkeypatch.setattr(_http.urllib.request, "urlopen", fake_urlopen)
    cache = tmp_path / "nested" / "dir" / "body.bin"
    assert cached_get("https://example.test/x", cache, timeout=5) == b"payload"
    assert cache.read_bytes() == b"payload"
    assert seen["ua"] == _http.USER_AGENT and seen["timeout"] == 5


def test_cached_get_without_cache_path_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(_http.urllib.request, "urlopen", lambda req, timeout: _FakeResponse(b"x"))
    assert cached_get("https://example.test/x", None) == b"x"
    assert list(tmp_path.iterdir()) == []


# --- weather ----------------------------------------------------------------------------------

WX_PAYLOAD = {
    "hourly": {
        "time": ["2099-01-01T02:00", "2099-01-01T00:00", "2099-01-01T01:00"],
        "temperature_2m": [3.0, 1.0, 2.0],
        "precipitation": [0.0, 0.0, 0.4],
    }
}


def test_parse_sorts_rows_by_time_even_when_payload_is_unordered():
    df = weather.parse_archive_json(WX_PAYLOAD)
    assert df.ts.is_monotonic_increasing
    assert df.temp_c.tolist() == [1.0, 2.0, 3.0]


def test_fetch_weather_reads_the_documented_cache_file_name(tmp_path, monkeypatch):
    monkeypatch.setattr(_http.urllib.request, "urlopen", _no_network)
    name = "open_meteo_archive_44.5_26.0_2099-01-01_2099-01-01.json"
    (tmp_path / name).write_text(json.dumps(WX_PAYLOAD))
    df = weather.fetch_weather(44.5, 26.0, "2099-01-01", "2099-01-01", cache_dir=tmp_path)
    assert len(df) == 3 and str(df.ts.dt.tz) == "UTC"


# --- pvgis --------------------------------------------------------------------------------

PV_TEXT = "\n".join([
    "Latitude (decimal degrees): 44.440",
    "Longitude (decimal degrees): 26.100",
    "time,G(i),P,T2m",          # P deliberately not the second column
    "20200101:0010,0.0,0.0,1.0",
    "20200101:1110,400.0,250.0,4.0",
    "20200101:2210,0.0,0.0,5.0",
    "",
    "PVGIS (c) European Union, 2001-2020",
])


def test_pvgis_finds_p_by_name_not_position():
    df = pvgis.parse_seriescalc_csv(PV_TEXT, peakpower_kw=1.0)
    assert df.pv_kw_per_kwp.tolist() == pytest.approx([0.0, 0.25, 0.0])


def test_pvgis_floors_hh10_stamps_to_the_hour_in_utc():
    df = pvgis.parse_seriescalc_csv(PV_TEXT, peakpower_kw=1.0)
    assert list(df.ts.dt.strftime("%Y-%m-%d %H:%M")) == ["2020-01-01 00:00", "2020-01-01 11:00", "2020-01-01 22:00"]
    assert str(df.ts.dt.tz) == "UTC"


def test_fetch_pv_profile_reads_the_documented_cache_file_name(tmp_path, monkeypatch):
    monkeypatch.setattr(_http.urllib.request, "urlopen", _no_network)
    (tmp_path / "pvgis_seriescalc_44.44_26.1_2020_2020_1.0kW.csv").write_text(PV_TEXT)
    df = pvgis.fetch_pv_profile(44.44, 26.1, 2020, 2020, peakpower_kw=1.0, cache_dir=tmp_path)
    assert len(df) == 3


# --- prices -------------------------------------------------------------------------------

PRICE_HEADER = ('"Trading Zone","Interval","Market Clearing Price (MCP) [Euro/MWh]",'
                '"Traded Volume [MW]","Traded Buy Volume [MW]","Traded Sell Volume [MW]"')


def _opcom_csv(n_intervals: int, base_price: float = 50.0) -> str:
    lines = ['"Mcp and Traded Volume"', "", PRICE_HEADER]
    for i in range(1, n_intervals + 1):
        lines.append(f'"Romania","{i}","{base_price + i}","1.0","1.0","1.0"')
    lines.append("")
    return "\n".join(lines) + "\n"


def test_spring_dst_day_with_23_hours_is_absolute_utc_hours():
    df = prices.parse_opcom_day_csv(_opcom_csv(23), date(2025, 3, 30))  # Europe/Bucharest clocks go forward
    assert len(df) == 23
    assert df.ts.iloc[0] == pd.Timestamp("2025-03-29 22:00", tz="UTC")
    assert df.ts.iloc[-1] == pd.Timestamp("2025-03-30 20:00", tz="UTC")
    assert df.ts.diff().dropna().eq(pd.Timedelta(hours=1)).all()


def test_autumn_dst_day_with_25_hours_is_absolute_utc_hours():
    df = prices.parse_opcom_day_csv(_opcom_csv(25), date(2025, 10, 26))
    assert len(df) == 25
    assert df.ts.iloc[-1] == pd.Timestamp("2025-10-26 21:00", tz="UTC")
    assert df.ts.diff().dropna().eq(pd.Timedelta(hours=1)).all()


def test_price_values_follow_the_mcp_column_per_interval():
    df = prices.parse_opcom_day_csv(_opcom_csv(24, base_price=10.0), date(2025, 1, 2))
    assert df.eur_per_mwh.tolist() == pytest.approx([10.0 + i for i in range(1, 25)])


def test_fetch_opcom_range_fetches_each_day_once_and_caches_per_day(tmp_path, monkeypatch):
    calls = []

    def fake_cached_get(url, cache_path, **kwargs):
        calls.append((url, cache_path))
        return _opcom_csv(24).encode("utf-8")

    monkeypatch.setattr(prices, "cached_get", fake_cached_get)
    df = prices.fetch_opcom_day_ahead(date(2025, 1, 2), date(2025, 1, 3), cache_dir=tmp_path)
    assert len(df) == 48 and df.ts.is_monotonic_increasing
    assert [c[1].name for c in calls] == ["opcom_dam_2025-01-02.csv", "opcom_dam_2025-01-03.csv"]
    assert calls[0][0] == prices.day_url(date(2025, 1, 2))


def test_fetch_opcom_single_day_range_returns_one_day(monkeypatch):
    monkeypatch.setattr(prices, "cached_get", lambda url, cache_path, **kw: _opcom_csv(24).encode())
    df = prices.fetch_opcom_day_ahead(date(2025, 1, 2), date(2025, 1, 2))
    assert len(df) == 24
