"""Price fetcher tests (GRI-14). Inline synthetic OPCOM-style fixtures only; no network access."""
from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from gridsight.contracts.schemas import ContractError, validate
from gridsight.data import prices
from gridsight.data.prices import day_url, entsoe_token, fetch_entsoe_day_ahead, parse_opcom_day_csv

HEADER = '"Trading Zone","Interval","Market Clearing Price (MCP) [Euro/MWh]","Traded Volume [MW]","Traded Buy Volume [MW]","Traded Sell Volume [MW]"'


def _day_csv(n_intervals: int) -> str:
    lines = [
        '"Mcp and Traded Volume for delivery day: 01/02/2099"',
        "",
        '"","Average Price [Euro/MWh]","Quantity [MWh]"',
        '"ROPEX_DAM_Base (1-24)","100.00","1.0"',
        "",
        HEADER,
    ]
    for i in range(1, n_intervals + 1):
        lines.append(f'"Romania","{i}","{50 + i}.00","2400.0","500.0","2400.0"')
    lines.append("")
    lines.append('"Trading Zone","Interval","Other"')
    return "\n".join(lines) + "\n"


def test_day_url_is_the_documented_pattern():
    assert day_url(date(2025, 1, 2)) == "https://www.opcom.ro/rapoarte-pzu-raportPIP-export-csv/02/01/2025/en"


def test_hourly_day_maps_to_utc_hours_from_local_midnight():
    df = parse_opcom_day_csv(_day_csv(24), date(2099, 1, 2))
    assert len(df) == 24
    assert str(df["ts"].dt.tz) == "UTC"
    # Europe/Bucharest is UTC+2 in January, so local midnight is 22:00 UTC the previous day.
    assert df["ts"].iloc[0] == pd.Timestamp("2099-01-01 22:00", tz="UTC")
    assert df["ts"].iloc[1] - df["ts"].iloc[0] == pd.Timedelta(hours=1)
    assert df["eur_per_mwh"].iloc[0] == pytest.approx(51.0)
    validate("prices", df)


def test_quarter_hour_day_uses_15_minute_steps():
    df = parse_opcom_day_csv(_day_csv(96), date(2099, 1, 2))
    assert len(df) == 96
    assert df["ts"].iloc[1] - df["ts"].iloc[0] == pd.Timedelta(minutes=15)
    validate("prices", df)


def test_non_consecutive_intervals_raise():
    text = _day_csv(24).replace('"Romania","5"', '"Romania","7"')
    with pytest.raises(ContractError):
        parse_opcom_day_csv(text, date(2099, 1, 2))


def test_missing_mcp_header_raises():
    with pytest.raises(ContractError):
        parse_opcom_day_csv("no block here\n", date(2099, 1, 2))


def test_unexpected_interval_count_raises():
    with pytest.raises(ContractError):
        parse_opcom_day_csv(_day_csv(10), date(2099, 1, 2))


def test_entsoe_is_skipped_without_token(monkeypatch):
    monkeypatch.delenv(prices.ENTSOE_TOKEN_ENV, raising=False)
    assert entsoe_token() is None
    assert fetch_entsoe_day_ahead(date(2099, 1, 1), date(2099, 1, 2)) is None


def test_blank_token_counts_as_absent(monkeypatch):
    monkeypatch.setenv(prices.ENTSOE_TOKEN_ENV, "   ")
    assert entsoe_token() is None
    assert fetch_entsoe_day_ahead(date(2099, 1, 1), date(2099, 1, 2)) is None


def test_entsoe_with_token_is_not_silently_faked(monkeypatch):
    monkeypatch.setenv(prices.ENTSOE_TOKEN_ENV, "not-a-real-token")
    with pytest.raises(NotImplementedError):
        fetch_entsoe_day_ahead(date(2099, 1, 1), date(2099, 1, 2))
