"""Day-ahead electricity prices for Romania -> `prices` contract (ts, eur_per_mwh).

Primary source: OPCOM (Romanian electricity market operator), Day-Ahead Market "PIP" CSV export.
    URL pattern: https://www.opcom.ro/rapoarte-pzu-raportPIP-export-csv/{day}/{month}/{year}/en
    Found on the OPCOM news page (https://opcom.ro/anunturi-stiri-pp/en/1, announcement of 02.12.2022).
    Column used: "Market Clearing Price (MCP) [Euro/MWh]" for trading zone "Romania".
    Licence: OPCOM disclaimer (https://opcom.ro/disclaimer/133/en): data may be used only for
    non-commercial purposes, only in internal company activity, must cite OPCOM, and must not be
    displayed publicly or in media. Publishing derived prices as a public release is NOT covered;
    see data/manifest.yaml (status: licence-review).

Fallback source: ENTSO-E Transparency Platform (day-ahead prices, documentType A44). It needs a
personal security token read from the ENTSOE_API_TOKEN environment variable. Without the token the
fallback is skipped (returns None). The endpoint and bidding-zone code are not yet verified against
the official ENTSO-E RESTful API guide, so a token alone does not enable the fetch (see GRI-14).
"""
from __future__ import annotations

import csv
import io
import logging
import os
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from gridsight.contracts.schemas import ContractError, validate
from gridsight.data._http import cached_get

LOG = logging.getLogger(__name__)

OPCOM_DAY_CSV_URL = "https://www.opcom.ro/rapoarte-pzu-raportPIP-export-csv/{day:02d}/{month:02d}/{year}/en"
DELIVERY_TZ = "Europe/Bucharest"
MCP_COLUMN = "Market Clearing Price (MCP) [Euro/MWh]"
ENTSOE_TOKEN_ENV = "ENTSOE_API_TOKEN"


def day_url(delivery_day: date) -> str:
    return OPCOM_DAY_CSV_URL.format(day=delivery_day.day, month=delivery_day.month, year=delivery_day.year)


def _interval_step(n_intervals: int) -> pd.Timedelta:
    """Market time unit from the number of intervals in a delivery day (DST days give 23 or 25)."""
    if n_intervals in (92, 96, 100):
        return pd.Timedelta(minutes=15)
    if n_intervals in (23, 24, 25):
        return pd.Timedelta(hours=1)
    raise ContractError(f"prices: unexpected number of intervals in a delivery day: {n_intervals}")


def parse_opcom_day_csv(text: str, delivery_day: date) -> pd.DataFrame:
    """Parse one OPCOM DAM PIP CSV (one delivery day) into the `prices` contract.

    Interval 1 starts at local midnight of `delivery_day`; each interval is one market time unit later,
    counted in absolute time so DST days stay correct.
    """
    rows = list(csv.reader(io.StringIO(text)))
    header_idx = next((i for i, row in enumerate(rows) if row[:1] == ["Trading Zone"]), None)
    if header_idx is None or MCP_COLUMN not in rows[header_idx]:
        raise ContractError("prices: OPCOM response has no MCP header for the Trading Zone block")
    mcp_index = rows[header_idx].index(MCP_COLUMN)

    intervals: list[int] = []
    prices: list[float] = []
    for row in rows[header_idx + 1 :]:
        if not row:
            break  # blank line ends the trading-zone block
        if row[0] != "Romania":
            continue
        intervals.append(int(row[1]))
        prices.append(float(row[mcp_index]))

    n = len(intervals)
    if n == 0 or intervals != list(range(1, n + 1)):
        raise ContractError(f"prices: intervals for {delivery_day} are not a consecutive 1..n block")
    start_utc = pd.Timestamp(delivery_day).tz_localize(DELIVERY_TZ).tz_convert("UTC")
    step = _interval_step(n)
    ts = [start_utc + step * (i - 1) for i in intervals]
    df = pd.DataFrame({"ts": pd.to_datetime(ts, utc=True), "eur_per_mwh": prices})
    return df


def fetch_opcom_day_ahead(start: date, end: date, cache_dir: Path | None = None) -> pd.DataFrame:
    """Download OPCOM day-ahead prices for [start, end] (inclusive), one request per delivery day."""
    frames = []
    day = start
    while day <= end:
        cache_path = None
        if cache_dir is not None:
            cache_path = cache_dir / f"opcom_dam_{day.isoformat()}.csv"
        text = cached_get(day_url(day), cache_path).decode("utf-8", errors="replace")
        frames.append(parse_opcom_day_csv(text, day))
        day += timedelta(days=1)
    df = pd.concat(frames, ignore_index=True).sort_values("ts").reset_index(drop=True)
    return validate("prices", df)


def entsoe_token() -> str | None:
    """ENTSO-E security token from the environment (never from the repo). None when absent."""
    token = os.environ.get(ENTSOE_TOKEN_ENV, "").strip()
    return token or None


def fetch_entsoe_day_ahead(start: date, end: date) -> pd.DataFrame | None:
    """ENTSO-E fallback. Skips cleanly (returns None) when the token is not set.

    Raises NotImplementedError when a token is present: the request is intentionally not
    implemented until the official ENTSO-E RESTful API guide is verified (GRI-14 ticket comment).
    """
    if entsoe_token() is None:
        LOG.warning("ENTSO-E fallback skipped: %s is not set (human-provided key, GRI-9)", ENTSOE_TOKEN_ENV)
        return None
    raise NotImplementedError(
        "ENTSO-E request not implemented: endpoint and bidding-zone code not yet verified against the official guide"
    )
