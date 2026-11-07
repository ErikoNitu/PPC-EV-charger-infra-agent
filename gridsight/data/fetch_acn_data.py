"""D1: ACN-Data EV charging sessions -> `sessions` contract (source = "acn").

Source: ACN-Data, Caltech, https://ev.caltech.edu/dataset
Endpoint (documented): https://ev.caltech.edu/api/v1/sessions/<site_id> (session metadata only).
The time-series endpoint (`/ts`) is not used: the docs ask users to use it only when needed.
Auth: a token registered on the ACN-Data site, read from the ACN_DATA_TOKEN environment variable
(human key, GRI-9). The docs say to enter the token as the username with a blank password, which is
sent here as HTTP Basic auth. Without the token this module skips cleanly (exit 0, no output).
Paging: 25 sessions per page; follow the `_links.next.href` link until it is absent.
Licence: the dataset page gives no formal terms; it asks users to cite the ACN-Data paper.
Recorded in data/manifest.yaml (status: data-blocked).

Output: `--out DIR/sessions_acn.parquet`. Raw pages are cached under `--cache-dir` (git-ignored).
The HTTP client is injectable (`client(url, token) -> dict`) so tests run without network.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

import pandas as pd

from gridsight.contracts.schemas import validate

LOG = logging.getLogger(__name__)

API_ROOT = "https://ev.caltech.edu/api/v1/"
API_BASE = API_ROOT + "sessions"
SITES = ("caltech", "jpl", "office001")  # site ids named in the ACN-Data API documentation
SITE_CITY = {"caltech": "Pasadena", "jpl": "Pasadena"}  # office001 has no documented city: "Unknown"
SOURCE = "acn"
TOKEN_ENV = "ACN_DATA_TOKEN"
OUT_NAME = "sessions_acn.parquet"
USER_AGENT = "gridsight-hackathon/0.1 (data-fetch workflow)"
TIMEOUT_S = 120
SESSION_COLUMNS = [
    "session_id", "source", "city", "site_id", "station_id", "connect_ts", "disconnect_ts",
    "done_charging_ts", "kwh_delivered", "kwh_requested", "requested_departure_ts",
]
TS_COLUMNS = ("connect_ts", "disconnect_ts", "done_charging_ts", "requested_departure_ts")

Client = Callable[[str, str], dict]


def http_client(url: str, token: str) -> dict:
    """GET one API page. The token travels in the Authorization header, never in the URL."""
    basic = base64.b64encode(f"{token}:".encode()).decode()
    request = urllib.request.Request(
        url, headers={"Authorization": f"Basic {basic}", "Accept": "application/json", "User-Agent": USER_AGENT}
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:  # noqa: S310 (fixed documented endpoint)
        return json.load(response)


def session_items(payload: dict) -> list[dict]:
    """Session records of one page. The list key is not documented, so take the first list-valued key
    that is not paging metadata."""
    for key, value in payload.items():
        if key not in ("_meta", "_links") and isinstance(value, list):
            return value
    return []


def next_url(payload: dict, current: str) -> str | None:
    """Absolute URL of the next page, or None on the last page.

    The live API returns hrefs relative to the API root (e.g. `sessions/caltech?page=2`), not to the
    current URL, so they are resolved against API_ROOT. Resolving against `current` gives a 404."""
    link = (payload.get("_links") or {}).get("next")
    if not link or not link.get("href"):
        return None
    return urllib.parse.urljoin(API_ROOT, link["href"])


def _utc(value) -> pd.Timestamp | None:
    if value is None or value == "":
        return None
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _user_input(item: dict) -> dict:
    """The user-entered request (kWhRequested, requestedDeparture) sits inside `userInputs`."""
    for entry in item.get("userInputs") or []:
        if isinstance(entry, dict) and ("kWhRequested" in entry or "requestedDeparture" in entry):
            return entry
    return {}


def to_sessions(items: list[dict], site_id: str) -> pd.DataFrame:
    """Map ACN-Data session records of one site to the `sessions` contract."""
    rows = []
    for item in items:
        user = _user_input(item)
        kwh_requested = user.get("kWhRequested")
        rows.append(
            {
                "session_id": str(item["sessionID"]),
                "source": SOURCE,
                "city": SITE_CITY.get(site_id, "Unknown"),
                "site_id": str(item.get("siteID") or site_id),
                "station_id": str(item["stationID"]),
                "connect_ts": _utc(item["connectionTime"]),
                "disconnect_ts": _utc(item["disconnectTime"]),
                "done_charging_ts": _utc(item.get("doneChargingTime")),
                "kwh_delivered": float(item["kWhDelivered"]),
                "kwh_requested": None if kwh_requested is None else float(kwh_requested),
                "requested_departure_ts": _utc(user.get("requestedDeparture")),
            }
        )
    df = pd.DataFrame(rows, columns=SESSION_COLUMNS)
    for col in TS_COLUMNS:
        df[col] = pd.to_datetime(df[col], utc=True)
    df["kwh_delivered"] = df["kwh_delivered"].astype(float)
    df["kwh_requested"] = df["kwh_requested"].astype(float)
    return df


def fetch_site(site_id: str, token: str, client: Client = http_client, cache_dir: Path | None = None) -> pd.DataFrame:
    """Follow every page of one site's session list and return its `sessions` rows."""
    url = f"{API_BASE}/{site_id}"
    items: list[dict] = []
    seen: set[str] = set()
    page = 0
    while url is not None:
        if url in seen:
            raise RuntimeError(f"acn: pagination loop at {url}")
        seen.add(url)
        cache_path = cache_dir / f"{site_id}_{page:05d}.json" if cache_dir is not None else None
        if cache_path is not None and cache_path.exists():
            payload = json.loads(cache_path.read_text())
        else:
            payload = client(url, token)
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(payload))
        items.extend(session_items(payload))
        url = next_url(payload, url)
        page += 1
    LOG.info("acn: site %s, %d pages, %d sessions", site_id, page, len(items))
    return to_sessions(items, site_id)


def fetch_sessions(
    sites=SITES, token: str = "", client: Client = http_client, cache_dir: Path | None = None
) -> pd.DataFrame:
    """All configured ACN-Data sites as one validated `sessions` table."""
    frames = [fetch_site(site, token, client=client, cache_dir=cache_dir) for site in sites]
    df = pd.concat(frames, ignore_index=True) if frames else to_sessions([], "unknown")
    if not df["session_id"].is_unique:
        raise ValueError("acn: duplicate session_id values across pages")
    return validate("sessions", df.sort_values(["site_id", "connect_ts"]).reset_index(drop=True))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cache-dir", default=Path("data/raw/acn"), type=Path)
    ap.add_argument("--sites", nargs="+", default=list(SITES))
    a = ap.parse_args(argv)
    token = os.environ.get(TOKEN_ENV, "").strip()
    if not token:
        LOG.warning("acn: skipped, %s is not set (human-provided key, GRI-9)", TOKEN_ENV)
        print(f"acn: skipped, {TOKEN_ENV} is not set (GRI-9); no {OUT_NAME} written")
        return 0
    df = fetch_sessions(a.sites, token=token, cache_dir=a.cache_dir)
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / OUT_NAME
    df.to_parquet(target, index=False)
    print(f"acn: {len(df)} rows, sha256 {hashlib.sha256(target.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
