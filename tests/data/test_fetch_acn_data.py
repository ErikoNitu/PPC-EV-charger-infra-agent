"""D1 ACN-Data fetcher tests (GRI-10). Inline fixtures only; no network access."""
from __future__ import annotations

import pandas as pd
import pytest

from gridsight.contracts.schemas import ContractError, validate
from gridsight.data import fetch_acn_data as acn

ITEM_1 = {
    "_id": "a1",
    "sessionID": "1_caltech_1",
    "siteID": "caltech",
    "stationID": "CA-321",
    "spaceID": "A-1",
    "clusterID": "c1",
    "userID": "u1",
    "timezone": "America/Los_Angeles",
    "connectionTime": "2019-01-02T16:00:00Z",
    "disconnectTime": "2019-01-02T18:30:00Z",
    "doneChargingTime": "2019-01-02T18:00:00Z",
    "kWhDelivered": 5.5,
    "userInputs": [{"WhPerMile": 300, "kWhRequested": 10.0, "requestedDeparture": "2019-01-03T00:00:00Z", "userID": "u1"}],
}
ITEM_2 = {
    "sessionID": "2_caltech_1",
    "stationID": "CA-322",
    "connectionTime": "2019-01-02T20:00:00Z",
    "disconnectTime": "2019-01-03T01:00:00Z",
    "kWhDelivered": 0.0,
}
PAGE_1 = {"_meta": {"page": 1, "max_results": 25, "total": 3}, "_links": {"next": {"title": "next", "href": "/api/v1/sessions/caltech?page=2"}}, "_items": [ITEM_1]}
PAGE_2 = {"_meta": {"page": 2, "max_results": 25, "total": 3}, "_links": {}, "_items": [ITEM_2]}


def test_mapping_matches_sessions_contract():
    df = acn.to_sessions([ITEM_1, ITEM_2], "caltech")
    assert list(df.columns) == acn.SESSION_COLUMNS
    assert set(df["source"]) == {"acn"}
    assert set(df["city"]) == {"Pasadena"}
    assert str(df["connect_ts"].dt.tz) == "UTC"
    row = df.iloc[0]
    assert row.session_id == "1_caltech_1" and row.station_id == "CA-321"
    assert row.kwh_delivered == 5.5 and row.kwh_requested == 10.0
    assert row.requested_departure_ts == pd.Timestamp("2019-01-03T00:00:00Z")
    validate("sessions", df)


def test_missing_optional_fields_become_null():
    df = acn.to_sessions([ITEM_2], "caltech")
    assert pd.isna(df.loc[0, "done_charging_ts"])
    assert pd.isna(df.loc[0, "kwh_requested"])
    assert pd.isna(df.loc[0, "requested_departure_ts"])
    validate("sessions", df)


def test_naive_timestamps_are_read_as_utc():
    item = {**ITEM_2, "connectionTime": "2019-01-02T20:00:00"}
    df = acn.to_sessions([item], "caltech")
    assert df.loc[0, "connect_ts"] == pd.Timestamp("2019-01-02T20:00:00Z")


def test_disconnect_before_connect_is_rejected():
    bad = {**ITEM_2, "disconnectTime": "2019-01-02T19:00:00Z"}
    df = acn.to_sessions([bad], "caltech")
    with pytest.raises(ContractError):
        validate("sessions", df)


def test_follows_next_links_and_caches_pages(tmp_path):
    calls = []

    def client(url, token):
        calls.append((url, token))
        return PAGE_1 if url.endswith("/caltech") else PAGE_2

    df = acn.fetch_site("caltech", "tok", client=client, cache_dir=tmp_path)
    assert [u for u, _ in calls] == [
        "https://ev.caltech.edu/api/v1/sessions/caltech",
        "https://ev.caltech.edu/api/v1/sessions/caltech?page=2",
    ]
    assert {t for _, t in calls} == {"tok"}
    assert list(df["session_id"]) == ["1_caltech_1", "2_caltech_1"]

    def no_network(*_args, **_kwargs):
        raise AssertionError("cached pages must not be requested again")

    again = acn.fetch_site("caltech", "tok", client=no_network, cache_dir=tmp_path)
    assert len(again) == 2


def test_pagination_loop_is_detected():
    looping = {"_items": [ITEM_2], "_links": {"next": {"href": "/api/v1/sessions/caltech"}}}
    with pytest.raises(RuntimeError, match="pagination loop"):
        acn.fetch_site("caltech", "tok", client=lambda url, token: looping)


def test_duplicate_session_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        acn.fetch_sessions(("caltech", "jpl"), token="tok", client=lambda url, token: PAGE_2 | {"_links": {}})


def test_http_client_sends_token_in_header_not_url(monkeypatch):
    seen = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b"{}"

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["auth"] = request.get_header("Authorization")
        return FakeResponse()

    monkeypatch.setattr(acn.urllib.request, "urlopen", fake_urlopen)
    assert acn.http_client(acn.API_BASE + "/jpl", "secret-token") == {}
    assert "secret-token" not in seen["url"]
    assert seen["auth"] == "Basic c2VjcmV0LXRva2VuOg=="  # base64("secret-token:")


def test_main_skips_cleanly_without_token(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(acn.TOKEN_ENV, raising=False)

    def no_network(*_args, **_kwargs):
        raise AssertionError("no request may be made without a token")

    monkeypatch.setattr(acn, "http_client", no_network)
    assert acn.main(["--out", str(tmp_path / "out")]) == 0
    assert not (tmp_path / "out" / acn.OUT_NAME).exists()
    assert "skipped" in capsys.readouterr().out


def test_main_writes_parquet_when_token_is_set(tmp_path, monkeypatch):
    monkeypatch.setenv(acn.TOKEN_ENV, "tok")
    fixture = acn.to_sessions([ITEM_1, ITEM_2], "caltech")
    monkeypatch.setattr(acn, "fetch_sessions", lambda sites, token, cache_dir: fixture)
    assert acn.main(["--out", str(tmp_path / "out")]) == 0
    written = pd.read_parquet(tmp_path / "out" / acn.OUT_NAME)
    assert len(written) == 2


def test_documented_endpoint_only():
    assert acn.API_BASE == "https://ev.caltech.edu/api/v1/sessions"
    assert "/ts" not in acn.API_BASE


def test_next_url_resolves_root_relative_href_like_the_live_api():
    """Verified live: the API returns `sessions/caltech?page=2`, relative to the API root."""
    payload = {"_links": {"next": {"title": "next page", "href": "sessions/caltech?page=2"}}}
    assert acn.next_url(payload, "https://ev.caltech.edu/api/v1/sessions/caltech") == (
        "https://ev.caltech.edu/api/v1/sessions/caltech?page=2"
    )
    assert acn.next_url({"_links": {}}, "https://ev.caltech.edu/api/v1/sessions/caltech") is None
