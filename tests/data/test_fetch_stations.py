"""D4 stations fetcher on hand-made OpenChargeMap and Overpass fixtures (no network, no real key)."""
import json
from pathlib import Path

import pandas as pd
import pytest

from gridsight.contracts.schemas import validate
from gridsight.data import fetch_stations as st

FIX = Path(__file__).parents[1] / "fixtures"
OCM = json.loads((FIX / "ocm_poi_sample.json").read_text())
OSM = json.loads((FIX / "osm_charging_sample.json").read_text())
BBOX = [44.40, 26.05, 44.48, 26.15]  # south, west, north, east


def fake_ocm(params, key):
    assert key == "test-key"
    return OCM


def fake_reference(key):
    assert key in ("test-key", "secret", "k")
    return {"Operators": [{"ID": 7, "Title": "Fixture Operator"}]}


def fake_overpass(query):
    assert "charging_station" in query and "44.4" in query
    return OSM


def fetch_all(**kw):
    return st.fetch("testville", BBOX, api_key="test-key", ocm_client=fake_ocm, overpass=fake_overpass,
                    ocm_reference=fake_reference, **kw)


def test_contract_and_ids():
    df = fetch_all()
    st.check_contract(df)
    validate("stations", df)
    assert list(df.columns) == st.COLUMNS
    assert df.station_id.is_unique
    # OCM 1001 kept; OSM 2001 (about 14 m away) dropped as a duplicate; 1003, 2004 outside bbox;
    # 2005 is parking, not a charger.
    assert sorted(df.station_id) == ["ocm:1001", "ocm:1002", "osm:node/2003", "osm:way/2002"]


def test_openchargemap_mapping():
    df = fetch_all().set_index("station_id")
    a = df.loc["ocm:1001"]
    assert (a.n_connectors, a.max_power_kw, a.operator, a.source) == (4, 50.0, "Electric Blue", "openchargemap")
    b = df.loc["ocm:1002"]
    assert (b.n_connectors, b.max_power_kw, b.operator) == (1, 22.0, None)  # Quantity null counts as 1


def test_osm_mapping_and_power_units():
    df = fetch_all().set_index("station_id")
    w = df.loc["osm:way/2002"]
    assert (w.n_connectors, w.max_power_kw, w.source) == (2, 50.0, "openstreetmap")  # 50000 W -> 50 kW
    n = df.loc["osm:node/2003"]
    assert (n.n_connectors, n.max_power_kw, n.operator) == (1, st.DEFAULT_CONNECTOR_KW, None)  # nothing tagged: documented fallbacks
    assert n.power_source == "default-per-connector"


@pytest.mark.parametrize("text,expected", [("22 kW", 22.0), ("50000 W", 50.0), ("22", 22.0),
                                           ("7.4kW", 7.4), ("22000", 22.0), ("fast", None)])
def test_parse_power_kw(text, expected):
    assert st.parse_power_kw(text) == expected


def test_capacity_beats_socket_counts():
    assert st._osm_connectors({"capacity": "4", "socket:type2": "1"}) == 4
    assert st._osm_connectors({"socket:type2": "2", "socket:type2:output": "22 kW"}) == 2  # output key is not a count


def test_without_key_ocm_is_skipped_and_osm_still_runs():
    def no_ocm(params, key):
        raise AssertionError("OpenChargeMap must not be called without a key")

    df = st.fetch("testville", BBOX, api_key=None, ocm_client=no_ocm, overpass=fake_overpass)
    assert set(df.source) == {"openstreetmap"}
    validate("stations", df)


def test_key_is_sent_in_header_not_url():
    seen = {}

    def ocm_url_capture(params, key):
        seen["params"] = params
        return []

    st.fetch("testville", BBOX, api_key="secret", ocm_client=ocm_url_capture, overpass=fake_overpass,
             ocm_reference=fake_reference)
    assert "key" not in seen["params"] and "secret" not in json.dumps(seen["params"])
    assert seen["params"]["boundingbox"] == "(44.48,26.05),(44.4,26.15)"


def test_ocm_result_cap_fails_loudly(monkeypatch):
    monkeypatch.setattr(st, "OCM_MAX_RESULTS", 3)
    with pytest.raises(ValueError, match="truncated"):
        st.fetch("c", BBOX, api_key="k", ocm_client=lambda p, k: OCM, overpass=fake_overpass,
                 ocm_reference=fake_reference)


def test_empty_answers_still_validate():
    df = st.fetch("c", BBOX, api_key=None, overpass=lambda q: {"elements": []})
    assert df.empty
    validate("stations", df)


def test_cache_avoids_second_download(tmp_path):
    calls = []

    def counting(query):
        calls.append(query)
        return OSM

    st.fetch("c", BBOX, api_key=None, overpass=counting, cache_dir=tmp_path)
    st.fetch("c", BBOX, api_key=None, overpass=counting, cache_dir=tmp_path)
    assert len(calls) == 1


def test_cities_from_config_defaults_to_city_bbox():
    assert st.cities_from_config({"city": "bucharest", "bbox": BBOX}) == [("bucharest", BBOX)]
    cfg = {"city": "bucharest", "bbox": BBOX, "cities": [{"city": "x", "bbox": BBOX}]}
    assert st.cities_from_config(cfg) == [("x", BBOX)]


def test_cli_writes_parquet_without_key(tmp_path, monkeypatch):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(f"city: testville\nbbox: {BBOX}\nh3_resolution: 8\n")
    monkeypatch.delenv(st.OCM_KEY_ENV, raising=False)
    monkeypatch.setattr(st, "http_overpass", fake_overpass)
    monkeypatch.setattr(st, "http_ocm", lambda p, k: pytest.fail("no key, no call"))
    st.main(["--out", str(tmp_path / "out"), "--config", str(cfg), "--cache-dir", str(tmp_path / "raw")])
    out = pd.read_parquet(tmp_path / "out" / st.OUT_NAME)
    assert list(out.columns) == st.COLUMNS
    assert set(out.source) == {"openstreetmap"}


def _row(sid, lat, lon, kw, how, operator=None, source="openstreetmap"):
    return {"station_id": sid, "city": "c", "lat": lat, "lon": lon, "max_power_kw": kw, "n_connectors": 1,
            "operator": operator, "source": source, "power_source": how}


def test_operator_names_resolve_from_reference_data():
    pois = [{"ID": 9, "OperatorID": 7, "AddressInfo": {"Latitude": 44.44, "Longitude": 26.1},
             "Connections": [{"PowerKW": 22}]}]
    rows = st.parse_ocm(pois, "c", BBOX, st.operator_names(fake_reference("k")))
    assert rows[0]["operator"] == "Fixture Operator"


def test_reference_data_is_cached(tmp_path):
    calls = []

    def ref(key):
        calls.append(key)
        return fake_reference(key)

    for _ in range(2):
        st.fetch("c", BBOX, api_key="k", ocm_client=lambda p, k: OCM, overpass=fake_overpass,
                 ocm_reference=ref, cache_dir=tmp_path)
    assert len(calls) == 1


def test_dedup_needs_distance_and_compatible_operator():
    ocm = [_row("ocm:1", 44.4400, 26.1000, 50.0, "tagged", "Enel X", "openchargemap")]
    near_same = _row("osm:a", 44.4401, 26.1001, 22.0, "tagged", "enel x")
    near_unknown = _row("osm:b", 44.4401, 26.1001, 11.0, "default-per-connector")
    near_other = _row("osm:c", 44.4401, 26.1001, 22.0, "tagged", "Electric Blue")
    far_same = _row("osm:d", 44.4500, 26.1000, 22.0, "tagged", "Enel X")
    _, kept, n = st.merge_osm_into_ocm([near_same, near_unknown, near_other, far_same], ocm)
    assert n == 2
    assert [r["station_id"] for r in kept] == ["osm:c", "osm:d"]


def test_ocm_power_replaces_osm_and_osm_fills_unknown_ocm_power():
    known = _row("ocm:1", 44.44, 26.10, 50.0, "tagged", None, "openchargemap")
    unknown = _row("ocm:2", 44.45, 26.10, 11.0, "default-per-connector", None, "openchargemap")
    osm_a = _row("osm:a", 44.44, 26.10, 7.0, "tagged", "Lidl")
    osm_b = _row("osm:b", 44.45, 26.10, 22.0, "tagged", "Lidl")
    ocm, kept, n = st.merge_osm_into_ocm([osm_a, osm_b], [known, unknown])
    assert n == 2 and kept == []
    by = {r["station_id"]: r for r in ocm}
    assert (by["ocm:1"]["max_power_kw"], by["ocm:1"]["power_source"]) == (50.0, "tagged")
    assert (by["ocm:2"]["max_power_kw"], by["ocm:2"]["power_source"]) == (22.0, "tagged-osm")
    assert by["ocm:1"]["operator"] == "Lidl" and by["ocm:1"]["source"] == "openchargemap"
