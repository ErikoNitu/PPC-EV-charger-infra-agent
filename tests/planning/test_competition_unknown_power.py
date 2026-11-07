"""GRI-56: chargers of unknown power must still count as competition, never as 0 kW."""
import h3
import pandas as pd

from gridsight.data import fetch_stations as st
from gridsight.planning.heuristic_demand import existing_chargers
from gridsight.planning.site_scoring import COMPETITION_SCALE_KW

RES = 8
LAT, LON = 44.43, 26.10
BBOX = [44.0, 26.0, 45.0, 27.0]


def _stations(powers):
    return pd.DataFrame({"station_id": [f"s{i}" for i in range(len(powers))], "city": "b", "lat": LAT, "lon": LON,
                         "max_power_kw": powers, "n_connectors": 1, "operator": None, "source": "openstreetmap"})


def _cells():
    return pd.DataFrame({"h3_id": [h3.latlng_to_cell(LAT, LON, RES)]})


def _osm(tags):
    el = {"type": "node", "id": 1, "lat": LAT, "lon": LON, "tags": {"amenity": "charging_station", **tags}}
    return st.parse_osm([el], "b", BBOX)[0]


def test_cell_with_only_unknown_power_stations_is_not_zero_competition():
    out = existing_chargers(_cells(), _stations([0.0, 0.0, float("nan")]), RES)
    assert out.existing_chargers.iloc[0] == 3
    assert out.existing_power_kw.iloc[0] == 3 * st.DEFAULT_CONNECTOR_KW
    assert 1.0 - out.existing_power_kw.iloc[0] / COMPETITION_SCALE_KW < 1.0


def test_known_power_is_unchanged():
    out = existing_chargers(_cells(), _stations([22.0, 50.0]), RES)
    assert out.existing_power_kw.iloc[0] == 72.0


def test_osm_unknown_power_is_never_zero_and_flows_into_competition():
    row = _osm({"operator": "x"})
    assert (row["max_power_kw"], row["power_source"]) == (st.DEFAULT_CONNECTOR_KW, "default-per-connector")
    out = existing_chargers(_cells(), st.to_frame([row]), RES)
    assert out.existing_power_kw.iloc[0] > 0


def test_socket_output_is_tagged():
    row = _osm({"socket:type2": "2", "socket:type2:output": "11 kW", "socket:chademo:output": "50 kW"})
    assert (row["max_power_kw"], row["power_source"]) == (50.0, "tagged")


def test_charging_station_output_is_tagged():
    row = _osm({"capacity": "2", "charging_station:output": "22 kW", "socket:type2": "2"})
    assert (row["max_power_kw"], row["power_source"]) == (22.0, "tagged")


def test_socket_types_without_output_are_imputed_with_highest_typical():
    row = _osm({"socket:type2": "1", "socket:type2_combo": "5"})
    assert (row["max_power_kw"], row["power_source"]) == (50.0, "imputed-socket")
    assert row["n_connectors"] == 6
    row = _osm({"socket:type2": "2"})
    assert (row["max_power_kw"], row["power_source"]) == (st.TYPICAL_SOCKET_KW["type2"], "imputed-socket")


def test_socket_current_and_unknown_types_are_not_imputed():
    row = _osm({"socket:type2_combo:current": "dc", "socket:weird": "1"})
    assert row["power_source"] == "default-per-connector"


def test_capacity_only_uses_default_per_connector():
    row = _osm({"capacity": "4"})
    assert (row["max_power_kw"], row["n_connectors"], row["power_source"]) == (
        st.DEFAULT_CONNECTOR_KW, 4, "default-per-connector")


def test_ocm_zero_power_gets_default():
    poi = {"ID": 1, "AddressInfo": {"Latitude": LAT, "Longitude": LON}, "Connections": [{"PowerKW": 0}]}
    row = st.parse_ocm([poi], "b", BBOX)[0]
    assert (row["max_power_kw"], row["power_source"]) == (st.DEFAULT_CONNECTOR_KW, "default-per-connector")
    poi["Connections"] = [{"PowerKW": 50}]
    assert st.parse_ocm([poi], "b", BBOX)[0]["power_source"] == "tagged"
