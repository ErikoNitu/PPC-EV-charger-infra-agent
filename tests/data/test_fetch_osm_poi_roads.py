"""D5 fetcher on a small hand-made Overpass-style fixture (no network)."""
import json
from pathlib import Path

import pandas as pd
import pytest

from gridsight.contracts.schemas import validate
from gridsight.data import fetch_osm_poi_roads as osm

FIXTURE = json.loads((Path(__file__).parents[1] / "fixtures" / "osm_overpass_sample.json").read_text())
BBOX = [44.43, 26.09, 44.44, 26.11]
CELL_A, CELL_B = "881eeeb6b1fffff", "881eeeb6b5fffff"


def fake_client(url, query):
    assert url == osm.OVERPASS_URL
    return FIXTURE["roads"] if "highway" in query else FIXTURE["pois"]


@pytest.fixture(scope="module")
def df():
    return osm.fetch("testville", BBOX, 8, client=fake_client)


def test_one_row_per_cell_and_contract(df):
    assert set(df.h3_id) == {CELL_A, CELL_B}
    assert df.h3_id.is_unique
    osm.check_contract(df)
    full = df.assign(population=0.0, existing_chargers=0, existing_power_kw=0.0, label_kwh=float("nan"))
    validate("cells", full)


def test_poi_counts(df):
    a, b = df.set_index("h3_id").loc[CELL_A], df.set_index("h3_id").loc[CELL_B]
    assert (a.poi_retail, a.poi_office, a.poi_restaurant, a.poi_parking) == (2, 1, 1, 1)
    assert (b.poi_retail, b.poi_office, b.poi_restaurant, b.poi_parking) == (1, 0, 1, 0)  # bench ignored


def test_road_features(df):
    a, b = df.set_index("h3_id").loc[CELL_A], df.set_index("h3_id").loc[CELL_B]
    assert a.road_density > 0 and b.road_density > 0
    assert a.dist_main_road_m < 50  # primary road runs through cell A
    assert b.dist_main_road_m > 300  # only a residential road near B, main road ~600 m away
    assert (df.dist_main_road_m <= osm.NO_MAIN_ROAD_M).all()


def test_no_roads_gives_cap():
    out = osm.aggregate("t", BBOX, 8, {"elements": []}, {"elements": []})
    assert (out.dist_main_road_m == osm.NO_MAIN_ROAD_M).all()
    assert (out.road_density == 0).all() and (out.poi_retail == 0).all()


def test_cache_avoids_second_download(tmp_path):
    calls = []

    def counting(url, query):
        calls.append(query)
        return fake_client(url, query)

    osm.fetch("c", BBOX, 8, client=counting, cache_dir=tmp_path)
    osm.fetch("c", BBOX, 8, client=counting, cache_dir=tmp_path)
    assert len(calls) == 2


def test_cli_writes_parquet(tmp_path, monkeypatch):
    monkeypatch.setattr(osm, "http_client", fake_client)
    monkeypatch.setattr(osm, "fetch", lambda city, bbox, res, cache_dir=None: osm.aggregate(
        city, bbox, res, FIXTURE["pois"], FIXTURE["roads"]))
    osm.main(["--out", str(tmp_path)])
    out = pd.read_parquet(tmp_path / osm.OUT_NAME)
    assert list(out.columns) == ["h3_id", "city", "poi_retail", "poi_office", "poi_restaurant",
                                 "poi_parking", "road_density", "dist_main_road_m"]
