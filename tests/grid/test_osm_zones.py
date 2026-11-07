"""GRI-58: OSM grid fetcher (offline, injected Overpass client) and real/assumed grid zones."""
import h3
import numpy as np
import pandas as pd
import pytest

from gridsight.agent import real_data as rd
from gridsight.contracts.schemas import validate
from gridsight.data import fetch_grid_osm as fg
from gridsight.grid import osm_zones
from gridsight.grid.sensitivity import rating_sensitivity, to_markdown
from gridsight.planning.heuristic_demand import build_cells
from gridsight.reports import grid_inputs_section

BBOX = [44.40, 26.05, 44.48, 26.15]
CENTRE = (44.43, 26.10)
RAW = {"elements": [
    {"type": "node", "id": 1, "lat": 44.43, "lon": 26.10, "tags": {"power": "transformer"}},
    {"type": "way", "id": 2, "center": {"lat": 44.44, "lon": 26.11},
     "tags": {"power": "substation", "substation": "minor_distribution"}},
    {"type": "node", "id": 3, "lat": 44.43, "lon": 26.101,
     "tags": {"power": "substation", "substation": "heat-exchanger"}},
    {"type": "node", "id": 4, "lat": 44.43, "lon": 26.102,
     "tags": {"power": "substation", "substation": "transmission"}},
    {"type": "node", "id": 5, "lat": 50.0, "lon": 26.10, "tags": {"power": "transformer"}},        # outside bbox
    {"type": "node", "id": 6, "lat": 44.43, "lon": 26.10, "tags": {"amenity": "cafe"}},           # not power
]}


def _cells(n=6):
    ids = sorted(h3.grid_disk(h3.latlng_to_cell(*CENTRE, 8), 2))[:n]
    k = np.arange(n, dtype=float)
    return pd.DataFrame(dict(h3_id=ids, city="bucharest", poi_retail=k * 4, poi_office=k, poi_restaurant=k,
                             poi_parking=k, road_density=5.0 + k, dist_main_road_m=100.0))


def _osm():
    return fg.parse(RAW["elements"], BBOX)


def _osm_near(cells):
    """OSM frame plus one transformer 40 m from the centre of the first cell."""
    lat, lon = h3.cell_to_latlng(cells.h3_id.iloc[0])
    row = dict(osm_id="node/99", kind="transformer", lat=lat + 0.0003, lon=lon, voltage=None, substation_tag=None)
    return pd.concat([_osm(), pd.DataFrame([row])], ignore_index=True)


def test_parse_keeps_power_elements_inside_bbox():
    df = _osm()
    assert sorted(df.osm_id) == ["node/1", "node/3", "node/4", "way/2"]
    assert list(df.columns) == fg.COLUMNS


def test_fetch_caches_and_retries(tmp_path):
    calls = []

    def flaky(q):
        calls.append(q)
        if len(calls) < 3:
            raise OSError("502")
        return RAW

    sleeps = []
    df = fg.fetch(BBOX, overpass=flaky, cache_dir=tmp_path, sleep=sleeps.append)
    assert len(calls) == 3 and len(sleeps) == 2 and len(df) == 4
    assert 'power"="substation' in calls[0] and 'power"="transformer' in calls[0]
    again = fg.fetch(BBOX, overpass=lambda q: pytest.fail("cache must be used"), cache_dir=tmp_path)
    assert len(again) == 4


def test_coverage_counts():
    cov = fg.coverage(_osm(), BBOX)
    assert cov["n_substation"] == 3 and cov["n_transformer"] == 1
    assert 0 < cov["res7_share"] <= 1


def test_distribution_filter_drops_heat_and_transmission():
    assert sorted(osm_zones.distribution_elements(_osm()).osm_id) == ["node/1", "way/2"]


def test_zones_use_osm_position_where_near_else_assumed():
    cells = _cells()
    osm = _osm_near(cells)
    z = rd.grid_zones_for(cells, osm)
    validate("grid_zones", z)
    assert set(z.transformer_source) == {"osm", "assumed"}
    real = z[z.transformer_source == "osm"]
    assert real.transformer_id.str.startswith("T_osm_").all()
    assert "T_osm_node99" in set(real.transformer_id)
    assert (z.rating_source == "assumed").all() and (z.profile_source == "assumed").all()
    assert z.groupby("transformer_id").rated_kva.nunique().eq(1).all()
    assert set(z.rated_kva) <= set(rd.RATINGS_KVA)
    far = osm.assign(lat=osm.lat + 1.0)                      # elements far from every cell never match
    assert (rd.grid_zones_for(cells, far).transformer_source == "assumed").all()


def test_no_osm_file_is_the_old_h3_rule():
    z = rd.grid_zones_for(_cells())
    assert (z.transformer_source == "assumed").all()
    assert "REAL: 0" in rd.grid_provenance(z)


def test_provenance_counts_real():
    c = _cells()
    z = rd.grid_zones_for(c, _osm_near(c))
    n = (z.drop_duplicates("transformer_id").transformer_source == "osm").sum()
    assert f"REAL: {n} transformer positions" in rd.grid_provenance(z)


def test_sensitivity_and_report_section(tmp_path):
    cells = build_cells(_cells(4), None, None, 8, anchor=40_000.0)
    zones = rd.grid_zones_for(cells, _osm_near(cells))
    ts = pd.date_range("2025-06-12", periods=24, freq="h", tz="UTC")
    df = rating_sensitivity(cells, zones, ts, scales=(0.5, 1.0, 2.0))
    assert list(df.rating_scale) == [0.5, 1.0, 2.0]
    assert df.same_sites_as_base.iloc[1]
    assert df.feasible_assessments.is_monotonic_increasing   # a larger rating never makes a site less feasible
    assert "rating_scale" in to_markdown(df)
    zones.to_csv(tmp_path / "grid_zones.csv", index=False)
    df.to_csv(tmp_path / "grid_sensitivity.csv", index=False)
    text = "\n".join(grid_inputs_section(tmp_path))
    assert "REAL" in text and "ASSUMED" in text and "Sensitivity" in text


def test_report_section_empty_for_old_outputs(tmp_path):
    pd.DataFrame(dict(h3_id=["a"], transformer_id=["T"], rated_kva=[250.0], base_load_profile_id="x")
                 ).to_csv(tmp_path / "grid_zones.csv", index=False)
    assert grid_inputs_section(tmp_path) == []
